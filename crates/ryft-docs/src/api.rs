//! The API reference: the `check api` command and the host-only rustdoc subset that `build --api` adds to the site.
//!
//! `check api` reads the reviewed feature profile in `docs/api.toml` and compares it with the public library set that
//! `cargo metadata` reports. It then builds each rustdoc artifact with one Cargo invocation in its own target
//! directory, so that rustdoc writes coherent navigation, search and implementor indexes. It checks the warnings, the
//! crate directories, the search index and representative feature-gated pages of each artifact, measures its size and
//! writes a manifest beside it. Finally, it packages the publishable crates and compares the files that each archive
//! must carry with their sources.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::book::SITE_PREFIX;
use crate::process::{Measurement, directory_bytes, run, tail};
use crate::{Error, Options, Repository, copy_tree, files_under, remove_tree};

/// The packages of the host-only rustdoc subset.
const SUBSET_PACKAGES: [&str; 5] = ["ryft", "ryft-core", "ryft-kernels", "ryft-macros", "ryft-optimizers"];

/// The rustdoc lints that the profile must deny in both artifacts.
const REQUIRED_DENIED_LINTS: [&str; 3] =
    ["rustdoc::broken_intra_doc_links", "rustdoc::private_intra_doc_links", "rustdoc::redundant_explicit_links"];

/// Features and optional dependencies that no profile package may enable. They generate the native bindings and need
/// build dependencies that a documentation build must not have.
const EXCLUDED_FEATURES: [&str; 2] = ["generate-bindings", "bindgen"];

/// The files that every package archive must carry, compared byte for byte with the repository originals.
const LEGAL_FILES: [&str; 3] = ["LICENSE-APACHE", "LICENSE-MIT", "NOTICE"];

/// The package that is a development tool and never part of the API reference.
const TOOL_PACKAGE: &str = "ryft-docs";

/// The environment variable that makes this tool act as the rustdoc of `check api`. It maps each documented crate to
/// the documented crates that it depends on, as JSON.
const RUSTDOC_ORDER: &str = "RYFT_DOCS_RUSTDOC_ORDER";

/// How long the rustdoc wrapper waits for the documentation of a dependency to start. Past it, rustdoc runs anyway,
/// and the links that it could not place make the check fail instead of hanging the build.
const DEPENDENCY_WAIT: Duration = Duration::from_secs(120);

/// The two rustdoc artifacts that `check api` builds from the same profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Artifact {
    /// The libraries whose profile entry sets `pages = true`, published at `/ryft/api/` beside the book.
    Pages,

    /// Every public library, offered as a download.
    Complete,
}

impl Artifact {
    /// Every artifact, in the order that `check api` builds them.
    const ALL: [Self; 2] = [Self::Pages, Self::Complete];

    /// Returns the artifact that `name` names on the command line.
    pub(crate) fn parse(name: &str) -> Option<Self> {
        match name {
            "pages" => Some(Self::Pages),
            "complete" => Some(Self::Complete),
            _ => None,
        }
    }

    /// Returns the name of this artifact, which also names its directory under the work directory.
    fn name(self) -> &'static str {
        match self {
            Self::Pages => "pages",
            Self::Complete => "complete",
        }
    }

    /// Returns whether this artifact documents `package`.
    fn includes(self, package: &ProfilePackage) -> bool {
        match self {
            Self::Pages => package.pages,
            Self::Complete => true,
        }
    }
}

/// Runs `check api`, which builds both rustdoc artifacts in isolated directories and checks their warnings, crates,
/// gated pages, search indexes, sizes and the package archives.
pub(crate) fn check(repository: &Repository, options: &Options) -> Result<(), Error> {
    let profile = Profile::load(repository)?;
    let metadata = Metadata::parse(repository.metadata()?)?;
    let problems = profile.compare(&metadata);
    if !problems.is_empty() {
        return Err(Error::check(format!("docs/api.toml does not match the workspace:\n  {}", problems.join("\n  "))));
    }
    println!("  ok  docs/api.toml lists the {} public libraries and their features", profile.packages.len());

    let work = options.work_directory(repository)?.join("api");
    let environment = BuildEnvironment::detect(repository, options)?;
    let mut measurements = Vec::new();
    let mut failures = Vec::new();
    let mut manifests = Vec::new();
    let artifacts = options.artifact().map_or(Artifact::ALL.to_vec(), |artifact| vec![artifact]);
    for artifact in artifacts {
        let directory = work.join(artifact.name());
        match build_artifact(
            repository,
            options,
            &profile,
            &metadata,
            &environment,
            artifact,
            &directory,
            &mut measurements,
        ) {
            Ok((manifest, problems)) => {
                let path = directory.join("manifest.json");
                let mut text = serde_json::to_string_pretty(&manifest).unwrap();
                text.push('\n');
                std::fs::write(&path, text).map_err(Error::io(&path))?;
                print_artifact(&manifest, &directory, &problems);
                failures.extend(problems.into_iter().map(|problem| format!("{} artifact: {problem}", artifact.name())));
                manifests.push(manifest);
            }
            Err(error) => {
                println!("  FAILED  {} artifact: {error}", artifact.name());
                failures.push(format!("{} artifact: {error}", artifact.name()));
            }
        }
    }

    // The budget covers what Pages serves: the Pages artifact and the book. The book counts only when a built site is
    // in the work directory, and then without the `api/` subset that `build --api` adds.
    let book = options.work_directory(repository)?.join("site").join(SITE_PREFIX);
    let book_bytes = if book.is_dir() { Some(book_bytes(&book)?) } else { None };
    if let Some(pages) = manifests.iter().find(|manifest| manifest.artifact == Artifact::Pages.name()) {
        match budget_problem(pages.bytes, book_bytes, profile.budget_bytes) {
            Some(problem) => {
                println!("  FAILED  {problem}");
                failures.push(problem);
            }
            None => println!(
                "  ok  Pages artifact {} bytes and book {} within the budget of {} bytes",
                grouped(pages.bytes),
                book_bytes.map_or("not measured (no built site in the work directory)".to_string(), |bytes| {
                    format!("{} bytes", grouped(bytes))
                }),
                grouped(profile.budget_bytes),
            ),
        }
    }

    let mut packages = Vec::new();
    if options.skip_packages() {
        println!("  --  package check skipped (`--skip-packages`)");
    } else {
        match check_packages(repository, options, &metadata, &environment, &work, &mut measurements) {
            Ok(results) => {
                for result in &results {
                    if result.problems.is_empty() {
                        println!("  ok  package {}", result.archive);
                    } else {
                        println!(
                            "  FAILED  package {}:\n        {}",
                            result.archive,
                            result.problems.join("\n        ")
                        );
                        failures.extend(result.problems.iter().map(|problem| format!("{}: {problem}", result.archive)));
                    }
                }
                packages = results;
            }
            Err(error) => {
                println!("  FAILED  package check: {error}");
                failures.push(format!("package check: {error}"));
            }
        }
    }

    options.write_report(&ApiReport { commands: measurements, artifacts: manifests, book_bytes, packages })?;
    if failures.is_empty() {
        Ok(())
    } else {
        let count = if failures.len() == 1 { "1 problem".to_string() } else { format!("{} problems", failures.len()) };
        Err(Error::check(format!("`check api` found {count}:\n  {}", failures.join("\n  "))))
    }
}

// TODO(eaplatanios): Copy the Pages artifact of `check api` into the site instead, once the site is deployed.
/// Runs rustdoc on behalf of Cargo when `check api` names this tool as its rustdoc, and returns the exit code to end
/// with. Returns `None` when this process is not such a wrapper.
///
/// Rustdoc links to the items of another crate only if the documentation directory of that crate exists when it starts
/// rendering. Otherwise it leaves the item path as the link target. Cargo starts rustdoc for a crate once its
/// dependencies have been checked, not documented, and it removes the directory of each crate that it documents. When
/// the dependencies are already compiled, every crate starts at once, and the links between them depend on timing.
/// The wrapper therefore waits until each documented dependency has started rendering, which keeps one Cargo
/// invocation per artifact and makes its links deterministic.
pub(crate) fn rustdoc_wrapper() -> Option<ExitCode> {
    let order = std::env::var(RUSTDOC_ORDER).ok()?;
    let order = serde_json::from_str::<BTreeMap<String, Vec<String>>>(&order).unwrap_or_default();
    let arguments = std::env::args_os().skip(1).collect::<Vec<_>>();
    let value = |flag: &str| arguments.windows(2).find(|pair| pair[0] == flag).map(|pair| PathBuf::from(&pair[1]));
    if let (Some(name), Some(output)) = (value("--crate-name"), value("-o")) {
        let started = Instant::now();
        for dependency in order.get(&*name.to_string_lossy()).into_iter().flatten() {
            while !output.join(dependency).is_dir() && started.elapsed() < DEPENDENCY_WAIT {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    Some(match Command::new("rustdoc").args(&arguments).status() {
        Ok(status) => ExitCode::from(u8::try_from(status.code().unwrap_or(1)).unwrap_or(1)),
        Err(error) => {
            eprintln!("error: `rustdoc` could not start: {error}");
            ExitCode::FAILURE
        }
    })
}

/// Builds rustdoc for the host-only crates under `api/` of the site.
///
/// This is a prototype of the layout, not the Pages profile. It lets the link check resolve the guide's API links.
pub(crate) fn build_subset(
    repository: &Repository,
    options: &Options,
    site: &Path,
    measurements: &mut Vec<Measurement>,
) -> Result<(), Error> {
    let target = options.work_directory(repository)?.join("target").join("api");
    let mut command = Command::new("cargo");
    command.args(["doc", "--locked", "--lib", "--no-deps", "--no-default-features"]);
    for package in SUBSET_PACKAGES {
        command.args(["-p", package]);
    }
    command
        .current_dir(repository.root())
        .env("CARGO_TARGET_DIR", &target)
        .env("RUSTDOCFLAGS", "-D rustdoc::broken_intra_doc_links");
    repository.toolchain_environment(&mut command)?;
    let (code, _, stderr) = run(&mut command, options.timeout(), Some((measurements, "cargo doc")))?;
    if code != 0 {
        return Err(Error::check(format!("`cargo doc` failed:\n{}", tail(&stderr))));
    }
    let destination = site.join(SITE_PREFIX).join("api");
    remove_tree(&destination)?;
    copy_tree(&target.join("doc"), &destination)
}

/// The reviewed feature profile of the API reference, read from `docs/api.toml`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Profile {
    budget_bytes: u64,
    denied_lints: Vec<String>,
    packages: Vec<ProfilePackage>,
    #[serde(default)]
    known_warnings: Vec<Warning>,
}

impl Profile {
    /// Reads and validates `docs/api.toml`.
    fn load(repository: &Repository) -> Result<Self, Error> {
        let path = repository.docs().join("api.toml");
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        Self::parse(&text)
    }

    /// Parses a profile and checks what it can check without the workspace.
    fn parse(text: &str) -> Result<Self, Error> {
        let profile: Self = toml::from_str(text)
            .map_err(|error| Error::check(format!("docs/api.toml is not a valid profile: {error}")))?;
        let mut problems = Vec::new();
        for lint in REQUIRED_DENIED_LINTS {
            if !profile.denied_lints.iter().any(|denied| denied == lint) {
                problems.push(format!("`denied-lints` must contain `{lint}`"));
            }
        }
        let mut names = BTreeSet::new();
        for package in &profile.packages {
            if !names.insert(package.name.as_str()) {
                problems.push(format!("package `{}` is listed twice", package.name));
            }
            let mut features = BTreeSet::new();
            for feature in &package.features {
                if !features.insert(feature) {
                    problems.push(format!("package `{}` lists feature `{feature}` twice", package.name));
                }
            }
            let texts = package.gated_text.iter().map(|text| &text.page);
            for page in package.gated_pages.iter().chain(texts) {
                if page.starts_with('/') || page.split('/').any(|part| part == ".." || part.is_empty()) {
                    problems.push(format!(
                        "package `{}` names the gated page `{page}`, which is not a relative path",
                        package.name
                    ));
                }
            }
        }
        let mut warnings = BTreeSet::new();
        for warning in &profile.known_warnings {
            if !warnings.insert(warning) {
                problems.push(format!("known warning {warning} is listed twice"));
            }
        }
        if problems.is_empty() {
            Ok(profile)
        } else {
            Err(Error::check(format!("docs/api.toml is not a valid profile:\n  {}", problems.join("\n  "))))
        }
    }

    /// Compares the profile with the public library set of the workspace and returns every difference.
    fn compare(&self, metadata: &Metadata) -> Vec<String> {
        let mut problems = Vec::new();
        let public = metadata.public_libraries().map(|package| package.name.as_str()).collect::<BTreeSet<_>>();
        let listed = self.packages.iter().map(|package| package.name.as_str()).collect::<BTreeSet<_>>();
        for name in public.difference(&listed) {
            problems.push(format!("`{name}` is a public library of the workspace, and docs/api.toml does not list it"));
        }
        for name in listed.difference(&public) {
            problems
                .push(format!("`{name}` is listed in docs/api.toml, and it is not a public library of the workspace"));
        }
        for package in self.packages.iter().filter(|package| public.contains(package.name.as_str())) {
            let declared = &metadata.package(&package.name).unwrap().features;
            for feature in &package.features {
                if !declared.contains_key(feature) {
                    problems.push(format!("`{}` has no feature `{feature}`", package.name));
                }
            }
            for (owner, excluded) in metadata.excluded_features(&package.name, &package.features) {
                problems.push(format!(
                    "`{}` with its profile features enables `{owner}/{excluded}`, which the API reference excludes",
                    package.name,
                ));
            }
        }
        problems
    }

    /// Returns the Cargo arguments that build `artifact`, without the environment.
    fn doc_arguments(&self, artifact: Artifact) -> Vec<String> {
        let mut arguments =
            ["doc", "--locked", "--lib", "--no-deps", "--message-format=json"].map(String::from).to_vec();
        let mut features = Vec::new();
        for package in self.packages.iter().filter(|package| artifact.includes(package)) {
            arguments.extend(["-p".to_string(), package.name.clone()]);
            features.extend(package.features.iter().map(|feature| format!("{}/{feature}", package.name)));
        }
        if !features.is_empty() {
            arguments.extend(["--features".to_string(), features.join(",")]);
        }
        arguments
    }

    /// Returns the `RUSTDOCFLAGS` value that denies the profile's lints.
    fn rustdoc_flags(&self) -> String {
        self.denied_lints.iter().map(|lint| format!("-D {lint}")).collect::<Vec<_>>().join(" ")
    }
}

/// One public library in the profile.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct ProfilePackage {
    name: String,
    #[serde(default)]
    features: Vec<String>,
    pages: bool,
    #[serde(default)]
    gated_pages: Vec<String>,
    #[serde(default)]
    gated_text: Vec<GatedText>,
}

impl ProfilePackage {
    /// Returns the gated checks of this package as `(page, text)` pairs. A page without text only has to exist.
    fn gated_checks(&self) -> impl Iterator<Item = (&str, Option<&str>)> {
        let pages = self.gated_pages.iter().map(|page| (page.as_str(), None));
        pages.chain(self.gated_text.iter().map(|text| (text.page.as_str(), Some(text.text.as_str()))))
    }
}

/// Text that a page of the output must contain only with the profile's features, such as the link that a
/// feature-gated re-export adds to a crate's index.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GatedText {
    page: String,
    text: String,
}

/// A warning that a build reported, or that the profile expects, identified without its line number.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Warning {
    package: String,
    file: String,
    lint: String,
    message: String,
}

impl std::fmt::Display for Warning {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let lint = if self.lint.is_empty() { String::new() } else { format!(" [{}]", self.lint) };
        let file = if self.file.is_empty() { String::new() } else { format!(" in {}", self.file) };
        write!(formatter, "`{}`{file}: {}{lint}", self.package, self.message)
    }
}

/// The parts of `cargo metadata --no-deps` output that the profile check reads.
#[derive(Debug, Deserialize)]
struct Metadata {
    packages: Vec<MetadataPackage>,
}

impl Metadata {
    /// Parses the JSON output of `cargo metadata`.
    fn parse(text: &str) -> Result<Self, Error> {
        serde_json::from_str(text)
            .map_err(|error| Error::check(format!("`cargo metadata` printed unexpected JSON: {error}")))
    }

    /// Returns the workspace package named `name`.
    fn package(&self, name: &str) -> Option<&MetadataPackage> {
        self.packages.iter().find(|package| package.name == name)
    }

    /// Returns the publishable packages, which `cargo package` archives.
    fn publishable(&self) -> impl Iterator<Item = &MetadataPackage> {
        self.packages
            .iter()
            .filter(|package| package.publish.as_ref().is_none_or(|registries| !registries.is_empty()))
    }

    /// Returns the public libraries: publishable packages with a library or procedural macro target, except this tool.
    fn public_libraries(&self) -> impl Iterator<Item = &MetadataPackage> {
        self.publishable().filter(|package| package.name != TOOL_PACKAGE && package.library().is_some())
    }

    /// Maps the crate of each package in `names` to the crates of the other packages in `names` that it depends on,
    /// directly or through other workspace packages. Development dependencies are not followed.
    fn documented_dependencies(&self, names: &[&str]) -> BTreeMap<String, Vec<String>> {
        let mut order = BTreeMap::new();
        for name in names {
            let mut reached = BTreeSet::new();
            let mut pending = vec![*name];
            while let Some(current) = pending.pop() {
                let Some(package) = self.package(current) else { continue };
                for dependency in package.dependencies.iter().filter(|dependency| !dependency.key().is_empty()) {
                    if self.package(&dependency.name).is_some() && reached.insert(dependency.name.as_str()) {
                        pending.push(&dependency.name);
                    }
                }
            }
            let crates = reached
                .into_iter()
                .filter(|dependency| names.contains(dependency) && dependency != name)
                .filter_map(|dependency| self.package(dependency).and_then(MetadataPackage::library))
                .collect();
            if let Some(library) = self.package(name).and_then(MetadataPackage::library) {
                order.insert(library, crates);
            }
        }
        order
    }

    /// Returns the excluded features and optional dependencies, as `(package, name)` pairs, that building `name` with
    /// its defaults and `features` enables in any workspace package.
    ///
    /// This follows Cargo's feature syntax through workspace dependencies. Dependencies from a registry have no
    /// excluded features, so their own features are not followed.
    fn excluded_features(&self, name: &str, features: &[String]) -> BTreeSet<(String, String)> {
        /// A step of the feature walk.
        enum Item {
            /// A package that the build uses, and whether its default features are enabled.
            Package(String, bool),

            /// A feature of a package.
            Feature(String, String),

            /// A dependency of a package, named as the package's features name it.
            Dependency(String, String),
        }

        let mut started = BTreeSet::new();
        let mut enabled = BTreeSet::new();
        let mut dependencies = BTreeSet::new();
        let mut weak = Vec::new();
        let mut pending = vec![Item::Package(name.to_string(), true)];
        pending.extend(features.iter().map(|feature| Item::Feature(name.to_string(), feature.clone())));
        loop {
            while let Some(item) = pending.pop() {
                match item {
                    Item::Package(name, default) => {
                        let Some(package) = self.package(&name) else { continue };
                        if default {
                            pending.push(Item::Feature(name.clone(), "default".to_string()));
                        }
                        if started.insert(name.clone()) {
                            for dependency in package.dependencies.iter().filter(|dependency| !dependency.optional) {
                                pending.push(Item::Dependency(name.clone(), dependency.key().to_string()));
                            }
                        }
                    }
                    Item::Feature(name, feature) => {
                        let Some(package) = self.package(&name) else { continue };
                        if !enabled.insert((name.clone(), feature.clone())) {
                            continue;
                        }
                        for entry in package.features.get(&feature).into_iter().flatten() {
                            if let Some(dependency) = entry.strip_prefix("dep:") {
                                pending.push(Item::Dependency(name.clone(), dependency.to_string()));
                            } else if let Some((dependency, feature)) = entry.split_once('/') {
                                match dependency.strip_suffix('?') {
                                    Some(dependency) => {
                                        weak.push((name.clone(), dependency.to_string(), feature.to_string()))
                                    }
                                    None => {
                                        pending.push(Item::Dependency(name.clone(), dependency.to_string()));
                                        if package.features.contains_key(dependency) {
                                            pending.push(Item::Feature(name.clone(), dependency.to_string()));
                                        }
                                        weak.push((name.clone(), dependency.to_string(), feature.to_string()));
                                    }
                                }
                            } else {
                                pending.push(Item::Feature(name.clone(), entry.clone()));
                            }
                        }
                    }
                    Item::Dependency(name, key) => {
                        let Some(package) = self.package(&name) else { continue };
                        if !dependencies.insert((name.clone(), key.clone())) {
                            continue;
                        }
                        for dependency in package.dependencies.iter().filter(|dependency| dependency.key() == key) {
                            pending.push(Item::Package(dependency.name.clone(), dependency.uses_default_features));
                            pending.extend(
                                dependency
                                    .features
                                    .iter()
                                    .map(|feature| Item::Feature(dependency.name.clone(), feature.clone())),
                            );
                        }
                    }
                }
            }

            // A feature of an optional dependency, written `dependency?/feature`, applies once something else enables
            // the dependency. A plain `dependency/feature` has already enabled it.
            for (name, key, feature) in std::mem::take(&mut weak) {
                if dependencies.contains(&(name.clone(), key.clone())) {
                    let package = self.package(&name).unwrap();
                    for dependency in package.dependencies.iter().filter(|dependency| dependency.key() == key) {
                        pending.push(Item::Feature(dependency.name.clone(), feature.clone()));
                    }
                } else {
                    weak.push((name, key, feature));
                }
            }
            if pending.is_empty() {
                break;
            }
        }
        enabled
            .into_iter()
            .chain(dependencies)
            .filter(|(_, name)| EXCLUDED_FEATURES.contains(&name.as_str()))
            .collect()
    }
}

/// A workspace package as `cargo metadata` describes it.
#[derive(Debug, Deserialize)]
struct MetadataPackage {
    name: String,
    version: String,
    id: String,
    publish: Option<Vec<String>>,
    targets: Vec<MetadataTarget>,
    features: BTreeMap<String, Vec<String>>,
    dependencies: Vec<MetadataDependency>,
    manifest_path: PathBuf,
    readme: Option<String>,
}

impl MetadataPackage {
    /// Returns the crate name of the package's library or procedural macro target, as rustdoc names its directory.
    fn library(&self) -> Option<String> {
        self.targets
            .iter()
            .find(|target| target.kind.iter().any(|kind| kind == "lib" || kind == "proc-macro"))
            .map(|target| target.name.replace('-', "_"))
    }
}

/// A target of a workspace package.
#[derive(Debug, Deserialize)]
struct MetadataTarget {
    name: String,
    kind: Vec<String>,
}

/// A dependency declaration of a workspace package.
#[derive(Debug, Deserialize)]
struct MetadataDependency {
    name: String,
    rename: Option<String>,
    kind: Option<String>,
    optional: bool,
    uses_default_features: bool,
    features: Vec<String>,
}

impl MetadataDependency {
    /// Returns the name that the package's features use for this dependency. Development dependencies take part in
    /// no library build, so they get a key that no feature can name.
    fn key(&self) -> &str {
        if self.kind.as_deref() == Some("dev") {
            return "";
        }
        self.rename.as_deref().unwrap_or(&self.name)
    }
}

/// The facts about the build that every manifest records.
struct BuildEnvironment {
    commit: String,
    dirty: bool,
    toolchain: String,
    target: String,
}

impl BuildEnvironment {
    /// Reads the commit, whether the working tree differs from it, and the pinned toolchain and its host target.
    fn detect(repository: &Repository, options: &Options) -> Result<Self, Error> {
        let mut command = Command::new("git");
        command.args(["status", "--porcelain"]).current_dir(repository.root());
        let (code, status, stderr) = run(&mut command, options.timeout(), None)?;
        if code != 0 {
            return Err(Error::check(format!("`git status` failed:\n{stderr}")));
        }
        let mut command = Command::new("rustc");
        command.arg("-vV").current_dir(repository.root());
        repository.toolchain_environment(&mut command)?;
        let (code, version, stderr) = run(&mut command, options.timeout(), None)?;
        if code != 0 {
            return Err(Error::check(format!("`rustc -vV` failed:\n{stderr}")));
        }
        let field = |name: &str| {
            version
                .lines()
                .find_map(|line| line.strip_prefix(name))
                .map(str::trim)
                .map(String::from)
                .ok_or_else(|| Error::check(format!("`rustc -vV` printed no `{name}` line")))
        };
        Ok(Self {
            commit: repository.revision()?.to_string(),
            dirty: !status.trim().is_empty(),
            toolchain: field("release:")?,
            target: field("host:")?,
        })
    }
}

/// The manifest written beside each artifact, also included in the `--report` file.
#[derive(Debug, Serialize)]
struct Manifest {
    artifact: &'static str,
    commit: String,
    dirty: bool,
    toolchain: String,
    target: String,
    documentation: PathBuf,
    packages: Vec<ManifestPackage>,
    crates: Vec<String>,
    bytes: u64,
    warnings: Vec<Warning>,
}

/// A documented package with the features of its profile and the features that Cargo resolved for it.
#[derive(Debug, Serialize)]
struct ManifestPackage {
    name: String,
    profile_features: Vec<String>,
    resolved_features: Vec<String>,
}

/// What a rustdoc build reported on its message stream.
#[derive(Debug, Default)]
struct Diagnostics {
    warnings: Vec<(Warning, String)>,
    errors: Vec<String>,
    features: BTreeMap<String, Vec<String>>,
}

impl Diagnostics {
    /// Reads Cargo's JSON messages from `stdout` and Cargo's own warnings from `stderr`. Package identifiers are mapped
    /// to names through `metadata`.
    fn parse(stdout: &str, stderr: &str, metadata: &Metadata) -> Self {
        let names = metadata
            .packages
            .iter()
            .map(|package| (package.id.as_str(), package.name.as_str()))
            .collect::<BTreeMap<_, _>>();
        let mut diagnostics = Self::default();
        for line in stdout.lines() {
            let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else { continue };
            let package = message["package_id"].as_str().map(|id| names.get(id).copied().unwrap_or(id)).unwrap_or("");
            match message["reason"].as_str() {
                Some("compiler-message") => {
                    let diagnostic = &message["message"];
                    let rendered = diagnostic["rendered"].as_str().unwrap_or("").to_string();
                    match diagnostic["level"].as_str() {
                        Some("warning") => {
                            let file = diagnostic["spans"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .find(|span| span["is_primary"].as_bool() == Some(true))
                                .and_then(|span| span["file_name"].as_str())
                                .unwrap_or("");
                            let warning = Warning {
                                package: package.to_string(),
                                file: file.to_string(),
                                lint: diagnostic["code"]["code"].as_str().unwrap_or("").to_string(),
                                message: diagnostic["message"].as_str().unwrap_or("").to_string(),
                            };
                            diagnostics.warnings.push((warning, rendered));
                        }
                        Some("error") | Some("error: internal compiler error") => diagnostics.errors.push(rendered),
                        _ => {}
                    }
                }
                Some("compiler-artifact") => {
                    let library = message["target"]["kind"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .any(|kind| kind == "lib" || kind == "proc-macro");
                    if library {
                        let features = message["features"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|feature| feature.as_str().map(String::from))
                            .collect();
                        diagnostics.features.insert(package.to_string(), features);
                    }
                }
                _ => {}
            }
        }

        // Cargo prints its own warnings as text even with JSON messages. The per-crate totals only repeat the
        // diagnostics above.
        for line in stderr.lines() {
            let total = |message: &str| {
                message.split_once(") generated ").is_some_and(|(_, count)| {
                    count.split_whitespace().nth(1).is_some_and(|word| word.starts_with("warning"))
                })
            };
            if let Some(message) = line.strip_prefix("warning: ")
                && !total(message)
            {
                let warning = Warning {
                    package: "cargo".to_string(),
                    file: String::new(),
                    lint: String::new(),
                    message: message.to_string(),
                };
                diagnostics.warnings.push((warning, line.to_string()));
            }
        }
        diagnostics
    }

    /// Returns the distinct warnings that were seen.
    fn seen(&self) -> BTreeSet<Warning> {
        self.warnings.iter().map(|(warning, _)| warning.clone()).collect()
    }
}

/// Builds one artifact and checks it. Returns its manifest and the problems found. An error means that no artifact
/// could be built or measured.
#[allow(clippy::too_many_arguments)]
fn build_artifact(
    repository: &Repository,
    options: &Options,
    profile: &Profile,
    metadata: &Metadata,
    environment: &BuildEnvironment,
    artifact: Artifact,
    directory: &Path,
    measurements: &mut Vec<Measurement>,
) -> Result<(Manifest, Vec<String>), Error> {
    // Cargo's build cache stays, so that a rerun does not compile the dependencies again. The documentation output is
    // always removed, so that nothing from an earlier build or another profile survives in the artifact.
    let target = directory.join("target");
    let documentation = target.join("doc");
    remove_tree(&documentation)?;
    std::fs::create_dir_all(&target).map_err(Error::io(&target))?;

    let packages = profile.packages.iter().filter(|package| artifact.includes(package)).collect::<Vec<_>>();
    let crates = packages
        .iter()
        .map(|package| metadata.package(&package.name).and_then(MetadataPackage::library).unwrap())
        .collect::<BTreeSet<_>>();
    let names = packages.iter().map(|package| package.name.as_str()).collect::<Vec<_>>();
    let order = serde_json::to_string(&metadata.documented_dependencies(&names)).unwrap();
    let wrapper = std::env::current_exe().map_err(Error::io(Path::new("ryft-docs")))?;

    let mut command = Command::new("cargo");
    command.args(profile.doc_arguments(artifact)).current_dir(repository.root());
    repository.toolchain_environment(&mut command)?;
    // Any value of `DOCS_RS` selects the documentation mode of the native build script, which neither downloads nor
    // links native code. It must be set after the toolchain environment, which removes it.
    command
        .env("CARGO_TARGET_DIR", &target)
        .env("RUSTDOCFLAGS", profile.rustdoc_flags())
        .env("DOCS_RS", "1")
        .env("RUSTDOC", wrapper)
        .env(RUSTDOC_ORDER, order);
    let label = format!("cargo doc ({})", artifact.name());
    let (code, stdout, stderr) = run(&mut command, options.timeout(), Some((measurements, &label)))?;
    let diagnostics = Diagnostics::parse(&stdout, &stderr, metadata);
    if code != 0 {
        let mut message = format!("`cargo doc` failed with exit code {code}");
        for error in &diagnostics.errors {
            write!(message, "\n{error}").unwrap();
        }
        if diagnostics.errors.is_empty() {
            write!(message, "\n{}", tail(&stderr)).unwrap();
        }
        return Err(Error::check(message));
    }

    let mut problems = compare_warnings(&profile.known_warnings, &diagnostics);
    let gated = packages
        .iter()
        .flat_map(|package| package.gated_checks().map(|(page, text)| (package.name.as_str(), page, text)))
        .collect::<Vec<_>>();
    problems.extend(check_output(&documentation, &crates, &gated)?);
    let (bytes, _) = directory_bytes(&documentation)?;
    let manifest = Manifest {
        artifact: artifact.name(),
        commit: environment.commit.clone(),
        dirty: environment.dirty,
        toolchain: environment.toolchain.clone(),
        target: environment.target.clone(),
        documentation,
        packages: packages
            .iter()
            .map(|package| ManifestPackage {
                name: package.name.clone(),
                profile_features: package.features.clone(),
                resolved_features: diagnostics.features.get(&package.name).cloned().unwrap_or_default(),
            })
            .collect(),
        crates: crates.into_iter().collect(),
        bytes,
        warnings: diagnostics.seen().into_iter().collect(),
    };
    Ok((manifest, problems))
}

/// Prints what one artifact contains and the problems that its checks found.
fn print_artifact(manifest: &Manifest, directory: &Path, problems: &[String]) {
    let status = if problems.is_empty() { "ok" } else { "FAILED" };
    println!(
        "  {status}  {} artifact: {} crates, {} bytes, {} distinct warnings, at {}",
        manifest.artifact,
        manifest.crates.len(),
        grouped(manifest.bytes),
        manifest.warnings.len(),
        manifest.documentation.display(),
    );
    println!("        crates: {}", manifest.crates.join(", "));
    println!("        manifest: {}", directory.join("manifest.json").display());
    for problem in problems {
        println!("        {problem}");
    }
}

/// Compares the warnings of a build with the known list. Every other warning, and every known warning that the build
/// no longer reports, is a problem.
fn compare_warnings(known: &[Warning], diagnostics: &Diagnostics) -> Vec<String> {
    let known = known.iter().collect::<BTreeSet<_>>();
    let mut problems = Vec::new();
    let mut reported = BTreeSet::new();
    for (warning, rendered) in &diagnostics.warnings {
        if !known.contains(warning) && reported.insert(warning) {
            problems.push(format!("unexpected warning {warning}\n{}", rendered.trim_end()));
        }
    }
    let seen = diagnostics.seen();
    for warning in known {
        if !seen.contains(warning) {
            problems.push(format!(
                "known warning {warning} no longer appears. Remove it from `known-warnings` in docs/api.toml"
            ));
        }
    }
    problems
}

/// Checks a rustdoc output directory: one documentation directory per expected crate and no other, every gated page,
/// and a search index that names every expected crate.
///
/// Each gated check is a `(package, page, text)` triple. The page must exist and, when `text` is given, contain it.
fn check_output(
    documentation: &Path,
    crates: &BTreeSet<String>,
    gated: &[(&str, &str, Option<&str>)],
) -> Result<Vec<String>, Error> {
    let mut problems = Vec::new();
    if !documentation.is_dir() {
        return Ok(vec![format!("rustdoc wrote no output to {}", documentation.display())]);
    }

    // Rustdoc's own directories have a dot in their name, except `src`. Every other directory documents a crate.
    let mut found = BTreeSet::new();
    for entry in std::fs::read_dir(documentation).map_err(Error::io(documentation))? {
        let path = entry.map_err(Error::io(documentation))?.path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.is_dir() && !name.contains('.') && name != "src" {
            found.insert(name);
        }
    }
    for name in crates.difference(&found) {
        problems.push(format!("no documentation directory for crate `{name}`"));
    }
    for name in found.difference(crates) {
        problems.push(format!("unexpected documentation directory `{name}`"));
    }
    for name in crates.intersection(&found) {
        if !documentation.join(name).join("index.html").is_file() {
            problems.push(format!("crate `{name}` has no `index.html`"));
        }
    }
    for (package, page, text) in gated {
        let path = documentation.join(page);
        if !path.is_file() {
            problems.push(format!("the gated page `{page}` of `{package}` is missing"));
        } else if let Some(text) = text
            && !std::fs::read_to_string(&path).map_err(Error::io(&path))?.contains(text)
        {
            problems.push(format!("the gated page `{page}` of `{package}` does not contain `{text}`"));
        }
    }

    // `crates.js` lists the crates that the search and the crate menu offer. The search index names them again.
    let path = documentation.join("crates.js");
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            // The list is followed by a comment that rustdoc uses to update it, so only the first value is read.
            let listed = text.find('[').and_then(|start| {
                serde_json::Deserializer::from_str(&text[start..]).into_iter::<BTreeSet<String>>().next()?.ok()
            });
            match listed {
                Some(listed) if &listed == crates => {}
                Some(listed) => problems.push(format!(
                    "`crates.js` lists {} and the artifact documents {}",
                    listed.into_iter().collect::<Vec<_>>().join(", "),
                    crates.iter().cloned().collect::<Vec<_>>().join(", "),
                )),
                None => problems.push("`crates.js` holds no crate list".to_string()),
            }
        }
        Err(_) => problems.push("the artifact has no `crates.js`".to_string()),
    }
    let index = documentation.join("search.index");
    if !index.join("root.js").is_file() {
        problems.push("the artifact has no `search.index/root.js`".to_string());
    }
    let mut names = String::new();
    let directory = index.join("crateNames");
    if directory.is_dir() {
        for entry in std::fs::read_dir(&directory).map_err(Error::io(&directory))? {
            let path = entry.map_err(Error::io(&directory))?.path();
            names.push_str(&std::fs::read_to_string(&path).map_err(Error::io(&path))?);
        }
    }
    for name in crates {
        if !names.contains(name.as_str()) {
            problems.push(format!("the search index does not name crate `{name}`"));
        }
    }

    // When rustdoc resolves an item but cannot locate the documentation of its crate, it writes the item's path as the
    // link target, which no browser can follow. No valid link of rustdoc's output contains `::`.
    let mut unlocated = Vec::new();
    for page in files_under(documentation, "html")? {
        let text = std::fs::read_to_string(&page).map_err(Error::io(&page))?;
        for link in text.split("href=\"").skip(1).filter_map(|rest| rest.split('"').next()) {
            // A fragment names an implementation by its signature, which may contain `::`.
            if link.split('#').next().is_some_and(|target| target.contains("::")) {
                let relative = page.strip_prefix(documentation).unwrap().display().to_string();
                unlocated.push(format!("`{link}` in {relative}"));
            }
        }
    }
    if !unlocated.is_empty() {
        problems.push(format!(
            "{} links name an item path instead of a page, for example {}",
            unlocated.len(),
            unlocated.iter().take(5).cloned().collect::<Vec<_>>().join(", "),
        ));
    }
    Ok(problems)
}

/// Returns the bytes of the built book at `book`, without the `api/` subset that `build --api` adds.
fn book_bytes(book: &Path) -> Result<u64, Error> {
    let (total, _) = directory_bytes(book)?;
    let api = book.join("api");
    let (api, _) = if api.is_dir() { directory_bytes(&api)? } else { (0, 0) };
    Ok(total - api)
}

/// Returns the problem when the Pages artifact and the book exceed the budget. Nothing is ever trimmed to fit.
fn budget_problem(pages: u64, book: Option<u64>, budget: u64) -> Option<String> {
    let total = pages + book.unwrap_or(0);
    (total > budget).then(|| {
        let book = book
            .map_or("a book that was not measured".to_string(), |bytes| format!("{} bytes of book", grouped(bytes)));
        format!(
            "the Pages artifact ({} bytes) and {book} exceed the budget of {} bytes by {} bytes",
            grouped(pages),
            grouped(budget),
            grouped(total - budget),
        )
    })
}

/// What the package check found for one archive.
#[derive(Debug, Serialize)]
struct PackageResult {
    archive: String,
    problems: Vec<String>,
}

/// Packages the publishable crates together, so that Cargo resolves their unpublished workspace dependencies, and
/// checks the files that each archive must carry.
fn check_packages(
    repository: &Repository,
    options: &Options,
    metadata: &Metadata,
    environment: &BuildEnvironment,
    work: &Path,
    measurements: &mut Vec<Measurement>,
) -> Result<Vec<PackageResult>, Error> {
    let target = work.join("package");
    remove_tree(&target.join("package"))?;
    std::fs::create_dir_all(&target).map_err(Error::io(&target))?;
    let packages = metadata.publishable().collect::<Vec<_>>();
    let mut command = Command::new("cargo");
    command.args(["package", "--locked", "--no-verify"]);
    if environment.dirty {
        println!(
            "  --  the working tree differs from {}, so `cargo package` runs with `--allow-dirty`",
            environment.commit
        );
        command.arg("--allow-dirty");
    }
    for package in &packages {
        command.args(["-p", &package.name]);
    }
    command.current_dir(repository.root()).env("CARGO_TARGET_DIR", &target);
    repository.toolchain_environment(&mut command)?;
    let (code, _, stderr) = run(&mut command, options.timeout(), Some((measurements, "cargo package")))?;
    if code != 0 {
        return Err(Error::check(format!("`cargo package` failed with exit code {code}:\n{}", tail(&stderr))));
    }

    let mut originals = Vec::new();
    for name in LEGAL_FILES {
        let path = repository.root().join(name);
        originals.push((name, std::fs::read(&path).map_err(Error::io(&path))?));
    }
    let mut results = Vec::new();
    for package in packages {
        let archive = format!("{}-{}", package.name, package.version);
        let path = target.join("package").join(format!("{archive}.crate"));
        let directory = package.manifest_path.parent().unwrap();
        let readme = directory.join(package.readme.as_deref().unwrap_or("README.md"));
        let problems = match (read_archive(&path), std::fs::read(&readme)) {
            (Ok(files), Ok(readme)) => check_archive(&archive, &files, &readme, &originals),
            (Err(error), _) => vec![error.to_string()],
            (_, Err(error)) => vec![format!("cannot read the README source {}: {error}", readme.display())],
        };
        results.push(PackageResult { archive, problems });
    }
    Ok(results)
}

/// Reads every file of a `.crate` archive into memory, keyed by its path inside the archive.
fn read_archive(path: &Path) -> Result<BTreeMap<String, Vec<u8>>, Error> {
    let file = std::fs::File::open(path).map_err(Error::io(path))?;
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(file));
    let mut files = BTreeMap::new();
    for entry in archive.entries().map_err(Error::io(path))? {
        let mut entry = entry.map_err(Error::io(path))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let name = entry.path().map_err(Error::io(path))?.to_string_lossy().into_owned();
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).map_err(Error::io(path))?;
        files.insert(name, bytes);
    }
    Ok(files)
}

/// Checks the files of the archive whose top-level directory is `archive`: the normalized manifest, the README that
/// the manifest names, which must equal `readme`, and the legal files, which must equal the repository originals.
fn check_archive(
    archive: &str,
    files: &BTreeMap<String, Vec<u8>>,
    readme: &[u8],
    originals: &[(&str, Vec<u8>)],
) -> Vec<String> {
    let mut problems = Vec::new();
    let file = |name: &str| files.get(&format!("{archive}/{name}"));
    let manifest = file("Cargo.toml").map(|bytes| toml::from_str::<toml::Table>(&String::from_utf8_lossy(bytes)));
    let packaged_readme = match manifest {
        None => {
            problems.push("the archive has no `Cargo.toml`".to_string());
            None
        }
        Some(Err(error)) => {
            problems.push(format!("the packaged `Cargo.toml` is not valid TOML: {error}"));
            None
        }
        Some(Ok(manifest)) => match manifest.get("package").and_then(|package| package.get("readme")) {
            Some(toml::Value::String(path)) => Some(path.clone()),
            _ => {
                problems.push("the packaged `Cargo.toml` names no `package.readme`".to_string());
                None
            }
        },
    };
    if let Some(path) = &packaged_readme
        && path != "README.md"
    {
        problems.push(format!("the packaged `Cargo.toml` names the README `{path}` instead of `README.md`"));
    }
    match file("README.md") {
        None => problems.push("the archive has no `README.md`".to_string()),
        Some(bytes) if bytes.as_slice() != readme => {
            problems.push("the packaged `README.md` differs from its source".to_string())
        }
        Some(_) => {}
    }
    for (name, original) in originals {
        match file(name) {
            None => problems.push(format!("the archive has no `{name}`")),
            Some(bytes) if bytes != original => {
                problems.push(format!("the packaged `{name}` differs from the repository's `{name}`"))
            }
            Some(_) => {}
        }
    }
    problems
}

/// The `--report` contents of `check api`.
#[derive(Serialize)]
struct ApiReport {
    commands: Vec<Measurement>,
    artifacts: Vec<Manifest>,
    book_bytes: Option<u64>,
    packages: Vec<PackageResult>,
}

/// Formats a byte count with thousands separators.
fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut grouped = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;

    const PROFILE: &str = r#"
        budget-bytes = 1_000
        denied-lints = [
          "rustdoc::broken_intra_doc_links",
          "rustdoc::private_intra_doc_links",
          "rustdoc::redundant_explicit_links",
        ]

        [[packages]]
        name = "alpha"
        features = ["extra"]
        pages = true
        gated-pages = ["alpha/extra/index.html"]
        gated-text = [{ page = "alpha/index.html", text = "beta_link" }]

        [[packages]]
        name = "beta"
        pages = false

        [[known-warnings]]
        package = "beta"
        file = "src/generated.rs"
        lint = "rustdoc::invalid_html_tags"
        message = "unclosed HTML tag `Name`"
    "#;

    fn package(name: &str, features: serde_json::Value, dependencies: serde_json::Value) -> serde_json::Value {
        json!({
            "name": name,
            "version": "0.1.0",
            "id": format!("path+file:///repository/{name}#0.1.0"),
            "publish": null,
            "targets": [{ "name": name, "kind": ["lib"] }],
            "features": features,
            "dependencies": dependencies,
            "manifest_path": format!("/repository/{name}/Cargo.toml"),
            "readme": "README.md",
        })
    }

    fn dependency(name: &str, optional: bool) -> serde_json::Value {
        json!({
            "name": name,
            "rename": null,
            "kind": null,
            "optional": optional,
            "uses_default_features": true,
            "features": [],
        })
    }

    fn metadata(packages: Vec<serde_json::Value>) -> Metadata {
        Metadata::parse(&json!({ "packages": packages }).to_string()).unwrap()
    }

    /// Returns a workspace with the two profile packages, this tool, an unpublished library and a package without a
    /// library. Enabling `alpha/generate` enables the excluded `beta/generate-bindings` and its `bindgen` dependency.
    fn workspace() -> Vec<serde_json::Value> {
        let mut tool = package(TOOL_PACKAGE, json!({}), json!([]));
        tool["targets"] = json!([{ "name": TOOL_PACKAGE, "kind": ["bin"] }]);
        let mut unpublished = package("internal", json!({}), json!([]));
        unpublished["publish"] = json!([]);
        let mut binary = package("binary", json!({}), json!([]));
        binary["targets"] = json!([{ "name": "binary", "kind": ["bin"] }]);
        vec![
            package(
                "alpha",
                json!({ "default": [], "extra": [], "generate": ["beta/generate-bindings"] }),
                json!([dependency("beta", false)]),
            ),
            package(
                "beta",
                json!({ "default": [], "generate-bindings": ["dep:bindgen"], "bindgen": ["dep:bindgen"] }),
                json!([dependency("bindgen", true)]),
            ),
            tool,
            unpublished,
            binary,
        ]
    }

    fn warning(message: &str) -> Warning {
        Warning {
            package: "beta".to_string(),
            file: "src/generated.rs".to_string(),
            lint: "rustdoc::invalid_html_tags".to_string(),
            message: message.to_string(),
        }
    }

    fn diagnostics(warnings: &[Warning]) -> Diagnostics {
        let warnings = warnings.iter().map(|warning| (warning.clone(), format!("rendered {}", warning.message)));
        Diagnostics { warnings: warnings.collect(), ..Diagnostics::default() }
    }

    #[test]
    fn test_artifact_parse() {
        assert_eq!(Artifact::parse("pages"), Some(Artifact::Pages));
        assert_eq!(Artifact::parse("complete"), Some(Artifact::Complete));
        assert_eq!(Artifact::parse("all"), None);
    }

    #[test]
    fn test_profile_parse() {
        let profile = Profile::parse(PROFILE).unwrap();
        assert_eq!(profile.budget_bytes, 1_000);
        assert_eq!(profile.packages.len(), 2);
        assert_eq!(
            profile.packages[0].gated_checks().collect::<Vec<_>>(),
            [("alpha/extra/index.html", None), ("alpha/index.html", Some("beta_link"))],
        );
        assert_eq!(profile.packages[1].gated_checks().collect::<Vec<_>>(), []);
        assert_eq!(profile.known_warnings, [warning("unclosed HTML tag `Name`")]);
    }

    #[test]
    fn test_profile_parse_errors() {
        let invalid = PROFILE
            .replace("  \"rustdoc::redundant_explicit_links\",\n", "")
            .replace("name = \"beta\"", "name = \"alpha\"")
            .replace("features = [\"extra\"]", "features = [\"extra\", \"extra\"]")
            .replace("alpha/extra/index.html", "../outside.html");
        assert!(matches!(
            Profile::parse(&invalid),
            Err(Error::Check { message }) if message == "docs/api.toml is not a valid profile:\n  \
                `denied-lints` must contain `rustdoc::redundant_explicit_links`\n  \
                package `alpha` lists feature `extra` twice\n  \
                package `alpha` names the gated page `../outside.html`, which is not a relative path\n  \
                package `alpha` is listed twice",
        ));

        // The message of an unknown key comes from the TOML parser, so only its stable part is compared.
        let unknown = PROFILE.replace("pages = false", "pages = false\nall-features = true");
        assert!(matches!(
            Profile::parse(&unknown),
            Err(Error::Check { message }) if message.contains("unknown field `all-features`"),
        ));
    }

    #[test]
    fn test_profile_compare() {
        let profile = Profile::parse(PROFILE).unwrap();
        assert_eq!(profile.compare(&metadata(workspace())), Vec::<String>::new());

        // A public library that the profile does not list, a listed package that left the workspace and a feature
        // that does not exist.
        let mut packages = workspace();
        packages[1]["name"] = json!("gamma");
        packages.push(package("delta", json!({}), json!([])));
        let profile = Profile::parse(&PROFILE.replace("features = [\"extra\"]", "features = [\"missing\"]")).unwrap();
        assert_eq!(
            profile.compare(&metadata(packages)),
            [
                "`delta` is a public library of the workspace, and docs/api.toml does not list it",
                "`gamma` is a public library of the workspace, and docs/api.toml does not list it",
                "`beta` is listed in docs/api.toml, and it is not a public library of the workspace",
                "`alpha` has no feature `missing`",
            ],
        );

        // A feature that enables an excluded feature and an excluded dependency of a workspace dependency.
        let profile = Profile::parse(&PROFILE.replace("features = [\"extra\"]", "features = [\"generate\"]")).unwrap();
        assert_eq!(
            profile.compare(&metadata(workspace())),
            [
                "`alpha` with its profile features enables `beta/bindgen`, which the API reference excludes",
                "`alpha` with its profile features enables `beta/generate-bindings`, which the API reference excludes",
            ],
        );
    }

    #[test]
    fn test_profile_doc_arguments() {
        let profile = Profile::parse(PROFILE).unwrap();
        let prefix = ["doc", "--locked", "--lib", "--no-deps", "--message-format=json"];
        assert_eq!(
            profile.doc_arguments(Artifact::Pages),
            [&prefix[..], &["-p", "alpha", "--features", "alpha/extra"]].concat(),
        );
        assert_eq!(
            profile.doc_arguments(Artifact::Complete),
            [&prefix[..], &["-p", "alpha", "-p", "beta", "--features", "alpha/extra"]].concat(),
        );
    }

    #[test]
    fn test_profile_rustdoc_flags() {
        assert_eq!(
            Profile::parse(PROFILE).unwrap().rustdoc_flags(),
            "-D rustdoc::broken_intra_doc_links -D rustdoc::private_intra_doc_links \
             -D rustdoc::redundant_explicit_links",
        );
    }

    #[test]
    fn test_warning_display() {
        assert_eq!(
            warning("unclosed HTML tag `Name`").to_string(),
            "`beta` in src/generated.rs: unclosed HTML tag `Name` [rustdoc::invalid_html_tags]",
        );
        let cargo = Warning {
            package: "cargo".to_string(),
            file: String::new(),
            lint: String::new(),
            message: "unused manifest key".to_string(),
        };
        assert_eq!(cargo.to_string(), "`cargo`: unused manifest key");
    }

    #[test]
    fn test_metadata_documented_dependencies() {
        // `alpha` reaches `gamma` through `beta`, which is not documented. A development dependency is not followed.
        let mut development = dependency("delta", false);
        development["kind"] = json!("dev");
        let metadata = metadata(vec![
            package("alpha", json!({}), json!([dependency("beta", true), development])),
            package("beta", json!({}), json!([dependency("gamma", false), dependency("serde", false)])),
            package("gamma", json!({}), json!([])),
            package("delta", json!({}), json!([])),
        ]);
        assert_eq!(
            metadata.documented_dependencies(&["alpha", "gamma", "delta"]),
            BTreeMap::from([
                ("alpha".to_string(), vec!["gamma".to_string()]),
                ("delta".to_string(), Vec::new()),
                ("gamma".to_string(), Vec::new()),
            ]),
        );
    }

    #[test]
    fn test_metadata_excluded_features() {
        // A weak feature applies only once something else enables the optional dependency.
        let metadata = metadata(vec![
            package(
                "alpha",
                json!({ "default": [], "weak": ["beta?/generate-bindings"], "strong": ["dep:beta"] }),
                json!([dependency("beta", true)]),
            ),
            package("beta", json!({ "default": [], "generate-bindings": [] }), json!([])),
        ]);
        assert_eq!(metadata.excluded_features("alpha", &["weak".to_string()]), BTreeSet::new());
        assert_eq!(
            metadata.excluded_features("alpha", &["weak".to_string(), "strong".to_string()]),
            BTreeSet::from([("beta".to_string(), "generate-bindings".to_string())]),
        );
    }

    #[test]
    fn test_diagnostics_parse() {
        let stdout = [
            json!({
                "reason": "compiler-message",
                "package_id": "path+file:///repository/beta#0.1.0",
                "message": {
                    "rendered": "warning: unclosed HTML tag `Name`",
                    "message": "unclosed HTML tag `Name`",
                    "level": "warning",
                    "code": { "code": "rustdoc::invalid_html_tags", "explanation": null },
                    "spans": [
                        { "file_name": "src/other.rs", "is_primary": false },
                        { "file_name": "src/generated.rs", "is_primary": true },
                    ],
                },
            }),
            json!({
                "reason": "compiler-message",
                "package_id": "path+file:///repository/alpha#0.1.0",
                "message": { "rendered": "error: unresolved link", "message": "unresolved link", "level": "error" },
            }),
            json!({
                "reason": "compiler-artifact",
                "package_id": "path+file:///repository/alpha#0.1.0",
                "target": { "kind": ["lib"] },
                "features": ["default", "extra"],
            }),
        ]
        .map(|message| message.to_string())
        .join("\n");

        // Cargo's per-crate totals repeat the diagnostics above. Its own warnings count.
        let stderr = "warning: `beta` (lib doc) generated 1 warning\n\
                      warning: `beta` (lib doc) generated 2 warnings (1 duplicate)\n\
                      warning: unused manifest key: package.bogus\n \
                      Documenting alpha v0.1.0";
        let diagnostics = Diagnostics::parse(&format!("{stdout}\nnot json"), stderr, &metadata(workspace()));
        let cargo = Warning {
            package: "cargo".to_string(),
            file: String::new(),
            lint: String::new(),
            message: "unused manifest key: package.bogus".to_string(),
        };
        assert_eq!(diagnostics.seen(), BTreeSet::from([warning("unclosed HTML tag `Name`"), cargo]));
        assert_eq!(diagnostics.errors, ["error: unresolved link"]);
        assert_eq!(
            diagnostics.features,
            BTreeMap::from([("alpha".to_string(), vec!["default".to_string(), "extra".to_string()])]),
        );
    }

    #[test]
    fn test_compare_warnings() {
        let known = [warning("unclosed HTML tag `Name`"), warning("unclosed HTML tag `ValueRange`")];
        assert_eq!(compare_warnings(&known, &diagnostics(&known)), Vec::<String>::new());

        // An unknown warning is reported once however often it occurs, and a known warning that is gone is reported.
        let seen = [
            warning("unclosed HTML tag `Name`"),
            warning("unclosed HTML tag `Other`"),
            warning("unclosed HTML tag `Other`"),
        ];
        assert_eq!(
            compare_warnings(&known, &diagnostics(&seen)),
            [
                "unexpected warning `beta` in src/generated.rs: unclosed HTML tag `Other` \
                 [rustdoc::invalid_html_tags]\nrendered unclosed HTML tag `Other`",
                "known warning `beta` in src/generated.rs: unclosed HTML tag `ValueRange` [rustdoc::invalid_html_tags] \
                 no longer appears. Remove it from `known-warnings` in docs/api.toml",
            ],
        );
    }

    #[test]
    fn test_check_output() {
        let directory = tempfile::tempdir().unwrap();
        let documentation = directory.path();
        for name in ["alpha/extra", "stale", "src/alpha", "static.files", "search.index/crateNames"] {
            std::fs::create_dir_all(documentation.join(name)).unwrap();
        }
        std::fs::write(documentation.join("alpha/index.html"), "<a href=\"../beta/index.html\">beta</a>").unwrap();
        std::fs::write(documentation.join("alpha/extra/index.html"), "<a href=\"../index.html#method.a\">a</a>")
            .unwrap();
        std::fs::write(documentation.join("stale/index.html"), "<a href=\"alpha::Item\">Item</a>").unwrap();
        std::fs::write(documentation.join("search.index/root.js"), "").unwrap();
        std::fs::write(documentation.join("search.index/crateNames/0.js"), "rd_(\"ealpha\")").unwrap();
        std::fs::write(
            documentation.join("crates.js"),
            "window.ALL_CRATES = [\"alpha\"];\n//{\"start\":21,\"fragment_lengths\":[7]}\n",
        )
        .unwrap();

        // Rustdoc's own directories are not crates. A directory that no expected crate explains is reported, and so is
        // a link that names an item path.
        let crates = BTreeSet::from(["alpha".to_string()]);
        let gated =
            [("alpha", "alpha/extra/index.html", None), ("alpha", "alpha/index.html", Some("../beta/index.html"))];
        assert_eq!(
            check_output(documentation, &crates, &gated).unwrap(),
            [
                "unexpected documentation directory `stale`",
                "1 links name an item path instead of a page, for example `alpha::Item` in stale/index.html",
            ],
        );

        // Missing crates, gated pages, gated text and search entries.
        let crates = BTreeSet::from(["alpha".to_string(), "beta".to_string(), "stale".to_string()]);
        let gated = [("alpha", "alpha/missing.html", None), ("alpha", "alpha/index.html", Some("gamma"))];
        assert_eq!(
            check_output(documentation, &crates, &gated).unwrap(),
            [
                "no documentation directory for crate `beta`",
                "the gated page `alpha/missing.html` of `alpha` is missing",
                "the gated page `alpha/index.html` of `alpha` does not contain `gamma`",
                "`crates.js` lists alpha and the artifact documents alpha, beta, stale",
                "the search index does not name crate `beta`",
                "the search index does not name crate `stale`",
                "1 links name an item path instead of a page, for example `alpha::Item` in stale/index.html",
            ],
        );
    }

    #[test]
    fn test_book_bytes() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(directory.path().join("api")).unwrap();
        std::fs::write(directory.path().join("index.html"), "abc").unwrap();
        std::fs::write(directory.path().join("api").join("index.html"), "defgh").unwrap();
        assert_eq!(book_bytes(directory.path()).unwrap(), 3);
    }

    #[test]
    fn test_budget_problem() {
        assert_eq!(budget_problem(600, Some(400), 1_000), None);
        assert_eq!(budget_problem(1_000, None, 1_000), None);
        assert_eq!(
            budget_problem(900, Some(1_200), 1_000),
            Some(
                "the Pages artifact (900 bytes) and 1,200 bytes of book exceed the budget of 1,000 bytes by 1,100 bytes"
                    .to_string(),
            ),
        );
        assert_eq!(
            budget_problem(1_500, None, 1_000),
            Some(
                "the Pages artifact (1,500 bytes) and a book that was not measured exceed the budget of 1,000 bytes by \
                 500 bytes"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_read_archive() {
        let entries: [(&str, &[u8]); 2] = [("alpha-0.1.0/Cargo.toml", b"[package]\n"), ("alpha-0.1.0/src/lib.rs", b"")];
        let mut builder = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default()));
        for (path, bytes) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append_data(&mut header, path, bytes).unwrap();
        }
        let compressed = builder.into_inner().unwrap().finish().unwrap();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("alpha-0.1.0.crate");
        std::fs::File::create(&path).unwrap().write_all(&compressed).unwrap();
        assert_eq!(
            read_archive(&path).unwrap(),
            BTreeMap::from([
                ("alpha-0.1.0/Cargo.toml".to_string(), b"[package]\n".to_vec()),
                ("alpha-0.1.0/src/lib.rs".to_string(), Vec::new()),
            ]),
        );
    }

    #[test]
    fn test_check_archive() {
        let originals =
            [("LICENSE-APACHE", b"apache".to_vec()), ("LICENSE-MIT", b"mit".to_vec()), ("NOTICE", b"notice".to_vec())];
        let files = BTreeMap::from([
            ("alpha-0.1.0/Cargo.toml".to_string(), b"[package]\nname = \"alpha\"\nreadme = \"README.md\"\n".to_vec()),
            ("alpha-0.1.0/README.md".to_string(), b"# Alpha\n".to_vec()),
            ("alpha-0.1.0/LICENSE-APACHE".to_string(), b"apache".to_vec()),
            ("alpha-0.1.0/LICENSE-MIT".to_string(), b"mit".to_vec()),
            ("alpha-0.1.0/NOTICE".to_string(), b"notice".to_vec()),
        ]);
        assert_eq!(check_archive("alpha-0.1.0", &files, b"# Alpha\n", &originals), Vec::<String>::new());

        // A README outside the normalized path, a README and a license that differ, and a missing notice.
        let mut changed = files.clone();
        changed.remove("alpha-0.1.0/NOTICE");
        changed.insert("alpha-0.1.0/LICENSE-MIT".to_string(), b"changed".to_vec());
        changed.insert(
            "alpha-0.1.0/Cargo.toml".to_string(),
            b"[package]\nname = \"alpha\"\nreadme = \"../../README.md\"\n".to_vec(),
        );
        assert_eq!(
            check_archive("alpha-0.1.0", &changed, b"# Other\n", &originals),
            [
                "the packaged `Cargo.toml` names the README `../../README.md` instead of `README.md`",
                "the packaged `README.md` differs from its source",
                "the packaged `LICENSE-MIT` differs from the repository's `LICENSE-MIT`",
                "the archive has no `NOTICE`",
            ],
        );

        // A manifest without a README and an archive without the other files.
        let files = BTreeMap::from([("alpha-0.1.0/Cargo.toml".to_string(), b"[package]\nname = \"alpha\"\n".to_vec())]);
        assert_eq!(
            check_archive("alpha-0.1.0", &files, b"", &originals[..1]),
            [
                "the packaged `Cargo.toml` names no `package.readme`",
                "the archive has no `README.md`",
                "the archive has no `LICENSE-APACHE`",
            ],
        );
    }

    #[test]
    fn test_grouped() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(1_000), "1,000");
        assert_eq!(grouped(632_369_465), "632,369,465");
    }
}
