//! The `check api` command, which builds and checks the API reference, and the host-only rustdoc subset that
//! `build --api` adds to the site.
//!
//! `check api` reads the reviewed feature profile in `docs/api.toml` and compares it with the public library set that
//! `cargo metadata` reports. It then builds each rustdoc artifact with one Cargo invocation in its own target
//! directory, so that rustdoc writes coherent navigation, search and implementor indexes. It checks the warnings, the
//! crate directories, the search index, the links that rustdoc could not place and representative feature-gated pages
//! of each artifact, measures its size and writes a manifest beside it. Finally, it packages the publishable crates and
//! compares the files that each archive must carry with their sources.
//!
//! `main` calls [`rustdoc_wrapper`] first, because `check api` runs this executable as Cargo's rustdoc.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fmt::{Display, Formatter, Write as _};
use std::io::{self, Read as _};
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

/// The environment variable that makes this tool act as the rustdoc of `check api`. It maps each documented crate to
/// the documented crates that it depends on, as JSON.
const RUSTDOC_ORDER: &str = "RYFT_DOCS_RUSTDOC_ORDER";

/// How long the rustdoc wrapper waits, in total, for the documentation of a crate's dependencies to start. Past it, the
/// wrapper fails instead of running rustdoc, which would write links that no browser can follow.
const DEPENDENCY_WAIT: Duration = Duration::from_secs(120);

/// How often the rustdoc wrapper looks for the documentation directory of a dependency while it waits.
const DEPENDENCY_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// How many unexpected broken links the check of one artifact names before it only counts the rest. A build whose
/// dependencies were not documented in time breaks thousands of links.
const NAMED_BROKEN_LINKS: usize = 5;

/// The two rustdoc artifacts that `check api` builds from the same profile.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Artifact {
    /// The libraries whose profile entry sets `pages = true`, meant to be published at `/ryft/api/` beside the book.
    Pages,

    /// Every public library, meant to be offered as a download.
    Complete,
}

impl Artifact {
    /// Every artifact, in the order that `check api` builds them.
    const ALL: [Self; 2] = [Self::Pages, Self::Complete];

    /// Returns the artifact that `name` names on the command line.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|artifact| artifact.name() == name)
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

/// Runs `check api`, which compares `docs/api.toml` with the workspace, builds the selected rustdoc artifacts in
/// isolated directories, checks their warnings, crates, gated pages, search indexes, broken links and sizes, and checks
/// the package archives.
pub(crate) fn check(repository: &Repository, options: &Options) -> Result<(), Error> {
    /// The `--report` contents of `check api`.
    #[derive(Serialize)]
    struct ApiReport {
        /// The time and peak memory of every command that the check ran.
        commands: Vec<Measurement>,

        /// The manifest of every artifact that was built and checked.
        artifacts: Vec<Manifest>,

        /// The bytes of the built book, or `None` when the work directory holds no built site.
        book_bytes: Option<u64>,

        /// What the package check found for each archive.
        packages: Vec<PackageResult>,
    }

    let profile = Profile::load(repository)?;
    let metadata = Metadata::parse(repository.metadata()?)?;
    let problems = profile.compare(&metadata);
    if !problems.is_empty() {
        return Err(Error::check(format!(
            "`docs/api.toml` does not match the workspace:\n  {}",
            problems.join("\n  ")
        )));
    }
    println!("  ok  `docs/api.toml` lists the {} public libraries and their features", profile.packages.len());

    let work_directory = options.work_directory(repository)?;
    let work = work_directory.join("api");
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
                let failure = format!("{} artifact: {error}", artifact.name());
                println!("  FAILED  {failure}");
                failures.push(failure);
            }
        }
    }

    // The budget covers what Pages serves, which is the Pages artifact and the book. The book counts only when a built
    // site is in the work directory, and then without the `api/` subset that `build --api` adds.
    let book = work_directory.join("site").join(SITE_PREFIX);
    let book_bytes = if book.is_dir() { Some(measure_book(&book)?) } else { None };
    if let Some(pages) = manifests.iter().find(|manifest| manifest.artifact == Artifact::Pages) {
        match budget_problem(pages.bytes, book_bytes, profile.budget_bytes) {
            Some(problem) => {
                println!("  FAILED  {problem}");
                failures.push(problem);
            }
            None => println!(
                "  ok  the Pages artifact ({} bytes) and {} stay within the budget of {} bytes",
                grouped(pages.bytes),
                book_description(book_bytes),
                grouped(profile.budget_bytes),
            ),
        }
    }

    let mut packages = Vec::new();
    if options.skip_packages() {
        println!("  --  package check skipped (`--skip-packages`)");
    } else {
        match validate_packages(repository, options, &metadata, &environment, &work, &mut measurements) {
            Ok(results) => {
                for result in &results {
                    if result.problems.is_empty() {
                        println!("  ok  package {}", result.archive);
                    } else {
                        println!(
                            "  FAILED  package {}:\n        {}",
                            result.archive,
                            result.problems.join("\n        "),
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

/// Runs rustdoc on behalf of Cargo when `check api` names this tool as its rustdoc, and returns the exit code to end
/// with. Returns `None` when this process is not such a wrapper, which the absence of [`RUSTDOC_ORDER`] tells.
///
/// Rustdoc links to the items of another crate only if the documentation directory of that crate exists when it starts
/// rendering. Otherwise it leaves the item path as the link target. Cargo starts rustdoc for a crate once its
/// dependencies have been checked, not documented, and it removes the directory of each crate that it documents. When
/// the dependencies are already compiled, every crate starts at once, and the links between them depend on timing. The
/// wrapper therefore waits until each documented dependency has started rendering, which keeps one Cargo invocation per
/// artifact and makes its links deterministic.
///
/// The wait rests on three facts. `check api` removes `target/doc` before every build, so no directory of an earlier
/// build can end a wait. The order map over-approximates the dependencies, because it also follows optional
/// dependencies that are not enabled, build dependencies and dependencies for other platforms, which only adds waiting.
/// The wait has one total deadline, [`DEPENDENCY_WAIT`], for all dependencies of a crate. When the deadline passes, the
/// wrapper fails with a message that names the crate and the dependency, so that a build never continues with links
/// that rustdoc could not place. A waiting wrapper holds one of Cargo's job slots while it sleeps.
pub(crate) fn rustdoc_wrapper() -> Option<ExitCode> {
    let order = std::env::var_os(RUSTDOC_ORDER)?;
    let arguments = std::env::args_os().skip(1).collect::<Vec<_>>();
    if let Err(error) = wait_for_dependencies(&order, &arguments, DEPENDENCY_WAIT) {
        eprintln!("error: {error}");
        return Some(ExitCode::FAILURE);
    }

    // `rustdoc` resolves through `PATH`. Under rustup, the `RUSTUP_TOOLCHAIN` that `check api` sets makes the proxy
    // select the pinned toolchain, which is the rustdoc that Cargo would have run itself.
    Some(match Command::new("rustdoc").args(&arguments).status() {
        Ok(status) => match status.code() {
            Some(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
            None => {
                eprintln!("error: `rustdoc` ended without an exit code ({status})");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("error: `rustdoc` could not start: {error}");
            ExitCode::FAILURE
        }
    })
}

// TODO(eaplatanios): Copy the Pages artifact of `check api` into the site instead, once the site is deployed.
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
    repository.apply_toolchain(&mut command)?;
    let (code, _, stderr) = run(&mut command, options.timeout(), Some((measurements, "cargo doc")))?;
    if code != 0 {
        return Err(Error::check(format!("`cargo doc` failed:\n{}", tail(&stderr))));
    }
    let destination = site.join(SITE_PREFIX).join("api");
    remove_tree(&destination)?;
    copy_tree(&target.join("doc"), &destination)
}

/// The reviewed feature profile of the API reference, read from `docs/api.toml`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Profile {
    /// The most bytes that the Pages artifact and the built book may have together.
    budget_bytes: u64,

    /// The rustdoc lints that both builds deny.
    denied_lints: Vec<String>,

    /// One entry for each public library of the workspace.
    packages: Vec<ProfilePackage>,

    /// The warnings that the builds report and that cannot be fixed yet.
    #[serde(default)]
    known_warnings: Vec<Warning>,

    /// The links that rustdoc cannot place in the builds and that cannot be fixed yet.
    #[serde(default)]
    known_broken_links: Vec<KnownBrokenLink>,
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
            .map_err(|error| Error::check(format!("`docs/api.toml` is not a valid profile: {error}")))?;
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
            let texts = package.gated_texts.iter().map(|text| &text.page);
            for page in package.gated_pages.iter().chain(texts) {
                if page.starts_with('/') || page.split('/').any(|part| part == ".." || part.is_empty()) {
                    problems.push(format!(
                        "package `{}` names the gated page `{page}`, which is not a path inside the rustdoc output",
                        package.name,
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
        let mut links = BTreeSet::new();
        for link in &profile.known_broken_links {
            if !links.insert((link.page.as_str(), link.href.as_str())) {
                problems.push(format!("known broken link `{}` in `{}` is listed twice", link.href, link.page));
            }
            if link.reason.trim().is_empty() {
                problems.push(format!("known broken link `{}` in `{}` gives no `reason`", link.href, link.page));
            }
        }
        if problems.is_empty() {
            Ok(profile)
        } else {
            Err(Error::check(format!("`docs/api.toml` is not a valid profile:\n  {}", problems.join("\n  "))))
        }
    }

    /// Compares the profile with the public library set of the workspace and returns every difference.
    fn compare(&self, metadata: &Metadata) -> Vec<String> {
        let mut problems = Vec::new();
        let public = metadata.public_libraries().map(|package| package.name.as_str()).collect::<BTreeSet<_>>();
        let listed = self.packages.iter().map(|package| package.name.as_str()).collect::<BTreeSet<_>>();
        for name in public.difference(&listed) {
            problems
                .push(format!("`{name}` is a public library of the workspace, and `docs/api.toml` does not list it"));
        }
        for name in listed.difference(&public) {
            problems.push(format!(
                "`{name}` is listed in `docs/api.toml`, and it is not a public library of the workspace",
            ));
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

    /// Returns the Cargo arguments that build `artifact`, without the environment. Only the packages that `artifact`
    /// documents contribute their profile features.
    fn cargo_arguments(&self, artifact: Artifact) -> Vec<String> {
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
#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct ProfilePackage {
    /// The package name.
    name: String,

    /// The features that the builds add to the package's defaults.
    #[serde(default)]
    features: Vec<String>,

    /// Whether the Pages artifact documents the package's own target. The complete artifact always does.
    pages: bool,

    /// The pages of the rustdoc output that exist only with the profile's features.
    #[serde(default)]
    gated_pages: Vec<String>,

    /// The text that pages of the rustdoc output contain only with the profile's features.
    #[serde(default)]
    gated_texts: Vec<GatedText>,
}

impl ProfilePackage {
    /// Returns the gated checks of this package as `(page, text)` pairs. A page without text only has to exist.
    fn gated_checks(&self) -> impl Iterator<Item = (&str, Option<&str>)> {
        let pages = self.gated_pages.iter().map(|page| (page.as_str(), None));
        pages.chain(self.gated_texts.iter().map(|text| (text.page.as_str(), Some(text.text.as_str()))))
    }
}

/// Text that a page of the output must contain only with the profile's features, such as the link that a feature-gated
/// re-export adds to a crate's index.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GatedText {
    /// The page, relative to the rustdoc output directory.
    page: String,

    /// The text that the page must contain.
    text: String,
}

/// A warning that a build reported, or that the profile expects, identified without its line number.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Warning {
    /// The name of the package whose build reported the warning, or `cargo` for a warning of Cargo itself.
    package: String,

    /// The file of the warning's primary span, or empty when the warning has none.
    file: String,

    /// The lint that the warning reports, or empty when it reports none.
    lint: String,

    /// The warning's message without its rendered source excerpt.
    message: String,
}

impl Display for Warning {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let lint = if self.lint.is_empty() { String::new() } else { format!(" [{}]", self.lint) };
        let file = if self.file.is_empty() { String::new() } else { format!(" in {}", self.file) };
        write!(formatter, "`{}`{file}: {}{lint}", self.package, self.message)
    }
}

/// A link that the profile expects an artifact to contain although no browser can follow it, because rustdoc wrote an
/// item path as its target.
#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct KnownBrokenLink {
    /// The artifacts that contain the link.
    artifact: ArtifactSelection,

    /// The page that contains the link, relative to the rustdoc output directory.
    page: String,

    /// The target of the link, exactly as the page writes it.
    href: String,

    /// Why the link cannot be fixed yet, written so that a reviewer can act on it.
    reason: String,
}

/// The artifacts that a known broken link appears in.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum ArtifactSelection {
    /// Only the Pages artifact.
    Pages,

    /// Only the complete artifact.
    Complete,

    /// Both artifacts.
    Both,
}

impl ArtifactSelection {
    /// Returns whether this selection includes `artifact`.
    fn includes(self, artifact: Artifact) -> bool {
        match self {
            Self::Pages => artifact == Artifact::Pages,
            Self::Complete => artifact == Artifact::Complete,
            Self::Both => true,
        }
    }
}

/// The parts of `cargo metadata --no-deps` output that the profile check reads.
#[derive(Deserialize)]
struct Metadata {
    /// The workspace packages, without their development dependencies.
    packages: Vec<MetadataPackage>,
}

impl Metadata {
    /// Parses the JSON output of `cargo metadata` and drops every development dependency, which takes part in no
    /// library build.
    fn parse(text: &str) -> Result<Self, Error> {
        let mut metadata: Self = serde_json::from_str(text)
            .map_err(|error| Error::check(format!("`cargo metadata` printed unexpected JSON: {error}")))?;
        for package in &mut metadata.packages {
            package.dependencies.retain(|dependency| dependency.kind.as_deref() != Some("dev"));
        }
        Ok(metadata)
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

    /// Returns the public libraries, which are the publishable packages with a library or procedural macro target.
    fn public_libraries(&self) -> impl Iterator<Item = &MetadataPackage> {
        self.publishable().filter(|package| package.library().is_some())
    }

    /// Maps the crate of each package in `names` to the crates of the other packages in `names` that it depends on,
    /// directly or through other workspace packages.
    ///
    /// The map over-approximates, because it follows every declared dependency, including optional dependencies that
    /// are not enabled, build dependencies and dependencies for other platforms. That only makes the rustdoc wrapper
    /// wait longer. A cycle through such a dependency makes two crates wait for each other until the wrapper fails.
    fn documented_dependencies(&self, names: &[&str]) -> BTreeMap<String, Vec<String>> {
        let mut order = BTreeMap::new();
        for name in names {
            let mut reached = BTreeSet::new();
            let mut pending = vec![*name];
            while let Some(current) = pending.pop() {
                let Some(package) = self.package(current) else { continue };
                for dependency in &package.dependencies {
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
#[derive(Deserialize)]
struct MetadataPackage {
    /// The package name.
    name: String,

    /// The package version.
    version: String,

    /// The package identifier that Cargo's JSON messages use.
    id: String,

    /// The registries that the package may be published to, where `None` means any and an empty list means none.
    publish: Option<Vec<String>>,

    /// The package's targets.
    targets: Vec<MetadataTarget>,

    /// The package's features, each with the entries that it enables.
    features: BTreeMap<String, Vec<String>>,

    /// The package's dependencies, without development dependencies once [`Metadata::parse`] has returned.
    dependencies: Vec<MetadataDependency>,

    /// The path of the package's `Cargo.toml`.
    manifest_path: PathBuf,

    /// The README path that the manifest names, relative to the manifest's directory.
    readme: Option<String>,
}

impl MetadataPackage {
    /// Returns the crate name of the package's library or procedural macro target, as rustdoc names its directory and
    /// Cargo passes it to rustdoc with `--crate-name`.
    fn library(&self) -> Option<String> {
        self.targets
            .iter()
            .find(|target| target.kind.iter().any(|kind| kind == "lib" || kind == "proc-macro"))
            .map(|target| target.name.replace('-', "_"))
    }
}

/// A target of a workspace package.
#[derive(Deserialize)]
struct MetadataTarget {
    /// The target name, which may contain hyphens.
    name: String,

    /// The target kinds, such as `lib`, `proc-macro` or `bin`.
    kind: Vec<String>,
}

/// A dependency declaration of a workspace package.
#[derive(Deserialize)]
struct MetadataDependency {
    /// The name of the package that the dependency resolves to.
    name: String,

    /// The name that the declaring package uses for the dependency, when it differs from `name`.
    rename: Option<String>,

    /// The dependency kind, which is `None` for a normal dependency, `build` or `dev`.
    kind: Option<String>,

    /// Whether the dependency is optional.
    optional: bool,

    /// Whether the dependency enables its default features.
    uses_default_features: bool,

    /// The features that the dependency enables.
    features: Vec<String>,
}

impl MetadataDependency {
    /// Returns the name that the package's features use for this dependency.
    fn key(&self) -> &str {
        self.rename.as_deref().unwrap_or(&self.name)
    }
}

/// The facts about the build that every manifest records.
struct BuildEnvironment {
    /// The commit of `HEAD`.
    commit: String,

    /// Whether the working tree differs from `HEAD`.
    dirty: bool,

    /// The release of the pinned toolchain.
    toolchain: String,

    /// The host target of the pinned toolchain.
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
        repository.apply_toolchain(&mut command)?;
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
#[derive(Serialize)]
struct Manifest {
    /// The artifact that the manifest describes.
    artifact: Artifact,

    /// The commit of `HEAD` when the artifact was built.
    commit: String,

    /// Whether the working tree differed from `HEAD`.
    dirty: bool,

    /// The release of the pinned toolchain.
    toolchain: String,

    /// The host target of the pinned toolchain.
    target: String,

    /// The absolute path of the artifact's `target/doc` directory.
    documentation: PathBuf,

    /// The documented packages.
    packages: Vec<ManifestPackage>,

    /// The documented crates, as rustdoc names their directories.
    crates: Vec<String>,

    /// The sum of the sizes of the artifact's files.
    bytes: u64,

    /// The distinct warnings that the build reported.
    warnings: Vec<Warning>,
}

/// A documented package with the features of its profile and the features that Cargo resolved for it.
#[derive(Serialize)]
struct ManifestPackage {
    /// The package name.
    name: String,

    /// The features that the profile adds to the package's defaults.
    profile_features: Vec<String>,

    /// The features that Cargo enabled for the package's library.
    resolved_features: Vec<String>,
}

/// What the package check found for one archive.
#[derive(Serialize)]
struct PackageResult {
    /// The archive name, which is the package name and version.
    archive: String,

    /// The problems found in the archive, which is empty when it passed.
    problems: Vec<String>,
}

/// What a rustdoc build reported on its message stream.
#[derive(Default)]
struct Diagnostics {
    /// Every warning, each with its rendered text, in the order that the build reported them.
    warnings: Vec<(Warning, String)>,

    /// The rendered text of every error.
    errors: Vec<String>,

    /// The features that Cargo resolved for each library, keyed by package name.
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
            if let Some(message) = line.strip_prefix("warning: ")
                && !message.split_once(") generated ").is_some_and(|(_, count)| {
                    count.split_whitespace().nth(1).is_some_and(|word| word.starts_with("warning"))
                })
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

    /// Returns the distinct warnings that were reported.
    fn distinct_warnings(&self) -> BTreeSet<Warning> {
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
    // always removed, so that nothing from an earlier build or another profile survives in the artifact. The rustdoc
    // wrapper relies on this removal, because a directory left from an earlier build would end its wait too early.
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
    let wrapper = std::env::current_exe()
        .map_err(|error| Error::check(format!("could not locate this tool's executable: {error}")))?;

    let mut command = Command::new("cargo");
    command.args(profile.cargo_arguments(artifact)).current_dir(repository.root());
    repository.apply_toolchain(&mut command)?;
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
    problems.extend(validate_output(&documentation, &crates, &gated)?);
    let broken_links = find_broken_links(&documentation)?;
    problems.extend(compare_broken_links(&profile.known_broken_links, artifact, &broken_links));
    let (bytes, _) = directory_bytes(&documentation)?;
    let manifest = Manifest {
        artifact,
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
        warnings: diagnostics.distinct_warnings().into_iter().collect(),
    };
    Ok((manifest, problems))
}

/// Prints what one artifact contains and the problems that its checks found.
fn print_artifact(manifest: &Manifest, directory: &Path, problems: &[String]) {
    let status = if problems.is_empty() { "ok" } else { "FAILED" };
    println!(
        "  {status}  {} artifact: {} crates, {} bytes, {} distinct warnings, at {}",
        manifest.artifact.name(),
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

/// Compares the warnings of a build with the known list. Every other warning, and every known warning that the build no
/// longer reports, is a problem.
fn compare_warnings(known: &[Warning], diagnostics: &Diagnostics) -> Vec<String> {
    let known = known.iter().collect::<BTreeSet<_>>();
    let mut problems = Vec::new();
    let mut reported = BTreeSet::new();
    for (warning, rendered) in &diagnostics.warnings {
        if !known.contains(warning) && reported.insert(warning) {
            problems.push(format!("unexpected warning {warning}\n{}", rendered.trim_end()));
        }
    }
    let distinct = diagnostics.distinct_warnings();
    for warning in known {
        if !distinct.contains(warning) {
            problems.push(format!(
                "known warning {warning} no longer appears, so remove it from `known-warnings` in `docs/api.toml`",
            ));
        }
    }
    problems
}

/// Validates a rustdoc output directory. It must hold one documentation directory with an `index.html` for each
/// expected crate and no other, every gated page with its text, and a `crates.js` and a search index that name every
/// expected crate.
///
/// Each gated check is a `(package, page, text)` triple. The page must exist and, when `text` is given, contain it.
fn validate_output(
    documentation: &Path,
    crates: &BTreeSet<String>,
    gated: &[(&str, &str, Option<&str>)],
) -> Result<Vec<String>, Error> {
    let mut problems = Vec::new();
    if !documentation.is_dir() {
        return Ok(vec![format!("rustdoc wrote no output to `{}`", documentation.display())]);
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
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            problems.push("the artifact has no `crates.js`".to_string())
        }
        Err(error) => return Err(Error::io(&path)(error)),
    }
    let index = documentation.join("search.index");
    if !index.join("root.js").is_file() {
        problems.push("the artifact has no `search.index/root.js`".to_string());
    }
    let mut names = BTreeSet::new();
    let directory = index.join("crateNames");
    if directory.is_dir() {
        for path in files_under(&directory, "js")? {
            let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
            match decode_crate_names(&text) {
                Some(decoded) => names.extend(decoded),
                None => problems.push(format!(
                    "`search.index/crateNames/{}` does not have the form that the pinned rustdoc writes",
                    path.strip_prefix(&directory).unwrap().display(),
                )),
            }
        }
    }
    for name in crates {
        if !names.contains(name) {
            problems.push(format!("the search index does not name crate `{name}`"));
        }
    }
    Ok(problems)
}

/// Decodes the crate names that a file of rustdoc's `search.index/crateNames` lists, or returns `None` when the file
/// does not have the form that the pinned toolchain writes.
///
/// The file holds `rd_("…")`, a string in which each crate name follows its length. The length is a hexadecimal number
/// whose last digit is written as a character from `` ` `` (0x60) onward and whose earlier digits are written from `@`
/// (0x40) onward. So `dryft` holds `ryft`, whose length is 4, and ``A`ryft_checkpoints`` holds a name of 16 bytes. This
/// encoding is internal to rustdoc and was read from the output of rustdoc 1.100.1.
fn decode_crate_names(text: &str) -> Option<Vec<String>> {
    let encoded = text.trim().strip_prefix("rd_(\"")?.strip_suffix("\")")?;
    let bytes = encoded.as_bytes();
    let mut names = Vec::new();
    let mut position = 0;
    while position < bytes.len() {
        let mut length = 0usize;
        loop {
            let byte = *bytes.get(position)?;
            position += 1;
            match byte {
                b'@'..=b'O' => length = length.checked_mul(16)? + usize::from(byte - b'@'),
                b'`'..=b'o' => {
                    length = length.checked_mul(16)? + usize::from(byte - b'`');
                    break;
                }
                _ => return None,
            }
        }
        names.push(encoded.get(position..position.checked_add(length)?)?.to_string());
        position += length;
    }
    Some(names)
}

/// Returns every link of the rustdoc output in `documentation` whose target is an item path, as `(page, href)` pairs
/// with the page relative to `documentation`.
///
/// When rustdoc resolves an item but cannot locate the documentation of its crate, it writes the item's path as the
/// link target, which no browser can follow. No valid link of rustdoc's output contains `::` before its fragment.
fn find_broken_links(documentation: &Path) -> Result<BTreeSet<(String, String)>, Error> {
    let mut links = BTreeSet::new();
    for page in files_under(documentation, "html")? {
        let text = std::fs::read_to_string(&page).map_err(Error::io(&page))?;
        let relative = page.strip_prefix(documentation).unwrap().display().to_string();
        for link in text.split("href=\"").skip(1).filter_map(|rest| rest.split('"').next()) {
            // A fragment names an implementation by its signature, which may contain `::`.
            if link.split('#').next().is_some_and(|target| target.contains("::")) {
                links.insert((relative.clone(), link.to_string()));
            }
        }
    }
    Ok(links)
}

/// Compares the broken links of `artifact`, as `(page, href)` pairs, with the known broken links that the profile lists
/// for it. Every other broken link, and every known broken link of `artifact` that is no longer found, is a problem.
/// Only the first [`NAMED_BROKEN_LINKS`] unexpected links are named, and the rest are counted.
fn compare_broken_links(
    known: &[KnownBrokenLink],
    artifact: Artifact,
    found: &BTreeSet<(String, String)>,
) -> Vec<String> {
    let known = known
        .iter()
        .filter(|link| link.artifact.includes(artifact))
        .map(|link| (link.page.as_str(), link.href.as_str()))
        .collect::<BTreeSet<_>>();
    let found = found.iter().map(|(page, href)| (page.as_str(), href.as_str())).collect::<BTreeSet<_>>();
    let unexpected = found.difference(&known).collect::<Vec<_>>();
    let mut problems = Vec::new();
    for (page, href) in unexpected.iter().take(NAMED_BROKEN_LINKS) {
        problems.push(format!("unexpected broken link `{href}` in `{page}`, whose target is an item path"));
    }
    match unexpected.len().saturating_sub(NAMED_BROKEN_LINKS) {
        0 => {}
        1 => problems.push("1 more unexpected broken link".to_string()),
        count => problems.push(format!("{count} more unexpected broken links")),
    }
    for (page, href) in known.difference(&found) {
        problems.push(format!(
            "known broken link `{href}` in `{page}` no longer appears, so remove it from `known-broken-links` in \
             `docs/api.toml` or correct its `artifact`",
        ));
    }
    problems
}

/// Returns the bytes of the built book at `book`, without the `api/` subset that `build --api` adds.
fn measure_book(book: &Path) -> Result<u64, Error> {
    let (total, _) = directory_bytes(book)?;
    let api = book.join("api");
    let (api, _) = if api.is_dir() { directory_bytes(&api)? } else { (0, 0) };
    Ok(total - api)
}

/// Describes the size of the book for the budget messages.
fn book_description(book: Option<u64>) -> String {
    book.map_or("a book that was not measured".to_string(), |bytes| format!("{} bytes of book", grouped(bytes)))
}

/// Returns the problem when the Pages artifact and the book exceed the budget. Nothing is ever trimmed to fit.
fn budget_problem(pages: u64, book: Option<u64>, budget: u64) -> Option<String> {
    let total = pages + book.unwrap_or(0);
    (total > budget).then(|| {
        format!(
            "the Pages artifact ({} bytes) and {} exceed the budget of {} bytes by {} bytes",
            grouped(pages),
            book_description(book),
            grouped(budget),
            grouped(total - budget),
        )
    })
}

/// Packages the publishable crates together, so that Cargo resolves their unpublished workspace dependencies, and
/// validates the files that each archive must carry.
fn validate_packages(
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
            environment.commit,
        );
        command.arg("--allow-dirty");
    }
    for package in &packages {
        command.args(["-p", &package.name]);
    }
    command.current_dir(repository.root()).env("CARGO_TARGET_DIR", &target);
    repository.apply_toolchain(&mut command)?;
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
            (Ok(files), Ok(readme)) => validate_archive(&archive, &files, &readme, &originals),
            (Err(error), _) => vec![error.to_string()],
            (_, Err(error)) => vec![format!("could not read the README source `{}`: {error}", readme.display())],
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

/// Validates the archive whose top-level directory is `archive`. Its normalized manifest must name `README.md`, its
/// README must equal `readme` and its legal files must equal the repository originals.
fn validate_archive(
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

/// Waits until the documentation directory of every documented dependency of the crate that `arguments` document
/// exists, and fails when `wait` passes first. `order` is the value of [`RUSTDOC_ORDER`].
///
/// The crate is the value of `--crate-name`, which Cargo passes with every hyphen replaced by an underscore, and the
/// directories are under the value of `-o`. Arguments without both, such as Cargo's version query `rustdoc -vV`, and a
/// crate that the order map does not name wait for nothing.
fn wait_for_dependencies(order: &OsStr, arguments: &[OsString], wait: Duration) -> Result<(), Error> {
    let order = order.to_str().ok_or_else(|| Error::check(format!("`{RUSTDOC_ORDER}` is not valid UTF-8")))?;
    let order = serde_json::from_str::<BTreeMap<String, Vec<String>>>(order)
        .map_err(|error| Error::check(format!("`{RUSTDOC_ORDER}` is not a valid order map: {error}")))?;
    let value = |flag: &str| arguments.windows(2).find(|pair| pair[0] == flag).map(|pair| &pair[1]);
    let (Some(name), Some(output)) = (value("--crate-name"), value("-o")) else { return Ok(()) };
    let name = name.to_string_lossy();
    let deadline = Instant::now() + wait;
    for dependency in order.get(name.as_ref()).into_iter().flatten() {
        let directory = Path::new(output).join(dependency);
        while !directory.is_dir() {
            if Instant::now() >= deadline {
                return Err(Error::check(format!(
                    "rustdoc for `{name}` timed out after {wait:?} waiting for the documentation of `{dependency}` \
                     to start",
                )));
            }
            std::thread::sleep(DEPENDENCY_POLL_INTERVAL);
        }
    }
    Ok(())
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
    #[cfg(unix)]
    use std::os::unix::ffi::OsStringExt;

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
        gated-texts = [{ page = "alpha/index.html", text = "beta_link" }]

        [[packages]]
        name = "beta"
        pages = false

        [[known-warnings]]
        package = "beta"
        file = "src/generated.rs"
        lint = "rustdoc::invalid_html_tags"
        message = "unclosed HTML tag `Name`"

        [[known-broken-links]]
        artifact = "pages"
        page = "alpha/index.html"
        href = "beta::Item"
        reason = "The Pages artifact leaves out `beta`."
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

    /// Returns a workspace with the two profile packages, an unpublished library and a package without a library.
    /// Enabling `alpha/generate` enables the excluded `beta/generate-bindings` and its `bindgen` dependency.
    fn workspace() -> Vec<serde_json::Value> {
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

    fn broken_link(artifact: ArtifactSelection, page: &str, href: &str) -> KnownBrokenLink {
        KnownBrokenLink {
            artifact,
            page: page.to_string(),
            href: href.to_string(),
            reason: "The link cannot be placed.".to_string(),
        }
    }

    #[test]
    fn test_artifact_from_name() {
        assert_eq!(Artifact::from_name("pages"), Some(Artifact::Pages));
        assert_eq!(Artifact::from_name("complete"), Some(Artifact::Complete));
        assert_eq!(Artifact::from_name("all"), None);
    }

    #[test]
    fn test_profile_parse() {
        let profile = Profile::parse(PROFILE).unwrap();
        assert_eq!(profile.budget_bytes, 1_000);
        assert_eq!(profile.packages.len(), 2);
        assert_eq!(profile.known_warnings, [warning("unclosed HTML tag `Name`")]);
        assert_eq!(
            profile.known_broken_links,
            [KnownBrokenLink {
                artifact: ArtifactSelection::Pages,
                page: "alpha/index.html".to_string(),
                href: "beta::Item".to_string(),
                reason: "The Pages artifact leaves out `beta`.".to_string(),
            }],
        );
    }

    #[test]
    fn test_profile_parse_errors() {
        let duplicate = "[[known-broken-links]]\nartifact = \"complete\"\npage = \"alpha/index.html\"\n\
                         href = \"beta::Item\"\nreason = \" \"\n";
        let invalid = PROFILE
            .replace("  \"rustdoc::redundant_explicit_links\",\n", "")
            .replace("name = \"beta\"", "name = \"alpha\"")
            .replace("features = [\"extra\"]", "features = [\"extra\", \"extra\"]")
            .replace("alpha/extra/index.html", "../outside.html")
            + duplicate;
        assert!(matches!(
            Profile::parse(&invalid),
            Err(Error::Check { message }) if message == "`docs/api.toml` is not a valid profile:\n  \
                `denied-lints` must contain `rustdoc::redundant_explicit_links`\n  \
                package `alpha` lists feature `extra` twice\n  \
                package `alpha` names the gated page `../outside.html`, which is not a path inside the rustdoc \
                output\n  \
                package `alpha` is listed twice\n  \
                known broken link `beta::Item` in `alpha/index.html` is listed twice\n  \
                known broken link `beta::Item` in `alpha/index.html` gives no `reason`",
        ));

        // The message of an unknown key or value comes from the TOML parser, so only its stable part is compared.
        let unknown = PROFILE.replace("pages = false", "pages = false\nall-features = true");
        assert!(matches!(
            Profile::parse(&unknown),
            Err(Error::Check { message }) if message.contains("unknown field `all-features`"),
        ));
        let unknown = PROFILE.replace("artifact = \"pages\"", "artifact = \"all\"");
        assert!(matches!(
            Profile::parse(&unknown),
            Err(Error::Check { message }) if message.contains("unknown variant `all`"),
        ));
    }

    #[test]
    fn test_profile_compare() {
        let profile = Profile::parse(PROFILE).unwrap();
        assert_eq!(profile.compare(&metadata(workspace())), Vec::<String>::new());

        // A public library that the profile does not list, a listed package that left the workspace and a feature that
        // does not exist.
        let mut packages = workspace();
        packages[1]["name"] = json!("gamma");
        packages.push(package("delta", json!({}), json!([])));
        let profile = Profile::parse(&PROFILE.replace("features = [\"extra\"]", "features = [\"missing\"]")).unwrap();
        assert_eq!(
            profile.compare(&metadata(packages)),
            [
                "`delta` is a public library of the workspace, and `docs/api.toml` does not list it",
                "`gamma` is a public library of the workspace, and `docs/api.toml` does not list it",
                "`beta` is listed in `docs/api.toml`, and it is not a public library of the workspace",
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
    fn test_profile_cargo_arguments() {
        let profile =
            Profile::parse(&PROFILE.replace("pages = false", "pages = false\nfeatures = [\"other\"]")).unwrap();
        let prefix = ["doc", "--locked", "--lib", "--no-deps", "--message-format=json"];
        assert_eq!(
            profile.cargo_arguments(Artifact::Pages),
            [&prefix[..], &["-p", "alpha", "--features", "alpha/extra"]].concat(),
        );
        assert_eq!(
            profile.cargo_arguments(Artifact::Complete),
            [&prefix[..], &["-p", "alpha", "-p", "beta", "--features", "alpha/extra,beta/other"]].concat(),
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
    fn test_profile_package_gated_checks() {
        let profile = Profile::parse(PROFILE).unwrap();
        assert_eq!(
            profile.packages[0].gated_checks().collect::<Vec<_>>(),
            [("alpha/extra/index.html", None), ("alpha/index.html", Some("beta_link"))],
        );
        assert_eq!(profile.packages[1].gated_checks().collect::<Vec<_>>(), []);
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
    fn test_artifact_selection_includes() {
        assert!(ArtifactSelection::Pages.includes(Artifact::Pages));
        assert!(!ArtifactSelection::Pages.includes(Artifact::Complete));
        assert!(!ArtifactSelection::Complete.includes(Artifact::Pages));
        assert!(ArtifactSelection::Complete.includes(Artifact::Complete));
        assert!(ArtifactSelection::Both.includes(Artifact::Pages));
        assert!(ArtifactSelection::Both.includes(Artifact::Complete));
    }

    #[test]
    fn test_metadata_parse() {
        let mut development = dependency("beta", false);
        development["kind"] = json!("dev");
        let mut build = dependency("gamma", false);
        build["kind"] = json!("build");
        let metadata =
            metadata(vec![package("alpha", json!({}), json!([dependency("delta", true), development, build]))]);
        assert_eq!(
            metadata.packages[0]
                .dependencies
                .iter()
                .map(|dependency| dependency.name.as_str())
                .collect::<Vec<_>>(),
            ["delta", "gamma"],
        );
        assert!(matches!(
            Metadata::parse("{}"),
            Err(Error::Check { message }) if message == "`cargo metadata` printed unexpected JSON: missing field \
                `packages` at line 1 column 2",
        ));
    }

    #[test]
    fn test_metadata_documented_dependencies() {
        // `alpha-core` reaches `gamma` through `beta`, which is not documented, and `delta` through a build dependency.
        // A development dependency is not followed. The crate names replace hyphens and follow renamed targets.
        let mut development = dependency("epsilon", false);
        development["kind"] = json!("dev");
        let mut build = dependency("delta", false);
        build["kind"] = json!("build");
        let mut delta = package("delta", json!({}), json!([]));
        delta["targets"] = json!([{ "name": "delta-renamed", "kind": ["proc-macro"] }]);
        let metadata = metadata(vec![
            package("alpha-core", json!({}), json!([dependency("beta", true), development, build])),
            package("beta", json!({}), json!([dependency("gamma", false), dependency("serde", false)])),
            package("gamma", json!({}), json!([])),
            delta,
            package("epsilon", json!({}), json!([])),
        ]);
        assert_eq!(
            metadata.documented_dependencies(&["alpha-core", "gamma", "delta", "epsilon"]),
            BTreeMap::from([
                ("alpha_core".to_string(), vec!["delta_renamed".to_string(), "gamma".to_string()]),
                ("delta_renamed".to_string(), Vec::new()),
                ("epsilon".to_string(), Vec::new()),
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
    fn test_metadata_excluded_features_development_dependencies() {
        let mut development = dependency("beta", false);
        development["kind"] = json!("dev");
        development["features"] = json!(["generate-bindings"]);
        let metadata = metadata(vec![
            package("alpha", json!({ "default": [] }), json!([development])),
            package("beta", json!({ "default": [], "generate-bindings": [] }), json!([])),
        ]);
        assert_eq!(metadata.excluded_features("alpha", &[]), BTreeSet::new());
    }

    #[test]
    fn test_metadata_excluded_features_dependency_forms() {
        // A renamed dependency is named by its new name, a dependency without default features does not enable them,
        // and a strong `dependency/feature` also enables the implicit feature of an optional dependency.
        let mut renamed = dependency("beta", true);
        renamed["rename"] = json!("renamed");
        let mut without_defaults = dependency("gamma", false);
        without_defaults["uses_default_features"] = json!(false);
        let metadata = metadata(vec![
            package(
                "alpha",
                json!({
                    "default": [],
                    "renamed": ["dep:renamed"],
                    "generate": ["renamed/generate-bindings"],
                    "bindgen": ["dep:bindgen"],
                    "strong": ["bindgen/std"],
                }),
                json!([renamed, without_defaults, dependency("bindgen", true)]),
            ),
            package("beta", json!({ "default": [], "generate-bindings": [] }), json!([])),
            package("gamma", json!({ "default": ["generate-bindings"], "generate-bindings": [] }), json!([])),
        ]);
        assert_eq!(metadata.excluded_features("alpha", &[]), BTreeSet::new());
        assert_eq!(
            metadata.excluded_features("alpha", &["generate".to_string()]),
            BTreeSet::from([("beta".to_string(), "generate-bindings".to_string())]),
        );
        assert_eq!(
            metadata.excluded_features("alpha", &["strong".to_string()]),
            BTreeSet::from([("alpha".to_string(), "bindgen".to_string())]),
        );
    }

    #[test]
    fn test_metadata_package_library() {
        let mut macros = package("alpha-macros", json!({}), json!([]));
        macros["targets"] = json!([{ "name": "alpha-macros", "kind": ["proc-macro"] }]);
        let mut renamed = package("beta", json!({}), json!([]));
        renamed["targets"] = json!([{ "name": "beta_main", "kind": ["bin"] }, { "name": "beta-lib", "kind": ["lib"] }]);
        let mut binary = package("gamma", json!({}), json!([]));
        binary["targets"] = json!([{ "name": "gamma", "kind": ["bin"] }]);
        let metadata = metadata(vec![package("alpha-core", json!({}), json!([])), macros, renamed, binary]);
        assert_eq!(
            metadata.packages.iter().map(MetadataPackage::library).collect::<Vec<_>>(),
            [Some("alpha_core".to_string()), Some("alpha_macros".to_string()), Some("beta_lib".to_string()), None,],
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
        assert_eq!(diagnostics.distinct_warnings(), BTreeSet::from([warning("unclosed HTML tag `Name`"), cargo]));
        assert_eq!(diagnostics.errors, ["error: unresolved link"]);
        assert_eq!(
            diagnostics.features,
            BTreeMap::from([("alpha".to_string(), vec!["default".to_string(), "extra".to_string()])]),
        );
    }

    #[test]
    fn test_diagnostics_parse_unusual_messages() {
        // A warning without a primary span or lint, an internal compiler error, a procedural macro artifact and a
        // package identifier that the metadata does not know, which stays as it is.
        let stdout = [
            json!({
                "reason": "compiler-message",
                "package_id": "registry+https://example.com#serde@1.0.0",
                "message": { "rendered": "warning: crate-wide", "message": "crate-wide", "level": "warning" },
            }),
            json!({
                "reason": "compiler-message",
                "package_id": "path+file:///repository/alpha#0.1.0",
                "message": {
                    "rendered": "error: internal compiler error: panic",
                    "message": "panic",
                    "level": "error: internal compiler error",
                },
            }),
            json!({
                "reason": "compiler-artifact",
                "package_id": "path+file:///repository/beta#0.1.0",
                "target": { "kind": ["proc-macro"] },
                "features": [],
            }),
        ]
        .map(|message| message.to_string())
        .join("\n");
        let diagnostics = Diagnostics::parse(&stdout, "", &metadata(workspace()));
        let crate_wide = Warning {
            package: "registry+https://example.com#serde@1.0.0".to_string(),
            file: String::new(),
            lint: String::new(),
            message: "crate-wide".to_string(),
        };
        assert_eq!(diagnostics.distinct_warnings(), BTreeSet::from([crate_wide]));
        assert_eq!(diagnostics.errors, ["error: internal compiler error: panic"]);
        assert_eq!(diagnostics.features, BTreeMap::from([("beta".to_string(), Vec::new())]));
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
                 no longer appears, so remove it from `known-warnings` in `docs/api.toml`",
            ],
        );
    }

    #[test]
    fn test_validate_output() {
        let directory = tempfile::tempdir().unwrap();
        let documentation = directory.path();
        for name in ["alpha/extra", "stale", "src/alpha", "static.files", "search.index/crateNames"] {
            std::fs::create_dir_all(documentation.join(name)).unwrap();
        }
        std::fs::write(documentation.join("alpha/index.html"), "<a href=\"../beta/index.html\">beta</a>").unwrap();
        std::fs::write(documentation.join("alpha/extra/index.html"), "").unwrap();
        std::fs::write(documentation.join("stale/index.html"), "").unwrap();
        std::fs::write(documentation.join("search.index/root.js"), "").unwrap();
        std::fs::write(documentation.join("search.index/crateNames/0.js"), "rd_(\"ealphaAaalpha_checkpoints\")")
            .unwrap();
        std::fs::write(
            documentation.join("crates.js"),
            "window.ALL_CRATES = [\"alpha\"];\n//{\"start\":21,\"fragment_lengths\":[7]}\n",
        )
        .unwrap();

        // Rustdoc's own directories are not crates. A directory that no expected crate explains is reported.
        let crates = BTreeSet::from(["alpha".to_string()]);
        let gated =
            [("alpha", "alpha/extra/index.html", None), ("alpha", "alpha/index.html", Some("../beta/index.html"))];
        assert_eq!(
            validate_output(documentation, &crates, &gated).unwrap(),
            ["unexpected documentation directory `stale`"]
        );

        // Missing crates, gated pages, gated text and search entries. The search index names `alpha_checkpoints`, which
        // does not name `alpha_check` although it starts with it.
        let crates = BTreeSet::from(["alpha".to_string(), "alpha_check".to_string(), "stale".to_string()]);
        let gated = [("alpha", "alpha/missing.html", None), ("alpha", "alpha/index.html", Some("gamma"))];
        assert_eq!(
            validate_output(documentation, &crates, &gated).unwrap(),
            [
                "no documentation directory for crate `alpha_check`",
                "the gated page `alpha/missing.html` of `alpha` is missing",
                "the gated page `alpha/index.html` of `alpha` does not contain `gamma`",
                "`crates.js` lists alpha and the artifact documents alpha, alpha_check, stale",
                "the search index does not name crate `alpha_check`",
                "the search index does not name crate `stale`",
            ],
        );
    }

    #[test]
    fn test_validate_output_missing_files() {
        let directory = tempfile::tempdir().unwrap();
        let documentation = directory.path().join("doc");
        let crates = BTreeSet::from(["alpha".to_string()]);
        assert_eq!(
            validate_output(&documentation, &crates, &[]).unwrap(),
            [format!("rustdoc wrote no output to `{}`", documentation.display())],
        );

        // A crate directory without `index.html`, no `crates.js` and an empty search index.
        std::fs::create_dir_all(documentation.join("alpha")).unwrap();
        assert_eq!(
            validate_output(&documentation, &crates, &[]).unwrap(),
            [
                "crate `alpha` has no `index.html`",
                "the artifact has no `crates.js`",
                "the artifact has no `search.index/root.js`",
                "the search index does not name crate `alpha`",
            ],
        );

        // A `crates.js` without a list and a search index file of another form.
        std::fs::write(documentation.join("crates.js"), "window.ALL_CRATES = undefined;").unwrap();
        std::fs::create_dir_all(documentation.join("search.index/crateNames")).unwrap();
        std::fs::write(documentation.join("search.index/crateNames/0.js"), "rd_(\"zalpha\")").unwrap();
        assert_eq!(
            validate_output(&documentation, &crates, &[]).unwrap(),
            [
                "crate `alpha` has no `index.html`",
                "`crates.js` holds no crate list",
                "the artifact has no `search.index/root.js`",
                "`search.index/crateNames/0.js` does not have the form that the pinned rustdoc writes",
                "the search index does not name crate `alpha`",
            ],
        );
    }

    #[test]
    fn test_decode_crate_names() {
        assert_eq!(
            decode_crate_names("rd_(\"dryftA`ryft_checkpointsiryft_core\")\n"),
            Some(vec!["ryft".to_string(), "ryft_checkpoints".to_string(), "ryft_core".to_string()]),
        );
        assert_eq!(decode_crate_names("rd_(\"\")"), Some(Vec::new()));

        // A length past the end, a character that encodes no digit and a file without the wrapper.
        assert_eq!(decode_crate_names("rd_(\"eryft\")"), None);
        assert_eq!(decode_crate_names("rd_(\"zryft\")"), None);
        assert_eq!(decode_crate_names("dryft"), None);
    }

    #[test]
    fn test_find_broken_links() {
        let directory = tempfile::tempdir().unwrap();
        let documentation = directory.path();
        std::fs::create_dir_all(documentation.join("alpha/nested")).unwrap();
        std::fs::write(
            documentation.join("alpha/index.html"),
            "<a href=\"beta::Item\">a</a><a href=\"beta::Item\">b</a>\
             <a href=\"../index.html#impl-From%3Cbeta::Item%3E\">c</a><a href=\"struct.Item.html\">d</a>",
        )
        .unwrap();
        std::fs::write(documentation.join("alpha/nested/index.html"), "<a href=\"Self::insert\">e</a>").unwrap();
        std::fs::write(documentation.join("alpha/script.js"), "href=\"gamma::Item\"").unwrap();

        // A fragment may contain `::`, a link that repeats is found once and only HTML pages are read.
        assert_eq!(
            find_broken_links(documentation).unwrap(),
            BTreeSet::from([
                ("alpha/index.html".to_string(), "beta::Item".to_string()),
                ("alpha/nested/index.html".to_string(), "Self::insert".to_string()),
            ]),
        );
    }

    #[test]
    fn test_compare_broken_links() {
        let known = [
            broken_link(ArtifactSelection::Pages, "alpha/index.html", "beta::Item"),
            broken_link(ArtifactSelection::Both, "alpha/map.html", "Self::insert"),
        ];
        let found = BTreeSet::from([
            ("alpha/index.html".to_string(), "beta::Item".to_string()),
            ("alpha/map.html".to_string(), "Self::insert".to_string()),
        ]);
        assert_eq!(compare_broken_links(&known, Artifact::Pages, &found), Vec::<String>::new());

        // In the complete artifact the Pages record does not apply, so its link is unexpected there.
        assert_eq!(
            compare_broken_links(&known, Artifact::Complete, &found),
            ["unexpected broken link `beta::Item` in `alpha/index.html`, whose target is an item path"],
        );

        // A known link that is gone is reported, and so is an unknown one.
        let found = BTreeSet::from([("alpha/index.html".to_string(), "gamma::Item".to_string())]);
        assert_eq!(
            compare_broken_links(&known, Artifact::Pages, &found),
            [
                "unexpected broken link `gamma::Item` in `alpha/index.html`, whose target is an item path",
                "known broken link `beta::Item` in `alpha/index.html` no longer appears, so remove it from \
                 `known-broken-links` in `docs/api.toml` or correct its `artifact`",
                "known broken link `Self::insert` in `alpha/map.html` no longer appears, so remove it from \
                 `known-broken-links` in `docs/api.toml` or correct its `artifact`",
            ],
        );
    }

    #[test]
    fn test_compare_broken_links_beyond_the_named_ones() {
        let found = (0..NAMED_BROKEN_LINKS + 2)
            .map(|index| ("alpha/index.html".to_string(), format!("beta::Item{index}")))
            .collect::<BTreeSet<_>>();
        let problems = compare_broken_links(&[], Artifact::Pages, &found);
        assert_eq!(problems.len(), NAMED_BROKEN_LINKS + 1);
        assert_eq!(
            problems[0],
            "unexpected broken link `beta::Item0` in `alpha/index.html`, whose target is an item path"
        );
        assert_eq!(problems[NAMED_BROKEN_LINKS], "2 more unexpected broken links");
    }

    #[test]
    fn test_measure_book() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(directory.path().join("api")).unwrap();
        std::fs::write(directory.path().join("index.html"), "abc").unwrap();
        std::fs::write(directory.path().join("api").join("index.html"), "defgh").unwrap();
        assert_eq!(measure_book(directory.path()).unwrap(), 3);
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
    fn test_validate_archive() {
        let originals =
            [("LICENSE-APACHE", b"apache".to_vec()), ("LICENSE-MIT", b"mit".to_vec()), ("NOTICE", b"notice".to_vec())];
        let files = BTreeMap::from([
            ("alpha-0.1.0/Cargo.toml".to_string(), b"[package]\nname = \"alpha\"\nreadme = \"README.md\"\n".to_vec()),
            ("alpha-0.1.0/README.md".to_string(), b"# Alpha\n".to_vec()),
            ("alpha-0.1.0/LICENSE-APACHE".to_string(), b"apache".to_vec()),
            ("alpha-0.1.0/LICENSE-MIT".to_string(), b"mit".to_vec()),
            ("alpha-0.1.0/NOTICE".to_string(), b"notice".to_vec()),
        ]);
        assert_eq!(validate_archive("alpha-0.1.0", &files, b"# Alpha\n", &originals), Vec::<String>::new());

        // A README outside the normalized path, a README and a license that differ, and a missing notice.
        let mut changed = files.clone();
        changed.remove("alpha-0.1.0/NOTICE");
        changed.insert("alpha-0.1.0/LICENSE-MIT".to_string(), b"changed".to_vec());
        changed.insert(
            "alpha-0.1.0/Cargo.toml".to_string(),
            b"[package]\nname = \"alpha\"\nreadme = \"../../README.md\"\n".to_vec(),
        );
        assert_eq!(
            validate_archive("alpha-0.1.0", &changed, b"# Other\n", &originals),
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
            validate_archive("alpha-0.1.0", &files, b"", &originals[..1]),
            [
                "the packaged `Cargo.toml` names no `package.readme`",
                "the archive has no `README.md`",
                "the archive has no `LICENSE-APACHE`",
            ],
        );
    }

    #[test]
    fn test_wait_for_dependencies() {
        // The order comes from the metadata, so the crate names that Cargo passes with `--crate-name` must match its
        // keys, including for a hyphenated package and a renamed library target.
        let mut beta = package("beta", json!({}), json!([]));
        beta["targets"] = json!([{ "name": "beta-lib", "kind": ["lib"] }]);
        let metadata = metadata(vec![package("alpha-core", json!({}), json!([dependency("beta", false)])), beta]);
        let order =
            OsString::from(serde_json::to_string(&metadata.documented_dependencies(&["alpha-core", "beta"])).unwrap());
        let directory = tempfile::tempdir().unwrap();
        let arguments = ["--edition", "2024", "--crate-name", "alpha_core", "src/lib.rs", "-o"]
            .into_iter()
            .map(OsString::from)
            .chain([directory.path().as_os_str().to_owned()])
            .collect::<Vec<_>>();

        // The dependency's directory appears while the wrapper waits, well before the deadline.
        let dependency = directory.path().join("beta_lib");
        let creator = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            std::fs::create_dir(dependency).unwrap();
        });
        let started = Instant::now();
        assert!(matches!(wait_for_dependencies(&order, &arguments, Duration::from_secs(30)), Ok(())));
        assert!(started.elapsed() >= Duration::from_millis(200));
        creator.join().unwrap();
    }

    #[test]
    fn test_wait_for_dependencies_without_a_wait() {
        let order = OsString::from(r#"{"alpha": ["beta"]}"#);
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().as_os_str().to_owned();

        // Cargo's version query has no crate, and a crate that the order map does not name has no dependency.
        assert!(matches!(wait_for_dependencies(&order, &[OsString::from("-vV")], Duration::ZERO), Ok(())));
        let arguments = [OsString::from("--crate-name"), OsString::from("gamma"), OsString::from("-o"), output];
        assert!(matches!(wait_for_dependencies(&order, &arguments, Duration::ZERO), Ok(())));
    }

    #[test]
    fn test_wait_for_dependencies_timeout() {
        let order = OsString::from(r#"{"alpha": ["beta"]}"#);
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().as_os_str().to_owned();
        let arguments = [OsString::from("--crate-name"), OsString::from("alpha"), OsString::from("-o"), output];
        let started = Instant::now();
        assert!(matches!(
            wait_for_dependencies(&order, &arguments, Duration::from_millis(100)),
            Err(Error::Check { message }) if message == "rustdoc for `alpha` timed out after 100ms waiting for the \
                documentation of `beta` to start",
        ));
        assert!(started.elapsed() >= Duration::from_millis(100));
    }

    #[test]
    fn test_wait_for_dependencies_invalid_order() {
        assert!(matches!(
            wait_for_dependencies(&OsString::from("[\"alpha\"]"), &[], Duration::ZERO),
            Err(Error::Check { message }) if message == "`RYFT_DOCS_RUSTDOC_ORDER` is not a valid order map: invalid \
                type: sequence, expected a map at line 1 column 0",
        ));
        #[cfg(unix)]
        assert!(matches!(
            wait_for_dependencies(&OsString::from_vec(vec![0xff]), &[], Duration::ZERO),
            Err(Error::Check { message }) if message == "`RYFT_DOCS_RUSTDOC_ORDER` is not valid UTF-8",
        ));
    }

    #[test]
    fn test_grouped() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(1_000), "1,000");
        assert_eq!(grouped(632_369_465), "632,369,465");
    }
}
