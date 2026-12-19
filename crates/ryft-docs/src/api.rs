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
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::book::SITE_PREFIX;
use crate::process::{Measurement, directory_bytes, run, tail};
use crate::{Error, Options, Repository, copy_tree, remove_tree};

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
        Err(Error::check(format!("`check api` found {} problems:\n  {}", failures.len(), failures.join("\n  "))))
    }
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
            for page in &package.gated_pages {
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

    /// Returns the excluded features and optional dependencies, as `(package, name)` pairs, that building `name` with
    /// its defaults and `features` enables in any workspace package.
    ///
    /// This follows Cargo's feature syntax through workspace dependencies. Dependencies from a registry have no
    /// excluded features, so their own features are not followed.
    fn excluded_features(&self, name: &str, features: &[String]) -> BTreeSet<(String, String)> {
        enum Item {
            Package(String, bool),
            Feature(String, String),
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

    let mut command = Command::new("cargo");
    command.args(profile.doc_arguments(artifact)).current_dir(repository.root());
    repository.toolchain_environment(&mut command)?;
    // Any value of `DOCS_RS` selects the documentation mode of the native build script, which neither downloads nor
    // links native code. It must be set after the toolchain environment, which removes it.
    command
        .env("CARGO_TARGET_DIR", &target)
        .env("RUSTDOCFLAGS", profile.rustdoc_flags())
        .env("DOCS_RS", "1");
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

    let packages = profile.packages.iter().filter(|package| artifact.includes(package)).collect::<Vec<_>>();
    let mut problems = compare_warnings(&profile.known_warnings, &diagnostics);
    let crates = packages
        .iter()
        .map(|package| metadata.package(&package.name).and_then(MetadataPackage::library).unwrap())
        .collect::<BTreeSet<_>>();
    let pages = packages
        .iter()
        .flat_map(|package| package.gated_pages.iter().map(|page| (package.name.as_str(), page.as_str())))
        .collect::<Vec<_>>();
    problems.extend(check_output(&documentation, &crates, &pages)?);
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
        "  {status}  {} artifact: {} crates, {} bytes, {} known warnings, at {}",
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
fn check_output(documentation: &Path, crates: &BTreeSet<String>, pages: &[(&str, &str)]) -> Result<Vec<String>, Error> {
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
    for (package, page) in pages {
        if !documentation.join(page).is_file() {
            problems.push(format!("the gated page `{page}` of `{package}` is missing"));
        }
    }

    // `crates.js` lists the crates that the search and the crate menu offer. The search index names them again.
    let path = documentation.join("crates.js");
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let listed = text
                .find('[')
                .zip(text.rfind(']'))
                .and_then(|(start, end)| serde_json::from_str::<BTreeSet<String>>(&text[start..=end]).ok());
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
