//! Checks, builds and previews the Ryft guide and its API reference. See `README.md` beside this crate's manifest for
//! the commands.
//!
//! The unit of verification is the program a reader copies. The inventory in `docs/examples/cases.toml` names the
//! source regions, Markdown block or Cargo example that supplies each program, and the check to perform. The book build
//! compares the rendered text with those sources. The example checks build consumer programs in isolated Cargo projects
//! with an empty `[workspace]` and only the listed dependencies. Cargo examples build in the workspace.
//!
//! The tool depends on no Ryft crate. Cargo unifies features within one build, so a consumer check must run in its own
//! project, and this tool must build without the native inputs that some of those consumers need.
//!
//! The `api` module builds and checks the API reference and the package archives. While `check api` builds the
//! reference, Cargo runs this executable in place of rustdoc, so that each crate waits for the documentation of the
//! Ryft crates that it links to.

mod api;
mod book;
mod consumers;
mod html;
mod inventory;
mod markdown;
mod process;
mod serve;
mod versions;

use std::collections::BTreeMap;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::OnceLock;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::api::{Artifact, DOCS_RS_URL, FACADE_PACKAGE};
use crate::book::SITE_PREFIX;
use crate::consumers::Partition;
use crate::inventory::Group;
use crate::process::{COMMAND_TIMEOUT, run};

/// A defect that a check found in the guide, an example or the environment, a failure to read or write a file, or a
/// command line that this tool does not accept.
#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error("{message}")]
    Check { message: String },

    #[error("could not access `{}`: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },

    #[error("{message}")]
    Usage { message: String },
}

impl Error {
    /// Creates an [`Error::Check`] with the given message.
    pub(crate) fn check(message: impl Into<String>) -> Self {
        Self::Check { message: message.into() }
    }

    /// Returns a closure that wraps an [`io::Error`] for `path`, for use with `map_err`.
    pub(crate) fn io(path: &Path) -> impl FnOnce(io::Error) -> Self + '_ {
        move |source| Self::Io { path: path.to_path_buf(), source }
    }
}

/// The repository that this tool checks, with the facts about it that several commands need.
///
/// The repository root is the checkout this tool was built from, so that `cargo run -p ryft-docs` checks the same tree
/// from any working directory.
pub(crate) struct Repository {
    /// The root directory of the checkout.
    root: PathBuf,

    /// How long a Cargo metadata or Git query may run, including output collection.
    command_timeout: Duration,

    /// The cached result of [`Repository::metadata`].
    metadata: OnceLock<Metadata>,

    /// The cached result of [`Repository::revision`].
    revision: OnceLock<String>,

    /// The cached result of [`Repository::is_dirty`].
    dirty: OnceLock<bool>,

    /// The cached result of [`Repository::tags`].
    tags: OnceLock<Vec<String>>,

    /// The cached toolchain channel that `rust-toolchain.toml` names, which [`Repository::apply_toolchain`] sets.
    toolchain: OnceLock<String>,
}

impl Repository {
    /// The URL of the repository that the guide documents. Displayed dependency entries and repository links use it.
    pub(crate) const URL: &str = "https://github.com/eaplatanios/ryft";

    /// The public URL of the deployed guide, which ends at the site prefix. A reference that is read away from the
    /// site, such as the downloaded one, links back to it.
    pub(crate) const SITE_URL: &str = "https://platanios.ai/ryft/";

    /// Creates a [`Repository`] rooted at `root`.
    pub(crate) fn new(root: PathBuf) -> Self {
        Self {
            root,
            command_timeout: COMMAND_TIMEOUT,
            metadata: OnceLock::new(),
            revision: OnceLock::new(),
            dirty: OnceLock::new(),
            tags: OnceLock::new(),
            toolchain: OnceLock::new(),
        }
    }

    /// Returns the repository root.
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the `docs` directory, which holds `book.toml`.
    pub(crate) fn docs(&self) -> PathBuf {
        self.root.join("docs")
    }

    /// Returns the directory that holds the example sources and `cases.toml`.
    pub(crate) fn examples(&self) -> PathBuf {
        self.docs().join("examples")
    }

    /// Returns the directory that holds the book's chapters.
    pub(crate) fn sources(&self) -> PathBuf {
        self.docs().join("src")
    }

    /// Returns the workspace packages as `cargo metadata --locked --no-deps --format-version 1` describes them. Cargo
    /// runs once, and later calls reuse its parsed output.
    pub(crate) fn metadata(&self) -> Result<&Metadata, Error> {
        if let Some(metadata) = self.metadata.get() {
            return Ok(metadata);
        }
        let mut command = Command::new("cargo");
        command.args(["metadata", "--locked", "--no-deps", "--format-version", "1"]).current_dir(&self.root);
        let (code, stdout, stderr) = run(&mut command, self.command_timeout, None)?;
        if code != 0 {
            return Err(Error::check(format!("`cargo metadata` failed:\n{stderr}")));
        }
        let metadata = Metadata::parse(&stdout)?;
        Ok(self.metadata.get_or_init(|| metadata))
    }

    /// Returns the full revision of `HEAD`. The guide pins every displayed Ryft dependency to it.
    pub(crate) fn revision(&self) -> Result<&str, Error> {
        if let Some(revision) = self.revision.get() {
            return Ok(revision);
        }
        let mut command = Command::new("git");
        command.args(["rev-parse", "HEAD"]).current_dir(&self.root);
        let (code, stdout, stderr) = run(&mut command, self.command_timeout, None)?;
        if code != 0 {
            return Err(Error::check(format!("`git rev-parse HEAD` failed:\n{stderr}")));
        }
        Ok(self.revision.get_or_init(|| stdout.trim().to_string()))
    }

    /// Returns whether the working tree differs from `HEAD`. A file that Git neither tracks nor ignores counts as a
    /// difference, because a build reads it like any other file. Git runs once, and later calls reuse the answer.
    pub(crate) fn is_dirty(&self) -> Result<bool, Error> {
        if let Some(dirty) = self.dirty.get() {
            return Ok(*dirty);
        }
        let mut command = Command::new("git");
        command.args(["status", "--porcelain"]).current_dir(&self.root);
        let (code, stdout, stderr) = run(&mut command, self.command_timeout, None)?;
        if code != 0 {
            return Err(Error::check(format!("`git status` failed:\n{stderr}")));
        }
        Ok(*self.dirty.get_or_init(|| !stdout.trim().is_empty()))
    }

    /// Returns the tags that point at `HEAD`. A release book is built from the commit of its tag. Git runs once, and
    /// later calls reuse the answer.
    pub(crate) fn tags(&self) -> Result<&[String], Error> {
        if let Some(tags) = self.tags.get() {
            return Ok(tags);
        }
        let mut command = Command::new("git");
        command.args(["tag", "--points-at", "HEAD"]).current_dir(&self.root);
        let (code, stdout, stderr) = run(&mut command, self.command_timeout, None)?;
        if code != 0 {
            return Err(Error::check(format!("`git tag --points-at HEAD` failed:\n{stderr}")));
        }
        Ok(self.tags.get_or_init(|| stdout.lines().map(str::trim).map(String::from).collect()))
    }

    /// Returns the toolchain channel that `rust-toolchain.toml` names. The file is read once and later calls reuse the
    /// channel.
    pub(crate) fn toolchain(&self) -> Result<&str, Error> {
        if let Some(channel) = self.toolchain.get() {
            return Ok(channel);
        }
        let path = self.root.join("rust-toolchain.toml");
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        let manifest: toml::Table = toml::from_str(&text)
            .map_err(|error| Error::check(format!("`rust-toolchain.toml` is not valid TOML: {error}")))?;
        let Some(channel) = manifest.get("toolchain").and_then(|toolchain| toolchain.get("channel")) else {
            return Err(Error::check("`rust-toolchain.toml` names no `toolchain.channel`"));
        };
        let Some(channel) = channel.as_str() else {
            return Err(Error::check("`rust-toolchain.toml` has a `toolchain.channel` that is not a string"));
        };
        Ok(self.toolchain.get_or_init(|| channel.to_string()))
    }

    /// Pins `command`, a Cargo or rustfmt command that builds or formats examples, to the toolchain that
    /// `rust-toolchain.toml` names, and removes `DOCS_RS` from its environment.
    ///
    /// Consumer builds are pinned to the workspace toolchain, so that their results do not depend on the default
    /// toolchain. `DOCS_RS` selects the documentation mode of the native build script even when it is set to `0`, so it
    /// is removed. The channel is read once and reused by later calls.
    pub(crate) fn apply_toolchain(&self, command: &mut Command) -> Result<(), Error> {
        command.env("RUSTUP_TOOLCHAIN", self.toolchain()?).env_remove("DOCS_RS");
        Ok(())
    }
}

/// The book that a build makes, which decides where its dependency entries point, which prose variants it keeps, where
/// its API links lead and how its entry page names the code that it documents.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Edition {
    /// The book of the commit of `HEAD`, whose dependency entries pin that commit of the public repository and whose
    /// API links lead to the reference on the same site.
    Development {
        /// The commit of `HEAD`.
        commit: String,

        /// Whether the working tree differed from that commit.
        dirty: bool,
    },

    /// The book of a release, whose dependency entries name the released package versions and whose API links lead to
    /// the docs.rs pages of those versions.
    Release(Release),
}

impl Edition {
    /// The name of the development edition in the prose markers of the chapters.
    pub(crate) const DEVELOPMENT: &str = "development";

    /// The name of the release edition in the prose markers of the chapters.
    pub(crate) const RELEASE: &str = "release";

    /// Returns the development edition of the commit of `HEAD` in `repository`.
    pub(crate) fn development(repository: &Repository) -> Result<Self, Error> {
        Ok(Self::Development { commit: repository.revision()?.to_string(), dirty: repository.is_dirty()? })
    }

    /// Returns the name that the prose markers of the chapters use for this edition.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Development { .. } => Self::DEVELOPMENT,
            Self::Release(_) => Self::RELEASE,
        }
    }

    /// Returns the commit that the book documents.
    pub(crate) fn commit(&self) -> &str {
        match self {
            Self::Development { commit, .. } => commit,
            Self::Release(release) => &release.commit,
        }
    }

    /// Returns whether the working tree differed from [`Edition::commit`].
    pub(crate) fn dirty(&self) -> bool {
        match self {
            Self::Development { dirty, .. } => *dirty,
            Self::Release(release) => release.dirty,
        }
    }

    /// Returns the release that this edition documents, if it is a release edition.
    pub(crate) fn as_release(&self) -> Option<&Release> {
        match self {
            Self::Development { .. } => None,
            Self::Release(release) => Some(release),
        }
    }

    /// Returns the path, without its slashes, that the site of this edition is deployed at (e.g., `ryft/v0.0.4`).
    pub(crate) fn site_root(&self) -> String {
        match self {
            Self::Development { .. } => SITE_PREFIX.to_string(),
            Self::Release(release) => format!("{SITE_PREFIX}/{}", release.tag),
        }
    }

    /// Returns the lines of a dependency entry that say where a Ryft package comes from. The development edition pins
    /// the commit in the public repository, and the release edition names the released version of `package`.
    pub(crate) fn dependency_source(&self, package: &str) -> Result<Vec<String>, Error> {
        match self {
            Self::Development { commit, .. } => {
                Ok(vec![format!("git = \"{}\"", Repository::URL), format!("rev = \"{commit}\"")])
            }
            Self::Release(release) => match release.packages.get(package) {
                Some(version) => Ok(vec![format!("version = \"{version}\"")]),
                None => Err(Error::check(format!("`{package}` is not a publishable workspace package"))),
            },
        }
    }
}

/// A release of the publishable workspace packages, which share the tag `v<version>` of the facade's version.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Release {
    /// The version of the facade package, which names the release.
    version: String,

    /// The tag of the release, `v<version>`.
    tag: String,

    /// The commit that the book documents, which is the commit of the tag in a release build.
    commit: String,

    /// Whether the working tree differed from that commit, which only a preview allows.
    dirty: bool,

    /// Whether this is a preview, which skips the checks of the tag and of the working tree.
    preview: bool,

    /// The version of each publishable package, by package name.
    packages: BTreeMap<String, String>,

    /// The package of each publishable library, by the crate name that rustdoc names its directory with.
    libraries: BTreeMap<String, String>,
}

impl Release {
    /// Returns the release of the publishable packages of `repository` at the current workspace versions.
    ///
    /// # Errors
    ///
    /// Without `preview`, fails unless `HEAD` is exactly the tag `v<version>` of the facade's version and the working
    /// tree matches it, because a release book must document exactly the tagged code.
    pub(crate) fn load(repository: &Repository, preview: bool) -> Result<Self, Error> {
        let release = Self::new(repository.metadata()?, repository.revision()?, repository.is_dirty()?, preview)?;
        if !preview {
            if !repository.tags()?.contains(&release.tag) {
                return Err(Error::check(format!(
                    "`HEAD` ({}) is not the tag `{}` of the facade's version, so it is not that release. Check out \
                     the tag, or pass `--release-preview` to preview the release book",
                    release.commit, release.tag,
                )));
            }
            if release.dirty {
                return Err(Error::check(format!(
                    "the working tree differs from tag `{}`, so a release book built from it would not document the \
                     release. Commit or remove the changes that `git status` lists, or pass `--release-preview`",
                    release.tag,
                )));
            }
        }
        Ok(release)
    }

    /// Returns the release that `metadata` describes, documented from `commit`.
    fn new(metadata: &Metadata, commit: &str, dirty: bool, preview: bool) -> Result<Self, Error> {
        let Some(facade) = metadata.package(FACADE_PACKAGE) else {
            return Err(Error::check(format!("the workspace has no facade package `{FACADE_PACKAGE}`")));
        };
        let publishable = metadata.packages().iter().filter(|package| package.is_publishable());
        let packages = publishable.clone().map(|package| (package.name.clone(), package.version.clone())).collect();
        let libraries = publishable
            .filter_map(|package| package.library().map(|library| (library, package.name.clone())))
            .collect();
        Ok(Self {
            version: facade.version.clone(),
            tag: format!("v{}", facade.version),
            commit: commit.to_string(),
            dirty,
            preview,
            packages,
            libraries,
        })
    }

    /// Returns the version of the facade package, which names the release.
    pub(crate) fn version(&self) -> &str {
        &self.version
    }

    /// Returns the tag of the release, `v<version>`.
    pub(crate) fn tag(&self) -> &str {
        &self.tag
    }

    /// Returns whether this is a preview, which skips the checks of the tag and of the working tree.
    pub(crate) fn preview(&self) -> bool {
        self.preview
    }

    /// Returns the version of each publishable package, by package name.
    pub(crate) fn packages(&self) -> &BTreeMap<String, String> {
        &self.packages
    }

    /// Returns the docs.rs address that a page of the library `library` has in this release, up to and including the
    /// library's directory and its final slash (e.g., `https://docs.rs/ryft-core/0.0.4/ryft_core/`). Returns `None` for
    /// a crate that is not a publishable library.
    pub(crate) fn docs_rs_prefix(&self, library: &str) -> Option<String> {
        let package = self.libraries.get(library)?;
        Some(format!("{DOCS_RS_URL}/{package}/{}/{library}/", self.packages[package]))
    }
}

/// The workspace packages as the output of `cargo metadata --no-deps` describes them, with the parts that the commands
/// read and without development dependencies.
#[derive(Deserialize)]
pub(crate) struct Metadata {
    /// The workspace packages, in the order that Cargo lists them.
    packages: Vec<MetadataPackage>,
}

impl Metadata {
    /// Parses the JSON output of `cargo metadata` and drops every development dependency, which takes part in no
    /// library build.
    pub(crate) fn parse(text: &str) -> Result<Self, Error> {
        let mut metadata: Self = serde_json::from_str(text)
            .map_err(|error| Error::check(format!("`cargo metadata` printed unexpected JSON: {error}")))?;
        for package in &mut metadata.packages {
            package.dependencies.retain(|dependency| dependency.kind.as_deref() != Some("dev"));
        }
        Ok(metadata)
    }

    /// Returns the workspace packages, in the order that Cargo lists them.
    pub(crate) fn packages(&self) -> &[MetadataPackage] {
        &self.packages
    }

    /// Returns the workspace package named `name`.
    pub(crate) fn package(&self, name: &str) -> Option<&MetadataPackage> {
        self.packages.iter().find(|package| package.name == name)
    }
}

/// A workspace package as `cargo metadata` describes it.
#[derive(Deserialize)]
pub(crate) struct MetadataPackage {
    /// The package name.
    name: String,

    /// The package version.
    version: String,

    /// The package identifier that Cargo's JSON messages use.
    #[serde(rename = "id")]
    identifier: String,

    /// The registries that the package may be published to, where `None` means any and an empty list means none.
    publish: Option<Vec<String>>,

    /// The package's targets.
    #[serde(default)]
    targets: Vec<MetadataTarget>,

    /// The package's features, each with the entries that it enables.
    #[serde(default)]
    features: BTreeMap<String, Vec<String>>,

    /// The package's dependencies, without development dependencies once [`Metadata::parse`] has returned.
    #[serde(default)]
    dependencies: Vec<MetadataDependency>,

    /// The path of the package's `Cargo.toml`.
    manifest_path: PathBuf,

    /// The README path that the manifest names, relative to the manifest's directory.
    readme: Option<String>,

    /// The `documentation` URL that the manifest names.
    documentation: Option<String>,

    /// The `homepage` URL that the manifest names.
    homepage: Option<String>,

    /// The manifest's `package.metadata` table, which is `null` when the manifest has none.
    #[serde(default)]
    metadata: serde_json::Value,
}

impl MetadataPackage {
    /// Returns the package name.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Returns the package version.
    pub(crate) fn version(&self) -> &str {
        &self.version
    }

    /// Returns the package identifier that Cargo's JSON messages use.
    pub(crate) fn identifier(&self) -> &str {
        &self.identifier
    }

    /// Returns whether the package may be published, which is what `cargo package` archives.
    pub(crate) fn is_publishable(&self) -> bool {
        self.publish.as_ref().is_none_or(|registries| !registries.is_empty())
    }

    /// Returns the package's targets.
    pub(crate) fn targets(&self) -> &[MetadataTarget] {
        &self.targets
    }

    /// Returns the package's features, each with the entries that it enables.
    pub(crate) fn features(&self) -> &BTreeMap<String, Vec<String>> {
        &self.features
    }

    /// Returns the package's dependencies, without development dependencies.
    pub(crate) fn dependencies(&self) -> &[MetadataDependency] {
        &self.dependencies
    }

    /// Returns the directory that holds the package's `Cargo.toml`.
    pub(crate) fn directory(&self) -> &Path {
        self.manifest_path.parent().unwrap()
    }

    /// Returns the README path that the manifest names, relative to [`MetadataPackage::directory`], if it names one.
    pub(crate) fn readme(&self) -> Option<&str> {
        self.readme.as_deref()
    }

    /// Returns the `documentation` URL that the manifest names, if it names one.
    pub(crate) fn documentation(&self) -> Option<&str> {
        self.documentation.as_deref()
    }

    /// Returns the `homepage` URL that the manifest names, if it names one.
    pub(crate) fn homepage(&self) -> Option<&str> {
        self.homepage.as_deref()
    }

    /// Returns the manifest's `package.metadata.docs.rs` table, which configures the build on docs.rs, if it has one.
    pub(crate) fn docs_rs(&self) -> Option<&serde_json::Value> {
        self.metadata.get("docs").and_then(|docs| docs.get("rs"))
    }

    /// Returns the crate name of the package's library or procedural macro target, as rustdoc names its directory and
    /// Cargo passes it to rustdoc with `--crate-name`.
    pub(crate) fn library(&self) -> Option<String> {
        self.targets
            .iter()
            .find(|target| target.kind.iter().any(|kind| kind == "lib" || kind == "proc-macro"))
            .map(|target| target.name.replace('-', "_"))
    }
}

/// A target of a workspace package.
#[derive(Deserialize)]
pub(crate) struct MetadataTarget {
    /// The target name, which may contain hyphens.
    name: String,

    /// The target kinds, such as `lib`, `proc-macro`, `bin` or `example`.
    kind: Vec<String>,

    /// The features that the target needs.
    #[serde(default, rename = "required-features")]
    required_features: Vec<String>,
}

impl MetadataTarget {
    /// Returns the target name.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Returns the features that the target needs.
    pub(crate) fn required_features(&self) -> &[String] {
        &self.required_features
    }

    /// Returns whether the target is an `[[example]]` target.
    pub(crate) fn is_example(&self) -> bool {
        self.kind.iter().any(|kind| kind == "example")
    }
}

/// A dependency declaration of a workspace package.
#[derive(Deserialize)]
pub(crate) struct MetadataDependency {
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
    /// Returns the name of the package that the dependency resolves to.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Returns whether the dependency is optional.
    pub(crate) fn optional(&self) -> bool {
        self.optional
    }

    /// Returns whether the dependency enables its default features.
    pub(crate) fn uses_default_features(&self) -> bool {
        self.uses_default_features
    }

    /// Returns the features that the dependency enables.
    pub(crate) fn features(&self) -> &[String] {
        &self.features
    }

    /// Returns the name that the package's features use for this dependency.
    pub(crate) fn key(&self) -> &str {
        self.rename.as_deref().unwrap_or(&self.name)
    }
}

/// The command-line options shared by all commands.
pub(crate) struct Options {
    /// The command to run.
    command: Subcommand,

    /// The case identifiers that `--case` selects. An empty list selects every case.
    cases: Vec<String>,

    /// The part of an example group to check on this runner.
    partition: Option<Partition>,

    /// The work directory as given, before [`Options::work_directory`] resolves and validates it.
    work_directory: PathBuf,

    /// The Cargo install root that holds the pinned mdBook tools.
    tools: PathBuf,

    /// The time allowed for each external command.
    timeout: Duration,

    /// Whether `build` also adds the Pages API reference to the site.
    api: bool,

    /// Whether `build` builds the site that `main` publishes.
    publish: bool,

    /// Whether `build --publish` and `check install` accept a working tree that differs from `HEAD`.
    allow_dirty: bool,

    /// Whether a placeholder chapter fails the build.
    reject_placeholders: bool,

    /// Whether `check host` and `check xla-cpu` run the selected `environment-required` cases.
    run_environment_required: bool,

    /// Whether a pending case fails the check.
    reject_pending: bool,

    /// The port of the preview server.
    port: u16,

    /// Whether `serve` serves the existing site without building it.
    no_build: bool,

    /// The file that [`Options::write_report`] writes, if any.
    report: Option<PathBuf>,

    /// The only API artifact that `check api` builds. `None` selects both.
    artifact: Option<Artifact>,

    /// Whether `check api` skips the package archive check.
    skip_packages: bool,

    /// Whether `check api` also documents each package archive alone, as docs.rs builds it.
    docs_rs: bool,

    /// Whether `build` and `check api` make the release edition, and whether that is a preview.
    release: Option<ReleaseMode>,

    /// The per-package rustdoc output of `check api --docs-rs` that a release build resolves its docs.rs links against.
    docs_rs_directory: Option<PathBuf>,

    /// The staged registry that `check install` takes the Ryft packages from, instead of the public repository.
    registry: Option<PathBuf>,

    /// The list of retained released books (`docs/versions.toml`) that `build` inserts beside the development book.
    versions: Option<PathBuf>,

    /// The directory that holds the release bundle of each version that [`Options::versions`] lists.
    bundles_directory: Option<PathBuf>,
}

/// How strictly `--release` and `--release-preview` tie the release edition to its tag.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReleaseMode {
    /// `HEAD` must be the release tag and the working tree must match it.
    Tagged,

    /// The checks of the tag and of the working tree are skipped, for local work and dry runs.
    Preview,
}

impl Options {
    /// The text that `--help` and every usage error print.
    const USAGE: &str = "\
usage: ryft-docs <command> [options]

commands:
  check host             check the examples that need no native code
  check xla-cpu          check the examples that enable `xla` on the CPU
  check api              build and check both API reference artifacts and the package archives
  check install <group>  run the guide's recipes of `host` or `xla-cpu` from the public repository at `HEAD`
  build                  build the book and check what it delivers
  serve                  build the book and preview it under /ryft/
  sync                   rewrite the static README copies from the assembled programs
  assemble               write the consumer projects without building them
  tools                  print the install command of the pinned mdBook tools and check their versions

options (a command ignores the options that it does not read):
  --case <id>             select a case in the requested group (repeatable, skips doctests)
  --partition <name>      check base or extended consumer projects, or workspace examples and doctests
  --work-dir <path>       directory outside the repository for staged sources, builds and the site
  --tools <path>          Cargo install root that holds the pinned mdBook tools
  --timeout <seconds>     seconds per external command, including output collection (default 600)
  --api                   also add the Pages API reference under api/, from `check api` or a build of its own
  --publish               build the site that `main` publishes, with `--api` and without unpublished chapters
  --allow-dirty           let `--publish` and `check install` accept a working tree that differs from `HEAD`
  --reject-placeholders   fail if a chapter is still a placeholder, for a book that must be complete
  --reject-pending        fail if a case is still pending
  --run-environment-required
                          run the selected environment-dependent programs, rejecting manual launches and
                          type-checking libraries (requires --case)
  --port <port>           port of the preview server (default 3000)
  --no-build              serve the existing site without rebuilding
  --report <path>         write measurements and, for example checks, case counts to this JSON file
  --artifact <name>       only `check api` reads this: build only the `pages` or the `complete` artifact
  --skip-packages         only `check api` reads this: skip the package archive check
  --docs-rs               only `check api` reads this: also document each package archive alone with the nightly
                          toolchain, as docs.rs builds it, against a staged registry (fetches dependencies)
  --release               `build` makes the release book, `check api` names the archive after the release and `check
                          install` takes the released versions from crates.io (or `--registry`), which requires
                          `HEAD` to be the tag `v<facade version>` and a clean working tree
  --release-preview       like `--release`, without the checks of the tag and of the working tree
  --docs-rs-dir <path>    with `--release`: resolve each docs.rs link against this per-package rustdoc output of
                          `check api --docs-rs` (`<work>/api/docs-rs/doc`)
  --registry <path>       only `check install` reads this: take the Ryft packages at their workspace versions from this
                          staged registry of `check api --docs-rs` (`<work>/api/docs-rs/registry`)
  --versions <path>       only `build` reads this: insert the released books that this list (`docs/versions.toml`)
                          retains, and write the version manifest and index of the site
  --bundles-dir <path>    with `--versions`: the directory that holds each `ryft-guide-v<version>.tar.gz` it lists

environment:
  RYFT_DOCS_WORK_DIR      default of `--work-dir` (otherwise `ryft-docs` in the temporary directory)
  RYFT_DOCS_TOOLS         default of `--tools` (otherwise `docs/target/tools` in the repository)";

    /// Returns the options that `arguments` select, with defaults taken from the environment and from `repository`.
    ///
    /// Returns `Ok(None)` when the arguments ask for help, which the caller then prints.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Usage`] for an unknown command or option, a missing or malformed option value, or a value given
    /// to an option that takes none.
    fn parse(repository: &Repository, arguments: impl IntoIterator<Item = String>) -> Result<Option<Self>, Error> {
        let mut arguments = arguments.into_iter();
        let mut positional = Vec::new();
        let mut options = Self {
            command: Subcommand::Tools,
            cases: Vec::new(),
            partition: None,
            work_directory: std::env::var_os("RYFT_DOCS_WORK_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("ryft-docs")),
            tools: std::env::var_os("RYFT_DOCS_TOOLS")
                .map(PathBuf::from)
                .unwrap_or_else(|| repository.docs().join("target").join("tools")),
            timeout: COMMAND_TIMEOUT,
            api: false,
            publish: false,
            allow_dirty: false,
            reject_placeholders: false,
            run_environment_required: false,
            reject_pending: false,
            port: 3000,
            no_build: false,
            report: None,
            artifact: None,
            skip_packages: false,
            docs_rs: false,
            release: None,
            docs_rs_directory: None,
            registry: None,
            versions: None,
            bundles_directory: None,
        };
        while let Some(argument) = arguments.next() {
            let (name, inline) = match argument.split_once('=') {
                Some((name, value)) if name.starts_with("--") => (name.to_string(), Some(value.to_string())),
                _ => (argument.clone(), None),
            };
            let mut value = || {
                inline
                    .clone()
                    .or_else(|| arguments.next())
                    .ok_or_else(|| Error::Usage { message: format!("`{name}` needs a value") })
            };
            let flag = matches!(
                name.as_str(),
                "--api"
                    | "--publish"
                    | "--allow-dirty"
                    | "--reject-placeholders"
                    | "--reject-pending"
                    | "--run-environment-required"
                    | "--no-build"
                    | "--skip-packages"
                    | "--docs-rs"
                    | "--release"
                    | "--release-preview"
                    | "--help",
            );
            if flag && inline.is_some() {
                return Err(Error::Usage { message: format!("`{name}` takes no value") });
            }
            match name.as_str() {
                "--case" => options.cases.push(value()?),
                "--partition" => {
                    options.partition = Some(match value()?.as_str() {
                        "base" => Partition::Base,
                        "extended" => Partition::Extended,
                        "workspace" => Partition::Workspace,
                        other => {
                            let message = format!("unknown example partition `{other}`");
                            return Err(Error::Usage { message });
                        }
                    });
                }
                "--work-dir" => options.work_directory = PathBuf::from(value()?),
                "--tools" => options.tools = PathBuf::from(value()?),
                "--timeout" => {
                    let seconds = value()?;
                    let seconds = seconds
                        .parse()
                        .map_err(|_| Error::Usage { message: format!("`--timeout` needs seconds, not `{seconds}`") })?;
                    options.timeout = Duration::from_secs(seconds);
                }
                "--api" => options.api = true,
                "--publish" => options.publish = true,
                "--allow-dirty" => options.allow_dirty = true,
                "--reject-placeholders" => options.reject_placeholders = true,
                "--run-environment-required" => options.run_environment_required = true,
                "--reject-pending" => options.reject_pending = true,
                "--port" => {
                    let port = value()?;
                    options.port = port
                        .parse()
                        .map_err(|_| Error::Usage { message: format!("`--port` needs a port number, not `{port}`") })?;
                }
                "--no-build" => options.no_build = true,
                "--report" => options.report = Some(PathBuf::from(value()?)),
                "--artifact" => {
                    let name = value()?;
                    let artifact = Artifact::from_name(&name).ok_or_else(|| Error::Usage {
                        message: format!("`--artifact` needs `pages` or `complete`, not `{name}`"),
                    })?;
                    options.artifact = Some(artifact);
                }
                "--skip-packages" => options.skip_packages = true,
                "--docs-rs" => options.docs_rs = true,
                "--release" | "--release-preview" => {
                    let mode = if name == "--release" { ReleaseMode::Tagged } else { ReleaseMode::Preview };
                    if options.release.is_some_and(|existing| existing != mode) {
                        let message = "`--release` and `--release-preview` exclude each other".to_string();
                        return Err(Error::Usage { message });
                    }
                    options.release = Some(mode);
                }
                "--docs-rs-dir" => options.docs_rs_directory = Some(PathBuf::from(value()?)),
                "--registry" => options.registry = Some(PathBuf::from(value()?)),
                "--versions" => options.versions = Some(PathBuf::from(value()?)),
                "--bundles-dir" => options.bundles_directory = Some(PathBuf::from(value()?)),
                "-h" | "--help" => return Ok(None),
                _ if name.starts_with('-') => return Err(Error::Usage { message: format!("unknown option `{name}`") }),
                _ => positional.push(argument),
            }
        }
        options.command = match positional.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
            ["check", "host"] => Subcommand::Check(CheckTarget::Group(Group::Host)),
            ["check", "xla-cpu"] => Subcommand::Check(CheckTarget::Group(Group::XlaCpu)),
            ["check", "api"] => Subcommand::Check(CheckTarget::Api),
            ["check", "install", group] => match Group::from_name(group) {
                Some(group) => Subcommand::Check(CheckTarget::Install(group)),
                None => {
                    let message = format!("`check install` needs the group `host` or `xla-cpu`, not `{group}`");
                    return Err(Error::Usage { message });
                }
            },
            ["build"] => Subcommand::Build,
            ["serve"] => Subcommand::Serve,
            ["sync"] => Subcommand::Sync,
            ["assemble"] => Subcommand::Assemble,
            ["tools"] => Subcommand::Tools,
            [] => return Err(Error::Usage { message: "missing command".to_string() }),
            other => return Err(Error::Usage { message: format!("unknown command `{}`", other.join(" ")) }),
        };
        if let Some(partition) = options.partition {
            if !options.cases.is_empty() {
                return Err(Error::Usage { message: "`--partition` excludes `--case`".to_string() });
            }
            match options.command {
                Subcommand::Check(CheckTarget::Group(_)) => {}
                Subcommand::Check(CheckTarget::Install(_)) if partition != Partition::Workspace => {}
                _ => return Err(Error::Usage { message: "invalid partition for this command".to_string() }),
            }
        }
        if options.run_environment_required && options.cases.is_empty() {
            let message = "`--run-environment-required` runs only the cases that `--case` names".to_string();
            return Err(Error::Usage { message });
        }
        if options.release.is_some() && (options.api || options.publish) {
            let message = "a release book carries no API reference of its own, so `--release` and `--release-preview` \
                           exclude `--api` and `--publish`"
                .to_string();
            return Err(Error::Usage { message });
        }
        if options.docs_rs_directory.is_some() && options.release.is_none() {
            let message = "`--docs-rs-dir` checks the docs.rs links of a release book, so it needs `--release` or \
                           `--release-preview`"
                .to_string();
            return Err(Error::Usage { message });
        }
        if options.versions.is_some() && options.release.is_some() {
            let message = "`--versions` inserts released books beside the development book, so it excludes \
                           `--release` and `--release-preview`"
                .to_string();
            return Err(Error::Usage { message });
        }
        if options.bundles_directory.is_some() && options.versions.is_none() {
            let message = "`--bundles-dir` holds the books that `--versions` lists, so it needs `--versions`";
            let message = message.to_string();
            return Err(Error::Usage { message });
        }
        if options.docs_rs && options.skip_packages {
            let message = "`--docs-rs` documents the package archives, which `--skip-packages` skips".to_string();
            return Err(Error::Usage { message });
        }
        Ok(Some(options))
    }

    /// Returns the selected case identifiers. An empty slice selects every case.
    pub(crate) fn cases(&self) -> &[String] {
        &self.cases
    }

    /// Returns the selected part of the example group, or `None` for the entire group.
    pub(crate) fn partition(&self) -> Option<Partition> {
        self.partition
    }

    /// Returns the Cargo install root that holds the pinned mdBook tools.
    pub(crate) fn tools(&self) -> &Path {
        &self.tools
    }

    /// Returns the timeout of each external command.
    pub(crate) fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Returns whether `build` also adds the Pages API reference to the site, which `--publish` implies.
    pub(crate) fn api(&self) -> bool {
        self.api || self.publish
    }

    /// Returns whether `build` builds the site that `main` publishes.
    pub(crate) fn publish(&self) -> bool {
        self.publish
    }

    /// Returns whether `build --publish` and `check install` accept a working tree that differs from `HEAD`.
    pub(crate) fn allow_dirty(&self) -> bool {
        self.allow_dirty
    }

    /// Returns whether `check host` and `check xla-cpu` build and run the `environment-required` cases named with
    /// `--case`, on a machine that provides what they need.
    pub(crate) fn run_environment_required(&self) -> bool {
        self.run_environment_required
    }

    /// Returns whether a placeholder chapter fails the build.
    pub(crate) fn reject_placeholders(&self) -> bool {
        self.reject_placeholders
    }

    /// Returns whether a pending case fails the check.
    pub(crate) fn reject_pending(&self) -> bool {
        self.reject_pending
    }

    /// Returns the port of the preview server.
    pub(crate) fn port(&self) -> u16 {
        self.port
    }

    /// Returns whether `serve` serves the existing site without building it.
    pub(crate) fn no_build(&self) -> bool {
        self.no_build
    }

    /// Returns the only API artifact that `check api` builds. `None` selects both.
    pub(crate) fn artifact(&self) -> Option<Artifact> {
        self.artifact
    }

    /// Returns whether `check api` skips the package archive check.
    pub(crate) fn skip_packages(&self) -> bool {
        self.skip_packages
    }

    /// Returns whether `check api` also documents each package archive alone, as docs.rs builds it.
    pub(crate) fn docs_rs(&self) -> bool {
        self.docs_rs
    }

    /// Returns the per-package rustdoc output that a release build resolves its docs.rs links against, if any.
    pub(crate) fn docs_rs_directory(&self) -> Option<&Path> {
        self.docs_rs_directory.as_deref()
    }

    /// Returns the staged registry that `check install` takes the Ryft packages from, if any.
    pub(crate) fn registry(&self) -> Option<&Path> {
        self.registry.as_deref()
    }

    /// Returns how strictly `--release` or `--release-preview` tie the release edition to its tag, if either is given.
    pub(crate) fn release(&self) -> Option<ReleaseMode> {
        self.release
    }

    /// Returns the list of retained released books that `build` inserts beside the development book, if any.
    pub(crate) fn versions(&self) -> Option<&Path> {
        self.versions.as_deref()
    }

    /// Returns the directory that holds the release bundles of the versions that [`Options::versions`] lists, if any.
    pub(crate) fn bundles_directory(&self) -> Option<&Path> {
        self.bundles_directory.as_deref()
    }

    /// Returns the edition that `build` and `check api` make, which is the release edition with `--release` or
    /// `--release-preview` and the development edition otherwise.
    pub(crate) fn edition(&self, repository: &Repository) -> Result<Edition, Error> {
        match self.release {
            None => Edition::development(repository),
            Some(mode) => Ok(Edition::Release(Release::load(repository, mode == ReleaseMode::Preview)?)),
        }
    }

    /// Returns the directory for staged sources, consumer projects, their target directories and the site.
    ///
    /// The directory must lie outside the repository, so that no build shares the workspace `target` and no staged file
    /// is mistaken for a tracked one.
    pub(crate) fn work_directory(&self, repository: &Repository) -> Result<PathBuf, Error> {
        // The check resolves symbolic links through the nearest existing ancestor, and it runs before anything is
        // created, so that a rejected path leaves no directory behind.
        let current = std::env::current_dir().map_err(Error::io(Path::new(".")))?;
        let requested = normalize(&current.join(&self.work_directory));
        let mut existing = requested.as_path();
        while !existing.exists() {
            existing = existing.parent().unwrap_or(Path::new("/"));
        }
        let resolved = existing.canonicalize().map_err(Error::io(existing))?;
        let work = resolved.join(requested.strip_prefix(existing).unwrap());
        let root = repository.root().canonicalize().map_err(Error::io(repository.root()))?;
        if work.starts_with(&root) {
            return Err(Error::check(format!(
                "the work directory `{}` must be outside the repository, so that no build shares its `target`",
                work.display(),
            )));
        }
        std::fs::create_dir_all(&work).map_err(Error::io(&work))?;
        Ok(work)
    }

    /// Writes `report` with [`write_json`] to the file that `--report` names. Without `--report` this does nothing.
    pub(crate) fn write_report(&self, report: &impl Serialize) -> Result<(), Error> {
        match &self.report {
            Some(path) => write_json(path, report),
            None => Ok(()),
        }
    }
}

/// Returns the files under `directory` with the given extension, recursively and sorted.
///
/// A symbolic link to a file counts as a file. A symbolic link to a directory is not followed, so a link cycle cannot
/// make the walk loop.
pub(crate) fn files_under(directory: &Path, extension: &str) -> Result<Vec<PathBuf>, Error> {
    let mut files = Vec::new();
    let mut pending = vec![directory.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).map_err(Error::io(&directory))? {
            let entry = entry.map_err(Error::io(&directory))?;
            let path = entry.path();
            if entry.file_type().map_err(Error::io(&path))?.is_dir() {
                pending.push(path);
            } else if path.is_file() && path.extension().is_some_and(|candidate| candidate == extension) {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Returns `path` with `.` and `..` components resolved lexically, without consulting the file system. A `..` that
/// would leave a relative path stays in the result.
pub(crate) fn normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push("..");
                }
            }
            other => normalized.push(other),
        }
    }
    normalized
}

/// Returns `text` with `\r\n` line endings replaced by `\n` and its final newlines removed, so that two texts that
/// differ only in those compare equal.
pub(crate) fn normalize_line_endings(text: &str) -> String {
    text.replace("\r\n", "\n").trim_end_matches('\n').to_string()
}

/// Describes where `actual` first differs from `expected`, line by line, for a message that continues with "differs in"
/// or "the first difference is in". The two names say what each text is (e.g., `["expected", "rendered"]`).
///
/// For texts that differ only in their trailing lines, the description gives the two line counts instead.
pub(crate) fn first_difference(expected: &str, actual: &str, names: [&str; 2]) -> String {
    let [expected_name, actual_name] = names;
    let expected_lines = expected.split('\n').collect::<Vec<_>>();
    let actual_lines = actual.split('\n').collect::<Vec<_>>();
    for (number, (left, right)) in expected_lines.iter().zip(&actual_lines).enumerate() {
        if left != right {
            return format!("line {}\n    {expected_name}: {left}\n    {actual_name}: {right}", number + 1);
        }
    }
    format!("the line count ({} {expected_name}, {} {actual_name})", expected_lines.len(), actual_lines.len(),)
}

/// Decodes the `%XX` escapes of a URL path. Invalid escapes stay as they are, and when the decoded bytes are not valid
/// UTF-8 the whole text stays as it is.
pub(crate) fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && bytes[index + 1].is_ascii_hexdigit()
            && bytes[index + 2].is_ascii_hexdigit()
        {
            decoded.push(u8::from_str_radix(&text[index + 1..index + 3], 16).unwrap());
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(decoded).unwrap_or_else(|_| text.to_string())
}

/// Formats a number with `,` between groups of three digits (e.g., `1,234,567`).
pub(crate) fn group_digits(number: u64) -> String {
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

/// Writes `value` as pretty-printed JSON, followed by a line break, to the file at `path`.
pub(crate) fn write_json(path: &Path, value: &impl Serialize) -> Result<(), Error> {
    let mut text = serde_json::to_string_pretty(value).unwrap();
    text.push('\n');
    std::fs::write(path, text).map_err(Error::io(path))
}

/// Copies the directory `from` to `to` with everything under it, creating `to` and merging into it if it exists.
///
/// A symbolic link to a file is copied as the file that it points to. A symbolic link to a directory is skipped. Like
/// [`files_under`] and [`directory_bytes`](process::directory_bytes), this function never follows such a link, because
/// following it could copy a tree twice or never end, and a copied relative link could point elsewhere from its new
/// place. A tree that needs the linked files then fails where they are missing (e.g., in the link check of the book).
pub(crate) fn copy_tree(from: &Path, to: &Path) -> Result<(), Error> {
    std::fs::create_dir_all(to).map_err(Error::io(to))?;
    for entry in std::fs::read_dir(from).map_err(Error::io(from))? {
        let entry = entry.map_err(Error::io(from))?;
        let source = entry.path();
        let destination = to.join(entry.file_name());
        if entry.file_type().map_err(Error::io(&source))?.is_dir() {
            copy_tree(&source, &destination)?;
        } else if !source.is_dir() {
            std::fs::copy(&source, &destination).map_err(Error::io(&source))?;
        }
    }
    Ok(())
}

/// Removes the directory `path` with everything under it. A missing directory is not an error.
pub(crate) fn remove_tree(path: &Path) -> Result<(), Error> {
    match std::fs::remove_dir_all(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(Error::io(path)(error)),
        _ => Ok(()),
    }
}

/// The commands of this tool, in the order of the usage text.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Subcommand {
    Check(CheckTarget),
    Build,
    Serve,
    Sync,
    Assemble,
    Tools,
}

/// The targets of the `check` command.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CheckTarget {
    Group(Group),
    Api,
    Install(Group),
}

/// Runs the rustdoc wrapper when `check api` started this process as Cargo's rustdoc, and otherwise runs the command
/// that the arguments name.
fn main() -> ExitCode {
    if let Some(code) = api::rustdoc_wrapper() {
        return code;
    }

    // The repository root is two levels above this crate's manifest.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
    let mut repository = Repository::new(root);
    let options = match Options::parse(&repository, std::env::args().skip(1)) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{}", Options::USAGE);
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("error: {error}\n");
            eprintln!("{}", Options::USAGE);
            // Exit code 2 conventionally marks a usage error, which scripts can tell apart from a failed check.
            return ExitCode::from(2);
        }
    };

    #[cfg(unix)]
    if let Err(error) = process::defer_interrupts(true) {
        eprintln!("FAILED: {error}");
        return ExitCode::FAILURE;
    }

    repository.command_timeout = options.timeout();
    let result = match options.command {
        Subcommand::Check(CheckTarget::Group(group)) => consumers::check_group(&repository, &options, group),
        Subcommand::Check(CheckTarget::Api) => api::check(&repository, &options),
        Subcommand::Check(CheckTarget::Install(group)) => consumers::check_install(&repository, &options, group),
        Subcommand::Build => book::build(&repository, &options).map(|_| ()),
        Subcommand::Serve => serve::serve(&repository, &options),
        Subcommand::Sync => consumers::sync(&repository),
        Subcommand::Assemble => consumers::assemble(&repository, &options),
        Subcommand::Tools => book::validate_tools(&options),
    };
    #[cfg(unix)]
    if let Some(status) = process::interrupted_status() {
        if let Err(error) = result {
            eprintln!("interrupted: {error}");
        }
        return ExitCode::from(status);
    }
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("FAILED: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ffi::OsStr;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::inventory::tests::{message, repository};

    use super::*;

    /// The commit that tests record as `HEAD`.
    pub(crate) const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    /// Returns a `cargo metadata` package record under `/repository` with one library target named after the package.
    pub(crate) fn package(
        name: &str,
        features: serde_json::Value,
        dependencies: serde_json::Value,
    ) -> serde_json::Value {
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
            "documentation": format!("https://docs.rs/{name}"),
            "homepage": Repository::SITE_URL,
            "metadata": { "docs": { "rs": { "rustdoc-args": ["--cfg", "docsrs"] } } },
        })
    }

    /// Returns a `cargo metadata` record of a normal dependency on `name` that enables its default features.
    pub(crate) fn dependency(name: &str, optional: bool) -> serde_json::Value {
        json!({
            "name": name,
            "rename": null,
            "kind": null,
            "optional": optional,
            "uses_default_features": true,
            "features": [],
        })
    }

    /// Returns the parsed metadata of a workspace with the given package records.
    pub(crate) fn metadata(packages: Vec<serde_json::Value>) -> Metadata {
        Metadata::parse(&json!({ "packages": packages }).to_string()).unwrap()
    }

    /// Returns the release of a workspace with the facade `ryft` at 0.0.4, `ryft-optimizers` at 0.0.2 and an
    /// unpublished `ryft-docs`, documented from [`COMMIT`] with a clean tree.
    pub(crate) fn release(preview: bool) -> Release {
        Release::new(&release_metadata(), COMMIT, false, preview).unwrap()
    }

    /// Returns the metadata of the workspace that [`release`] describes.
    fn release_metadata() -> Metadata {
        let mut facade = package("ryft", json!({}), json!([]));
        facade["version"] = json!("0.0.4");
        let mut optimizers = package("ryft-optimizers", json!({}), json!([]));
        optimizers["version"] = json!("0.0.2");
        let mut tool = package("ryft-docs", json!({}), json!([]));
        tool["publish"] = json!([]);
        tool["targets"] = json!([{ "name": "ryft-docs", "kind": ["bin"] }]);
        metadata(vec![facade, optimizers, tool])
    }

    /// Records `revision` as the commit of `HEAD` and `dirty` as the state of the working tree, so that a test of a
    /// repository that Git does not manage never runs Git.
    fn pin(repository: &Repository, revision: &str, dirty: bool) {
        assert!(repository.revision.set(revision.to_string()).is_ok());
        assert!(repository.dirty.set(dirty).is_ok());
    }

    fn parse(arguments: &[&str]) -> Result<Option<Options>, Error> {
        let checkout = Repository::new(PathBuf::from("/checkout"));
        Options::parse(&checkout, arguments.iter().map(|argument| argument.to_string()))
    }

    /// Returns the options that the valid command line `arguments` spells.
    pub(crate) fn options(arguments: &[&str]) -> Options {
        parse(arguments).unwrap().unwrap()
    }

    #[test]
    fn test_repository_metadata() {
        // The parsed metadata is cached, so a later call does not run Cargo, which would fail in this checkout.
        let checkout = Repository::new(PathBuf::from("/checkout"));
        assert!(checkout.metadata.set(metadata(vec![package("ryft", json!({}), json!([]))])).is_ok());
        assert_eq!(checkout.metadata().unwrap().package("ryft").unwrap().directory(), Path::new("/repository/ryft"));
    }

    #[test]
    fn test_repository_revision() {
        // The revision and the tree state are cached, so later calls do not run Git, which would fail here.
        let checkout = Repository::new(PathBuf::from("/checkout"));
        pin(&checkout, "0123456789abcdef0123456789abcdef01234567", true);
        assert_eq!(checkout.revision().unwrap(), "0123456789abcdef0123456789abcdef01234567");
    }

    #[test]
    fn test_repository_is_dirty() {
        let checkout = Repository::new(PathBuf::from("/checkout"));
        pin(&checkout, "0123456789abcdef0123456789abcdef01234567", true);
        assert!(checkout.is_dirty().unwrap());

        let checkout = Repository::new(PathBuf::from("/checkout"));
        pin(&checkout, "0123456789abcdef0123456789abcdef01234567", false);
        assert!(!checkout.is_dirty().unwrap());
    }

    #[test]
    fn test_repository_apply_toolchain() {
        let (_directory, checkout) = repository(&[("rust-toolchain.toml", "[toolchain]\nchannel = \"1.2.3\"\n")]);
        let mut command = Command::new("cargo");
        command.env("DOCS_RS", "1");
        checkout.apply_toolchain(&mut command).unwrap();
        assert_eq!(
            command.get_envs().collect::<BTreeMap<_, _>>(),
            BTreeMap::from([
                (OsStr::new("DOCS_RS"), None),
                (OsStr::new("RUSTUP_TOOLCHAIN"), Some(OsStr::new("1.2.3"))),
            ]),
        );

        // The channel is cached, so a later call does not read the file again.
        std::fs::remove_file(checkout.root().join("rust-toolchain.toml")).unwrap();
        checkout.apply_toolchain(&mut Command::new("cargo")).unwrap();
    }

    #[test]
    fn test_repository_apply_toolchain_errors() {
        let (_directory, checkout) = repository(&[]);
        assert!(matches!(
            checkout.apply_toolchain(&mut Command::new("cargo")),
            Err(Error::Io { path, .. }) if path == checkout.root().join("rust-toolchain.toml"),
        ));

        let (_directory, checkout) = repository(&[("rust-toolchain.toml", "[toolchain")]);
        assert!(matches!(
            checkout.apply_toolchain(&mut Command::new("cargo")),
            Err(Error::Check { message }) if message.starts_with("`rust-toolchain.toml` is not valid TOML: "),
        ));

        let (_directory, checkout) = repository(&[("rust-toolchain.toml", "[toolchain]\n")]);
        assert!(matches!(
            checkout.apply_toolchain(&mut Command::new("cargo")),
            Err(Error::Check { message }) if message == "`rust-toolchain.toml` names no `toolchain.channel`",
        ));

        let (_directory, checkout) = repository(&[("rust-toolchain.toml", "[toolchain]\nchannel = 1\n")]);
        assert!(matches!(
            checkout.apply_toolchain(&mut Command::new("cargo")),
            Err(Error::Check { message })
                if message == "`rust-toolchain.toml` has a `toolchain.channel` that is not a string",
        ));
    }

    #[test]
    fn test_repository_tags() {
        // The tags are cached, so a later call does not run Git, which would fail here.
        let checkout = Repository::new(PathBuf::from("/checkout"));
        assert!(checkout.tags.set(vec!["v0.0.4".to_string()]).is_ok());
        assert_eq!(checkout.tags().unwrap(), ["v0.0.4"]);
    }

    #[test]
    fn test_repository_toolchain() {
        let (_directory, checkout) = repository(&[("rust-toolchain.toml", "[toolchain]\nchannel = \"1.2.3\"\n")]);
        assert_eq!(checkout.toolchain().unwrap(), "1.2.3");

        // The channel is cached, so a later call does not read the file again.
        std::fs::remove_file(checkout.root().join("rust-toolchain.toml")).unwrap();
        assert_eq!(checkout.toolchain().unwrap(), "1.2.3");
    }

    #[test]
    fn test_edition() {
        let development = Edition::Development { commit: COMMIT.to_string(), dirty: true };
        assert_eq!(development.name(), "development");
        assert_eq!(development.commit(), COMMIT);
        assert!(development.dirty());
        assert_eq!(development.as_release(), None);
        assert_eq!(development.site_root(), "ryft");
        assert_eq!(
            development.dependency_source("ryft-core").unwrap(),
            ["git = \"https://github.com/eaplatanios/ryft\"", &format!("rev = \"{COMMIT}\"")],
        );

        let release = Edition::Release(release(false));
        assert_eq!(release.name(), "release");
        assert_eq!(release.commit(), COMMIT);
        assert!(!release.dirty());
        assert_eq!(release.as_release().map(Release::tag), Some("v0.0.4"));
        assert_eq!(release.site_root(), "ryft/v0.0.4");
        assert_eq!(release.dependency_source("ryft-optimizers").unwrap(), ["version = \"0.0.2\""]);
        assert_eq!(
            message(release.dependency_source("ryft-docs")),
            "`ryft-docs` is not a publishable workspace package",
        );
    }

    #[test]
    fn test_edition_development() {
        let checkout = Repository::new(PathBuf::from("/checkout"));
        pin(&checkout, COMMIT, true);
        assert_eq!(
            Edition::development(&checkout).unwrap(),
            Edition::Development { commit: COMMIT.to_string(), dirty: true },
        );
    }

    #[test]
    fn test_release_load() {
        let checkout = |dirty: bool, tags: &[&str]| {
            let checkout = Repository::new(PathBuf::from("/checkout"));
            assert!(checkout.metadata.set(release_metadata()).is_ok());
            assert!(checkout.tags.set(tags.iter().map(|tag| tag.to_string()).collect()).is_ok());
            pin(&checkout, COMMIT, dirty);
            checkout
        };
        assert_eq!(Release::load(&checkout(false, &["v0.0.3", "v0.0.4"]), false).unwrap(), release(false));

        // A release needs its tag at `HEAD` and a clean tree, and a preview needs neither.
        assert_eq!(
            message(Release::load(&checkout(false, &["v0.0.3"]), false)),
            "`HEAD` (0123456789abcdef0123456789abcdef01234567) is not the tag `v0.0.4` of the facade's version, so \
             it is not that release. Check out the tag, or pass `--release-preview` to preview the release book",
        );
        assert_eq!(
            message(Release::load(&checkout(true, &["v0.0.4"]), false)),
            "the working tree differs from tag `v0.0.4`, so a release book built from it would not document the \
             release. Commit or remove the changes that `git status` lists, or pass `--release-preview`",
        );
        let preview = Release::load(&checkout(true, &[]), true).unwrap();
        assert!(preview.preview());
        assert!(preview.dirty);
        assert_eq!(preview.version(), "0.0.4");
    }

    #[test]
    fn test_release_new() {
        let release = release(false);
        assert_eq!(release.version(), "0.0.4");
        assert_eq!(release.tag(), "v0.0.4");
        assert!(!release.preview());
        assert_eq!(
            release.packages(),
            &BTreeMap::from([
                ("ryft".to_string(), "0.0.4".to_string()),
                ("ryft-optimizers".to_string(), "0.0.2".to_string()),
            ]),
        );
        assert_eq!(
            message(Release::new(&metadata(vec![package("ryft-core", json!({}), json!([]))]), COMMIT, false, false)),
            "the workspace has no facade package `ryft`",
        );
    }

    #[test]
    fn test_release_docs_rs_prefix() {
        let release = release(false);
        assert_eq!(release.docs_rs_prefix("ryft").as_deref(), Some("https://docs.rs/ryft/0.0.4/ryft/"));
        assert_eq!(
            release.docs_rs_prefix("ryft_optimizers").as_deref(),
            Some("https://docs.rs/ryft-optimizers/0.0.2/ryft_optimizers/"),
        );
        assert_eq!(release.docs_rs_prefix("ryft_docs"), None);
        assert_eq!(release.docs_rs_prefix("static.files"), None);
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
            metadata.packages()[0].dependencies().iter().map(MetadataDependency::name).collect::<Vec<_>>(),
            ["delta", "gamma"],
        );
        assert!(matches!(
            Metadata::parse("{}"),
            Err(Error::Check { message }) if message == "`cargo metadata` printed unexpected JSON: missing field \
                `packages` at line 1 column 2",
        ));
        assert!(matches!(
            Metadata::parse(r#"{"packages": [{"name": "ryft"}]}"#),
            Err(Error::Check { message }) if message == "`cargo metadata` printed unexpected JSON: missing field \
                `version` at line 1 column 30",
        ));
    }

    #[test]
    fn test_metadata_package() {
        let metadata = metadata(vec![package("alpha", json!({}), json!([])), package("beta", json!({}), json!([]))]);
        assert_eq!(metadata.package("beta").map(MetadataPackage::name), Some("beta"));
        assert!(metadata.package("gamma").is_none());
    }

    #[test]
    fn test_metadata_package_is_publishable() {
        let mut unpublished = package("alpha", json!({}), json!([]));
        unpublished["publish"] = json!([]);
        let mut registry = package("beta", json!({}), json!([]));
        registry["publish"] = json!(["crates-io"]);
        let metadata = metadata(vec![unpublished, registry, package("gamma", json!({}), json!([]))]);
        assert_eq!(
            metadata.packages().iter().map(MetadataPackage::is_publishable).collect::<Vec<_>>(),
            [false, true, true],
        );
    }

    #[test]
    fn test_metadata_package_directory() {
        let metadata = metadata(vec![package("alpha", json!({}), json!([]))]);
        assert_eq!(metadata.packages()[0].directory(), Path::new("/repository/alpha"));
    }

    #[test]
    fn test_metadata_package_documentation() {
        let mut bare = package("beta", json!({}), json!([]));
        bare["documentation"] = json!(null);
        let metadata = metadata(vec![package("alpha", json!({}), json!([])), bare]);
        assert_eq!(metadata.packages()[0].documentation(), Some("https://docs.rs/alpha"));
        assert_eq!(metadata.packages()[1].documentation(), None);
    }

    #[test]
    fn test_metadata_package_homepage() {
        let mut bare = package("beta", json!({}), json!([]));
        bare["homepage"] = json!(null);
        let metadata = metadata(vec![package("alpha", json!({}), json!([])), bare]);
        assert_eq!(metadata.packages()[0].homepage(), Some(Repository::SITE_URL));
        assert_eq!(metadata.packages()[1].homepage(), None);
    }

    #[test]
    fn test_metadata_package_docs_rs() {
        // Cargo reports `null` for a manifest without `package.metadata`, and other tools have tables of their own.
        let mut bare = package("beta", json!({}), json!([]));
        bare["metadata"] = json!(null);
        let mut release = package("gamma", json!({}), json!([]));
        release["metadata"] = json!({ "release": { "shared-version": true } });
        let metadata = metadata(vec![package("alpha", json!({}), json!([])), bare, release]);
        assert_eq!(metadata.packages()[0].docs_rs(), Some(&json!({ "rustdoc-args": ["--cfg", "docsrs"] })));
        assert_eq!(metadata.packages()[1].docs_rs(), None);
        assert_eq!(metadata.packages()[2].docs_rs(), None);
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
            metadata.packages().iter().map(MetadataPackage::library).collect::<Vec<_>>(),
            [Some("alpha_core".to_string()), Some("alpha_macros".to_string()), Some("beta_lib".to_string()), None],
        );
    }

    #[test]
    fn test_metadata_target_is_example() {
        let mut alpha = package("alpha", json!({}), json!([]));
        alpha["targets"] = json!([
            { "name": "alpha", "kind": ["lib"] },
            { "name": "demo", "kind": ["example"], "required-features": ["extra"] },
        ]);
        let metadata = metadata(vec![alpha]);
        let targets = metadata.packages()[0].targets();
        assert_eq!(targets.iter().map(MetadataTarget::is_example).collect::<Vec<_>>(), [false, true]);
        assert_eq!(targets[1].name(), "demo");
        assert_eq!(targets[1].required_features(), ["extra"]);
        assert_eq!(targets[0].required_features(), Vec::<String>::new());
    }

    #[test]
    fn test_metadata_dependency_key() {
        let mut renamed = dependency("beta", false);
        renamed["rename"] = json!("renamed");
        let metadata = metadata(vec![package("alpha", json!({}), json!([renamed, dependency("gamma", false)]))]);
        assert_eq!(
            metadata.packages()[0].dependencies().iter().map(MetadataDependency::key).collect::<Vec<_>>(),
            ["renamed", "gamma"],
        );
    }

    #[test]
    fn test_options_parse_partition() {
        assert_eq!(parse(&["check", "host"]).unwrap().unwrap().partition(), None);
        for (name, partition) in
            [("base", Partition::Base), ("extended", Partition::Extended), ("workspace", Partition::Workspace)]
        {
            let options = parse(&["check", "xla-cpu", "--partition", name]).unwrap().unwrap();
            assert_eq!(options.partition(), Some(partition));
        }
        let options = parse(&["check", "install", "host", "--partition=extended"]).unwrap().unwrap();
        assert_eq!(options.partition(), Some(Partition::Extended));

        for arguments in [
            &["check", "host", "--partition", "base", "--case", "example"][..],
            &["check", "host", "--partition", "unknown"],
            &["check", "install", "xla-cpu", "--partition", "workspace"],
            &["check", "api", "--partition", "base"],
        ] {
            assert!(matches!(parse(arguments), Err(Error::Usage { .. })));
        }
    }

    #[test]
    fn test_options_parse() {
        let options = parse(&["check", "host", "--case", "a", "--case=b", "--timeout", "30", "--reject-pending"])
            .unwrap()
            .unwrap();
        assert_eq!(options.command, Subcommand::Check(CheckTarget::Group(Group::Host)));
        assert_eq!(options.cases(), ["a", "b"]);
        assert_eq!(options.timeout(), Duration::from_secs(30));
        assert!(options.reject_pending());
        assert!(!options.reject_placeholders());

        let options = parse(&["check", "xla-cpu"]).unwrap().unwrap();
        assert_eq!(options.command, Subcommand::Check(CheckTarget::Group(Group::XlaCpu)));

        let options = parse(&["check", "api"]).unwrap().unwrap();
        assert_eq!(options.command, Subcommand::Check(CheckTarget::Api));
        assert_eq!(options.artifact(), None);
        assert!(!options.skip_packages());
        assert!(!options.docs_rs());

        let options = parse(&["check", "api", "--artifact", "pages", "--skip-packages"]).unwrap().unwrap();
        assert_eq!(options.artifact(), Some(Artifact::Pages));
        assert!(options.skip_packages());

        let options = parse(&["check", "api", "--docs-rs"]).unwrap().unwrap();
        assert!(options.docs_rs());

        let options = parse(&["check", "install", "host"]).unwrap().unwrap();
        assert_eq!(options.command, Subcommand::Check(CheckTarget::Install(Group::Host)));
        assert!(!options.allow_dirty());

        let options = parse(&["check", "install", "xla-cpu", "--allow-dirty"]).unwrap().unwrap();
        assert_eq!(options.command, Subcommand::Check(CheckTarget::Install(Group::XlaCpu)));
        assert!(options.allow_dirty());

        let options = parse(&["build", "--api", "--reject-placeholders", "--tools=/tools"]).unwrap().unwrap();
        assert_eq!(options.command, Subcommand::Build);
        assert!(options.api());
        assert!(!options.publish());
        assert!(options.reject_placeholders());
        assert_eq!(options.tools(), Path::new("/tools"));

        let options = parse(&["check", "xla-cpu", "--case", "triton-run", "--run-environment-required"]);
        let options = options.unwrap().unwrap();
        assert!(options.run_environment_required());
        assert_eq!(options.cases(), ["triton-run"]);

        // A publication build always carries the API reference.
        let options = parse(&["build", "--publish"]).unwrap().unwrap();
        assert!(options.publish());
        assert!(options.api());
        assert!(!options.allow_dirty());

        let options = parse(&["serve", "--no-build", "--port", "3190"]).unwrap().unwrap();
        assert_eq!(options.command, Subcommand::Serve);
        assert!(options.no_build());
        assert_eq!(options.port(), 3190);

        let options = parse(&["build", "--release-preview", "--docs-rs-dir", "/work/api/docs-rs/doc"]);
        let options = options.unwrap().unwrap();
        assert_eq!(options.release, Some(ReleaseMode::Preview));
        assert_eq!(options.docs_rs_directory(), Some(Path::new("/work/api/docs-rs/doc")));
        let options = parse(&["build", "--release", "--release"]).unwrap().unwrap();
        assert_eq!(options.release, Some(ReleaseMode::Tagged));
        assert_eq!(options.docs_rs_directory(), None);

        let options = parse(&["check", "install", "host", "--registry", "/work/api/docs-rs/registry"]);
        let options = options.unwrap().unwrap();
        assert_eq!(options.registry(), Some(Path::new("/work/api/docs-rs/registry")));
        assert_eq!(parse(&["check", "install", "host"]).unwrap().unwrap().registry(), None);
        assert_eq!(options.release(), None);
        let options = parse(&["check", "install", "host", "--release"]).unwrap().unwrap();
        assert_eq!(options.command, Subcommand::Check(CheckTarget::Install(Group::Host)));
        assert_eq!((options.release(), options.registry()), (Some(ReleaseMode::Tagged), None));

        let options = parse(&["build", "--publish", "--versions", "docs/versions.toml", "--bundles-dir=/bundles"]);
        let options = options.unwrap().unwrap();
        assert_eq!(options.versions(), Some(Path::new("docs/versions.toml")));
        assert_eq!(options.bundles_directory(), Some(Path::new("/bundles")));
        let options = parse(&["build", "--versions", "docs/versions.toml"]).unwrap().unwrap();
        assert_eq!(options.bundles_directory(), None);
        assert_eq!(parse(&["build"]).unwrap().unwrap().versions(), None);

        assert_eq!(parse(&["sync"]).unwrap().unwrap().command, Subcommand::Sync);
        assert_eq!(parse(&["assemble"]).unwrap().unwrap().command, Subcommand::Assemble);
        assert_eq!(parse(&["tools"]).unwrap().unwrap().command, Subcommand::Tools);
    }

    #[test]
    fn test_options_parse_help() {
        assert!(matches!(parse(&["--help"]), Ok(None)));
        assert!(matches!(parse(&["build", "-h"]), Ok(None)));
    }

    #[test]
    fn test_options_parse_errors() {
        assert!(matches!(parse(&[]), Err(Error::Usage { message }) if message == "missing command"));
        assert!(matches!(
            parse(&["check"]),
            Err(Error::Usage { message }) if message == "unknown command `check`",
        ));
        assert!(matches!(
            parse(&["check", "install"]),
            Err(Error::Usage { message }) if message == "unknown command `check install`",
        ));
        assert!(matches!(
            parse(&["check", "install", "api"]),
            Err(Error::Usage { message })
                if message == "`check install` needs the group `host` or `xla-cpu`, not `api`",
        ));
        assert!(matches!(
            parse(&["build", "--bogus"]),
            Err(Error::Usage { message }) if message == "unknown option `--bogus`",
        ));
        assert!(matches!(
            parse(&["build", "--case"]),
            Err(Error::Usage { message }) if message == "`--case` needs a value",
        ));
        assert!(matches!(
            parse(&["build", "--timeout", "soon"]),
            Err(Error::Usage { message }) if message == "`--timeout` needs seconds, not `soon`",
        ));
        assert!(matches!(
            parse(&["serve", "--port", "70000"]),
            Err(Error::Usage { message }) if message == "`--port` needs a port number, not `70000`",
        ));
        assert!(matches!(
            parse(&["check", "api", "--artifact", "all"]),
            Err(Error::Usage { message }) if message == "`--artifact` needs `pages` or `complete`, not `all`",
        ));
        assert!(matches!(
            parse(&["check", "api", "--skip-packages=false"]),
            Err(Error::Usage { message }) if message == "`--skip-packages` takes no value",
        ));
        assert!(matches!(
            parse(&["check", "api", "--docs-rs", "--skip-packages"]),
            Err(Error::Usage { message })
                if message == "`--docs-rs` documents the package archives, which `--skip-packages` skips",
        ));
        assert!(matches!(
            parse(&["build", "--release", "--release-preview"]),
            Err(Error::Usage { message }) if message == "`--release` and `--release-preview` exclude each other",
        ));
        let excluded = "a release book carries no API reference of its own, so `--release` and `--release-preview` \
                        exclude `--api` and `--publish`";
        assert!(matches!(
            parse(&["build", "--release", "--api"]),
            Err(Error::Usage { message }) if message == excluded,
        ));
        assert!(matches!(
            parse(&["build", "--publish", "--release-preview"]),
            Err(Error::Usage { message }) if message == excluded,
        ));
        assert!(matches!(
            parse(&["build", "--docs-rs-dir", "/doc"]),
            Err(Error::Usage { message }) if message == "`--docs-rs-dir` checks the docs.rs links of a release book, \
                so it needs `--release` or `--release-preview`",
        ));
        assert!(matches!(
            parse(&["build", "--release-preview", "--versions", "docs/versions.toml"]),
            Err(Error::Usage { message }) if message == "`--versions` inserts released books beside the development \
                book, so it excludes `--release` and `--release-preview`",
        ));
        assert!(matches!(
            parse(&["build", "--bundles-dir", "/bundles"]),
            Err(Error::Usage { message })
                if message == "`--bundles-dir` holds the books that `--versions` lists, so it needs `--versions`",
        ));
        assert!(matches!(
            parse(&["build", "--release=yes"]),
            Err(Error::Usage { message }) if message == "`--release` takes no value",
        ));
        assert!(matches!(
            parse(&["check", "install", "host", "--registry"]),
            Err(Error::Usage { message }) if message == "`--registry` needs a value",
        ));
        assert!(matches!(
            parse(&["check", "xla-cpu", "--run-environment-required"]),
            Err(Error::Usage { message })
                if message == "`--run-environment-required` runs only the cases that `--case` names",
        ));
        assert!(matches!(
            parse(&["build", "--publish=yes"]),
            Err(Error::Usage { message }) if message == "`--publish` takes no value",
        ));
        assert!(matches!(
            parse(&["build", "--help=no"]),
            Err(Error::Usage { message }) if message == "`--help` takes no value",
        ));
    }

    #[test]
    fn test_options_edition() {
        let checkout = Repository::new(PathBuf::from("/checkout"));
        assert!(checkout.metadata.set(release_metadata()).is_ok());
        assert!(checkout.tags.set(Vec::new()).is_ok());
        pin(&checkout, COMMIT, true);
        assert_eq!(
            options(&["build"]).edition(&checkout).unwrap(),
            Edition::Development { commit: COMMIT.to_string(), dirty: true },
        );
        let Edition::Release(preview) = options(&["build", "--release-preview"]).edition(&checkout).unwrap() else {
            panic!("`--release-preview` makes the release edition");
        };
        assert!(preview.preview());
        assert!(options(&["build", "--release"]).edition(&checkout).is_err());
    }

    #[test]
    fn test_options_work_directory() {
        let (_directory, checkout) = repository(&[]);
        let inside = checkout.root().join("docs").join("target").join("work");
        let mut options = parse(&["build", "--work-dir", inside.to_str().unwrap()]).unwrap().unwrap();
        let expected = format!(
            "the work directory `{}` must be outside the repository, so that no build shares its `target`",
            inside.display(),
        );
        assert!(matches!(
            options.work_directory(&checkout),
            Err(Error::Check { message }) if message == expected,
        ));
        assert!(!inside.exists());

        let outside = tempfile::tempdir().unwrap();
        options.work_directory = outside.path().join("nested").join("work");
        let work = options.work_directory(&checkout).unwrap();
        assert!(work.is_dir());
        assert_eq!(work, outside.path().canonicalize().unwrap().join("nested").join("work"));
    }

    #[test]
    fn test_options_write_report() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("report.json");
        let options = parse(&["build", "--report", path.to_str().unwrap()]).unwrap().unwrap();
        options.write_report(&BTreeMap::from([("seconds", 1)])).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\n  \"seconds\": 1\n}\n");

        // Without `--report`, nothing is written.
        let options = parse(&["build"]).unwrap().unwrap();
        options.write_report(&BTreeMap::from([("seconds", 1)])).unwrap();
    }

    #[test]
    fn test_files_under() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(directory.path().join("b")).unwrap();
        std::fs::write(directory.path().join("b").join("x.rs"), "").unwrap();
        std::fs::write(directory.path().join("a.rs"), "").unwrap();
        std::fs::write(directory.path().join("a.txt"), "").unwrap();
        let files = files_under(directory.path(), "rs").unwrap();
        assert_eq!(files, [directory.path().join("a.rs"), directory.path().join("b").join("x.rs")]);
    }

    #[cfg(unix)]
    #[test]
    fn test_files_under_symbolic_links() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(directory.path().join("b")).unwrap();
        std::fs::write(directory.path().join("b").join("x.rs"), "").unwrap();

        // A link back to the root would make a walk that follows links list `x.rs` without end.
        symlink(directory.path(), directory.path().join("b").join("root")).unwrap();
        symlink(directory.path().join("b").join("x.rs"), directory.path().join("y.rs")).unwrap();
        let files = files_under(directory.path(), "rs").unwrap();
        assert_eq!(files, [directory.path().join("b").join("x.rs"), directory.path().join("y.rs")]);
    }

    #[test]
    fn test_normalize() {
        assert_eq!(normalize(Path::new("/site/ryft/training/../index.html")), PathBuf::from("/site/ryft/index.html"));
        assert_eq!(normalize(Path::new("/site/./ryft/")), PathBuf::from("/site/ryft"));
        assert_eq!(normalize(Path::new("ryft/../../site")), PathBuf::from("../site"));
    }

    #[test]
    fn test_normalize_line_endings() {
        assert_eq!(normalize_line_endings("a\r\nb\n\n"), "a\nb");
        assert_eq!(normalize_line_endings("a\n\nb"), "a\n\nb");
    }

    #[test]
    fn test_first_difference() {
        let names = ["expected", "rendered"];
        assert_eq!(first_difference("a\nb", "a\nc", names), "line 2\n    expected: b\n    rendered: c");
        assert_eq!(first_difference("a\nb", "a", names), "the line count (2 expected, 1 rendered)");
    }

    #[test]
    fn test_percent_decode() {
        assert_eq!(percent_decode("a%20b%2Fc"), "a b/c");
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("%zz"), "%zz");
        assert_eq!(percent_decode("caf%C3%A9"), "café");
        assert_eq!(percent_decode("a%20%FF"), "a%20%FF");
    }

    #[test]
    fn test_group_digits() {
        assert_eq!(group_digits(0), "0");
        assert_eq!(group_digits(1_234), "1,234");
        assert_eq!(group_digits(632_369_465), "632,369,465");
    }

    #[test]
    fn test_write_json() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("manifest.json");
        write_json(&path, &BTreeMap::from([("bytes", vec![1, 2])])).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\n  \"bytes\": [\n    1,\n    2\n  ]\n}\n");
    }

    #[test]
    fn test_copy_tree() {
        let directory = tempfile::tempdir().unwrap();
        let from = directory.path().join("from");
        std::fs::create_dir_all(from.join("nested")).unwrap();
        std::fs::write(from.join("nested").join("file.txt"), "text").unwrap();
        let to = directory.path().join("to");
        copy_tree(&from, &to).unwrap();
        assert_eq!(std::fs::read_to_string(to.join("nested").join("file.txt")).unwrap(), "text");
    }

    #[cfg(unix)]
    #[test]
    fn test_copy_tree_symbolic_links() {
        let directory = tempfile::tempdir().unwrap();
        let from = directory.path().join("from");
        std::fs::create_dir_all(from.join("nested")).unwrap();
        std::fs::write(from.join("nested").join("file.txt"), "text").unwrap();

        // A link back to the root would make a copy that follows links nest `from` without end. A link to a file is
        // copied as the file.
        symlink(&from, from.join("nested").join("root")).unwrap();
        symlink(from.join("nested").join("file.txt"), from.join("linked.txt")).unwrap();
        let to = directory.path().join("to");
        copy_tree(&from, &to).unwrap();
        assert!(!to.join("nested").join("root").exists());
        let linked = to.join("linked.txt");
        assert!(!std::fs::symlink_metadata(&linked).unwrap().file_type().is_symlink());
        assert_eq!(std::fs::read_to_string(&linked).unwrap(), "text");
    }

    #[test]
    fn test_remove_tree() {
        let directory = tempfile::tempdir().unwrap();
        let tree = directory.path().join("tree");
        std::fs::create_dir_all(tree.join("nested")).unwrap();
        std::fs::write(tree.join("nested").join("file.txt"), "text").unwrap();
        remove_tree(&tree).unwrap();
        assert!(!tree.exists());

        // A missing directory is not an error.
        remove_tree(&tree).unwrap();
    }
}
