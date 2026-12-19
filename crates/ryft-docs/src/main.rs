//! Checks, builds and previews the Ryft guide and its API reference. See `README.md` beside this crate's manifest for
//! the commands.
//!
//! The unit of verification is the program a reader copies. Each case in `docs/examples/cases.toml` names the source
//! regions or the Markdown block that make up one program and the dependency entries the guide advertises for it. This
//! tool assembles the program, compares it with what the built book and the static README copies deliver, and runs it
//! in a fresh Cargo project that has an empty `[workspace]` and no dependencies beyond the advertised ones.
//!
//! The tool depends on no Ryft crate. Cargo unifies features within one build, so a consumer check must run in its own
//! project, and this tool must build without the native inputs that some of those consumers need.
//!
//! The [`api`] module builds and checks the API reference and the package archives. While `check api` builds the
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

use std::collections::BTreeMap;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::OnceLock;
use std::time::Duration;

use serde::Serialize;

use crate::api::Artifact;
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

    /// The cached result of [`Repository::packages`].
    packages: OnceLock<BTreeMap<String, PathBuf>>,

    /// The cached result of [`Repository::metadata`].
    metadata: OnceLock<String>,

    /// The cached result of [`Repository::revision`].
    revision: OnceLock<String>,

    /// The cached toolchain channel that `rust-toolchain.toml` names, which [`Repository::apply_toolchain`] sets.
    toolchain: OnceLock<String>,
}

impl Repository {
    /// The URL of the repository that the guide documents. Displayed dependency entries and repository links use it.
    pub(crate) const URL: &str = "https://github.com/eaplatanios/ryft";

    /// Creates a [`Repository`] rooted at `root`.
    pub(crate) fn new(root: PathBuf) -> Self {
        Self {
            root,
            packages: OnceLock::new(),
            metadata: OnceLock::new(),
            revision: OnceLock::new(),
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

    /// Returns the output of `cargo metadata --locked --no-deps --format-version 1` for the workspace.
    pub(crate) fn metadata(&self) -> Result<&str, Error> {
        if let Some(metadata) = self.metadata.get() {
            return Ok(metadata);
        }
        let mut command = Command::new("cargo");
        command.args(["metadata", "--locked", "--no-deps", "--format-version", "1"]).current_dir(&self.root);
        let (code, stdout, stderr) = run(&mut command, COMMAND_TIMEOUT, None)?;
        if code != 0 {
            return Err(Error::check(format!("`cargo metadata` failed:\n{stderr}")));
        }
        Ok(self.metadata.get_or_init(|| stdout))
    }

    /// Maps each workspace package to its directory, as Cargo reports it.
    pub(crate) fn packages(&self) -> Result<&BTreeMap<String, PathBuf>, Error> {
        if let Some(packages) = self.packages.get() {
            return Ok(packages);
        }
        let metadata: serde_json::Value = serde_json::from_str(self.metadata()?)
            .map_err(|error| Error::check(format!("`cargo metadata` printed invalid JSON: {error}")))?;
        let mut packages = BTreeMap::new();
        for package in metadata["packages"].as_array().into_iter().flatten() {
            let (Some(name), Some(manifest)) = (package["name"].as_str(), package["manifest_path"].as_str()) else {
                return Err(Error::check("`cargo metadata` listed a package without a name or manifest path"));
            };
            packages.insert(name.to_string(), Path::new(manifest).parent().unwrap().to_path_buf());
        }
        Ok(self.packages.get_or_init(|| packages))
    }

    /// Returns the full revision of `HEAD`. The guide pins every displayed Ryft dependency to it.
    pub(crate) fn revision(&self) -> Result<&str, Error> {
        if let Some(revision) = self.revision.get() {
            return Ok(revision);
        }
        let mut command = Command::new("git");
        command.args(["rev-parse", "HEAD"]).current_dir(&self.root);
        let (code, stdout, stderr) = run(&mut command, COMMAND_TIMEOUT, None)?;
        if code != 0 {
            return Err(Error::check(format!("`git rev-parse HEAD` failed:\n{stderr}")));
        }
        Ok(self.revision.get_or_init(|| stdout.trim().to_string()))
    }

    /// Pins `command`, a Cargo or rustfmt command that builds or formats examples, to the toolchain that
    /// `rust-toolchain.toml` names, and removes `DOCS_RS` from its environment.
    ///
    /// Consumer builds are pinned to the workspace toolchain, so that their results do not depend on the default
    /// toolchain. `DOCS_RS` selects the documentation mode of the native build script even when it is set to `0`, so it
    /// is removed. The channel is read once and reused by later calls.
    pub(crate) fn apply_toolchain(&self, command: &mut Command) -> Result<(), Error> {
        let channel = match self.toolchain.get() {
            Some(channel) => channel,
            None => {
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
                self.toolchain.get_or_init(|| channel.to_string())
            }
        };
        command.env("RUSTUP_TOOLCHAIN", channel).env_remove("DOCS_RS");
        Ok(())
    }
}

/// The command-line options shared by all commands.
pub(crate) struct Options {
    /// The command to run.
    command: Subcommand,

    /// The case identifiers that `--case` selects. An empty list selects every case.
    cases: Vec<String>,

    /// The work directory as given, before [`Options::work_directory`] resolves and validates it.
    work_directory: PathBuf,

    /// The Cargo install root that holds the pinned mdBook tools.
    tools: PathBuf,

    /// The time allowed for each Cargo command.
    timeout: Duration,

    /// Whether `build` also builds the host-only rustdoc subset.
    api: bool,

    /// Whether a placeholder chapter fails the build.
    reject_placeholders: bool,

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
}

impl Options {
    /// The text that `--help` and every usage error print.
    const USAGE: &str = "\
usage: ryft-docs <command> [options]

commands:
  check host          check the examples that need no native code
  check xla-cpu       check the examples that enable `xla` on the CPU
  check api           build and check both API reference artifacts and the package archives
  build               build the book and check what it delivers
  serve               build the book and preview it under /ryft/
  sync                rewrite the static README copies from the assembled programs
  assemble            write the consumer projects without building them
  tools               print the install command of the pinned mdBook tools and check their versions

options (a command ignores the options that it does not read):
  --case <id>             check only this case (repeatable)
  --work-dir <path>       directory outside the repository for staged sources, builds and the site
  --tools <path>          Cargo install root that holds the pinned mdBook tools
  --timeout <seconds>     seconds allowed for each Cargo command (default 600)
  --api                   also build the host-only rustdoc subset under api/
  --reject-placeholders   fail if a chapter is still a placeholder, for publishing
  --reject-pending        fail if a case is still pending
  --port <port>           port of the preview server (default 3000)
  --no-build              serve the existing site without rebuilding
  --report <path>         write timings and sizes to this JSON file
  --artifact <name>       only `check api` reads this: build only the `pages` or the `complete` artifact
  --skip-packages         only `check api` reads this: skip the package archive check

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
            work_directory: std::env::var_os("RYFT_DOCS_WORK_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("ryft-docs")),
            tools: std::env::var_os("RYFT_DOCS_TOOLS")
                .map(PathBuf::from)
                .unwrap_or_else(|| repository.docs().join("target").join("tools")),
            timeout: COMMAND_TIMEOUT,
            api: false,
            reject_placeholders: false,
            reject_pending: false,
            port: 3000,
            no_build: false,
            report: None,
            artifact: None,
            skip_packages: false,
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
                "--api" | "--reject-placeholders" | "--reject-pending" | "--no-build" | "--skip-packages" | "--help",
            );
            if flag && inline.is_some() {
                return Err(Error::Usage { message: format!("`{name}` takes no value") });
            }
            match name.as_str() {
                "--case" => options.cases.push(value()?),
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
                "--reject-placeholders" => options.reject_placeholders = true,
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
                "-h" | "--help" => return Ok(None),
                _ if name.starts_with('-') => return Err(Error::Usage { message: format!("unknown option `{name}`") }),
                _ => positional.push(argument),
            }
        }
        options.command = match positional.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
            ["check", "host"] => Subcommand::Check(CheckTarget::Group(Group::Host)),
            ["check", "xla-cpu"] => Subcommand::Check(CheckTarget::Group(Group::XlaCpu)),
            ["check", "api"] => Subcommand::Check(CheckTarget::Api),
            ["build"] => Subcommand::Build,
            ["serve"] => Subcommand::Serve,
            ["sync"] => Subcommand::Sync,
            ["assemble"] => Subcommand::Assemble,
            ["tools"] => Subcommand::Tools,
            [] => return Err(Error::Usage { message: "missing command".to_string() }),
            other => return Err(Error::Usage { message: format!("unknown command `{}`", other.join(" ")) }),
        };
        Ok(Some(options))
    }

    /// Returns the selected case identifiers. An empty slice selects every case.
    pub(crate) fn cases(&self) -> &[String] {
        &self.cases
    }

    /// Returns the Cargo install root that holds the pinned mdBook tools.
    pub(crate) fn tools(&self) -> &Path {
        &self.tools
    }

    /// Returns the timeout of each Cargo command.
    pub(crate) fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Returns whether `build` also builds the host-only rustdoc subset.
    pub(crate) fn api(&self) -> bool {
        self.api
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

    /// Writes `report` as pretty-printed JSON, followed by a line break, to the file that `--report` names. Without
    /// `--report` this does nothing.
    pub(crate) fn write_report(&self, report: &impl Serialize) -> Result<(), Error> {
        let Some(path) = &self.report else {
            return Ok(());
        };
        let mut text = serde_json::to_string_pretty(report).unwrap();
        text.push('\n');
        std::fs::write(path, text).map_err(Error::io(path))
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

/// Copies the directory `from` to `to` with everything under it, creating `to` and merging into it if it exists.
pub(crate) fn copy_tree(from: &Path, to: &Path) -> Result<(), Error> {
    std::fs::create_dir_all(to).map_err(Error::io(to))?;
    for entry in std::fs::read_dir(from).map_err(Error::io(from))? {
        let source = entry.map_err(Error::io(from))?.path();
        let destination = to.join(source.file_name().unwrap());
        if source.is_dir() {
            copy_tree(&source, &destination)?;
        } else {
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
}

/// Runs the rustdoc wrapper when `check api` started this process as Cargo's rustdoc, and otherwise runs the command
/// that the arguments name.
fn main() -> ExitCode {
    if let Some(code) = api::rustdoc_wrapper() {
        return code;
    }

    // The repository root is two levels above this crate's manifest.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
    let repository = Repository::new(root);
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

    let result = match options.command {
        Subcommand::Check(CheckTarget::Group(group)) => consumers::check_group(&repository, &options, group),
        Subcommand::Check(CheckTarget::Api) => api::check(&repository, &options),
        Subcommand::Build => book::build(&repository, &options).map(|_| ()),
        Subcommand::Serve => serve::serve(&repository, &options),
        Subcommand::Sync => consumers::sync(&repository),
        Subcommand::Assemble => consumers::assemble(&repository, &options),
        Subcommand::Tools => book::validate_tools(&options),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("FAILED: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;

    use crate::inventory::tests::repository;

    use super::*;

    fn parse(arguments: &[&str]) -> Result<Option<Options>, Error> {
        let checkout = Repository::new(PathBuf::from("/checkout"));
        Options::parse(&checkout, arguments.iter().map(|argument| argument.to_string()))
    }

    #[test]
    fn test_repository_packages() {
        let checkout = Repository::new(PathBuf::from("/checkout"));
        let metadata = r#"{"packages": [{"name": "ryft", "manifest_path": "/checkout/crates/ryft/Cargo.toml"}]}"#;
        checkout.metadata.set(metadata.to_string()).unwrap();
        assert_eq!(
            checkout.packages().unwrap(),
            &BTreeMap::from([("ryft".to_string(), PathBuf::from("/checkout/crates/ryft"))]),
        );

        let checkout = Repository::new(PathBuf::from("/checkout"));
        checkout.metadata.set(r#"{"packages": [{"name": "ryft"}]}"#.to_string()).unwrap();
        assert!(matches!(
            checkout.packages(),
            Err(Error::Check { message })
                if message == "`cargo metadata` listed a package without a name or manifest path",
        ));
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

        let options = parse(&["check", "api", "--artifact", "pages", "--skip-packages"]).unwrap().unwrap();
        assert_eq!(options.artifact(), Some(Artifact::Pages));
        assert!(options.skip_packages());

        let options = parse(&["build", "--api", "--reject-placeholders", "--tools=/tools"]).unwrap().unwrap();
        assert_eq!(options.command, Subcommand::Build);
        assert!(options.api());
        assert!(options.reject_placeholders());
        assert_eq!(options.tools(), Path::new("/tools"));

        let options = parse(&["serve", "--no-build", "--port", "3190"]).unwrap().unwrap();
        assert_eq!(options.command, Subcommand::Serve);
        assert!(options.no_build());
        assert_eq!(options.port(), 3190);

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
            parse(&["build", "--help=no"]),
            Err(Error::Usage { message }) if message == "`--help` takes no value",
        ));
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
    fn test_percent_decode() {
        assert_eq!(percent_decode("a%20b%2Fc"), "a b/c");
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("%zz"), "%zz");
        assert_eq!(percent_decode("caf%C3%A9"), "café");
        assert_eq!(percent_decode("a%20%FF"), "a%20%FF");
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
