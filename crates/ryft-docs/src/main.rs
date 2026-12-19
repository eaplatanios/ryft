//! Checks, builds and previews the Ryft guide. See `README.md` beside this crate's manifest for the commands.
//!
//! The unit of verification is the program a reader copies. Each case in `docs/examples/cases.toml` names the source
//! regions or the Markdown block that make up one program and the dependency entries the guide advertises for it.
//! This tool assembles the program, compares it with what the built book and the static README copies deliver, and
//! runs it in a fresh Cargo project that has an empty `[workspace]` and no dependencies beyond the advertised ones.
//!
//! The tool depends on no Ryft crate. Cargo unifies features within one build, so a consumer check must run in its
//! own project, and this tool must build without the native inputs that some of those consumers need.

mod api;
mod book;
mod consumers;
mod html;
mod inventory;
mod markdown;
mod process;
mod serve;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::OnceLock;
use std::time::Duration;

use serde::Serialize;

use crate::api::Artifact;
use crate::inventory::Group;
use crate::process::run;

/// A defect that a check found in the guide, an example or the environment, or a failure to read or write a file.
#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error("{message}")]
    Check { message: String },

    #[error("could not access `{}`: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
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
/// The repository root is the checkout this tool was built from, so that `cargo run -p ryft-docs` checks the same
/// tree from any working directory.
pub(crate) struct Repository {
    root: PathBuf,
    packages: OnceLock<BTreeMap<String, PathBuf>>,
    metadata: OnceLock<String>,
    revision: OnceLock<String>,
}

impl Repository {
    /// The URL of the repository that the guide documents. Displayed dependency entries and repository links use it.
    pub(crate) const URL: &str = "https://github.com/eaplatanios/ryft";

    /// Creates a [`Repository`] rooted at `root`.
    pub(crate) fn new(root: PathBuf) -> Self {
        Self { root, packages: OnceLock::new(), metadata: OnceLock::new(), revision: OnceLock::new() }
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
        self.root.join("docs").join("examples")
    }

    /// Returns the directory that holds the book's chapters.
    pub(crate) fn sources(&self) -> PathBuf {
        self.root.join("docs").join("src")
    }

    /// Returns the output of `cargo metadata --locked --no-deps --format-version 1` for the workspace.
    pub(crate) fn metadata(&self) -> Result<&str, Error> {
        if let Some(metadata) = self.metadata.get() {
            return Ok(metadata);
        }
        let mut command = Command::new("cargo");
        command.args(["metadata", "--locked", "--no-deps", "--format-version", "1"]).current_dir(&self.root);
        let (code, stdout, stderr) = run(&mut command, Duration::from_secs(600), None)?;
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
        let (code, stdout, stderr) = run(&mut command, Duration::from_secs(600), None)?;
        if code != 0 {
            return Err(Error::check(format!("`git rev-parse HEAD` failed:\n{stderr}")));
        }
        Ok(self.revision.get_or_init(|| stdout.trim().to_string()))
    }

    /// Returns the environment for Cargo and rustfmt commands that build or format examples.
    ///
    /// Consumer builds are pinned to the workspace toolchain, so that their results do not depend on the default
    /// toolchain. `DOCS_RS` selects the documentation mode of the native build script even when it is set to `0`, so it
    /// is removed.
    pub(crate) fn toolchain_environment(&self, command: &mut Command) -> Result<(), Error> {
        let path = self.root.join("rust-toolchain.toml");
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        let manifest: toml::Table = toml::from_str(&text)
            .map_err(|error| Error::check(format!("rust-toolchain.toml is not valid TOML: {error}")))?;
        let Some(channel) = manifest.get("toolchain").and_then(|toolchain| toolchain.get("channel")) else {
            return Err(Error::check("rust-toolchain.toml names no `toolchain.channel`"));
        };
        let Some(channel) = channel.as_str() else {
            return Err(Error::check("rust-toolchain.toml has a `toolchain.channel` that is not a string"));
        };
        command.env("RUSTUP_TOOLCHAIN", channel).env_remove("DOCS_RS");
        Ok(())
    }
}

/// The command-line options shared by all commands.
pub(crate) struct Options {
    command: Commands,
    cases: Vec<String>,
    work_directory: PathBuf,
    tools: PathBuf,
    timeout: Duration,
    api: bool,
    reject_placeholders: bool,
    reject_pending: bool,
    port: u16,
    no_build: bool,
    report: Option<PathBuf>,
    artifact: Option<Artifact>,
    skip_packages: bool,
}

/// The commands of this tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Commands {
    Tools,
    Assemble,
    Check(Checks),
    Build,
    Serve,
    Sync,
}

/// The targets of the `check` command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Checks {
    Group(Group),
    Api,
}

impl Options {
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
  tools               check the versions of the pinned mdBook tools

options:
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
  --artifact <name>       `check api`: build only the `pages` or the `complete` artifact
  --skip-packages         `check api`: skip the package archive check";

    /// Returns the options that `arguments` select, with defaults taken from the environment.
    fn parse(arguments: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut arguments = arguments.into_iter();
        let mut positional = Vec::new();
        let mut options = Self {
            command: Commands::Tools,
            cases: Vec::new(),
            work_directory: std::env::var_os("RYFT_DOCS_WORK_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("ryft-docs")),
            tools: PathBuf::new(),
            timeout: Duration::from_secs(600),
            api: false,
            reject_placeholders: false,
            reject_pending: false,
            port: 3000,
            no_build: false,
            report: None,
            artifact: None,
            skip_packages: false,
        };
        let mut tools = std::env::var_os("RYFT_DOCS_TOOLS").map(PathBuf::from);
        while let Some(argument) = arguments.next() {
            let (name, inline) = match argument.split_once('=') {
                Some((name, value)) if name.starts_with("--") => (name.to_string(), Some(value.to_string())),
                _ => (argument.clone(), None),
            };
            let mut value =
                || inline.clone().or_else(|| arguments.next()).ok_or_else(|| format!("`{name}` needs a value"));
            match name.as_str() {
                "--case" => options.cases.push(value()?),
                "--work-dir" => options.work_directory = PathBuf::from(value()?),
                "--tools" => tools = Some(PathBuf::from(value()?)),
                "--timeout" => {
                    let seconds = value()?;
                    let seconds = seconds.parse().map_err(|_| format!("`--timeout` needs seconds, not `{seconds}`"))?;
                    options.timeout = Duration::from_secs(seconds);
                }
                "--port" => {
                    let port = value()?;
                    options.port = port.parse().map_err(|_| format!("`--port` needs a port number, not `{port}`"))?;
                }
                "--report" => options.report = Some(PathBuf::from(value()?)),
                "--artifact" => {
                    let name = value()?;
                    let artifact = Artifact::parse(&name)
                        .ok_or_else(|| format!("`--artifact` needs `pages` or `complete`, not `{name}`"))?;
                    options.artifact = Some(artifact);
                }
                "--skip-packages" => options.skip_packages = true,
                "--api" => options.api = true,
                "--reject-placeholders" => options.reject_placeholders = true,
                "--reject-pending" => options.reject_pending = true,
                "--no-build" => options.no_build = true,
                "-h" | "--help" => return Err(String::new()),
                _ if name.starts_with('-') => return Err(format!("unknown option `{name}`")),
                _ => positional.push(argument),
            }
        }
        options.command = match positional.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
            ["tools"] => Commands::Tools,
            ["assemble"] => Commands::Assemble,
            ["check", "host"] => Commands::Check(Checks::Group(Group::Host)),
            ["check", "xla-cpu"] => Commands::Check(Checks::Group(Group::XlaCpu)),
            ["check", "api"] => Commands::Check(Checks::Api),
            ["build"] => Commands::Build,
            ["serve"] => Commands::Serve,
            ["sync"] => Commands::Sync,
            [] => return Err("missing command".to_string()),
            other => return Err(format!("unknown command `{}`", other.join(" "))),
        };
        options.tools = tools.unwrap_or_default();
        Ok(options)
    }

    /// Returns the selected case identifiers. An empty slice selects every case.
    pub(crate) fn cases(&self) -> &[String] {
        &self.cases
    }

    /// Returns the timeout of each Cargo command.
    pub(crate) fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Returns the Cargo install root that holds the pinned mdBook tools.
    pub(crate) fn tools(&self) -> &Path {
        &self.tools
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
    /// The directory must lie outside the repository, so that no build shares the workspace `target` and no staged
    /// file is mistaken for a tracked one.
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
                "the work directory {} must be outside the repository, so that no build shares its `target`",
                work.display(),
            )));
        }
        std::fs::create_dir_all(&work).map_err(Error::io(&work))?;
        Ok(work)
    }

    /// Writes `report` as JSON to the file that `--report` names, if any.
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
pub(crate) fn files_under(directory: &Path, extension: &str) -> Result<Vec<PathBuf>, Error> {
    let mut files = Vec::new();
    let mut pending = vec![directory.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).map_err(Error::io(&directory))? {
            let path = entry.map_err(Error::io(&directory))?.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|candidate| candidate == extension) {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Returns `path` with `.` and `..` components resolved lexically, without consulting the file system.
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

/// Decodes the `%XX` escapes of a URL path. Invalid escapes and invalid UTF-8 stay as they are.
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

/// Copies the directory `from` to `to`, which must not exist yet, with everything under it.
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
        Err(error) if error.kind() != io::ErrorKind::NotFound => {
            Err(Error::Io { path: path.to_path_buf(), source: error })
        }
        _ => Ok(()),
    }
}

fn main() -> ExitCode {
    if let Some(code) = api::rustdoc_wrapper() {
        return code;
    }

    let mut options = match Options::parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            let mut text = String::new();
            if !message.is_empty() {
                writeln!(text, "error: {message}\n").unwrap();
            }
            eprintln!("{text}{}", Options::USAGE);
            return if message.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(2) };
        }
    };

    // The repository root is two levels above this crate's manifest.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
    let repository = Repository::new(root);
    if options.tools.as_os_str().is_empty() {
        options.tools = repository.docs().join("target").join("tools");
    }

    let result = match options.command {
        Commands::Tools => book::check_tools(&options),
        Commands::Assemble => consumers::assemble(&repository, &options),
        Commands::Check(Checks::Group(group)) => consumers::check_group(&repository, &options, group),
        Commands::Check(Checks::Api) => api::check(&repository, &options),
        Commands::Build => book::build(&repository, &options).map(|_| ()),
        Commands::Serve => serve::serve(&repository, &options),
        Commands::Sync => consumers::sync(&repository),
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
    use pretty_assertions::assert_eq;

    use super::*;

    fn parse(arguments: &[&str]) -> Result<Options, String> {
        Options::parse(arguments.iter().map(|argument| argument.to_string()))
    }

    #[test]
    fn test_options_parse() {
        let options =
            parse(&["check", "host", "--case", "a", "--case=b", "--timeout", "30", "--reject-pending"]).unwrap();
        assert_eq!(options.command, Commands::Check(Checks::Group(Group::Host)));
        assert_eq!(options.cases(), ["a", "b"]);
        assert_eq!(options.timeout(), Duration::from_secs(30));
        assert!(options.reject_pending());
        assert!(!options.reject_placeholders());

        let options = parse(&["serve", "--no-build", "--port", "3190"]).unwrap();
        assert_eq!(options.command, Commands::Serve);
        assert!(options.no_build());
        assert_eq!(options.port(), 3190);

        assert_eq!(parse(&["check", "api"]).unwrap().command, Commands::Check(Checks::Api));
        let options = parse(&["check", "api", "--artifact", "pages", "--skip-packages"]).unwrap();
        assert_eq!(options.artifact(), Some(Artifact::Pages));
        assert!(options.skip_packages());
        let options = parse(&["check", "api"]).unwrap();
        assert_eq!(options.artifact(), None);
        assert!(!options.skip_packages());
        assert_eq!(parse(&["check", "xla-cpu"]).unwrap().command, Commands::Check(Checks::Group(Group::XlaCpu)));
    }

    #[test]
    fn test_options_work_directory() {
        let (_directory, repository) = crate::inventory::tests::repository(&[]);
        let inside = repository.root().join("docs").join("target").join("work");
        let mut options = parse(&["build", "--work-dir", inside.to_str().unwrap()]).unwrap();
        assert!(matches!(
            options.work_directory(&repository),
            Err(Error::Check { message }) if message.contains("must be outside the repository"),
        ));
        assert!(!inside.exists());

        let outside = tempfile::tempdir().unwrap();
        options.work_directory = outside.path().join("nested").join("work");
        let work = options.work_directory(&repository).unwrap();
        assert!(work.is_dir());
        assert_eq!(work, outside.path().canonicalize().unwrap().join("nested").join("work"));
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

    #[test]
    fn test_normalize() {
        assert_eq!(normalize(Path::new("/site/ryft/training/../index.html")), PathBuf::from("/site/ryft/index.html"));
        assert_eq!(normalize(Path::new("/site/./ryft/")), PathBuf::from("/site/ryft"));
    }

    #[test]
    fn test_percent_decode() {
        assert_eq!(percent_decode("a%20b%2Fc"), "a b/c");
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("%zz"), "%zz");
        assert_eq!(percent_decode("caf%C3%A9"), "café");
    }

    #[test]
    fn test_copy_tree_and_remove_tree() {
        let directory = tempfile::tempdir().unwrap();
        let from = directory.path().join("from");
        std::fs::create_dir_all(from.join("nested")).unwrap();
        std::fs::write(from.join("nested").join("file.txt"), "text").unwrap();
        let to = directory.path().join("to");
        copy_tree(&from, &to).unwrap();
        assert_eq!(std::fs::read_to_string(to.join("nested").join("file.txt")).unwrap(), "text");
        remove_tree(&to).unwrap();
        assert!(!to.exists());
        remove_tree(&to).unwrap();
    }

    #[test]
    fn test_options_parse_errors() {
        assert_eq!(parse(&[]).err(), Some("missing command".to_string()));
        assert_eq!(parse(&["check"]).err(), Some("unknown command `check`".to_string()));
        assert_eq!(parse(&["build", "--bogus"]).err(), Some("unknown option `--bogus`".to_string()));
        assert_eq!(parse(&["build", "--case"]).err(), Some("`--case` needs a value".to_string()));
        assert_eq!(
            parse(&["build", "--timeout", "soon"]).err(),
            Some("`--timeout` needs seconds, not `soon`".to_string()),
        );
        assert_eq!(
            parse(&["check", "api", "--artifact", "all"]).err(),
            Some("`--artifact` needs `pages` or `complete`, not `all`".to_string()),
        );
    }
}
