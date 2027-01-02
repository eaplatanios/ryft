//! Checks programs that readers copy from the guide and package READMEs, and example targets in the workspace.
//!
//! Cargo unifies features within a build. To check that the advertised dependencies suffice, `check host` and
//! `check xla-cpu` build each consumer in a fresh binary or library project with an empty `[workspace]`. Its Ryft
//! dependencies point at this checkout by path. Cargo example targets build in the workspace with the features that
//! their manifests require.
//!
//! `check install` runs the guide's recipes with the displayed Git dependencies pinned to `HEAD`. Cargo fetches that
//! commit from the public repository. With `--registry`, it runs them with the dependency entries of the release book
//! instead, against the staged registry of `check api --docs-rs`, which stands in for crates.io. With `--release` and
//! no registry, it takes those entries from crates.io itself, once the release is published. Both checkout and install
//! builds can download a native archive for XLA. `assemble` writes projects without building them, and `sync` updates
//! the static copies of programs in READMEs.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::book::Publication;
use crate::inventory::{
    Case, Check, EXAMPLE_PACKAGE, Group, Inventory, WORKSPACE_CODE_WIDTH, example_required_features,
};
use crate::markdown::columns;
use crate::process::{Measurement, run, tail};
use crate::{Edition, Error, Metadata, Options, Release, ReleaseMode, Repository, normalize_line_endings, remove_tree};

/// Packages that a reference consumer must never pull in, because they build or load the native XLA stack.
const NATIVE_PACKAGES: [&str; 4] = ["ryft-xla-sys", "ryft-xla", "ryft-mlir", "ryft-pjrt"];

/// The compiler diagnostics that summarize other errors and do not describe a defect of their own.
const SUMMARY_DIAGNOSTICS: [&str; 3] =
    ["error: could not compile", "error: aborting due to", "error: process didn't exit successfully"];

/// Independent parts of a group that CI runs in parallel. Keep projects with identical dependencies on one runner
/// so they reuse compiled dependencies. The workspace has its own target directory.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Partition {
    Base,
    Extended,
    Workspace,
}

impl Partition {
    fn for_dependencies(dependencies: Option<&str>) -> Self {
        match dependencies {
            Some("reference" | "xla") => Self::Base,
            Some(_) => Self::Extended,
            None => Self::Workspace,
        }
    }
}

/// Where the Ryft packages of a consumer project come from.
#[derive(Copy, Clone)]
enum Source<'o> {
    /// This checkout, through the directory that the workspace metadata gives for each package.
    Checkout(&'o Metadata),

    /// The dependency entries that the book of the edition displays, which name the public repository at a commit or
    /// the released versions. With a registry, the project replaces crates.io with that directory source.
    Displayed { edition: &'o Edition, registry: Option<&'o Path> },
}

/// Runs `check host` or `check xla-cpu` to validate the inventory and check the selected cases of `group`. Checking the
/// full group also runs its doctests.
///
/// With `--run-environment-required`, the runner executes the selected `environment-required` programs and prints their
/// output. A manual case needs a separate launch. A library can only be type-checked.
pub(crate) fn check_group(repository: &Repository, options: &Options, group: Group) -> Result<(), Error> {
    /// The `--report` contents of `check host` and `check xla-cpu`.
    #[derive(Serialize)]
    struct GroupReport<'o> {
        group: &'o str,
        counts: CaseCounts,
        commands: Vec<Measurement>,
    }

    let inventory = Inventory::load(repository)?;
    let mut checks = select_checks(&inventory, options.cases(), group, options.run_environment_required())?;
    if let Some(partition) = options.partition() {
        checks.retain(|(case, _)| Partition::for_dependencies(case.dependencies()) == partition);
    }
    validate_inventory(repository, options, &inventory)?;
    let work = options.work_directory(repository)?;
    let mut measurements = Vec::new();
    for &(case, action) in &checks {
        validate_case(repository, options, &inventory, case, action, &work, &mut measurements)?;
    }
    let counts = CaseCounts::new(&checks);
    counts.print(group);

    // Doctests are package checks and not cases, so selecting a case skips them.
    if options.cases().is_empty() && matches!(options.partition(), None | Some(Partition::Workspace)) {
        for doctest in inventory.doctests().iter().filter(|doctest| doctest.belongs_to(group)) {
            let mut command = Command::new("cargo");
            command.args(["test", "--doc", "--locked", "-p", doctest.package()]).current_dir(repository.root());
            if !doctest.default_features() {
                command.arg("--no-default-features");
            }
            if !doctest.features().is_empty() {
                command.args(["--features", &doctest.features().join(",")]);
            }
            repository.apply_toolchain(&mut command)?;
            command.env("CARGO_TARGET_DIR", workspace_target(&work, group));
            let label = format!("doctests of {}", doctest.package());
            let (code, _, stderr) = run(&mut command, options.timeout(), Some((&mut measurements, &label)))?;
            if code != 0 {
                return Err(Error::check(format!(
                    "the doctests of `{}` failed with exit code {code}:\n{}",
                    doctest.package(),
                    tail(&stderr),
                )));
            }
            println!("  ok  doctests of {}", doctest.package());
        }
    }
    options.write_report(&GroupReport { group: group.name(), counts, commands: measurements })
}

/// Runs `check install`, which builds and runs the `run` cases of `group` that a published chapter shows, from projects
/// with exactly the dependency entries that the chapter displays, and compares their output.
///
/// The entries name the commit of `HEAD` in the public repository, so that commit must be pushed, and Cargo downloads
/// it. The working tree must match the commit unless `--allow-dirty` is given, because the programs come from the
/// working tree and the crates from the commit.
///
/// With `--registry`, the entries are those of the release book, which name the workspace versions, and each project
/// replaces crates.io with the staged registry, so that nothing is downloaded for a Ryft crate. `cargo tree` must then
/// show every Ryft package at its workspace version and from the registry, not from a path or a Git repository. The
/// registry holds the package archives of the working tree, so the state of the tree is not checked.
///
/// With `--release` and no registry, the entries are those of the release book, and Cargo resolves them from crates.io
/// with a fresh lockfile, as a reader's new project would. `HEAD` must then be the release tag, and `cargo tree` must
/// show every Ryft package at its released version and from crates.io. This is the check of a published release.
pub(crate) fn check_install(repository: &Repository, options: &Options, group: Group) -> Result<(), Error> {
    /// The `--report` contents of `check install`.
    #[derive(Serialize)]
    struct InstallReport<'o> {
        group: &'o str,
        commit: &'o str,
        #[serde(skip_serializing_if = "Option::is_none")]
        registry: Option<&'o Path>,
        cases: Vec<&'o str>,
        counts: CaseCounts,
        commands: Vec<Measurement>,
    }

    let inventory = Inventory::load(repository)?;
    let publication = Publication::load(repository, true)?;
    let mut recipes = select_recipes(&inventory, options.cases(), group, publication.published())?;
    if let Some(partition) = options.partition() {
        recipes.retain(|case| Partition::for_dependencies(case.dependencies()) == partition);
        if recipes.is_empty() {
            return Err(Error::check("the selected partition has no installable recipes"));
        }
    }

    let revision = repository.revision()?;
    let registry = match options.registry() {
        Some(registry) => Some(registry.canonicalize().map_err(Error::io(registry))?),
        None => None,
    };

    // A staged registry stands in for crates.io before the release tag exists, so it implies a preview.
    let edition = match (&registry, options.release()) {
        (None, None) => Edition::development(repository)?,
        (registry, mode) => {
            let release = Release::load(repository, mode != Some(ReleaseMode::Tagged))?;
            if let Some(registry) = registry {
                validate_registry(registry, &release)?;
            }
            Edition::Release(release)
        }
    };
    if registry.is_none() && edition.dirty() && !options.allow_dirty() {
        return Err(Error::check(format!(
            "the working tree differs from commit {revision}, whose crates the displayed dependency entries name, so \
             the programs could differ from the crates that they are built with. Commit or remove the changes that \
             `git status` lists, or pass `--allow-dirty`",
        )));
    }
    let work = options.work_directory(repository)?;
    let origin = package_origin(registry.as_deref(), &edition, revision);
    let kind = match (&registry, &edition) {
        (Some(_), _) => "install-registry",
        (None, Edition::Release(_)) => "install-crates-io",
        (None, Edition::Development { .. }) => "install",
    };
    let target = work.join("target").join(format!("{kind}-{}", group.name()));
    let mut measurements = Vec::new();
    let mut cases = Vec::new();
    for case in recipes {
        let identifier = case.identifier();
        let source = Source::Displayed { edition: &edition, registry: registry.as_deref() };
        let project = materialize(&inventory, case, source, &work.join("install"))?;
        let mut cargo = |arguments: &[&str], label: &str| -> Result<(i32, String, String), Error> {
            let mut command = Command::new("cargo");
            command.args(arguments).current_dir(&project).env("CARGO_TARGET_DIR", &target);
            repository.apply_toolchain(&mut command)?;
            run(&mut command, options.timeout(), Some((&mut measurements, &format!("{identifier}: {label}"))))
        };
        let (code, _, stderr) = cargo(&["generate-lockfile"], "resolve")?;
        if code != 0 {
            let advice = match (&registry, &edition) {
                (Some(registry), _) => format!("The staged registry `{}` must hold every package", registry.display()),
                (None, Edition::Release(_)) => "crates.io must serve every package at its released version".to_string(),
                (None, Edition::Development { .. }) => {
                    format!("Commit {revision} must be pushed to {}", Repository::URL)
                }
            };
            return Err(Error::check(format!(
                "case `{identifier}`: Cargo could not resolve the displayed dependency entries. {advice}:\n{}",
                tail(&stderr),
            )));
        }
        if let Some(release) = edition.as_release() {
            let (code, tree, stderr) =
                cargo(&["tree", "--locked", "--edges", "normal,build", "--prefix", "none"], "tree")?;
            if code != 0 {
                return Err(Error::check(format!("case `{identifier}`: `cargo tree` failed:\n{}", tail(&stderr))));
            }
            let problems = registry_problems(&tree, release);
            if !problems.is_empty() {
                return Err(Error::check(format!(
                    "case `{identifier}`: Ryft packages do not all come from {origin}:\n  {}",
                    problems.join("\n  "),
                )));
            }
        }
        let (code, stdout, stderr) = cargo(&["run", "--locked", "--quiet"], "run")?;
        if code != 0 {
            return Err(Error::check(format!(
                "case `{identifier}`: `cargo run --locked --quiet` failed with exit code {code} in `{}`:\n{}",
                project.display(),
                tail(&stderr),
            )));
        }
        validate_output(repository, case, &stdout)?;
        println!("  ok  {identifier} (run with the displayed dependency entries)");
        cases.push(identifier);
    }
    let counts = CaseCounts { selected: cases.len(), run: cases.len(), ..Default::default() };
    counts.print(group);
    println!("  ok  {} recipes of group `{}` install from {origin}", cases.len(), group.name());
    options.write_report(&InstallReport {
        group: group.name(),
        commit: revision,
        registry: registry.as_deref(),
        cases,
        counts,
        commands: measurements,
    })
}

/// Names where `check install` takes the Ryft packages from, which is the staged `registry` if there is one, crates.io
/// for a release edition without one, and the commit of `HEAD` in the public repository otherwise.
fn package_origin(registry: Option<&Path>, edition: &Edition, revision: &str) -> String {
    match (registry, edition) {
        (Some(registry), _) => format!("the staged registry `{}` at the workspace versions", registry.display()),
        (None, Edition::Release(_)) => "crates.io at the released versions".to_string(),
        (None, Edition::Development { .. }) => format!("commit {revision}"),
    }
}

/// Requires that the staged `registry` holds the unpacked archive of every publishable package of `release`, as
/// `check api --docs-rs` stages it.
fn validate_registry(registry: &Path, release: &Release) -> Result<(), Error> {
    let missing = release
        .packages()
        .iter()
        .map(|(name, version)| format!("{name}-{version}"))
        .filter(|stem| !registry.join(stem).join("Cargo.toml").is_file())
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(Error::check(format!(
            "the staged registry `{}` does not hold {}, so stage it with `ryft-docs check api --docs-rs` first",
            registry.display(),
            missing.join(", "),
        )));
    }
    Ok(())
}

/// Returns a description of each line of `cargo tree --prefix none` output that lists a Ryft package at another version
/// than `release` gives it, or from a source other than the registry. Cargo marks a path or Git source after the
/// version, and neither crates.io nor a registry that replaces it carries a mark.
fn registry_problems(tree: &str, release: &Release) -> Vec<String> {
    let mut problems = Vec::new();
    for line in tree.lines().map(str::trim) {
        let mut words = line.split_whitespace();
        let Some(name) = words.next().filter(|name| name.starts_with("ryft")) else { continue };
        let version = words.next().unwrap_or_default();
        let marks = words.filter(|word| *word != "(*)" && *word != "(proc-macro)").collect::<Vec<_>>();
        let problem = match release.packages().get(name) {
            None => Some("is not a publishable package of the release".to_string()),
            Some(expected) if version.strip_prefix('v') != Some(expected) => {
                Some(format!("has the version {version}, and the release has v{expected}"))
            }
            Some(_) if !marks.is_empty() => Some(format!("comes from {}", marks.join(" "))),
            Some(_) => None,
        };
        if let Some(problem) = problem {
            let problem = format!("`{line}` {problem}");
            if !problems.contains(&problem) {
                problems.push(problem);
            }
        }
    }
    problems
}

/// Writes the consumer project of every selected case that has a dependency set, without building it.
pub(crate) fn assemble(repository: &Repository, options: &Options) -> Result<(), Error> {
    let inventory = Inventory::load(repository)?;
    let work = options.work_directory(repository)?;
    for case in inventory.select(options.cases())? {
        if case.dependencies().is_some() {
            let source = Source::Checkout(repository.metadata()?);
            let project = materialize(&inventory, case, source, &work.join("consumers"))?;
            println!("  ok  {} -> {}", case.identifier(), project.display());
        }
    }
    Ok(())
}

/// Rewrites every static README copy that differs from its assembled program. This is the only command that changes
/// tracked files.
pub(crate) fn sync(repository: &Repository) -> Result<(), Error> {
    let inventory = Inventory::load(repository)?;
    let rewritten = inventory.validate_copies(repository, true)?;
    for path in &rewritten {
        println!("  ok  rewrote {path}");
    }
    if rewritten.is_empty() {
        println!("  ok  every README copy matches its assembled program");
    }
    Ok(())
}

/// What this invocation does with a case given its requirements and the command's options.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Action {
    Run,
    TypeCheck,
    ExpectedFailure,
    Skip,
}

/// The selected cases by outcome. Each case counts once, even when it takes several Cargo commands to check it.
#[derive(Default, Serialize)]
struct CaseCounts {
    selected: usize,
    run: usize,
    type_checked: usize,
    expected_failures: usize,
    skipped: usize,
}

impl CaseCounts {
    /// Counts the outcomes once all selected checks have succeeded.
    fn new(checks: &[(&Case, Action)]) -> Self {
        let mut counts = Self { selected: checks.len(), ..Default::default() };
        for (_, action) in checks {
            match action {
                Action::Run => counts.run += 1,
                Action::TypeCheck => counts.type_checked += 1,
                Action::ExpectedFailure => counts.expected_failures += 1,
                Action::Skip => counts.skipped += 1,
            }
        }
        counts
    }

    /// Prints the same counts as the group's JSON report.
    fn print(&self, group: Group) {
        println!(
            "  --  `{}` cases: {} selected, {} run, {} type-checked, {} expected failures, {} skipped",
            group.name(),
            self.selected,
            self.run,
            self.type_checked,
            self.expected_failures,
            self.skipped,
        );
    }
}

/// Resolves the whole selection before starting any program. A manual case can still be type-checked if the case's
/// dependencies are portable, but the runner cannot supply its arguments, runtime features or files.
fn select_checks<'o>(
    inventory: &'o Inventory,
    selected: &[String],
    group: Group,
    run_environment_required: bool,
) -> Result<Vec<(&'o Case, Action)>, Error> {
    let mut checks = Vec::new();
    for case in inventory.select_group(selected, group)? {
        let action = match case.check() {
            Check::Run => Action::Run,
            Check::CheckOnly => Action::TypeCheck,
            Check::ExpectedFailure { .. } => Action::ExpectedFailure,
            Check::EnvironmentRequired { environment, manual: true, .. } if run_environment_required => {
                return Err(Error::check(format!(
                    "case `{}` requires a manual launch. It needs {environment}. Omit `--run-environment-required` \
                     to perform the regular check",
                    case.identifier(),
                )));
            }
            Check::EnvironmentRequired { .. } if run_environment_required && !case.library() => Action::Run,
            Check::EnvironmentRequired { type_check, .. } if *type_check || run_environment_required => {
                Action::TypeCheck
            }
            Check::EnvironmentRequired { .. } | Check::Excerpt { .. } | Check::Pending { .. } => Action::Skip,
        };
        checks.push((case, action));
    }
    Ok(checks)
}

/// Selects the runnable recipes that a published chapter shows with their dependency entries. An explicitly named case
/// outside this set must fail even when the command also names an eligible recipe.
fn select_recipes<'o>(
    inventory: &'o Inventory,
    selected: &[String],
    group: Group,
    published: &[String],
) -> Result<Vec<&'o Case>, Error> {
    let mut recipes = Vec::new();
    for case in inventory.select_group(selected, group)? {
        let shown = case.shown_in().iter().any(|chapter| published.contains(chapter));
        if matches!(case.check(), Check::Run) && case.dependencies().is_some() && shown {
            recipes.push(case);
        } else if !selected.is_empty() {
            return Err(Error::check(format!(
                "case `{}` cannot be installed because `check install` requires a `run` case with dependency entries \
                 in a published chapter",
                case.identifier(),
            )));
        }
    }
    if recipes.is_empty() {
        return Err(Error::check(format!(
            "no selected `run` case of group `{}` is shown in a published chapter, so nothing was installed",
            group.name(),
        )));
    }
    Ok(recipes)
}

/// Runs the validations of the inventory that need no build, which cover include directives, region use, README
/// coverage and copies, owners, doctest packages, example targets when they are required, and pending cases. It prints
/// every excerpt and every pending case with its reason.
fn validate_inventory(repository: &Repository, options: &Options, inventory: &Inventory) -> Result<(), Error> {
    inventory.validate_includes(repository)?;
    inventory.validate_region_use(repository)?;
    inventory.validate_readmes(repository)?;
    inventory.validate_copies(repository, false)?;
    let metadata = repository.metadata()?;
    inventory.validate_owners(metadata)?;
    if inventory.require_example_targets() {
        inventory.validate_example_targets(metadata)?;
    }
    for case in inventory.cases() {
        match case.check() {
            Check::Run | Check::CheckOnly | Check::ExpectedFailure { .. } | Check::EnvironmentRequired { .. } => {}
            Check::Excerpt { of } => println!("  ok  {} (excerpt of {of})", case.identifier()),
            Check::Pending { reason } => println!("  --  {} is pending: {reason}", case.identifier()),
        }
    }

    // The counts cover every group, so that a reader sees how much of the inventory each kind of check establishes.
    let mut counts = BTreeMap::new();
    for case in inventory.cases() {
        *counts.entry(case.check().name()).or_insert(0) += 1;
    }
    let counts = counts.into_iter().map(|(check, count)| format!("{count} {check}")).collect::<Vec<_>>();
    println!("  --  {} inventory cases across all groups: {}", inventory.cases().len(), counts.join(", "));
    let pending = inventory.pending();
    if options.reject_pending() && !pending.is_empty() {
        let identifiers = pending.iter().map(|case| case.identifier()).collect::<Vec<_>>().join(", ");
        return Err(Error::check(format!("{} cases are pending and must be checked: {identifiers}", pending.len())));
    }

    Ok(())
}

/// Writes a fresh project for `case` under `projects` and returns its directory. The dependency entry of each Ryft
/// package says that it comes from `source`. With [`Source::Displayed`], the entries are exactly the text that the
/// guide displays, with no path that would override them, and a registry is set in its `.cargo/config.toml`.
///
/// A library has no caller in its own project, so its manifest allows the `dead_code` lint. rustc attaches the note
/// that names the lint to the first such warning of a compilation only, so the manifest is the one place to allow it.
fn materialize(inventory: &Inventory, case: &Case, source: Source, projects: &Path) -> Result<PathBuf, Error> {
    let project = projects.join(case.identifier());
    remove_tree(&project)?;
    std::fs::create_dir_all(project.join("src")).map_err(Error::io(&project))?;
    let dependencies = match source {
        Source::Checkout(metadata) => {
            inventory.dependency_entries(case, |package| match metadata.package(package) {
                Some(package) => {
                    // TOML strings need quoting even when a backslash is just a Windows path separator.
                    let path = toml::Value::String(package.directory().display().to_string());
                    Ok(vec![format!("path = {path}")])
                }
                None => {
                    Err(Error::check(format!("case `{}`: `{package}` is not a workspace package", case.identifier())))
                }
            })?
        }
        Source::Displayed { edition, .. } => inventory.displayed_dependency_entries(case, edition)?,
    };
    if let Source::Displayed { registry: Some(registry), .. } = source {
        let configuration = project.join(".cargo");
        std::fs::create_dir_all(&configuration).map_err(Error::io(&configuration))?;
        let path = configuration.join("config.toml");
        let text = format!(
            "# The staged registry stands in for crates.io, so the released versions resolve before they are \
             published.\n[source.crates-io]\nreplace-with = \"ryft-docs-staged\"\n\n\
             [source.ryft-docs-staged]\ndirectory = {}\n",
            toml::Value::String(registry.display().to_string()),
        );
        std::fs::write(&path, text).map_err(Error::io(&path))?;
    }
    let mut manifest = format!(
        "[package]\nname = \"{}\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
         # An empty workspace table keeps Cargo from attaching this project to a workspace above it.\n[workspace]\n\n\
         {dependencies}",
        case.identifier(),
    );
    if case.library() {
        manifest.push_str(
            "\n# A library has no caller in its own project. The reader calls its functions from their own code.\n\
             [lints.rust]\ndead_code = \"allow\"\n",
        );
    }
    let manifest_path = project.join("Cargo.toml");
    std::fs::write(&manifest_path, manifest).map_err(Error::io(&manifest_path))?;
    let source = project.join("src").join(source_file(case));
    std::fs::write(&source, case.program()).map_err(Error::io(&source))?;
    Ok(project)
}

/// Returns the file under `src` that holds the program of `case`.
fn source_file(case: &Case) -> &'static str {
    if case.library() { "lib.rs" } else { "main.rs" }
}

/// Returns the target directory of the workspace builds of `group`, which doctests and example targets share. It is
/// separate from the consumers' directory, because those projects have their own lockfiles and profiles.
fn workspace_target(work: &Path, group: Group) -> PathBuf {
    work.join("target").join(format!("workspace-{}", group.name()))
}

/// Requires that the program of `case` in `project` is formatted with the workspace rustfmt settings at the width of
/// its code blocks, and that no line exceeds that width, including lines of comments and string literals. The program
/// of a case with a `rustfmt-exemption` must fail rustfmt instead, so that the exemption does not outlive the defect.
fn validate_format(repository: &Repository, options: &Options, case: &Case, project: &Path) -> Result<(), Error> {
    let width = case.code_width();
    let mut command = Command::new("rustfmt");
    command
        .args(["--check", "--edition", "2024", "--config-path"])
        .arg(repository.root().join("rustfmt.toml"));
    let settings = format!("max_width={width},chain_width={width}");
    if width != WORKSPACE_CODE_WIDTH {
        command.args(["--config", &settings]);
    }
    command.arg(project.join("src").join(source_file(case)));
    repository.apply_toolchain(&mut command)?;
    let (code, stdout, stderr) = run(&mut command, options.timeout(), None)?;
    if let Some(reason) = case.rustfmt_exemption() {
        if code == 0 {
            return Err(Error::check(format!(
                "case `{}`: the program is formatted now, so remove its `rustfmt-exemption`",
                case.identifier(),
            )));
        }
        println!("  --  {} is not checked with rustfmt: {reason}", case.identifier());
    } else if code != 0 {
        return Err(Error::check(format!(
            "case `{}`: the assembled program is not formatted with the workspace settings at {width} columns. Format \
             its sources with `--config {settings}`:\n{stdout}{stderr}",
            case.identifier(),
        )));
    }

    // rustfmt leaves comments and string literals as they are, so their width is checked here.
    for (number, line) in case.program().split('\n').enumerate() {
        let line_width = columns(line);
        if line_width > width {
            return Err(Error::check(format!(
                "case `{}`: line {} has {line_width} columns and the limit is {width}:\n{line}",
                case.identifier(),
                number + 1,
            )));
        }
    }
    Ok(())
}

/// Performs the selected action for one case, reporting skipped programs before any build or formatting step.
///
/// A case with a dependency set builds as a downstream consumer in its own project, with its own lockfile, and its
/// program must be formatted and free of compiler diagnostics. A case with an `[[example]]` target of `ryft` builds
/// that target in the workspace with the workspace lockfile, the default features of `ryft` disabled and its required
/// features enabled, as the commands in the READMEs run it, so that a `host` target shows that it needs no native code.
/// Both kinds of build use target directories under the work directory.
fn validate_case(
    repository: &Repository,
    options: &Options,
    inventory: &Inventory,
    case: &Case,
    action: Action,
    work: &Path,
    measurements: &mut Vec<Measurement>,
) -> Result<(), Error> {
    let identifier = case.identifier();
    let command = match action {
        Action::Run | Action::ExpectedFailure => "run",
        Action::TypeCheck => "check",
        Action::Skip => {
            if let Check::EnvironmentRequired { environment, .. } = case.check() {
                println!("  --  {identifier} untested: needs {environment} (not built)");
            }
            return Ok(());
        }
    };
    let group = case.group().unwrap();
    let example = case.example_target();
    let features = match example {
        Some(example) => example_required_features(repository.metadata()?, example)?.join(","),
        None => String::new(),
    };
    let mut selection = vec!["--locked"];
    let (directory, target) = if example.is_some() {
        selection.extend(["-p", EXAMPLE_PACKAGE, "--no-default-features"]);
        if !features.is_empty() {
            selection.extend(["--features", &features]);
        }
        (repository.root().to_path_buf(), workspace_target(work, group))
    } else {
        let source = Source::Checkout(repository.metadata()?);
        let project = materialize(inventory, case, source, &work.join("consumers"))?;
        validate_format(repository, options, case, &project)?;

        // Cases in one group share compiled dependencies. The two groups have different native inputs.
        (project, work.join("target").join(group.name()))
    };
    let mut cargo = |arguments: &[&str], label: &str| -> Result<(i32, String, String), Error> {
        let mut command = Command::new("cargo");
        command.args(arguments).current_dir(&directory).env("CARGO_TARGET_DIR", &target);
        repository.apply_toolchain(&mut command)?;
        run(&mut command, options.timeout(), Some((&mut *measurements, &format!("{identifier}: {label}"))))
    };

    // A consumer project resolves its own lockfile, which `--locked` then holds every later command to.
    if example.is_none() {
        let (code, _, stderr) = cargo(&["generate-lockfile"], "resolve")?;
        if code != 0 {
            return Err(Error::check(format!("case `{identifier}`: dependency resolution failed:\n{stderr}")));
        }
    }

    // A `host` case must build without the native XLA stack. Building an example also builds the package's development
    // dependencies, so the graph of an example target includes them.
    if group == Group::Host {
        let edges = if example.is_some() { "normal,build,dev" } else { "normal,build" };
        let arguments = [&["tree"], selection.as_slice(), &["--edges", edges, "--prefix", "none"]].concat();
        let (code, tree, stderr) = cargo(&arguments, "tree")?;
        if code != 0 {
            return Err(Error::check(format!("case `{identifier}`: `cargo tree` failed:\n{stderr}")));
        }
        let native = native_packages(&tree);
        if !native.is_empty() {
            let (kind, advice) = match example {
                Some(_) => ("example target", "it belongs to group `xla-cpu`".to_string()),
                None => ("case", format!("check the features of dependency set `{}`", case.dependencies().unwrap())),
            };
            return Err(Error::check(format!(
                "case `{identifier}`: a `host` {kind} must not depend on {}, so {advice}",
                native.join(", "),
            )));
        }
    }

    let mut arguments = [&[command], selection.as_slice()].concat();
    if let Some(example) = example {
        arguments.extend(["--example", example]);
    }
    arguments.push("--quiet");
    let (code, stdout, stderr) = cargo(&arguments, command)?;
    if let Check::ExpectedFailure { expected_error, passes_with } = case.check() {
        validate_expected_failure(identifier, code, &stderr, expected_error)?;
        println!("  ok  {identifier} (fails as expected with `{expected_error}`, companion case `{passes_with}`)");
        return Ok(());
    }

    // A program can report measurements on standard error, or print progress before a failure.
    let environment_run = action == Action::Run && matches!(case.check(), Check::EnvironmentRequired { .. });
    if environment_run {
        write_environment_output(identifier, &stdout, &stderr, io::stdout().lock(), io::stderr().lock())
            .map_err(|error| Error::check(format!("case `{identifier}`: could not print the output: {error}")))?;
    }
    if code != 0 {
        let mut message = format!("case `{identifier}`: `cargo {}` failed with exit code {code}", arguments.join(" "));
        if !environment_run {
            message.push_str(":\n");
            message.push_str(tail(&stderr));
        }
        return Err(Error::check(message));
    }

    // Compiler diagnostics fail a consumer program only. An example target builds under the workspace lints, which this
    // check does not enforce.
    if example.is_none() {
        let diagnostics = program_diagnostics(&stderr, source_file(case));
        if !diagnostics.is_empty() {
            return Err(Error::check(format!(
                "case `{identifier}`: the compiler reported a diagnostic in the example itself:\n{}",
                diagnostics.join("\n"),
            )));
        }
    }
    validate_output(repository, case, &stdout)?;
    let target_text = example.map(|example| format!(" example {example}")).unwrap_or_default();
    if environment_run {
        println!("  ok  {identifier} (run{target_text} on this machine, which must provide what the case needs)");
    } else if let Check::EnvironmentRequired { environment, .. } = case.check() {
        println!("  --  {identifier} untested: needs {environment} (type-checked{target_text})");
    } else {
        println!("  ok  {identifier} ({command}{target_text})");
    }
    Ok(())
}

/// Prints each captured stream on its original channel. Label the blocks separately because the captures do not
/// preserve the order of writes across the two pipes.
fn write_environment_output(
    identifier: &str,
    stdout: &str,
    stderr: &str,
    mut output: impl Write,
    mut errors: impl Write,
) -> io::Result<()> {
    let streams: [(&str, &str, &mut dyn Write); 2] = [("stdout", stdout, &mut output), ("stderr", stderr, &mut errors)];
    for (name, text, writer) in streams {
        if !text.is_empty() {
            writeln!(writer, "  --  {identifier} {name}:")?;
            for line in text.lines() {
                writeln!(writer, "        {line}")?;
            }
        }
    }
    Ok(())
}

/// Requires that a `run` case printed the text that its `expected-output` file or `expected-output-text` states. Line
/// endings and final newlines may differ on both sides.
fn validate_output(repository: &Repository, case: &Case, stdout: &str) -> Result<(), Error> {
    if !matches!(case.check(), Check::Run) {
        return Ok(());
    }
    let (expected, source) = match (case.expected_output(), case.expected_output_text()) {
        (Some(output), _) => {
            let path = repository.examples().join(output);
            (std::fs::read_to_string(&path).map_err(Error::io(&path))?, format!("`docs/examples/{output}`"))
        }
        (None, Some(text)) => (text.to_string(), "`expected-output-text`".to_string()),
        (None, None) => return Ok(()),
    };
    let expected = normalize_line_endings(&expected);
    if normalize_line_endings(stdout) != expected {
        return Err(Error::check(format!(
            "case `{}`: output differs from {source}.\n--- expected\n{expected}\n--- actual\n{stdout}",
            case.identifier(),
        )));
    }
    Ok(())
}

/// Splits compiler output into diagnostics, each of which runs from its `error` or `warning` headline to the next
/// headline. Lines before the first headline belong to no diagnostic.
fn diagnostics(stderr: &str) -> Vec<Vec<&str>> {
    let mut diagnostics: Vec<Vec<&str>> = Vec::new();
    for line in stderr.lines() {
        if line.starts_with("error") || line.starts_with("warning") {
            diagnostics.push(vec![line]);
        } else if let Some(diagnostic) = diagnostics.last_mut() {
            diagnostic.push(line);
        }
    }
    diagnostics
}

/// Returns the compiler diagnostics in `stderr` that point into `src/<file>`, each with its following lines.
fn program_diagnostics(stderr: &str, file: &str) -> Vec<String> {
    let location = format!("--> src/{file}");
    diagnostics(stderr)
        .into_iter()
        .filter(|diagnostic| diagnostic.iter().any(|line| line.trim_start().starts_with(&location)))
        .map(|diagnostic| diagnostic.join("\n"))
        .collect()
}

/// Returns the native packages that the output of `cargo tree --prefix none` lists.
fn native_packages(tree: &str) -> Vec<&'static str> {
    let resolved = tree.lines().filter_map(|line| line.split_whitespace().next()).collect::<Vec<_>>();
    NATIVE_PACKAGES.into_iter().filter(|package| resolved.contains(package)).collect()
}

/// Requires that the command of case `identifier` failed in the expected way.
///
/// When the compiler reported errors, every error must contain `expected`, so that an unrelated error such as a missing
/// import fails the check even when the expected error is also present. Otherwise the program ran and failed, and its
/// error output must contain `expected`.
fn validate_expected_failure(identifier: &str, code: i32, stderr: &str, expected: &str) -> Result<(), Error> {
    if code == 0 {
        return Err(Error::check(format!(
            "case `{identifier}`: the program succeeded, and it must fail with `{expected}`",
        )));
    }
    let errors = diagnostics(stderr)
        .into_iter()
        .filter(|diagnostic| {
            let headline = diagnostic[0];
            (headline.starts_with("error[") || headline.starts_with("error:"))
                && !SUMMARY_DIAGNOSTICS.iter().any(|summary| headline.starts_with(summary))
        })
        .collect::<Vec<_>>();
    if errors.is_empty() {
        return if stderr.contains(expected) {
            Ok(())
        } else {
            Err(Error::check(format!(
                "case `{identifier}`: the program failed without `{expected}` in its error output:\n{}",
                tail(stderr),
            )))
        };
    }
    match errors.iter().find(|diagnostic| !diagnostic.join("\n").contains(expected)) {
        Some(unrelated) => Err(Error::check(format!(
            "case `{identifier}`: the compiler reported an error that does not contain `{expected}`, so the example \
             fails for another reason:\n{}",
            unrelated.join("\n"),
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::json;
    use tempfile::tempdir;

    use crate::inventory::tests::{message, repository};
    use crate::tests::{COMMIT, metadata, package, release};

    use super::*;

    const MISSING_IMPORT: &str = "\
error[E0433]: failed to resolve: use of undeclared type `Array`
 --> src/main.rs:4:13
  |
4 |     let x = Array::scalar(1.0f32);
  |             ^^^^^ use of undeclared type `Array`
";

    const MISMATCHED_TYPES: &str = "\
error[E0308]: mismatched types
 --> src/main.rs:5:18
  |
5 |     let y: u32 = x;
  |            ---   ^ expected `u32`, found `f32`
";

    const SUMMARY: &str = "error: could not compile `case` (bin \"case\") due to previous errors\n";

    const README: &str =
        "# Crate\n\n## Program\n\n```rust\nfn main() {}\n```\n\n## Library\n\n```rust\npub fn one() {}\n```\n";

    const CASES: &str = "\
[dependency-sets.reference]
ryft = { default-features = false }

[[cases]]
id = \"program\"
markdown = { path = \"README.md\", heading = \"Program\", index = 1 }
dependencies = \"reference\"
group = \"host\"
check = \"run\"
expected-output-text = \"Kernel: add_one\\n\"

[[cases]]
id = \"library\"
markdown = { path = \"README.md\", heading = \"Library\", index = 1 }
dependencies = \"reference\"
group = \"host\"
check = \"check-only\"
library = true

[[cases]]
id = \"output-file\"
markdown = { path = \"README.md\", heading = \"Program\", index = 1 }
dependencies = \"reference\"
group = \"host\"
check = \"run\"
expected-output = \"output.txt\"
";

    // The expected-output file has other line endings than the program prints.
    const FILES: [(&str, &str); 3] = [
        ("docs/examples/cases.toml", CASES),
        ("docs/examples/output.txt", "Kernel: add_one\r\n"),
        ("README.md", README),
    ];

    #[test]
    fn test_partition_for_dependencies() {
        assert_eq!(Partition::for_dependencies(Some("reference")), Partition::Base);
        assert_eq!(Partition::for_dependencies(Some("xla")), Partition::Base);
        assert_eq!(Partition::for_dependencies(Some("xla-training")), Partition::Extended);
        assert_eq!(Partition::for_dependencies(None), Partition::Workspace);
    }

    #[test]
    fn test_case_counts_new() {
        let (_directory, repository) = repository(&FILES);
        let inventory = Inventory::load(&repository).unwrap();
        let checks = select_checks(&inventory, &[], Group::Host, false).unwrap();
        assert_eq!(
            serde_json::to_value(CaseCounts::new(&checks)).unwrap(),
            json!({ "selected": 3, "run": 2, "type_checked": 1, "expected_failures": 0, "skipped": 0 }),
        );
    }

    #[test]
    fn test_select_checks() {
        let cases = format!(
            r#"{CASES}
[[cases]]
id = "device"
markdown = {{ path = "README.md", heading = "Program", index = 1 }}
dependencies = "reference"
group = "host"
check = "environment-required"
environment = "a GPU"
type-check = false

[[cases]]
id = "device-library"
markdown = {{ path = "README.md", heading = "Library", index = 1 }}
dependencies = "reference"
group = "host"
check = "environment-required"
environment = "a GPU"
type-check = false
library = true

[[cases]]
id = "broken"
markdown = {{ path = "README.md", heading = "Program", index = 1 }}
dependencies = "reference"
group = "host"
check = "expected-failure"
expected-error = "E0308"
passes-with = "program"
"#,
        );
        let (_directory, repository) = repository(&[("docs/examples/cases.toml", &cases), FILES[1], FILES[2]]);
        let inventory = Inventory::load(&repository).unwrap();

        // Both device cases are skipped on the host. Expected failures are a separate outcome.
        let checks = select_checks(&inventory, &[], Group::Host, false).unwrap();
        assert_eq!(
            serde_json::to_value(CaseCounts::new(&checks)).unwrap(),
            json!({ "selected": 6, "run": 2, "type_checked": 1, "expected_failures": 1, "skipped": 2 }),
        );

        // An explicit device run still only type-checks libraries.
        let selected = ["device".to_string(), "device-library".to_string()];
        let checks = select_checks(&inventory, &selected, Group::Host, true).unwrap();
        assert_eq!(checks[0].1, Action::Run);
        assert_eq!(checks[1].1, Action::TypeCheck);
        assert_eq!(
            serde_json::to_value(CaseCounts::new(&checks)).unwrap(),
            json!({ "selected": 2, "run": 1, "type_checked": 1, "expected_failures": 0, "skipped": 0 }),
        );
    }

    #[test]
    fn test_select_checks_manual() {
        let cases = format!(
            r#"{CASES}
[[cases]]
id = "manual"
markdown = {{ path = "README.md", heading = "Program", index = 1 }}
dependencies = "reference"
group = "host"
check = "environment-required"
environment = "two arguments"
manual = true
"#,
        );
        let (_directory, repository) = repository(&[("docs/examples/cases.toml", &cases), FILES[1], FILES[2]]);
        let inventory = Inventory::load(&repository).unwrap();
        let selected = ["program".to_string(), "manual".to_string()];
        let checks = select_checks(&inventory, &selected, Group::Host, false).unwrap();
        assert_eq!(checks[1].1, Action::TypeCheck);
        assert_eq!(
            message(select_checks(&inventory, &selected, Group::Host, true)),
            "case `manual` requires a manual launch. It needs two arguments. Omit `--run-environment-required` to \
             perform the regular check",
        );
    }

    #[test]
    fn test_select_recipes() {
        let cases = format!("{CASES}shown-in = [\"chapter.md\"]\n");
        let (_directory, repository) = repository(&[
            ("docs/examples/cases.toml", &cases),
            FILES[1],
            FILES[2],
            ("docs/src/SUMMARY.md", "[Chapter](chapter.md)\n"),
            ("docs/src/chapter.md", "# Chapter\n"),
        ]);
        let inventory = Inventory::load(&repository).unwrap();
        let published = ["chapter.md".to_string()];
        let recipes = select_recipes(&inventory, &[], Group::Host, &published).unwrap();
        assert_eq!(recipes.len(), 1);
        assert_eq!(recipes[0].identifier(), "output-file");
        assert_eq!(
            message(select_recipes(&inventory, &[], Group::Host, &[])),
            "no selected `run` case of group `host` is shown in a published chapter, so nothing was installed",
        );

        // A README-only program cannot be installed even when the same selection names a published recipe.
        let selected = ["output-file".to_string(), "program".to_string()];
        assert_eq!(
            message(select_recipes(&inventory, &selected, Group::Host, &published)),
            "case `program` cannot be installed because `check install` requires a `run` case with dependency entries \
             in a published chapter",
        );
        assert_eq!(
            message(select_recipes(&inventory, &["output-file".to_string()], Group::XlaCpu, &published)),
            "case `output-file` belongs to group `host` and cannot be selected for `xla-cpu`",
        );
    }

    #[test]
    fn test_materialize() {
        let (_directory, repository) = repository(&FILES);
        let inventory = Inventory::load(&repository).unwrap();
        let [program, library, _] = inventory.cases() else { panic!("expected three cases") };
        let workspace = metadata(vec![package("ryft", json!({}), json!([]))]);
        let work = tempdir().unwrap();
        let project = materialize(&inventory, program, Source::Checkout(&workspace), work.path()).unwrap();
        assert_eq!(project, work.path().join("program"));
        assert_eq!(
            std::fs::read_to_string(project.join("Cargo.toml")).unwrap(),
            "[package]\nname = \"program\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
             # An empty workspace table keeps Cargo from attaching this project to a workspace above it.\n\
             [workspace]\n\n\
             [dependencies.ryft]\npath = \"/repository/ryft\"\ndefault-features = false\n",
        );
        assert_eq!(std::fs::read_to_string(project.join("src").join("main.rs")).unwrap(), "fn main() {}\n");

        // A library has no caller in its own project, so its manifest allows dead code.
        let project = materialize(&inventory, library, Source::Checkout(&workspace), work.path()).unwrap();
        assert_eq!(
            std::fs::read_to_string(project.join("Cargo.toml")).unwrap(),
            "[package]\nname = \"library\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
             # An empty workspace table keeps Cargo from attaching this project to a workspace above it.\n\
             [workspace]\n\n\
             [dependencies.ryft]\npath = \"/repository/ryft\"\ndefault-features = false\n\n\
             # A library has no caller in its own project. The reader calls its functions from their own code.\n\
             [lints.rust]\ndead_code = \"allow\"\n",
        );
        assert_eq!(std::fs::read_to_string(project.join("src").join("lib.rs")).unwrap(), "pub fn one() {}\n");

        // A dependency that is not a workspace package fails.
        assert!(matches!(
            materialize(&inventory, program, Source::Checkout(&metadata(Vec::new())), work.path()),
            Err(Error::Check { message }) if message == "case `program`: `ryft` is not a workspace package",
        ));
    }

    #[test]
    fn test_materialize_checkout_paths() {
        let (_directory, repository) = repository(&FILES);
        let inventory = Inventory::load(&repository).unwrap();
        let program = &inventory.cases()[0];
        let work = tempdir().unwrap();

        // Parse the generated TOML to check that both Windows separators and quotes survive verbatim.
        for directory in [r"C:\Users\O'Brien\ryft\crates\ryft", r#"/work/"guide"/crates/ryft"#] {
            let mut record = package("ryft", json!({}), json!([]));
            record["manifest_path"] = json!(Path::new(directory).join("Cargo.toml"));
            let workspace = metadata(vec![record]);
            let project = materialize(&inventory, program, Source::Checkout(&workspace), work.path()).unwrap();
            let manifest = std::fs::read_to_string(project.join("Cargo.toml")).unwrap();
            let manifest = toml::from_str::<toml::Table>(&manifest).unwrap();
            assert_eq!(manifest["dependencies"]["ryft"]["path"].as_str(), Some(directory));
        }
    }

    #[test]
    fn test_materialize_revision() {
        let (_directory, repository) = repository(&FILES);
        let inventory = Inventory::load(&repository).unwrap();
        let program = &inventory.cases()[0];
        let edition = Edition::Development { commit: COMMIT.to_string(), dirty: false };
        let work = tempdir().unwrap();
        let source = Source::Displayed { edition: &edition, registry: None };
        let project = materialize(&inventory, program, source, work.path()).unwrap();
        assert_eq!(project, work.path().join("program"));
        assert!(!project.join(".cargo").exists());

        // The manifest carries the displayed entries verbatim, and no path or patch that would override them.
        let manifest = std::fs::read_to_string(project.join("Cargo.toml")).unwrap();
        let displayed = inventory.displayed_dependency_entries(program, &edition).unwrap();
        assert_eq!(
            displayed,
            "[dependencies.ryft]\ngit = \"https://github.com/eaplatanios/ryft\"\n\
             rev = \"0123456789abcdef0123456789abcdef01234567\"\ndefault-features = false\n",
        );
        assert_eq!(
            manifest,
            format!(
                "[package]\nname = \"program\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
                 # An empty workspace table keeps Cargo from attaching this project to a workspace above it.\n\
                 [workspace]\n\n{displayed}",
            ),
        );
        assert!(!manifest.contains("path =") && !manifest.contains("[patch"));
        assert_eq!(std::fs::read_to_string(project.join("src").join("main.rs")).unwrap(), "fn main() {}\n");
    }

    #[test]
    fn test_materialize_registry() {
        let (_directory, repository) = repository(&FILES);
        let inventory = Inventory::load(&repository).unwrap();
        let program = &inventory.cases()[0];
        let edition = Edition::Release(release(true));
        let work = tempdir().unwrap();
        let registry = Path::new("/work/api/docs-rs/registry");
        let source = Source::Displayed { edition: &edition, registry: Some(registry) };
        let project = materialize(&inventory, program, source, work.path()).unwrap();

        // The project names the released version, and its configuration replaces crates.io with the registry.
        let manifest = std::fs::read_to_string(project.join("Cargo.toml")).unwrap();
        assert!(manifest.ends_with("[dependencies.ryft]\nversion = \"0.0.4\"\ndefault-features = false\n"));
        let configuration = std::fs::read_to_string(project.join(".cargo").join("config.toml")).unwrap();
        let configuration = toml::from_str::<toml::Table>(&configuration).unwrap();
        assert_eq!(configuration["source"]["crates-io"]["replace-with"].as_str(), Some("ryft-docs-staged"));
        assert_eq!(
            configuration["source"]["ryft-docs-staged"]["directory"].as_str(),
            Some("/work/api/docs-rs/registry"),
        );
    }

    #[test]
    fn test_materialize_crates_io() {
        let (_directory, repository) = repository(&FILES);
        let inventory = Inventory::load(&repository).unwrap();
        let program = &inventory.cases()[0];
        let edition = Edition::Release(release(false));
        let work = tempdir().unwrap();
        let source = Source::Displayed { edition: &edition, registry: None };
        let project = materialize(&inventory, program, source, work.path()).unwrap();

        // The project names the released version and resolves it from crates.io, with no source replacement.
        let manifest = std::fs::read_to_string(project.join("Cargo.toml")).unwrap();
        assert!(manifest.ends_with("[dependencies.ryft]\nversion = \"0.0.4\"\ndefault-features = false\n"));
        assert!(!project.join(".cargo").exists());
    }

    #[test]
    fn test_package_origin() {
        let development = Edition::Development { commit: COMMIT.to_string(), dirty: false };
        let release = Edition::Release(release(false));
        let registry = Path::new("/work/api/docs-rs/registry");
        assert_eq!(package_origin(None, &development, COMMIT), format!("commit {COMMIT}"));
        assert_eq!(package_origin(None, &release, COMMIT), "crates.io at the released versions");
        assert_eq!(
            package_origin(Some(registry), &release, COMMIT),
            "the staged registry `/work/api/docs-rs/registry` at the workspace versions",
        );
    }

    #[test]
    fn test_validate_registry() {
        let registry = tempdir().unwrap();
        for stem in ["ryft-0.0.4", "ryft-optimizers-0.0.2"] {
            std::fs::create_dir_all(registry.path().join(stem)).unwrap();
            std::fs::write(registry.path().join(stem).join("Cargo.toml"), "").unwrap();
        }
        validate_registry(registry.path(), &release(true)).unwrap();

        std::fs::remove_dir_all(registry.path().join("ryft-optimizers-0.0.2")).unwrap();
        assert_eq!(
            message(validate_registry(registry.path(), &release(true))),
            format!(
                "the staged registry `{}` does not hold ryft-optimizers-0.0.2, so stage it with `ryft-docs check api \
                 --docs-rs` first",
                registry.path().display(),
            ),
        );
    }

    #[test]
    fn test_registry_problems() {
        let release = release(true);
        let tree = "program v0.0.0 (/work/install/program)\nryft v0.0.4\nryft-optimizers v0.0.2 (*)\n\
                    serde v1.0.230\nryft-optimizers v0.0.2\n";
        assert_eq!(registry_problems(tree, &release), Vec::<String>::new());

        let tree = "program v0.0.0 (/work/install/program)\nryft v0.0.4 (/repository/crates/ryft)\n\
                    ryft-optimizers v0.0.1\nryft-optimizers v0.0.1\n\
                    ryft-docs v0.0.1 (https://github.com/eaplatanios/ryft?rev=0123#0123)\n";
        assert_eq!(
            registry_problems(tree, &release),
            [
                "`ryft v0.0.4 (/repository/crates/ryft)` comes from (/repository/crates/ryft)",
                "`ryft-optimizers v0.0.1` has the version v0.0.1, and the release has v0.0.2",
                "`ryft-docs v0.0.1 (https://github.com/eaplatanios/ryft?rev=0123#0123)` is not a publishable package \
                 of the release",
            ],
        );
    }

    #[test]
    fn test_source_file() {
        let (_directory, repository) = repository(&FILES);
        let inventory = Inventory::load(&repository).unwrap();
        assert_eq!(source_file(&inventory.cases()[0]), "main.rs");
        assert_eq!(source_file(&inventory.cases()[1]), "lib.rs");
    }

    #[test]
    fn test_workspace_target() {
        let work = Path::new("/work");
        assert_eq!(workspace_target(work, Group::Host), PathBuf::from("/work/target/workspace-host"));
        assert_eq!(workspace_target(work, Group::XlaCpu), PathBuf::from("/work/target/workspace-xla-cpu"));
    }

    // `validate_format` and `validate_case` run `rustfmt` and `cargo` with the repository toolchain, so `check host`
    // covers them instead of a unit test.

    #[test]
    fn test_write_environment_output() {
        let mut output = Vec::new();
        let mut errors = Vec::new();
        write_environment_output("bundle", "squares\n", "median\nbest", &mut output, &mut errors).unwrap();
        assert_eq!(String::from_utf8(output).unwrap(), "  --  bundle stdout:\n        squares\n");
        assert_eq!(String::from_utf8(errors).unwrap(), "  --  bundle stderr:\n        median\n        best\n");

        // A program can report timings without printing a result on standard output.
        let mut output = Vec::new();
        let mut errors = Vec::new();
        write_environment_output("timing", "", "elapsed\n", &mut output, &mut errors).unwrap();
        assert!(output.is_empty());
        assert_eq!(String::from_utf8(errors).unwrap(), "  --  timing stderr:\n        elapsed\n");
    }

    #[test]
    fn test_validate_output() {
        let (_directory, repository) = repository(&FILES);
        let inventory = Inventory::load(&repository).unwrap();
        let [program, library, output_file] = inventory.cases() else { panic!("expected three cases") };

        // Line endings and final newlines may differ. Anything else fails and names the stated text.
        validate_output(&repository, program, "Kernel: add_one\r\n").unwrap();
        assert!(matches!(
            validate_output(&repository, program, "Kernel: add_two\n"),
            Err(Error::Check { message }) if message == "case `program`: output differs from \
                `expected-output-text`.\n--- expected\nKernel: add_one\n--- actual\nKernel: add_two\n",
        ));

        // An expected-output file may have other line endings than the program prints.
        validate_output(&repository, output_file, "Kernel: add_one\n").unwrap();
        assert!(matches!(
            validate_output(&repository, output_file, "Kernel: add_two\n"),
            Err(Error::Check { message }) if message == "case `output-file`: output differs from \
                `docs/examples/output.txt`.\n--- expected\nKernel: add_one\n--- actual\nKernel: add_two\n",
        ));

        // A case that only type-checks has no output to compare.
        validate_output(&repository, library, "anything").unwrap();
    }

    #[test]
    fn test_diagnostics() {
        let stderr = format!("   Compiling case v0.0.0\n{MISSING_IMPORT}{MISMATCHED_TYPES}");
        assert_eq!(
            diagnostics(&stderr),
            [MISSING_IMPORT.lines().collect::<Vec<_>>(), MISMATCHED_TYPES.lines().collect::<Vec<_>>(),],
        );
        assert_eq!(diagnostics("   Compiling case v0.0.0\n"), Vec::<Vec<&str>>::new());
    }

    #[test]
    fn test_program_diagnostics() {
        let dependency = "warning: unused import\n --> /checkout/crates/ryft-core/src/lib.rs:3:5\n";
        assert_eq!(program_diagnostics(&format!("{MISSING_IMPORT}{SUMMARY}"), "main.rs"), [MISSING_IMPORT.trim_end()]);
        assert_eq!(program_diagnostics(dependency, "main.rs"), Vec::<String>::new());
        assert_eq!(program_diagnostics(MISSING_IMPORT, "lib.rs"), Vec::<String>::new());
    }

    #[test]
    fn test_program_diagnostics_dead_code() {
        // rustc names the `dead_code` lint on its first warning only, so both warnings are reported here, and a library
        // allows the lint in its manifest instead.
        let type_alias = "warning: type alias `Pair` is never used\n --> src/lib.rs:3:6\n  |\n\
                          3 | type Pair = (u32, u32);\n  |      ^^^^\n  |\n\
                          = note: `#[warn(dead_code)]` (part of `#[warn(unused)]`) on by default";
        let function = "warning: function `add` is never used\n --> src/lib.rs:5:4\n  |\n5 | fn add() {}\n  |    ^^^";
        assert_eq!(program_diagnostics(&format!("{type_alias}\n{function}\n"), "lib.rs"), [type_alias, function]);
    }

    #[test]
    fn test_native_packages() {
        let tree = "xor v0.0.0 (/work/xor)\nryft v0.0.4 (/checkout/crates/ryft)\nryft-xla v0.0.2 (/c)\n\
                    ryft-xla-sys v0.0.4 (/c)\nryft-xla-sys v0.0.4 (/c)\nserde v1.0.230\n";
        assert_eq!(native_packages(tree), ["ryft-xla-sys", "ryft-xla"]);
        assert_eq!(native_packages("ryft v0.0.4\nryft-core v0.0.4\n"), Vec::<&str>::new());
    }

    #[test]
    fn test_validate_expected_failure() {
        // The only error is the expected one.
        validate_expected_failure("case", 101, &format!("{MISMATCHED_TYPES}{SUMMARY}"), "E0308").unwrap();

        // Text from the body of the diagnostic counts as well as its headline.
        validate_expected_failure("case", 101, MISMATCHED_TYPES, "expected `u32`, found `f32`").unwrap();

        // A runtime failure carries the error in the program's output.
        let panic = "thread 'main' panicked at src/main.rs:3:5:\nshape mismatch: [2] and [3]\n\
                     error: process didn't exit successfully: `target/debug/case` (exit status: 101)\n";
        validate_expected_failure("case", 101, panic, "shape mismatch").unwrap();
    }

    #[test]
    fn test_validate_expected_failure_unrelated() {
        // An unrelated missing import fails the check even when the expected error is also present.
        let both = format!("{MISSING_IMPORT}{MISMATCHED_TYPES}{SUMMARY}");
        let unrelated = format!(
            "case `case`: the compiler reported an error that does not contain `E0308`, so the example fails for \
             another reason:\n{}",
            MISSING_IMPORT.trim_end(),
        );
        assert!(matches!(
            validate_expected_failure("case", 101, &both, "E0308"),
            Err(Error::Check { message }) if message == unrelated,
        ));

        // The expected diagnostic does not match.
        assert!(matches!(
            validate_expected_failure("case", 101, MISSING_IMPORT, "E0308"),
            Err(Error::Check { message }) if message == unrelated,
        ));

        // A runtime failure with other output does not match.
        let panic = "thread 'main' panicked at src/main.rs:3:5:\nindex out of bounds\n";
        let missing = format!("case `case`: the program failed without `shape mismatch` in its error output:\n{panic}");
        assert!(matches!(
            validate_expected_failure("case", 101, panic, "shape mismatch"),
            Err(Error::Check { message }) if message == missing,
        ));

        // Success is never the expected failure.
        assert!(matches!(
            validate_expected_failure("case", 0, "", "E0308"),
            Err(Error::Check { message })
                if message == "case `case`: the program succeeded, and it must fail with `E0308`",
        ));
    }
}
