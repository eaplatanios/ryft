//! Running cases as downstream consumers, and the `check host`, `check xla-cpu`, `assemble` and `sync` commands.
//!
//! Each built case becomes a fresh binary project with an empty `[workspace]` and only the advertised dependencies,
//! pointed at this checkout by path. Cargo unifies features within one build, so only such a project shows that the
//! advertised entries suffice.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::inventory::{Case, Check, EXAMPLE_PACKAGE, Group, Inventory, example_required_features};
use crate::markdown::columns;
use crate::process::{Measurement, run, tail};
use crate::{Error, Options, Repository, remove_tree};

/// Packages that a reference consumer must never pull in, because they build or load the native XLA stack.
const NATIVE_PACKAGES: [&str; 4] = ["ryft-xla-sys", "ryft-xla", "ryft-mlir", "ryft-pjrt"];

/// The compiler diagnostics that summarize other errors and do not describe a defect of their own.
const SUMMARY_DIAGNOSTICS: [&str; 3] =
    ["error: could not compile", "error: aborting due to", "error: process didn't exit successfully"];

/// The `--report` contents of `check host` and `check xla-cpu`.
#[derive(Serialize)]
struct GroupReport<'o> {
    group: &'o str,
    commands: Vec<Measurement>,
}

/// Runs `check host` or `check xla-cpu`: validates the inventory, then builds, runs and compares every selected case
/// of `group` and runs the group's doctests.
pub(crate) fn check_group(repository: &Repository, options: &Options, group: Group) -> Result<(), Error> {
    let inventory = Inventory::load(repository)?;
    validate_inventory(repository, options, &inventory)?;
    let work = options.work_directory(repository)?;
    let mut measurements = Vec::new();
    for case in inventory.select(options.cases())? {
        if case.group() != Some(group) {
            continue;
        }
        match case.check() {
            Check::EnvironmentRequired { environment, type_check: false } => {
                println!("  --  {} untested: needs {environment} (not built)", case.id());
            }
            Check::Excerpt { .. } | Check::Pending { .. } => {}
            _ if case.example_target().is_some() => check_example(repository, options, case, &work, &mut measurements)?,
            _ => check_consumer(repository, options, &inventory, case, &work, &mut measurements)?,
        }
    }

    // Doctests are package checks and not cases, so selecting a case skips them.
    if options.cases().is_empty() {
        for doctest in inventory.doctests().iter().filter(|doctest| doctest.belongs_to(group)) {
            if !repository.packages()?.contains_key(doctest.package()) {
                return Err(Error::check(format!("doctests: `{}` is not a workspace package", doctest.package())));
            }
            let mut command = Command::new("cargo");
            command.args(["test", "--doc", "--locked", "-p", doctest.package()]).current_dir(repository.root());
            if !doctest.default_features() {
                command.arg("--no-default-features");
            }
            if !doctest.features().is_empty() {
                command.args(["--features", &doctest.features().join(",")]);
            }
            repository.toolchain_environment(&mut command)?;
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
    options.write_report(&GroupReport { group: group.name(), commands: measurements })
}

/// Writes the consumer project of every selected case that has a dependency set, without building it.
pub(crate) fn assemble(repository: &Repository, options: &Options) -> Result<(), Error> {
    let inventory = Inventory::load(repository)?;
    let work = options.work_directory(repository)?;
    for case in inventory.select(options.cases())? {
        if case.dependencies().is_some() {
            let project = materialize(repository, &inventory, case, &work)?;
            println!("  ok  {} -> {}", case.id(), project.display());
        }
    }
    Ok(())
}

/// Rewrites every static README copy that differs from its assembled program. This is the only command that changes
/// tracked files.
pub(crate) fn sync(repository: &Repository) -> Result<(), Error> {
    let inventory = Inventory::load(repository)?;
    let rewritten = inventory.synchronize_copies(repository)?;
    for path in &rewritten {
        println!("  ok  rewrote {path}");
    }
    if rewritten.is_empty() {
        println!("  ok  every README copy matches its assembled program");
    }
    Ok(())
}

/// Runs the validations of the inventory that need no build: include directives, region use, README coverage and
/// copies, owners, example targets when they are required, and pending cases.
fn validate_inventory(repository: &Repository, options: &Options, inventory: &Inventory) -> Result<(), Error> {
    inventory.validate_includes(repository)?;
    inventory.validate_region_use(repository)?;
    inventory.validate_readmes(repository)?;
    inventory.validate_copies(repository)?;
    inventory.validate_owners(repository.packages()?)?;
    if inventory.require_example_targets() {
        inventory.validate_example_targets(repository.metadata()?)?;
    }
    for case in inventory.cases() {
        if let Check::Excerpt { of } = case.check() {
            println!("  ok  {} (excerpt of {of})", case.id());
        }
    }

    // The counts cover every group, so that a reader sees how much of the inventory each kind of check establishes.
    let mut counts = BTreeMap::new();
    for case in inventory.cases() {
        *counts.entry(case.check().name()).or_insert(0) += 1;
    }
    let counts = counts.into_iter().map(|(check, count)| format!("{count} {check}")).collect::<Vec<_>>();
    println!("  --  {} cases by check: {}", inventory.cases().len(), counts.join(", "));
    let pending = inventory.pending();
    if !pending.is_empty() {
        let identifiers = pending.iter().map(|case| case.id()).collect::<Vec<_>>().join(", ");
        if options.reject_pending() {
            return Err(Error::check(format!(
                "{} cases are pending and must be checked: {}",
                pending.len(),
                identifiers,
            )));
        }
        println!("  --  {} cases are pending: {}", pending.len(), identifiers);
    }

    Ok(())
}

/// Writes a fresh binary project for `case` and returns its directory.
fn materialize(repository: &Repository, inventory: &Inventory, case: &Case, work: &Path) -> Result<PathBuf, Error> {
    let project = work.join("consumers").join(case.id());
    remove_tree(&project)?;
    std::fs::create_dir_all(project.join("src")).map_err(Error::io(&project))?;
    let packages = repository.packages()?;
    let dependencies = inventory.dependency_entries(case, |package| match packages.get(package) {
        Some(directory) => Ok(vec![format!("path = \"{}\"", directory.display())]),
        None => Err(Error::check(format!("case `{}`: `{package}` is not a workspace package", case.id()))),
    })?;
    let manifest = format!(
        "[package]\nname = \"{}\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
         # An empty workspace table keeps Cargo from attaching this project to a workspace above it.\n[workspace]\n\n\
         {dependencies}",
        case.id(),
    );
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

/// Checks a program against the workspace rustfmt settings at the width of the case's code blocks.
fn validate_format(repository: &Repository, case: &Case, project: &Path) -> Result<(), Error> {
    let width = case.code_width();
    let mut command = Command::new("rustfmt");
    command
        .args(["--check", "--edition", "2024", "--config-path"])
        .arg(repository.root().join("rustfmt.toml"));
    let settings = format!("max_width={width},chain_width={width}");
    if width != crate::inventory::WORKSPACE_CODE_WIDTH {
        command.args(["--config", &settings]);
    }
    command.arg(project.join("src").join(source_file(case)));
    repository.toolchain_environment(&mut command)?;
    let (code, stdout, stderr) = run(&mut command, std::time::Duration::from_secs(600), None)?;
    if let Some(reason) = case.rustfmt_exemption() {
        if code == 0 {
            return Err(Error::check(format!(
                "case `{}`: the program is formatted now, so remove its `rustfmt-exemption`",
                case.id(),
            )));
        }
        println!("  --  {} is not checked with rustfmt: {reason}", case.id());
    } else if code != 0 {
        return Err(Error::check(format!(
            "case `{}`: the assembled program is not formatted with the workspace settings at {width} columns. Format \
             its sources with `--config {settings}`:\n{stdout}{stderr}",
            case.id(),
        )));
    }

    // rustfmt leaves comments and string literals as they are, so their width is checked here.
    for (number, line) in case.program().split('\n').enumerate() {
        if columns(line) > width {
            return Err(Error::check(format!(
                "case `{}`: line {} has {} columns and the limit is {width}:\n{line}",
                case.id(),
                number + 1,
                columns(line),
            )));
        }
    }
    Ok(())
}

/// Builds one case as a downstream consumer and checks its result as its check requires.
fn check_consumer(
    repository: &Repository,
    options: &Options,
    inventory: &Inventory,
    case: &Case,
    work: &Path,
    measurements: &mut Vec<Measurement>,
) -> Result<(), Error> {
    let identifier = case.id();
    let group = case.group().unwrap();
    let project = materialize(repository, inventory, case, work)?;
    validate_format(repository, case, &project)?;

    // Cases in one group share compiled dependencies. The two groups have different native inputs.
    let target = work.join("target").join(group.name());
    let mut cargo = |arguments: &[&str], label: &str| -> Result<(i32, String, String), Error> {
        let mut command = Command::new("cargo");
        command.args(arguments).current_dir(&project).env("CARGO_TARGET_DIR", &target);
        repository.toolchain_environment(&mut command)?;
        run(&mut command, options.timeout(), Some((&mut *measurements, &format!("{identifier}: {label}"))))
    };

    let (code, _, stderr) = cargo(&["generate-lockfile"], "resolve")?;
    if code != 0 {
        return Err(Error::check(format!("case `{identifier}`: dependency resolution failed:\n{stderr}")));
    }
    let (code, tree, stderr) = cargo(&["tree", "--locked", "--edges", "normal,build", "--prefix", "none"], "tree")?;
    if code != 0 {
        return Err(Error::check(format!("case `{identifier}`: `cargo tree` failed:\n{stderr}")));
    }
    if group == Group::Host {
        let native = native_packages(&tree);
        if !native.is_empty() {
            return Err(Error::check(format!(
                "case `{identifier}`: a reference example must not depend on {}. Check the features of dependency set \
                 `{}`.",
                native.join(", "),
                case.dependencies().unwrap(),
            )));
        }
    }

    let action = if matches!(case.check(), Check::Run | Check::ExpectedFailure { .. }) { "run" } else { "check" };
    let (code, stdout, stderr) = cargo(&[action, "--locked", "--quiet"], action)?;
    if let Check::ExpectedFailure { expected_error, passes_with } = case.check() {
        match_expected_failure(code, &stderr, expected_error)
            .map_err(|message| Error::check(format!("case `{identifier}`: {message}")))?;
        println!("  ok  {identifier} (fails as expected with `{expected_error}`, passes with `{passes_with}`)");
        return Ok(());
    }
    if code != 0 {
        return Err(Error::check(format!(
            "case `{identifier}`: `cargo {action}` failed with exit code {code}:\n{}",
            tail(&stderr),
        )));
    }
    let diagnostics = program_diagnostics(&stderr, source_file(case), case.library());
    if !diagnostics.is_empty() {
        return Err(Error::check(format!(
            "case `{}`: the compiler reported a diagnostic in the example itself:\n{}",
            identifier,
            diagnostics.join("\n"),
        )));
    }
    validate_output(repository, case, &stdout)?;
    match case.check() {
        Check::EnvironmentRequired { environment, .. } => {
            println!("  --  {identifier} untested: needs {environment} (type-checked)");
        }
        _ => println!("  ok  {identifier} ({action})"),
    }
    Ok(())
}

/// Requires that a `run` case printed the text that its `expected-output` file or `expected-output-text` states.
fn validate_output(repository: &Repository, case: &Case, stdout: &str) -> Result<(), Error> {
    if !matches!(case.check(), Check::Run) {
        return Ok(());
    }
    let (expected, source) = match (case.expected_output(), case.expected_output_text()) {
        (Some(output), _) => {
            let path = repository.examples().join(output);
            (std::fs::read_to_string(&path).map_err(Error::io(&path))?, format!("docs/examples/{output}"))
        }
        (None, Some(text)) => (text.to_string(), "`expected-output-text`".to_string()),
        (None, None) => return Ok(()),
    };
    if stdout.replace("\r\n", "\n").trim_end_matches('\n') != expected.trim_end_matches('\n') {
        return Err(Error::check(format!(
            "case `{}`: output differs from {source}.\n--- expected\n{expected}\n--- actual\n{stdout}",
            case.id(),
        )));
    }
    Ok(())
}

/// Builds one `[[example]]` target of `ryft` in the workspace and checks its result as its check requires.
///
/// The target builds with the default features of `ryft` disabled and its required features enabled, as the commands
/// in the READMEs run it, so that a `host` target shows that it needs no native code. The workspace lockfile applies,
/// and the target directory lies under the work directory.
fn check_example(
    repository: &Repository,
    options: &Options,
    case: &Case,
    work: &Path,
    measurements: &mut Vec<Measurement>,
) -> Result<(), Error> {
    let identifier = case.id();
    let group = case.group().unwrap();
    let example = case.example_target().unwrap();
    let features = example_required_features(repository.metadata()?, example)?.join(",");
    let mut selection = vec!["--locked", "-p", EXAMPLE_PACKAGE, "--no-default-features"];
    if !features.is_empty() {
        selection.extend(["--features", &features]);
    }
    let target = workspace_target(work, group);
    let mut cargo = |arguments: &[&str], label: &str| -> Result<(i32, String, String), Error> {
        let mut command = Command::new("cargo");
        command.args(arguments).current_dir(repository.root()).env("CARGO_TARGET_DIR", &target);
        repository.toolchain_environment(&mut command)?;
        run(&mut command, options.timeout(), Some((&mut *measurements, &format!("{identifier}: {label}"))))
    };

    // Building an example also builds the package's development dependencies, so the graph includes them.
    if group == Group::Host {
        let arguments = [&["tree"], selection.as_slice(), &["--edges", "normal,build,dev", "--prefix", "none"]];
        let (code, tree, stderr) = cargo(&arguments.concat(), "tree")?;
        if code != 0 {
            return Err(Error::check(format!("case `{identifier}`: `cargo tree` failed:\n{stderr}")));
        }
        let native = native_packages(&tree);
        if !native.is_empty() {
            return Err(Error::check(format!(
                "case `{identifier}`: a `host` example target must not depend on {}, so it belongs to group `xla-cpu`",
                native.join(", "),
            )));
        }
    }

    let action = if matches!(case.check(), Check::Run) { "run" } else { "check" };
    let arguments = [&[action], selection.as_slice(), &["--example", example, "--quiet"]];
    let (code, stdout, stderr) = cargo(&arguments.concat(), action)?;
    if code != 0 {
        return Err(Error::check(format!(
            "case `{identifier}`: `cargo {action} --example {example}` failed with exit code {code}:\n{}",
            tail(&stderr),
        )));
    }
    validate_output(repository, case, &stdout)?;
    match case.check() {
        Check::EnvironmentRequired { environment, .. } => {
            println!("  --  {identifier} untested: needs {environment} (type-checked example {example})");
        }
        _ => println!("  ok  {identifier} ({action} example {example})"),
    }
    Ok(())
}

/// Returns the compiler diagnostics in `stderr` that point into `src/<file>`, each with its following lines.
///
/// A library has no caller in its own project, so the `dead_code` warning about a private function is left out for
/// it. The reader calls that function from their own code.
fn program_diagnostics(stderr: &str, file: &str, library: bool) -> Vec<String> {
    let location = format!("--> src/{file}");
    let mut diagnostics: Vec<Vec<&str>> = Vec::new();
    for line in stderr.lines() {
        if line.starts_with("error") || line.starts_with("warning") {
            diagnostics.push(vec![line]);
        } else if let Some(diagnostic) = diagnostics.last_mut() {
            diagnostic.push(line);
        }
    }
    diagnostics
        .into_iter()
        .filter(|diagnostic| diagnostic.iter().any(|line| line.trim_start().starts_with(&location)))
        .filter(|diagnostic| !(library && diagnostic.iter().any(|line| line.contains("`#[warn(dead_code)]`"))))
        .map(|diagnostic| diagnostic.join("\n"))
        .collect()
}

/// Returns the native packages that the output of `cargo tree --prefix none` lists.
fn native_packages(tree: &str) -> Vec<&'static str> {
    let resolved = tree.lines().filter_map(|line| line.split_whitespace().next()).collect::<Vec<_>>();
    NATIVE_PACKAGES.into_iter().filter(|package| resolved.contains(package)).collect()
}

/// Checks that a command failed in the expected way.
///
/// When the compiler reported errors, every error must contain `expected`, so that an unrelated error such as a
/// missing import fails the check even when the expected error is also present. Otherwise the program ran and failed,
/// and its error output must contain `expected`.
fn match_expected_failure(code: i32, stderr: &str, expected: &str) -> Result<(), String> {
    if code == 0 {
        return Err(format!("the program succeeded, and it must fail with `{expected}`"));
    }

    // A diagnostic runs from its `error` or `warning` headline to the next headline.
    let mut diagnostics: Vec<Vec<&str>> = Vec::new();
    for line in stderr.lines() {
        if line.starts_with("error") || line.starts_with("warning") {
            diagnostics.push(vec![line]);
        } else if let Some(diagnostic) = diagnostics.last_mut() {
            diagnostic.push(line);
        }
    }
    let errors = diagnostics
        .iter()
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
            Err(format!("the program failed without `{expected}` in its error output:\n{}", tail(stderr)))
        };
    }
    match errors.iter().find(|diagnostic| !diagnostic.join("\n").contains(expected)) {
        Some(unrelated) => Err(format!(
            "the compiler reported an error that does not contain `{expected}`, so the example fails for another \
             reason:\n{}",
            unrelated.join("\n"),
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::inventory::tests::repository;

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

    #[test]
    fn test_match_expected_failure() {
        // The only error is the expected one.
        assert_eq!(match_expected_failure(101, &format!("{MISMATCHED_TYPES}{SUMMARY}"), "E0308"), Ok(()));

        // Text from the body of the diagnostic counts as well as its headline.
        assert_eq!(match_expected_failure(101, MISMATCHED_TYPES, "expected `u32`, found `f32`"), Ok(()));

        // A runtime failure carries the error in the program's output.
        let panic = "thread 'main' panicked at src/main.rs:3:5:\nshape mismatch: [2] and [3]\n\
                     error: process didn't exit successfully: `target/debug/case` (exit status: 101)\n";
        assert_eq!(match_expected_failure(101, panic, "shape mismatch"), Ok(()));
    }

    #[test]
    fn test_match_expected_failure_unrelated() {
        // An unrelated missing import fails the check even when the expected error is also present.
        let both = format!("{MISSING_IMPORT}{MISMATCHED_TYPES}{SUMMARY}");
        let message = match_expected_failure(101, &both, "E0308").unwrap_err();
        assert!(message.starts_with(
            "the compiler reported an error that does not contain `E0308`, so the example fails for another reason:\n\
             error[E0433]",
        ));

        // The expected diagnostic does not match.
        assert!(match_expected_failure(101, MISSING_IMPORT, "E0308").is_err());

        // A runtime failure with other output does not match.
        let panic = "thread 'main' panicked at src/main.rs:3:5:\nindex out of bounds\n";
        assert_eq!(
            match_expected_failure(101, panic, "shape mismatch"),
            Err(format!("the program failed without `shape mismatch` in its error output:\n{panic}")),
        );

        // Success is never the expected failure.
        assert_eq!(
            match_expected_failure(0, "", "E0308"),
            Err("the program succeeded, and it must fail with `E0308`".to_string()),
        );
    }

    #[test]
    fn test_native_packages() {
        let tree = "xor v0.0.0 (/work/xor)\nryft v0.0.4 (/checkout/crates/ryft)\nryft-xla v0.0.2 (/c)\n\
                    ryft-xla-sys v0.0.4 (/c)\nryft-xla-sys v0.0.4 (/c)\nserde v1.0.230\n";
        assert_eq!(native_packages(tree), ["ryft-xla-sys", "ryft-xla"]);
        assert_eq!(native_packages("ryft v0.0.4\nryft-core v0.0.4\n"), Vec::<&str>::new());
    }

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
";

    #[test]
    fn test_program_diagnostics() {
        let dead_code = "warning: function `add_vectors` is never used\n  --> src/lib.rs:16:11\n   |\n\
                         16 | unsafe fn add_vectors(\n\
                         = note: `#[warn(dead_code)]` (part of `#[warn(unused)]`) on by default\n";
        let dependency = "warning: unused import\n --> /checkout/crates/ryft-core/src/lib.rs:3:5\n";
        assert_eq!(
            program_diagnostics(&format!("{MISSING_IMPORT}{SUMMARY}"), "main.rs", false),
            [MISSING_IMPORT.trim_end()]
        );
        assert_eq!(program_diagnostics(dependency, "main.rs", false), Vec::<String>::new());

        // Only a library may leave a private function uncalled, because the reader calls it from their own code.
        assert_eq!(program_diagnostics(dead_code, "lib.rs", true), Vec::<String>::new());
        assert_eq!(program_diagnostics(dead_code, "lib.rs", false), [dead_code.trim_end()]);
        assert_eq!(program_diagnostics(MISSING_IMPORT, "lib.rs", true), Vec::<String>::new());
    }

    #[test]
    fn test_source_file() {
        let (_directory, repository) = repository(&[("docs/examples/cases.toml", CASES), ("README.md", README)]);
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

    #[test]
    fn test_validate_output() {
        let (_directory, repository) = repository(&[("docs/examples/cases.toml", CASES), ("README.md", README)]);
        let inventory = Inventory::load(&repository).unwrap();
        let [program, library] = inventory.cases() else { panic!("expected two cases") };

        // Line endings and final newlines may differ. Anything else fails and names the stated text.
        validate_output(&repository, program, "Kernel: add_one\r\n").unwrap();
        assert!(matches!(
            validate_output(&repository, program, "Kernel: add_two\n"),
            Err(Error::Check { message }) if message.starts_with("case `program`: output differs from \
                `expected-output-text`."),
        ));

        // A case that only type-checks has no output to compare.
        validate_output(&repository, library, "anything").unwrap();
    }
}
