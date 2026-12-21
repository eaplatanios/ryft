//! The case inventory in `docs/examples/cases.toml`, the source regions it names and the checks that need no build.
//!
//! A case identifies a program or excerpt and the check to perform. Its source can be a list of regions under
//! `docs/examples`, a Markdown block or a Cargo example target. Loading the inventory assembles the programs and
//! rejects duplicate identifiers, unknown keys, missing files and regions, ambiguous Markdown blocks and unreferenced
//! cases. Each command then runs the checks that need the chapters, the READMEs or Cargo metadata as appropriate.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;

use crate::markdown::{MarkdownDocument, includes, is_region_character, summary_chapters};
use crate::{Edition, Error, Metadata, Repository, files_under, first_difference, normalize, normalize_line_endings};

/// The workspace package whose `[[example]]` targets each need a case when `require-example-targets` is set.
pub(crate) const EXAMPLE_PACKAGE: &str = "ryft";

/// The width of programs that live in a README, which follows the workspace formatting.
pub(crate) const WORKSPACE_CODE_WIDTH: usize = 120;

/// The `owner` of a case that only the guide shows, which is the one owner that is not a workspace package.
const GUIDE_OWNER: &str = "guide";

/// The width of guide programs. The book shows 86 columns of code, and the rest leaves room for the copy button.
const GUIDE_CODE_WIDTH: usize = 80;

/// A group of cases that share compiled dependencies. The groups have different native inputs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    /// Cases that use the reference backend and must not pull in the native XLA stack.
    Host,

    /// Cases that enable the `xla` feature and run on the CPU.
    XlaCpu,
}

impl Group {
    /// Returns the group that `name` spells, if any.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "host" => Some(Self::Host),
            "xla-cpu" => Some(Self::XlaCpu),
            _ => None,
        }
    }

    /// Returns the name of this group as `cases.toml` spells it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::XlaCpu => "xla-cpu",
        }
    }
}

/// What a case's check establishes, with the keys that each kind of check needs.
// The variants spell the values of the `check` key, one of which is `check-only`.
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    /// The program runs, completes and passes its assertions.
    Run,

    /// The program type-checks in the advertised configuration.
    CheckOnly,

    /// The program fails with a diagnostic or error output that contains `expected_error`. The case `passes_with` is a
    /// valid neighbor that succeeds.
    ExpectedFailure { expected_error: String, passes_with: String },

    /// The program needs an `environment` such as a GPU or a dataset. A regular check type-checks it by default. A
    /// `manual` case needs a launch that the runner cannot reproduce even in that environment.
    EnvironmentRequired { environment: String, type_check: bool, manual: bool },

    /// The text occurs in the assembled program of the case `of`.
    Excerpt { of: String },

    /// The program has no check yet, for the stated `reason`.
    Pending { reason: String },
}

impl Check {
    /// Returns the name of this check as `cases.toml` spells it.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::CheckOnly => "check-only",
            Self::ExpectedFailure { .. } => "expected-failure",
            Self::EnvironmentRequired { .. } => "environment-required",
            Self::Excerpt { .. } => "excerpt",
            Self::Pending { .. } => "pending",
        }
    }

    /// Returns whether a case with this check is built, either as a consumer project or, for an example target, in the
    /// workspace.
    fn is_built(&self) -> bool {
        match self {
            Self::Run | Self::CheckOnly | Self::ExpectedFailure { .. } => true,
            Self::EnvironmentRequired { type_check, .. } => *type_check,
            Self::Excerpt { .. } | Self::Pending { .. } => false,
        }
    }
}

/// A `cargo test --doc` run for one package and feature profile.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) struct Doctest {
    package: String,
    #[serde(default)]
    features: Vec<String>,
    #[serde(default = "default_true")]
    default_features: bool,
    group: String,
}

impl Doctest {
    /// Returns the package whose doctests run.
    pub(crate) fn package(&self) -> &str {
        &self.package
    }

    /// Returns the features to enable.
    pub(crate) fn features(&self) -> &[String] {
        &self.features
    }

    /// Returns whether the package's default features stay enabled.
    pub(crate) fn default_features(&self) -> bool {
        self.default_features
    }

    /// Returns whether this run belongs to `group`.
    pub(crate) fn belongs_to(&self, group: Group) -> bool {
        self.group == group.name()
    }
}

/// One validated case with its assembled program.
#[derive(Debug)]
pub(crate) struct Case {
    identifier: String,
    owner: Option<String>,
    backend: Option<String>,
    source: ProgramSource,
    dependencies: Option<String>,
    group: Option<Group>,
    check: Check,
    expected_output: Option<String>,
    expected_output_text: Option<String>,
    library: bool,
    rustfmt_exemption: Option<String>,
    shown_in: Vec<String>,
    excerpted_in: Vec<String>,
    copies: Vec<MarkdownBlock>,
    program: String,
    excerpt: String,
}

impl Case {
    /// Validates one case record and assembles its program. `chapters` lists the chapters of `SUMMARY.md`, which are
    /// the only ones that the book checks.
    fn from_record(
        repository: &Repository,
        record: CaseRecord,
        dependency_sets: &BTreeMap<String, Vec<(String, DependencyOptions)>>,
        chapters: &[String],
    ) -> Result<Self, Error> {
        let identifier = record.identifier.ok_or_else(|| Error::check("case `<missing id>`: missing `id`"))?;
        let location = format!("case `{identifier}`");

        // The identifier names a Cargo package, a directory under the work directory and a generated file.
        let mut characters = identifier.chars();
        if !characters.next().is_some_and(|character| character.is_ascii_lowercase())
            || !characters
                .all(|character| character.is_ascii_lowercase() || character.is_ascii_digit() || character == '-')
        {
            return Err(Error::check(format!(
                "{location}: the identifier must start with a lowercase ASCII letter and hold only lowercase ASCII \
                 letters, digits and `-`, because it names a Cargo package and a directory",
            )));
        }
        if dependency_sets.values().flatten().any(|(package, _)| *package == identifier) {
            return Err(Error::check(format!(
                "{location}: the identifier is the name of a package in a dependency set, and a consumer package \
                 cannot depend on a package with its own name",
            )));
        }

        let Some(check_name) = record.check else {
            return Err(Error::check(format!("{location}: missing `check`")));
        };
        let check_specific = [
            ("expected-error", record.expected_error.is_some(), "expected-failure"),
            ("passes-with", record.passes_with.is_some(), "expected-failure"),
            ("environment", record.environment.is_some(), "environment-required"),
            ("type-check", record.type_check.is_some(), "environment-required"),
            ("manual", record.manual.is_some(), "environment-required"),
            ("of", record.of.is_some(), "excerpt"),
            ("reason", record.reason.is_some(), "pending"),
            ("expected-output", record.expected_output.is_some(), "run"),
            ("expected-output-text", record.expected_output_text.is_some(), "run"),
        ];
        for (key, present, owner) in check_specific {
            if present && check_name != owner {
                return Err(Error::check(format!("{location}: `{key}` applies only to `check = \"{owner}\"`")));
            }
        }

        // The text keys that a kind of check needs must say something, because each one explains the case to a reader.
        let required = [
            ("expected-error", &record.expected_error, "expected-failure"),
            ("passes-with", &record.passes_with, "expected-failure"),
            ("environment", &record.environment, "environment-required"),
            ("of", &record.of, "excerpt"),
            ("reason", &record.reason, "pending"),
        ];
        for (key, value, owner) in required {
            match value {
                _ if check_name != owner => {}
                None => return Err(Error::check(format!("{location}: `check = \"{check_name}\"` needs `{key}`"))),
                Some(text) if text.trim().is_empty() => {
                    return Err(Error::check(format!("{location}: `{key}` must not be empty")));
                }
                Some(_) => {}
            }
        }
        let check = match check_name.as_str() {
            "run" => Check::Run,
            "check-only" => Check::CheckOnly,
            "expected-failure" => Check::ExpectedFailure {
                expected_error: record.expected_error.unwrap(),
                passes_with: record.passes_with.unwrap(),
            },
            "environment-required" => Check::EnvironmentRequired {
                environment: record.environment.unwrap(),
                type_check: record.type_check.unwrap_or(true),
                manual: record.manual.unwrap_or(false),
            },
            "excerpt" => Check::Excerpt { of: record.of.unwrap() },
            "pending" => Check::Pending { reason: record.reason.unwrap() },
            _ => {
                return Err(Error::check(format!(
                    "{location}: `check` must be `run`, `check-only`, `expected-failure`, `environment-required`, \
                     `excerpt` or `pending`",
                )));
            }
        };
        if record.expected_output.is_some() && record.expected_output_text.is_some() {
            return Err(Error::check(format!(
                "{location}: has both `expected-output` and `expected-output-text`, and may have one of them",
            )));
        }
        let library = record.library;
        if library && !matches!(check, Check::CheckOnly | Check::EnvironmentRequired { .. }) {
            return Err(Error::check(format!(
                "{location}: `library` applies only to `check = \"check-only\"` and `check = \"environment-required\"`",
            )));
        }
        if let Some(backend) = &record.backend
            && !matches!(backend.as_str(), "reference" | "xla")
        {
            return Err(Error::check(format!("{location}: `backend` must be `reference` or `xla`")));
        }

        // A case takes its program from exactly one place. A guide snippet that also named an example target would
        // count as covering that target without building it.
        let source = match (record.sources, record.markdown, record.example) {
            (Some(sources), None, None) => ProgramSource::Regions(sources),
            (None, Some(block), None) => ProgramSource::Markdown(block),
            (None, None, Some(target)) => ProgramSource::Example(target),
            (None, None, None) => {
                return Err(Error::check(format!("{location}: missing `sources`, `markdown` or `example`")));
            }
            _ => {
                return Err(Error::check(format!(
                    "{location}: has more than one of `sources`, `markdown` and `example`, and needs one of them",
                )));
            }
        };

        // An example target builds with the manifest of its package, so it takes a group but no dependency set.
        let target = matches!(source, ProgramSource::Example(_));
        if target && record.dependencies.is_some() {
            return Err(Error::check(format!(
                "{location}: `dependencies` does not apply to an example target, which builds with the manifest of \
                 `{EXAMPLE_PACKAGE}`",
            )));
        }
        if target && library {
            return Err(Error::check(format!("{location}: `library` does not apply to an example target")));
        }
        if target && matches!(check, Check::ExpectedFailure { .. }) {
            return Err(Error::check(format!("{location}: an example target cannot be an expected failure")));
        }

        // A built case needs dependencies and a group. An excerpt or a pending case may name them for later.
        let builds = !matches!(check, Check::Excerpt { .. } | Check::Pending { .. });
        if builds && !target && record.dependencies.is_none() {
            return Err(Error::check(format!("{location}: missing `dependencies`")));
        }
        if builds && record.group.is_none() {
            return Err(Error::check(format!("{location}: missing `group`")));
        }
        if let Some(set) = &record.dependencies
            && !dependency_sets.contains_key(set)
        {
            return Err(Error::check(format!("{location}: unknown dependency set `{set}`")));
        }
        let group = match record.group.as_deref() {
            None => None,
            Some(name) => match Group::from_name(name) {
                Some(group) => Some(group),
                None => return Err(Error::check(format!("{location}: `group` must be `host` or `xla-cpu`"))),
            },
        };

        for chapter in record.shown_in.iter().chain(&record.excerpted_in) {
            if !chapters.contains(chapter) {
                return Err(Error::check(format!(
                    "{location}: `{chapter}` is not a chapter that `docs/src/SUMMARY.md` lists, so the book never \
                     checks it",
                )));
            }
        }
        if let Some(output) = &record.expected_output
            && !repository.examples().join(output).is_file()
        {
            return Err(Error::check(format!("{location}: expected output `{output}` does not exist")));
        }

        let (program, excerpt) = match &source {
            ProgramSource::Regions(sources) => {
                if sources.is_empty() {
                    return Err(Error::check(format!("{location}: `sources` is empty")));
                }
                let program = concatenate_regions(sources, |source| region(repository, source, &location))?;
                let excerpt = region(repository, sources.last().unwrap(), &location)?;
                (program, excerpt)
            }
            ProgramSource::Markdown(block) => {
                let (document, index) = block.read(repository, &location)?;
                let text = document.blocks()[index].text().trim_end_matches('\n');
                (format!("{text}\n"), text.to_string())
            }
            ProgramSource::Example(target) => {
                let program = example_source(repository, target, &location)?;
                let excerpt = program.trim_end_matches('\n').to_string();
                (program, excerpt)
            }
        };

        // A library is assembled as `src/lib.rs` and has no `main`. An example target may keep `main` in a module.
        if builds && !target {
            let mains = program.lines().filter(|line| declares_main(line)).count();
            if library && mains != 0 {
                return Err(Error::check(format!(
                    "{location}: the library has {mains} `main` functions and needs none"
                )));
            }
            if !library && mains != 1 {
                return Err(Error::check(format!(
                    "{location}: the assembled program has {mains} `main` functions and needs exactly one",
                )));
            }
        }
        for copy in &record.copies {
            copy.read(repository, &location)?;
        }

        // Only a README program may differ from rustfmt, because its text lives in a README that the check reports
        // instead of rewriting. A guide program is formatted at its source.
        if let Some(reason) = &record.rustfmt_exemption {
            if !matches!(source, ProgramSource::Markdown(_)) {
                return Err(Error::check(format!(
                    "{location}: `rustfmt-exemption` applies only to a `markdown` program"
                )));
            }
            if reason.trim().is_empty() {
                return Err(Error::check(format!(
                    "{location}: `rustfmt-exemption` must state why the README block is not formatted",
                )));
            }
        }

        Ok(Self {
            identifier,
            owner: record.owner,
            backend: record.backend,
            source,
            dependencies: record.dependencies,
            group,
            check,
            expected_output: record.expected_output,
            expected_output_text: record.expected_output_text,
            library,
            rustfmt_exemption: record.rustfmt_exemption,
            shown_in: record.shown_in,
            excerpted_in: record.excerpted_in,
            copies: record.copies,
            program,
            excerpt,
        })
    }

    /// Returns the case identifier, which also names its consumer package and generated dependency entries.
    pub(crate) fn identifier(&self) -> &str {
        &self.identifier
    }

    /// Returns the backend this case uses, if it names one.
    pub(crate) fn backend(&self) -> Option<&str> {
        self.backend.as_deref()
    }

    /// Returns the name of the dependency set. Every built case has one, except an example target, which builds with
    /// the manifest of its package.
    pub(crate) fn dependencies(&self) -> Option<&str> {
        self.dependencies.as_deref()
    }

    /// Returns the group whose target directory this case shares. Every built case has one.
    pub(crate) fn group(&self) -> Option<Group> {
        self.group
    }

    /// Returns the check this case receives. The check of a pending case holds the reason it is pending.
    pub(crate) fn check(&self) -> &Check {
        &self.check
    }

    /// Returns the path of the expected output under `docs/examples`, if any.
    pub(crate) fn expected_output(&self) -> Option<&str> {
        self.expected_output.as_deref()
    }

    /// Returns the text that a `run` case must print exactly when the README states it inline instead of in a file
    /// under `docs/examples`, if any.
    pub(crate) fn expected_output_text(&self) -> Option<&str> {
        self.expected_output_text.as_deref()
    }

    /// Returns whether the program is a library, assembled as `src/lib.rs` instead of `src/main.rs`.
    pub(crate) fn library(&self) -> bool {
        self.library
    }

    /// Returns why the README program is exempt from the rustfmt check, if it is. Its line width is still checked.
    pub(crate) fn rustfmt_exemption(&self) -> Option<&str> {
        self.rustfmt_exemption.as_deref()
    }

    /// Returns the `[[example]]` target that this case builds in the workspace, if it takes its program from one.
    pub(crate) fn example_target(&self) -> Option<&str> {
        match &self.source {
            ProgramSource::Regions(_) | ProgramSource::Markdown(_) => None,
            ProgramSource::Example(target) => Some(target),
        }
    }

    /// Returns the chapters that show the complete program and its dependency entries.
    pub(crate) fn shown_in(&self) -> &[String] {
        &self.shown_in
    }

    /// Returns the chapters that show only the excerpt.
    pub(crate) fn excerpted_in(&self) -> &[String] {
        &self.excerpted_in
    }

    /// Returns the assembled program, which ends with one newline.
    pub(crate) fn program(&self) -> &str {
        &self.program
    }

    /// Returns the text that chapters that list this case in `excerpted-in` show. For a case assembled from regions it
    /// is the last region. For a Markdown block or an example target it is the whole program without its final newline.
    pub(crate) fn excerpt(&self) -> &str {
        &self.excerpt
    }

    /// Returns the width that the program must fit. Guide programs fit the book's code column.
    pub(crate) fn code_width(&self) -> usize {
        match self.source {
            ProgramSource::Regions(_) => GUIDE_CODE_WIDTH,
            ProgramSource::Markdown(_) | ProgramSource::Example(_) => WORKSPACE_CODE_WIDTH,
        }
    }
}

/// The validated contents of `cases.toml`.
#[derive(Debug)]
pub(crate) struct Inventory {
    cases: Vec<Case>,
    dependency_sets: BTreeMap<String, Vec<(String, DependencyOptions)>>,
    readmes: Vec<String>,
    doctests: Vec<Doctest>,
    require_example_targets: bool,
}

impl Inventory {
    /// Reads and validates `docs/examples/cases.toml` and assembles every case's program.
    pub(crate) fn load(repository: &Repository) -> Result<Self, Error> {
        let path = repository.examples().join("cases.toml");
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        Self::from_text(repository, &text)
    }

    /// Validates an inventory given as text, reading the sources it names from `repository`.
    fn from_text(repository: &Repository, text: &str) -> Result<Self, Error> {
        let record: InventoryRecord =
            toml::from_str(text).map_err(|error| Error::check(format!("`cases.toml`: {error}")))?;

        let mut dependency_sets = BTreeMap::new();
        for (name, packages) in &record.dependency_sets {
            let location = format!("dependency set `{name}`");
            let Some(packages) = packages.as_table() else {
                return Err(Error::check(format!("{location}: must be a table of packages")));
            };
            let mut entries = Vec::new();
            for (package, options) in packages {
                entries.push((package.clone(), dependency_options(options, &format!("{location}: `{package}`"))?));
            }
            dependency_sets.insert(name.clone(), entries);
        }

        // Only a case that a chapter shows needs the chapter list, so an inventory of README cases needs no
        // `SUMMARY.md`.
        let chapters = if record.cases.iter().any(|case| !case.shown_in.is_empty() || !case.excerpted_in.is_empty()) {
            chapters(repository)?
        } else {
            Vec::new()
        };
        let mut cases: Vec<Case> = Vec::new();
        for record in record.cases {
            let case = Case::from_record(repository, record, &dependency_sets, &chapters)?;
            if cases.iter().any(|other| other.identifier == case.identifier) {
                return Err(Error::check(format!("case `{}`: duplicate identifier", case.identifier)));
            }
            cases.push(case);
        }

        let mut readmes = Vec::new();
        for readme in record.readmes {
            if readmes.contains(&readme.path) {
                return Err(Error::check(format!("`cases.toml` lists the README `{}` twice", readme.path)));
            }
            if !repository.root().join(&readme.path).is_file() {
                return Err(Error::check(format!(
                    "`cases.toml` lists the README `{}`, which does not exist",
                    readme.path,
                )));
            }
            readmes.push(readme.path);
        }
        for doctest in &record.doctests {
            if Group::from_name(&doctest.group).is_none() {
                return Err(Error::check(format!(
                    "doctests of `{}`: `group` must be `host` or `xla-cpu`",
                    doctest.package,
                )));
            }
        }

        let inventory = Self {
            cases,
            dependency_sets,
            readmes,
            doctests: record.doctests,
            require_example_targets: record.require_example_targets,
        };
        inventory.validate_relations()?;
        Ok(inventory)
    }

    /// Returns every case in inventory order.
    pub(crate) fn cases(&self) -> &[Case] {
        &self.cases
    }

    /// Returns the doctest runs.
    pub(crate) fn doctests(&self) -> &[Doctest] {
        &self.doctests
    }

    /// Returns whether every example target of `ryft` needs a case.
    pub(crate) fn require_example_targets(&self) -> bool {
        self.require_example_targets
    }

    /// Returns the cases that `selected` names, or every case when `selected` is empty.
    pub(crate) fn select(&self, selected: &[String]) -> Result<Vec<&Case>, Error> {
        if selected.is_empty() {
            return Ok(self.cases.iter().collect());
        }
        let missing = selected
            .iter()
            .filter(|identifier| !self.cases.iter().any(|case| &case.identifier == *identifier))
            .cloned()
            .collect::<BTreeSet<_>>();
        if !missing.is_empty() {
            return Err(Error::check(format!("no case named {}", missing.into_iter().collect::<Vec<_>>().join(", "))));
        }
        Ok(self.cases.iter().filter(|case| selected.contains(&case.identifier)).collect())
    }

    /// Selects the cases of `group`. An explicit selection must belong to the group in its entirety, so an incorrect
    /// `--case` fails before any of the other cases can run.
    pub(crate) fn select_group(&self, selected: &[String], group: Group) -> Result<Vec<&Case>, Error> {
        if selected.is_empty() {
            return Ok(self.cases.iter().filter(|case| case.group == Some(group)).collect());
        }
        let cases = self.select(selected)?;
        for case in &cases {
            if case.group != Some(group) {
                let actual = match case.group {
                    Some(actual) => format!("belongs to group `{}`", actual.name()),
                    None => "has no group".to_string(),
                };
                return Err(Error::check(format!(
                    "case `{}` {actual} and cannot be selected for `{}`",
                    case.identifier,
                    group.name(),
                )));
            }
        }
        Ok(cases)
    }

    /// Returns the cases whose check is still pending.
    pub(crate) fn pending(&self) -> Vec<&Case> {
        self.cases.iter().filter(|case| matches!(case.check, Check::Pending { .. })).collect()
    }

    /// Renders the `[dependencies]` tables of the dependency set of `case`. `source` maps a package to the lines that
    /// say where it comes from. A package with a `version` comes from crates.io instead.
    pub(crate) fn dependency_entries(
        &self,
        case: &Case,
        mut source: impl FnMut(&str) -> Result<Vec<String>, Error>,
    ) -> Result<String, Error> {
        let Some(set) = case.dependencies.as_deref() else {
            return Err(Error::check(format!("case `{}`: has no dependency set", case.identifier)));
        };
        let mut tables = Vec::new();
        for (package, options) in &self.dependency_sets[set] {
            let mut lines = vec![format!("[dependencies.{package}]")];
            match &options.version {
                Some(version) => lines.push(format!("version = \"{version}\"")),
                None => lines.extend(source(package)?),
            }
            if !options.default_features {
                lines.push("default-features = false".to_string());
            }
            if !options.features.is_empty() {
                let features = options.features.iter().map(|feature| format!("\"{feature}\"")).collect::<Vec<_>>();
                lines.push(format!("features = [{}]", features.join(", ")));
            }
            tables.push(lines.join("\n"));
        }
        Ok(tables.join("\n\n") + "\n")
    }

    /// Renders the dependency entries that the book of `edition` shows for `case`. The development book pins every Ryft
    /// crate to the full commit of the public repository, and a release book names the released version of each. A
    /// reader pastes exactly this text, and `check install` builds with it.
    pub(crate) fn displayed_dependency_entries(&self, case: &Case, edition: &Edition) -> Result<String, Error> {
        self.dependency_entries(case, |package| edition.dependency_source(package))
    }

    /// Checks every include directive of every chapter against the sources, before mdBook runs.
    ///
    /// mdBook logs a missing file and renders a missing region as an empty block, and its build still succeeds. This
    /// check turns both into failures.
    pub(crate) fn validate_includes(&self, repository: &Repository) -> Result<(), Error> {
        for (chapter, path, name) in chapter_includes(repository)? {
            let location = format!("docs/src/{chapter}");
            if let Some(generated) = path.strip_prefix("generated/") {
                let identifier = Path::new(generated).file_stem().unwrap_or_default().to_string_lossy();
                if !self.cases.iter().any(|case| case.identifier == identifier) {
                    return Err(Error::check(
                        format!("{location}: include of `{path}` names no case in `cases.toml`",),
                    ));
                }
            } else if path.ends_with(".rs") {
                region(repository, &format!("{path}:{}", name.as_deref().unwrap_or("")), &location)?;
            } else if !repository.examples().join(&path).is_file() {
                return Err(Error::check(format!(
                    "{location}: included file `{path}` does not exist under `docs/examples`",
                )));
            }
        }
        Ok(())
    }

    /// Rejects regions that no case and no chapter uses, because a stale region is code nobody checks.
    pub(crate) fn validate_region_use(&self, repository: &Repository) -> Result<(), Error> {
        let mut used: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for case in &self.cases {
            if let ProgramSource::Regions(sources) = &case.source {
                for source in sources {
                    let (path, name) = source.split_once(':').unwrap_or((source, ""));
                    used.entry(path.to_string()).or_default().insert(name.to_string());
                }
            }
        }
        for (_, path, region) in chapter_includes(repository)? {
            if let Some(region) = region
                && !path.starts_with("generated/")
            {
                used.entry(path).or_default().insert(region);
            }
        }
        let examples = repository.examples();
        for path in files_under(&examples, "rs")? {
            let relative = slash_path(path.strip_prefix(&examples).unwrap());
            for name in regions(repository, &path)?.keys() {
                if !used.get(&relative).is_some_and(|names| names.contains(name)) {
                    return Err(Error::check(format!(
                        "docs/examples/{relative}: region `{name}` is not used by any case or chapter",
                    )));
                }
            }
        }
        Ok(())
    }

    /// Compares every static README copy with the assembled program. Line endings and a final newline may differ. A
    /// copy that differs is an error, unless `rewrite` is set. In that case this rewrites the copy and returns the
    /// files that it rewrote.
    pub(crate) fn validate_copies(&self, repository: &Repository, rewrite: bool) -> Result<Vec<String>, Error> {
        let mut rewritten = Vec::new();
        for case in &self.cases {
            for copy in &case.copies {
                let location = format!("case `{}`", case.identifier);
                let (document, index) = copy.read(repository, &location)?;
                let block = &document.blocks()[index];
                let Some(difference) = copy_difference(&case.program, block.text()) else {
                    continue;
                };
                if !rewrite {
                    return Err(Error::check(format!(
                        "{location}: the Rust block {} under `{}` in `{}` differs from the assembled program, so run \
                         `ryft-docs sync` to rewrite it. The first difference is in {difference}",
                        copy.index, copy.heading, copy.path,
                    )));
                }
                let path = repository.root().join(&copy.path);
                std::fs::write(&path, document.replace_block(block, &case.program)).map_err(Error::io(&path))?;
                rewritten.push(copy.path.clone());
            }
        }
        Ok(rewritten)
    }

    /// Requires that a case claims every Rust block of every README listed under `[[readmes]]`, and that no block has
    /// two claims. A case claims a block through `markdown` or `copies`.
    pub(crate) fn validate_readmes(&self, repository: &Repository) -> Result<(), Error> {
        let mut claims: BTreeMap<(String, usize), Vec<&str>> = BTreeMap::new();
        for case in &self.cases {
            let blocks = match &case.source {
                ProgramSource::Markdown(block) => std::iter::once(block).chain(&case.copies).collect::<Vec<_>>(),
                ProgramSource::Regions(_) | ProgramSource::Example(_) => case.copies.iter().collect(),
            };
            for block in blocks {
                let (document, index) = block.read(repository, &format!("case `{}`", case.identifier))?;
                claims
                    .entry((block.path.clone(), document.blocks()[index].opening_line()))
                    .or_default()
                    .push(&case.identifier);
            }
        }
        for readme in &self.readmes {
            let path = repository.root().join(readme);
            let document = MarkdownDocument::parse(&std::fs::read_to_string(&path).map_err(Error::io(&path))?);
            for block in document.blocks().iter().filter(|block| block.is_rust()) {
                let line = block.opening_line();
                let location = match document.heading_before(line) {
                    Some(heading) => format!("the Rust block at line {} under `{heading}`", line + 1),
                    None => format!("the Rust block at line {}", line + 1),
                };
                match claims.get(&(readme.clone(), line)).map(Vec::as_slice) {
                    None | Some([]) => {
                        return Err(Error::check(format!(
                            "{readme}: {location} is not registered in `cases.toml`. Give it a case with `markdown` \
                             or list it in the `copies` of the case it copies",
                        )));
                    }
                    Some([_]) => {}
                    Some(identifiers) => {
                        return Err(Error::check(format!(
                            "{readme}: {location} is claimed by several cases ({})",
                            identifiers.join(", "),
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Requires that every `owner` names a workspace package of `metadata` or `guide`, and that every `[[doctests]]`
    /// entry names a workspace package.
    pub(crate) fn validate_owners(&self, metadata: &Metadata) -> Result<(), Error> {
        for case in &self.cases {
            if let Some(owner) = &case.owner
                && owner != GUIDE_OWNER
                && metadata.package(owner).is_none()
            {
                return Err(Error::check(format!(
                    "case `{}`: owner `{owner}` is neither a workspace package nor `{GUIDE_OWNER}`",
                    case.identifier,
                )));
            }
        }
        for doctest in &self.doctests {
            if metadata.package(&doctest.package).is_none() {
                return Err(Error::check(format!("doctests: `{}` is not a workspace package", doctest.package)));
            }
        }
        Ok(())
    }

    /// Requires a case with `example = "<target>"` for every `[[example]]` target of `ryft` that `metadata` lists, and
    /// that every such case names an existing target.
    pub(crate) fn validate_example_targets(&self, metadata: &Metadata) -> Result<(), Error> {
        let targets = example_targets(metadata)?;
        for target in targets.keys() {
            if !self.cases.iter().any(|case| case.example_target() == Some(target)) {
                return Err(Error::check(format!(
                    "example target `{target}` of `{EXAMPLE_PACKAGE}` has no case with `example = \"{target}\"`",
                )));
            }
        }
        for case in &self.cases {
            if let Some(target) = case.example_target()
                && !targets.contains_key(target)
            {
                return Err(Error::check(format!(
                    "case `{}`: `{EXAMPLE_PACKAGE}` has no example target `{target}`",
                    case.identifier,
                )));
            }
        }
        Ok(())
    }

    /// Checks that every expected failure names a valid neighbor, that every excerpt occurs in the program it names,
    /// and that something shows or claims every case.
    fn validate_relations(&self) -> Result<(), Error> {
        for case in &self.cases {
            let location = format!("case `{}`", case.identifier);
            match &case.check {
                Check::ExpectedFailure { passes_with, .. } => {
                    match self.cases.iter().find(|other| other.identifier == *passes_with) {
                        None => {
                            return Err(Error::check(format!(
                                "{location}: `passes-with` names no case `{passes_with}`",
                            )));
                        }
                        Some(neighbor) if !matches!(neighbor.check, Check::Run | Check::CheckOnly) => {
                            return Err(Error::check(format!(
                                "{location}: `passes-with` must name a case that runs or type-checks, and \
                                 `{passes_with}` is `{}`",
                                neighbor.check.name(),
                            )));
                        }
                        Some(_) => {}
                    }
                }
                Check::Excerpt { of } => match self.cases.iter().find(|other| other.identifier == *of) {
                    None => return Err(Error::check(format!("{location}: `of` names no case `{of}`"))),
                    Some(program) if !program.check.is_built() => {
                        return Err(Error::check(format!(
                            "{location}: `of` must name a checked program, and `{of}` is `{}`",
                            program.check.name(),
                        )));
                    }
                    Some(program) => {
                        let excerpt = case.program.trim_end_matches('\n').split('\n').collect::<Vec<_>>();
                        if !contains_excerpt(&program.program, &excerpt) {
                            return Err(Error::check(format!(
                                "{location}: the excerpt does not occur in the assembled program of `{of}`. It starts \
                                 with `{}`",
                                excerpt[0],
                            )));
                        }
                    }
                },
                Check::Run | Check::CheckOnly | Check::EnvironmentRequired { .. } | Check::Pending { .. } => {}
            }
            let referenced_by_case = self.cases.iter().any(|other| match &other.check {
                Check::ExpectedFailure { passes_with, .. } => *passes_with == case.identifier,
                Check::Excerpt { of } => *of == case.identifier,
                Check::Run | Check::CheckOnly | Check::EnvironmentRequired { .. } | Check::Pending { .. } => false,
            });
            let referenced = !case.shown_in.is_empty()
                || !case.excerpted_in.is_empty()
                || !case.copies.is_empty()
                || matches!(case.source, ProgramSource::Markdown(_) | ProgramSource::Example(_))
                || referenced_by_case;
            if !referenced {
                return Err(Error::check(format!(
                    "{location}: no chapter, README or example target shows this case, so nobody can copy what it \
                     checks",
                )));
            }
        }
        Ok(())
    }
}

/// Returns whether `program` contains `lines`. A fragment that a page takes from inside a function starts at the first
/// column, so `lines` may leave out the leading spaces that all of its lines share in `program`. A blank line matches a
/// blank line. A fragment may also open with the `use` statements that its other lines need. A complete program keeps
/// its imports at the top of the file and may group them differently, so each path that those statements import must
/// be imported somewhere in `program`, and the lines after them must occur as consecutive lines. An empty `lines` shows
/// nothing of a program, so it is contained in none.
pub(crate) fn contains_lines(program: &str, lines: &[&str]) -> bool {
    let shown = program.trim_end_matches('\n').split('\n').collect::<Vec<_>>();
    if contains_consecutive_lines(&shown, lines) {
        return true;
    }

    let Some((imported, rest)) = leading_imports(lines) else {
        return false;
    };
    !imported.is_empty()
        && imports_paths(&shown, &imported)
        && (rest == lines.len() || contains_consecutive_lines(&shown, &lines[rest..]))
}

/// Returns whether `program` contains the fragment `lines` of a README, which a reader inserts into a function of their
/// own. Everything that [`contains_lines`] accepts is contained. rustfmt also lays a statement out by the width that
/// its indentation leaves, so a statement that fits on one line at the first column can wrap inside a function, and a
/// statement that a README wraps can fit on one line of the program. A fragment is therefore also contained when
/// `program` has the same tokens in the same order, whatever their layout. Leading `use` statements are still compared
/// by the paths that they import.
pub(crate) fn contains_excerpt(program: &str, lines: &[&str]) -> bool {
    if contains_lines(program, lines) {
        return true;
    }
    let shown = program.trim_end_matches('\n').split('\n').collect::<Vec<_>>();
    let Some((imported, rest)) = leading_imports(lines) else {
        return false;
    };
    let fragment = lines[rest..].join("\n");
    let fragment = layout_tokens(&fragment);
    let tokens = layout_tokens(program);
    !fragment.is_empty()
        && imports_paths(&shown, &imported)
        && tokens.windows(fragment.len()).any(|window| window == fragment)
}

/// Returns the tokens of `text` that do not depend on how rustfmt lays it out. A run of letters, digits and
/// underscores is one token, a string literal is one token with its spaces, and every other character that is not
/// white space is a token of its own. A comma right before a closing delimiter is left out, because rustfmt adds one
/// when it breaks a list over several lines and removes it when the list fits on one line.
fn layout_tokens(text: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut rest = text.trim_start();
    while let Some(first) = rest.chars().next() {
        let word = |character: char| character.is_alphanumeric() || character == '_';
        let length = if word(first) {
            rest.find(|character| !word(character)).unwrap_or(rest.len())
        } else if first == '"' {
            // The literal ends at the first quote that no backslash escapes. An unterminated one runs to the end.
            let mut escaped = false;
            let end = rest[1..].char_indices().find(|(_, character)| {
                let closes = *character == '"' && !escaped;
                escaped = *character == '\\' && !escaped;
                closes
            });
            end.map_or(rest.len(), |(index, _)| index + 2)
        } else {
            first.len_utf8()
        };
        let (token, remainder) = rest.split_at(length);
        if matches!(token, ")" | "]" | "}") && tokens.last() == Some(&",") {
            tokens.pop();
        }
        tokens.push(token);
        rest = remainder.trim_start();
    }
    tokens
}

/// Returns the paths that the `use` statements at the start of `lines` import, with the index of the first line after
/// them. Those statements end at the first line that neither continues one nor is blank. Returns `None` when the last
/// of them is unfinished.
fn leading_imports(lines: &[&str]) -> Option<(Vec<String>, usize)> {
    let mut imported = Vec::new();
    let mut statement = String::new();
    let mut rest = 0;
    for (index, line) in lines.iter().enumerate() {
        if statement.is_empty() && !line.is_empty() && !line.starts_with("use ") {
            break;
        }
        statement.push_str(line);
        if line.ends_with(';') {
            imported.extend(imported_paths(&statement));
            statement.clear();
        }
        rest = index + 1;
    }
    statement.is_empty().then_some((imported, rest))
}

/// Returns whether the `use` statements of `program` import every path in `paths`.
fn imports_paths(program: &[&str], paths: &[String]) -> bool {
    let available = import_statements(program)
        .iter()
        .flat_map(|statement| imported_paths(statement))
        .collect::<Vec<_>>();
    paths.iter().all(|path| available.contains(path))
}

/// Returns whether `program` contains `lines` as consecutive whole lines, after removing the leading spaces that all
/// of `lines` leave out.
fn contains_consecutive_lines(program: &[&str], lines: &[&str]) -> bool {
    !lines.is_empty()
        && lines.len() <= program.len()
        && program.windows(lines.len()).any(|window| {
            // The first line that is not blank fixes the indentation that every other line must have left out as well.
            let shown = window.iter().zip(lines).find(|(_, line)| !line.is_empty());
            let Some(indentation) = shown.and_then(|(shown, line)| shown.strip_suffix(line)) else {
                return false;
            };
            indentation.bytes().all(|byte| byte == b' ')
                && window.iter().zip(lines).all(|(shown, line)| match line.is_empty() {
                    true => shown.trim().is_empty(),
                    false => shown.strip_prefix(indentation) == Some(line),
                })
        })
}

/// Returns the `use` statements of `program`, each joined into one line. A statement starts on a line that begins with
/// `use` or `pub use` after its indentation and ends on the first line that ends with a semicolon.
fn import_statements(program: &[&str]) -> Vec<String> {
    let mut statements = Vec::new();
    let mut statement = String::new();
    for line in program {
        let line = line.trim();
        if statement.is_empty() && !line.starts_with("use ") && !line.starts_with("pub use ") {
            continue;
        }
        statement.push_str(line);
        if line.ends_with(';') {
            statements.push(std::mem::take(&mut statement));
        }
    }
    statements
}

/// Returns every path that the `use` statement `statement` imports, with nested groups expanded. For example,
/// `use a::{b, c::{self, d as e}};` imports `a::b`, `a::c` and `a::c::d as e`.
fn imported_paths(statement: &str) -> Vec<String> {
    fn expand(prefix: &str, tree: &str, paths: &mut Vec<String>) {
        let tree = tree.trim();
        match tree.split_once('{') {
            Some((head, group)) => {
                // The items of a group are separated by the commas that sit outside every nested group.
                let group = group.strip_suffix('}').unwrap_or(group);
                let prefix = format!("{prefix}{}", head.trim());
                let mut depth = 0usize;
                let mut start = 0;
                for (index, character) in group.char_indices().chain(std::iter::once((group.len(), ','))) {
                    match character {
                        '{' => depth += 1,
                        '}' => depth = depth.saturating_sub(1),
                        ',' if depth == 0 => {
                            expand(&prefix, &group[start..index], paths);
                            start = index + 1;
                        }
                        _ => {}
                    }
                }
            }
            None if tree.is_empty() => {}
            None if tree == "self" => paths.push(prefix.trim_end_matches("::").to_string()),
            None => paths.push(format!("{prefix}{}", tree.split_whitespace().collect::<Vec<_>>().join(" "))),
        }
    }

    let statement = statement.trim().trim_end_matches(';');
    let tree = statement.strip_prefix("pub ").unwrap_or(statement).trim_start();
    let mut paths = Vec::new();
    expand("", tree.strip_prefix("use ").unwrap_or(tree), &mut paths);
    paths
}

/// Returns the chapter paths listed in `SUMMARY.md`, relative to `docs/src`.
pub(crate) fn chapters(repository: &Repository) -> Result<Vec<String>, Error> {
    let path = repository.sources().join("SUMMARY.md");
    let listed = summary_chapters(&std::fs::read_to_string(&path).map_err(Error::io(&path))?);
    for chapter in &listed {
        if !repository.sources().join(chapter).is_file() {
            return Err(Error::check(format!("`SUMMARY.md` lists `{chapter}`, which does not exist")));
        }
    }
    Ok(listed)
}

/// Returns the text of chapter `chapter` as the book is staged, where `text` is the chapter as tracked.
///
/// mdBook includes the lines of a region as the source has them, so a region taken from inside a function would render
/// with the indentation of that function. Each line that holds only an include of such a region is therefore replaced
/// by the region without the leading spaces that its lines share, as [`dedent`] removes them. Every other line stays as
/// it is, including the include of a region that starts at the first column, of a whole file and of generated
/// dependency entries, all of which mdBook resolves.
pub(crate) fn dedent_includes(repository: &Repository, chapter: &str, text: &str) -> Result<String, Error> {
    let location = format!("docs/src/{chapter}");
    let chapter_path = repository.sources().join(chapter);
    let examples = repository.examples();
    let mut staged = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let directive = line.trim_end_matches(['\n', '\r']);
        if let Some(body) = directive.strip_prefix("{{#include ").and_then(|rest| rest.strip_suffix("}}"))
            && let Some((path, name)) = body.trim().split_once(':')
            && path.ends_with(".rs")
            && !name.is_empty()
            && name.chars().all(is_region_character)
            && let Ok(relative) = normalize(&chapter_path.parent().unwrap().join(path)).strip_prefix(&examples)
        {
            let included = region(repository, &format!("{}:{name}", slash_path(relative)), &location)?;
            let dedented = dedent(&included);
            if dedented != included {
                staged.push_str(&dedented);
                staged.push_str(&line[directive.len()..]);
                continue;
            }
        }
        staged.push_str(line);
    }
    Ok(staged)
}

/// Returns `text` without the leading spaces that all of its lines share. A line that holds only whitespace does not
/// count toward what the lines share, and it becomes empty.
pub(crate) fn dedent(text: &str) -> String {
    let indentation = |line: &str| line.len() - line.trim_start_matches(' ').len();
    let shared = text.split('\n').filter(|line| !line.trim().is_empty()).map(indentation).min().unwrap_or(0);
    if shared == 0 {
        return text.to_string();
    }
    let lines = text.split('\n').map(|line| if line.trim().is_empty() { "" } else { &line[shared..] });
    lines.collect::<Vec<_>>().join("\n")
}

/// Returns the required features of the `[[example]]` target `target` of `ryft` that `metadata` lists.
pub(crate) fn example_required_features<'o>(metadata: &'o Metadata, target: &str) -> Result<&'o [String], Error> {
    example_targets(metadata)?
        .remove(target)
        .ok_or_else(|| Error::check(format!("`{EXAMPLE_PACKAGE}` has no example target `{target}`")))
}

/// The top level of `cases.toml` as written.
#[derive(Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
struct InventoryRecord {
    #[serde(default)]
    require_example_targets: bool,
    #[serde(default)]
    dependency_sets: toml::Table,
    #[serde(default)]
    cases: Vec<CaseRecord>,
    #[serde(default)]
    readmes: Vec<ReadmeRecord>,
    #[serde(default)]
    doctests: Vec<Doctest>,
}

/// One `[[readmes]]` entry as written.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadmeRecord {
    path: String,
}

/// One `[[cases]]` entry as written, with its keys in the order that `cases.toml` writes them. Every key is optional
/// here, so that a missing key fails with the case's name.
#[derive(Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
struct CaseRecord {
    #[serde(rename = "id")]
    identifier: Option<String>,
    owner: Option<String>,
    backend: Option<String>,
    sources: Option<Vec<String>>,
    markdown: Option<MarkdownBlock>,
    example: Option<String>,
    dependencies: Option<String>,
    group: Option<String>,
    check: Option<String>,
    expected_error: Option<String>,
    passes_with: Option<String>,
    environment: Option<String>,
    type_check: Option<bool>,
    manual: Option<bool>,
    of: Option<String>,
    reason: Option<String>,
    expected_output: Option<String>,
    expected_output_text: Option<String>,
    #[serde(default)]
    library: bool,
    rustfmt_exemption: Option<String>,
    #[serde(default)]
    shown_in: Vec<String>,
    #[serde(default)]
    excerpted_in: Vec<String>,
    #[serde(default)]
    copies: Vec<MarkdownBlock>,
}

/// A fenced Rust block in a Markdown file, named by its path from the repository root, the heading it appears under and
/// its one-based position among the Rust blocks under that heading.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MarkdownBlock {
    path: String,
    heading: String,
    index: usize,
}

impl MarkdownBlock {
    /// Reads the Markdown file and returns its parsed form with the position of the selected block in its blocks.
    fn read(&self, repository: &Repository, location: &str) -> Result<(MarkdownDocument, usize), Error> {
        let path = repository.root().join(&self.path);
        if !path.is_file() {
            return Err(Error::check(format!("{location}: `{}` does not exist", self.path)));
        }
        let document = MarkdownDocument::parse(&std::fs::read_to_string(&path).map_err(Error::io(&path))?);
        let line = document
            .rust_block(&self.heading, self.index, &format!("{location}: `{}`", self.path))?
            .opening_line();
        let index = document.blocks().iter().position(|block| block.opening_line() == line).unwrap();
        Ok((document, index))
    }
}

/// Where a case's program comes from.
#[derive(Debug)]
enum ProgramSource {
    /// Regions under `docs/examples`, written as `path:region` and concatenated in order.
    Regions(Vec<String>),

    /// One fenced Rust block of a Markdown file.
    Markdown(MarkdownBlock),

    /// The `[[example]]` target of `ryft` with this name, built in the workspace and not as a consumer.
    Example(String),
}

/// The options of one package in a dependency set.
#[derive(Debug)]
struct DependencyOptions {
    default_features: bool,
    features: Vec<String>,
    version: Option<String>,
}

/// Parses the options of one package in a dependency set.
fn dependency_options(options: &toml::Value, location: &str) -> Result<DependencyOptions, Error> {
    let Some(options) = options.as_table() else {
        return Err(Error::check(format!("{location}: must be a table such as `{{ default-features = false }}`")));
    };
    let unknown = options
        .keys()
        .filter(|key| !matches!(key.as_str(), "default-features" | "features" | "version"))
        .cloned()
        .collect::<Vec<_>>();
    if !unknown.is_empty() {
        return Err(Error::check(format!("{location}: unsupported keys {}", unknown.join(", "))));
    }
    let default_features = match options.get("default-features") {
        None => true,
        Some(toml::Value::Boolean(value)) => *value,
        Some(_) => return Err(Error::check(format!("{location}: `default-features` must be a boolean"))),
    };
    let features = match options.get("features") {
        None => Vec::new(),
        Some(value) => value
            .as_array()
            .and_then(|values| {
                values.iter().map(|value| value.as_str().map(str::to_string)).collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| Error::check(format!("{location}: `features` must be an array of strings")))?,
    };

    // A package outside the workspace, such as `tempfile`, comes from crates.io with a version requirement.
    let version = match options.get("version") {
        None => None,
        Some(toml::Value::String(version)) => Some(version.clone()),
        Some(_) => return Err(Error::check(format!("{location}: `version` must be a string"))),
    };
    Ok(DependencyOptions { default_features, features, version })
}

/// Resolves `path:name` under `docs/examples` to the text of one region.
fn region(repository: &Repository, reference: &str, location: &str) -> Result<String, Error> {
    let (path_text, name) = reference.split_once(':').unwrap_or((reference, ""));
    let path = repository.examples().join(path_text);
    if !path.is_file() {
        return Err(Error::check(format!("{location}: `{path_text}` does not exist under `docs/examples`")));
    }
    if name.is_empty() {
        return Err(Error::check(format!(
            "{location}: `{reference}` must name a region, because a whole Rust file carries its region markers",
        )));
    }
    let found = regions(repository, &path)?;
    match found.get(name) {
        Some(lines) => Ok(lines.join("\n")),
        None => {
            let names = found.keys().cloned().collect::<Vec<_>>();
            let names = if names.is_empty() { "none".to_string() } else { names.join(", ") };
            Err(Error::check(format!("{location}: `{path_text}` has no region `{name}` (it has {names})")))
        }
    }
}

/// Returns the named regions of the example source at `path` as lists of lines, with all region markers removed.
fn regions(repository: &Repository, path: &Path) -> Result<BTreeMap<String, Vec<String>>, Error> {
    let text = std::fs::read_to_string(path).map_err(Error::io(path))?;
    parse_regions(&text, &slash_path(path.strip_prefix(repository.root()).unwrap_or(path)))
}

/// Returns the regions of `text`. Regions may nest and overlap. Every marker line is left out of every region. Every
/// error message starts with `location`, which names the file.
fn parse_regions(text: &str, location: &str) -> Result<BTreeMap<String, Vec<String>>, Error> {
    let mut opened: Vec<(String, Vec<String>)> = Vec::new();
    let mut closed = BTreeMap::new();
    for line in text.lines() {
        if let Some(name) = marker(line, "ANCHOR") {
            if opened.iter().any(|(open, _)| open == name) || closed.contains_key(name) {
                return Err(Error::check(format!("{location}: region `{name}` starts more than once")));
            }
            opened.push((name.to_string(), Vec::new()));
        } else if let Some(name) = marker(line, "ANCHOR_END") {
            let Some(position) = opened.iter().position(|(open, _)| open == name) else {
                return Err(Error::check(format!("{location}: region `{name}` ends without a matching start")));
            };
            let (name, lines) = opened.remove(position);
            closed.insert(name, lines);
        } else {
            for (_, lines) in &mut opened {
                lines.push(line.to_string());
            }
        }
    }
    match opened.first() {
        Some((name, _)) => Err(Error::check(format!("{location}: region `{name}` never ends"))),
        None => Ok(closed),
    }
}

/// Returns the region name of a `// ANCHOR: name` or `// ANCHOR_END: name` line.
fn marker<'o>(line: &'o str, keyword: &str) -> Option<&'o str> {
    let name = line.trim().strip_prefix("//")?.trim_start().strip_prefix(keyword)?.strip_prefix(':')?.trim();
    (!name.is_empty() && name.chars().all(is_region_character)).then_some(name)
}

/// Concatenates source regions into one program that ends with a newline.
///
/// Regions are separated by a blank line. Adjacent regions named `imports` are joined without one, because rustfmt
/// expects one group of imports.
fn concatenate_regions(
    sources: &[String],
    mut region: impl FnMut(&str) -> Result<String, Error>,
) -> Result<String, Error> {
    let mut program = String::new();
    for (index, source) in sources.iter().enumerate() {
        if index > 0 {
            let grouped = source.ends_with(":imports") && sources[index - 1].ends_with(":imports");
            program.push_str(if grouped { "\n" } else { "\n\n" });
        }
        program.push_str(&region(source)?);
    }
    program.push('\n');
    Ok(program)
}

/// Returns the source of the `[[example]]` target `target` of `ryft`, as its manifest names it. A target with several
/// files contributes only the file that holds `main`.
fn example_source(repository: &Repository, target: &str, location: &str) -> Result<String, Error> {
    let directory = repository.root().join("crates").join(EXAMPLE_PACKAGE);
    let path = directory.join("Cargo.toml");
    let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
    let manifest: toml::Table = toml::from_str(&text)
        .map_err(|error| Error::check(format!("`crates/{EXAMPLE_PACKAGE}/Cargo.toml` is not valid TOML: {error}")))?;
    let source = manifest
        .get("example")
        .and_then(toml::Value::as_array)
        .into_iter()
        .flatten()
        .find(|example| example.get("name").and_then(toml::Value::as_str) == Some(target))
        .and_then(|example| example.get("path").and_then(toml::Value::as_str))
        .ok_or_else(|| {
            Error::check(format!("{location}: `{EXAMPLE_PACKAGE}` declares no example target `{target}` with a `path`"))
        })?;
    let path = directory.join(source);
    std::fs::read_to_string(&path).map_err(Error::io(&path))
}

/// Returns whether `line` declares a `main` function at the top level of a program, including `pub fn main()`,
/// `pub(crate) fn main()` and the `async fn main()` of an asynchronous runtime.
fn declares_main(line: &str) -> bool {
    let rest = line.strip_prefix("pub(crate) ").or_else(|| line.strip_prefix("pub ")).unwrap_or(line);
    let rest = rest.strip_prefix("async ").unwrap_or(rest);
    rest.strip_prefix("fn ")
        .and_then(|rest| rest.trim_start().strip_prefix("main"))
        .is_some_and(|rest| rest.trim_start().starts_with('('))
}

/// Returns `(chapter, path, region)` for every include directive, where `path` is relative to `docs/examples` or starts
/// with `generated/`.
fn chapter_includes(repository: &Repository) -> Result<Vec<(String, String, Option<String>)>, Error> {
    let examples = repository.examples();
    let generated = repository.docs().join("generated");
    let mut found = Vec::new();
    for chapter in chapters(repository)? {
        let location = format!("docs/src/{chapter}");
        let chapter_path = repository.sources().join(&chapter);
        let text = std::fs::read_to_string(&chapter_path).map_err(Error::io(&chapter_path))?;
        for include in includes(&text, &location)? {
            let target = normalize(&chapter_path.parent().unwrap().join(include.path()));
            let region = include.region().map(str::to_string);
            if let Ok(relative) = target.strip_prefix(&generated) {
                found.push((chapter.clone(), format!("generated/{}", slash_path(relative)), region));
            } else if let Ok(relative) = target.strip_prefix(&examples) {
                found.push((chapter.clone(), slash_path(relative), region));
            } else {
                return Err(Error::check(format!(
                    "{location}: include `{}` must point into `docs/examples` or `docs/generated`",
                    include.path(),
                )));
            }
        }
    }
    Ok(found)
}

/// Describes where a README copy first differs from the program, or returns `None` when they agree up to line endings
/// and final newlines.
fn copy_difference(program: &str, copy: &str) -> Option<String> {
    let (program, copy) = (normalize_line_endings(program), normalize_line_endings(copy));
    (program != copy).then(|| first_difference(&program, &copy, ["assembled", "copy"]))
}

/// Returns the `[[example]]` targets of `ryft` that `metadata` lists, each with its required features.
fn example_targets(metadata: &Metadata) -> Result<BTreeMap<&str, &[String]>, Error> {
    let Some(package) = metadata.package(EXAMPLE_PACKAGE) else {
        return Err(Error::check(format!("`cargo metadata` lists no package `{EXAMPLE_PACKAGE}`")));
    };
    Ok(package
        .targets()
        .iter()
        .filter(|target| target.is_example())
        .map(|target| (target.name(), target.required_features()))
        .collect())
}

/// Returns a relative path with `/` separators.
fn slash_path(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Returns `true`, the default of boolean keys that enable something.
fn default_true() -> bool {
    true
}

#[cfg(test)]
pub(crate) mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::json;
    use tempfile::TempDir;

    use crate::tests::{metadata, package, release};

    use super::*;

    /// Writes `files` under a fresh directory and returns it as the root of a [`Repository`].
    pub(crate) fn repository(files: &[(&str, &str)]) -> (TempDir, Repository) {
        let directory = tempfile::tempdir().unwrap();
        for (path, text) in files {
            let path = directory.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        let repository = Repository::new(directory.path().canonicalize().unwrap());
        (directory, repository)
    }

    /// Returns the message of a check failure.
    pub(crate) fn message(result: Result<impl std::fmt::Debug, Error>) -> String {
        match result {
            Err(Error::Check { message }) => message,
            other => panic!("expected a check failure, got {other:?}"),
        }
    }

    const MODEL: &str = "\
// ANCHOR: imports
use ryft::Array;
// ANCHOR_END: imports

// ANCHOR: model
fn model() {}
// ANCHOR_END: model
";

    const MAIN: &str = "\
// ANCHOR: imports
use std::fmt;
// ANCHOR_END: imports

// ANCHOR: main
fn main() {
    model();
}
// ANCHOR_END: main
";

    const CHAPTER: &str = "\
# Chapter

```toml
{{#include ../generated/example.toml}}
```

```rust
{{#include ../examples/example/main.rs:imports}}
{{#include ../examples/example/model.rs:imports}}

{{#include ../examples/example/model.rs:model}}

{{#include ../examples/example/main.rs:main}}
```
";

    const CASE: &str = "\
[dependency-sets.reference]
ryft = { default-features = false }
ryft-optimizers = {}

[dependency-sets.xla]
ryft = { default-features = false, features = [\"xla\", \"triton\"] }

[[cases]]
id = \"example\"
backend = \"reference\"
sources = [\"example/main.rs:imports\", \"example/model.rs:imports\", \"example/model.rs:model\", \
           \"example/main.rs:main\"]
dependencies = \"reference\"
group = \"host\"
check = \"run\"
shown-in = [\"chapter.md\"]
";

    /// Returns the files of a small valid guide, with `cases` appended to the one valid case. The files are, in order,
    /// `cases.toml`, the two example sources, `SUMMARY.md` and the one chapter.
    fn guide(cases: &str) -> Vec<(&'static str, String)> {
        vec![
            ("docs/examples/cases.toml", format!("{CASE}{cases}")),
            ("docs/examples/example/model.rs", MODEL.to_string()),
            ("docs/examples/example/main.rs", MAIN.to_string()),
            ("docs/src/SUMMARY.md", "# Summary\n\n[Chapter](chapter.md)\n".to_string()),
            ("docs/src/chapter.md", CHAPTER.to_string()),
        ]
    }

    /// Returns the files of a small valid guide with a `ryft` manifest that declares the example target `demo`.
    fn guide_with_example(cases: &str) -> Vec<(&'static str, String)> {
        let mut files = guide(cases);
        let manifest = "[package]\nname = \"ryft\"\n\n[[example]]\nname = \"demo\"\npath = \"examples/demo.rs\"\n";
        files.push(("crates/ryft/Cargo.toml", manifest.to_string()));
        files.push(("crates/ryft/examples/demo.rs", "//! Demo.\n\nfn main() {\n    demo();\n}\n".to_string()));
        files
    }

    /// Returns the metadata of a workspace whose `ryft` package has the example targets `kernels_cutile`, which needs
    /// the feature `cutile`, and `models_import`, and whose other package has the example target `elsewhere`.
    fn example_workspace() -> Metadata {
        let mut ryft = package("ryft", json!({}), json!([]));
        ryft["targets"] = json!([
            { "name": "ryft", "kind": ["lib"] },
            { "name": "kernels_cutile", "kind": ["example"], "required-features": ["cutile"] },
            { "name": "models_import", "kind": ["example"] },
        ]);
        let mut other = package("other", json!({}), json!([]));
        other["targets"] = json!([{ "name": "elsewhere", "kind": ["example"] }]);
        metadata(vec![ryft, other])
    }

    /// Loads the inventory of `files`, keeping the directory alive alongside it.
    fn load(files: &[(&str, String)]) -> (TempDir, Repository, Result<Inventory, Error>) {
        let files = files.iter().map(|(path, text)| (*path, text.as_str())).collect::<Vec<_>>();
        let (directory, repository) = repository(&files);
        let inventory = Inventory::load(&repository);
        (directory, repository, inventory)
    }

    #[test]
    fn test_group_from_name() {
        assert_eq!(Group::from_name("host"), Some(Group::Host));
        assert_eq!(Group::from_name("xla-cpu"), Some(Group::XlaCpu));
        assert_eq!(Group::from_name("gpu"), None);
    }

    #[test]
    fn test_group_name() {
        assert_eq!(Group::Host.name(), "host");
        assert_eq!(Group::XlaCpu.name(), "xla-cpu");
    }

    #[test]
    fn test_check_name() {
        assert_eq!(Check::Run.name(), "run");
        assert_eq!(Check::CheckOnly.name(), "check-only");
        assert_eq!(
            Check::ExpectedFailure { expected_error: "E0308".to_string(), passes_with: "a".to_string() }.name(),
            "expected-failure",
        );
        assert_eq!(
            Check::EnvironmentRequired { environment: "a GPU".to_string(), type_check: true, manual: false }.name(),
            "environment-required",
        );
        assert_eq!(Check::Excerpt { of: "a".to_string() }.name(), "excerpt");
        assert_eq!(Check::Pending { reason: "later".to_string() }.name(), "pending");
    }

    #[test]
    fn test_check_is_built() {
        assert!(Check::Run.is_built());
        assert!(Check::CheckOnly.is_built());
        assert!(
            Check::ExpectedFailure { expected_error: "E0308".to_string(), passes_with: "a".to_string() }.is_built()
        );
        assert!(
            Check::EnvironmentRequired { environment: "a GPU".to_string(), type_check: true, manual: true }.is_built()
        );
        assert!(
            !Check::EnvironmentRequired { environment: "a GPU".to_string(), type_check: false, manual: false }
                .is_built()
        );
        assert!(!Check::Excerpt { of: "a".to_string() }.is_built());
        assert!(!Check::Pending { reason: "later".to_string() }.is_built());
    }

    #[test]
    fn test_doctest_belongs_to() {
        let doctests = "\n[[doctests]]\npackage = \"ryft-core\"\nfeatures = [\"serde\"]\ngroup = \"host\"\n";
        let (_directory, _repository, inventory) = load(&guide(doctests));
        let inventory = inventory.unwrap();
        let doctest = &inventory.doctests()[0];
        assert_eq!(doctest.package(), "ryft-core");
        assert_eq!(doctest.features(), ["serde"]);
        assert!(doctest.default_features());
        assert!(doctest.belongs_to(Group::Host));
        assert!(!doctest.belongs_to(Group::XlaCpu));
    }

    #[test]
    fn test_inventory_load() {
        let (_directory, _repository, inventory) = load(&guide(""));
        let inventory = inventory.unwrap();
        let case = &inventory.cases()[0];
        assert_eq!(case.identifier(), "example");
        assert_eq!(case.backend(), Some("reference"));
        assert_eq!(
            case.program(),
            "use std::fmt;\nuse ryft::Array;\n\nfn model() {}\n\nfn main() {\n    model();\n}\n",
        );
        assert_eq!(case.excerpt(), "fn main() {\n    model();\n}");
        assert_eq!(case.code_width(), GUIDE_CODE_WIDTH);
        assert_eq!(case.group(), Some(Group::Host));
        assert_eq!(case.check(), &Check::Run);
    }

    #[test]
    fn test_inventory_load_errors() {
        let duplicate = "[[cases]]\nid = \"example\"\nsources = [\"example/main.rs:main\"]\n\
                         dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"run\"\n\
                         shown-in = [\"chapter.md\"]\n";
        assert_eq!(message(load(&guide(duplicate)).2), "case `example`: duplicate identifier");

        // Each kind of check needs its own keys and rejects the keys of the other kinds.
        let record = |extra: &str| {
            format!(
                "[[cases]]\nid = \"other\"\nsources = [\"example/main.rs:main\"]\nshown-in = [\"chapter.md\"]\n{extra}",
            )
        };
        assert_eq!(
            message(load(&guide(&record("dependencies = \"reference\"\ngroup = \"host\"\n"))).2),
            "case `other`: missing `check`",
        );
        assert_eq!(
            message(load(&guide(&record("dependencies = \"nope\"\ngroup = \"host\"\ncheck = \"run\"\n"))).2),
            "case `other`: unknown dependency set `nope`",
        );
        assert_eq!(
            message(load(&guide(&record("dependencies = \"reference\"\ngroup = \"gpu\"\ncheck = \"run\"\n"))).2),
            "case `other`: `group` must be `host` or `xla-cpu`",
        );
        assert_eq!(
            message(load(&guide(&record("group = \"host\"\ncheck = \"run\"\n"))).2),
            "case `other`: missing `dependencies`",
        );
        assert_eq!(
            message(load(&guide(&record("dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"maybe\"\n"))).2),
            "case `other`: `check` must be `run`, `check-only`, `expected-failure`, `environment-required`, `excerpt` \
             or `pending`",
        );
        assert_eq!(
            message(
                load(&guide(&record(
                    "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"expected-failure\"\n\
                     passes-with = \"example\"\n",
                )))
                .2,
            ),
            "case `other`: `check = \"expected-failure\"` needs `expected-error`",
        );
        assert_eq!(
            message(
                load(&guide(&record(
                    "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"run\"\nexpected-error = \"E0308\"\n",
                )))
                .2,
            ),
            "case `other`: `expected-error` applies only to `check = \"expected-failure\"`",
        );
        assert_eq!(
            message(
                load(&guide(&record(
                    "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"environment-required\"\n"
                )))
                .2,
            ),
            "case `other`: `check = \"environment-required\"` needs `environment`",
        );
        assert_eq!(
            message(load(&guide(&record("check = \"pending\"\n"))).2),
            "case `other`: `check = \"pending\"` needs `reason`",
        );
        assert_eq!(
            message(load(&guide(&record("check = \"excerpt\"\n"))).2),
            "case `other`: `check = \"excerpt\"` needs `of`"
        );
        assert_eq!(
            message(
                load(&guide(&record(
                    "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"check-only\"\n\
                     expected-output = \"x.txt\"\n",
                )))
                .2,
            ),
            "case `other`: `expected-output` applies only to `check = \"run\"`",
        );

        // A required text must say something, because it explains the case to a reader.
        assert_eq!(
            message(load(&guide(&record("check = \"pending\"\nreason = \" \"\n"))).2),
            "case `other`: `reason` must not be empty",
        );
        assert_eq!(
            message(
                load(&guide(&record(
                    "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"environment-required\"\n\
                     environment = \"\"\n",
                )))
                .2,
            ),
            "case `other`: `environment` must not be empty",
        );
        assert_eq!(
            message(
                load(&guide(&record(
                    "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"expected-failure\"\n\
                     expected-error = \"\"\npasses-with = \"example\"\n",
                )))
                .2,
            ),
            "case `other`: `expected-error` must not be empty",
        );

        // The book compares the backend tab groups by name, so a misspelled backend would turn that check off.
        assert_eq!(
            message(
                load(&guide(&record(
                    "backend = \"XLA\"\ndependencies = \"reference\"\ngroup = \"host\"\ncheck = \"run\"\n",
                )))
                .2,
            ),
            "case `other`: `backend` must be `reference` or `xla`",
        );

        // Unknown keys are typos, not extensions.
        let unknown = "[[cases]]\nid = \"other\"\nsource = []\n";
        assert!(message(load(&guide(unknown)).2).contains("unknown field `source`"));

        // A doctest run belongs to a group.
        assert_eq!(
            message(load(&guide("\n[[doctests]]\npackage = \"ryft-core\"\ngroup = \"gpu\"\n")).2),
            "doctests of `ryft-core`: `group` must be `host` or `xla-cpu`",
        );
    }

    #[test]
    fn test_inventory_load_identifier_errors() {
        let record = |identifier: &str| {
            format!(
                "[[cases]]\nid = \"{identifier}\"\nsources = [\"example/main.rs:main\"]\ndependencies = \"reference\"\n\
                 group = \"host\"\ncheck = \"run\"\nshown-in = [\"chapter.md\"]\n",
            )
        };
        assert_eq!(message(load(&guide("[[cases]]\ncheck = \"run\"\n")).2), "case `<missing id>`: missing `id`");
        assert_eq!(
            message(load(&guide(&record("../escape"))).2),
            "case `../escape`: the identifier must start with a lowercase ASCII letter and hold only lowercase ASCII \
             letters, digits and `-`, because it names a Cargo package and a directory",
        );
        assert_eq!(
            message(load(&guide(&record("2-step"))).2),
            "case `2-step`: the identifier must start with a lowercase ASCII letter and hold only lowercase ASCII \
             letters, digits and `-`, because it names a Cargo package and a directory",
        );
        assert_eq!(
            message(load(&guide(&record("Upper"))).2),
            "case `Upper`: the identifier must start with a lowercase ASCII letter and hold only lowercase ASCII \
             letters, digits and `-`, because it names a Cargo package and a directory",
        );

        // A consumer package named after one of its dependencies would depend on itself.
        assert_eq!(
            message(load(&guide(&record("ryft-optimizers"))).2),
            "case `ryft-optimizers`: the identifier is the name of a package in a dependency set, and a consumer \
             package cannot depend on a package with its own name",
        );
    }

    #[test]
    fn test_inventory_load_chapter_errors() {
        // The book checks only the chapters of `SUMMARY.md`, so a case shown in an unlisted chapter is never compared.
        let mut files = guide("");
        files[0].1 = files[0].1.replace("shown-in = [\"chapter.md\"]", "shown-in = [\"unlisted.md\"]");
        files.push(("docs/src/unlisted.md", CHAPTER.to_string()));
        assert_eq!(
            message(load(&files).2),
            "case `example`: `unlisted.md` is not a chapter that `docs/src/SUMMARY.md` lists, so the book never checks \
             it",
        );

        let mut files = guide("");
        files[0].1 = files[0].1.replace("shown-in = [\"chapter.md\"]", "excerpted-in = [\"missing.md\"]");
        assert_eq!(
            message(load(&files).2),
            "case `example`: `missing.md` is not a chapter that `docs/src/SUMMARY.md` lists, so the book never checks \
             it",
        );
    }

    #[test]
    fn test_inventory_load_program_errors() {
        let case = |sources: &str| {
            format!(
                "[[cases]]\nid = \"other\"\nsources = {sources}\ndependencies = \"reference\"\ngroup = \"host\"\n\
                 check = \"run\"\nshown-in = [\"chapter.md\"]\n",
            )
        };
        assert_eq!(
            message(load(&guide(&case("[\"example/model.rs:model\"]"))).2),
            "case `other`: the assembled program has 0 `main` functions and needs exactly one",
        );
        assert_eq!(
            message(load(&guide(&case("[\"example/main.rs:main\", \"example/main.rs:main\"]"))).2),
            "case `other`: the assembled program has 2 `main` functions and needs exactly one",
        );
        assert_eq!(
            message(load(&guide(&case("[\"example/main.rs:missing\"]"))).2),
            "case `other`: `example/main.rs` has no region `missing` (it has imports, main)",
        );
        assert_eq!(
            message(load(&guide(&case("[\"example/gone.rs:main\"]"))).2),
            "case `other`: `example/gone.rs` does not exist under `docs/examples`",
        );
        assert_eq!(
            message(load(&guide(&case("[\"example/main.rs\"]"))).2),
            "case `other`: `example/main.rs` must name a region, because a whole Rust file carries its region markers",
        );
        assert_eq!(message(load(&guide(&case("[]"))).2), "case `other`: `sources` is empty");

        // A file without markers lists no regions.
        let mut files = guide(&case("[\"example/plain.rs:main\"]"));
        files.push(("docs/examples/example/plain.rs", "fn main() {}\n".to_string()));
        assert_eq!(message(load(&files).2), "case `other`: `example/plain.rs` has no region `main` (it has none)");

        // An asynchronous `main` counts as the program's `main`.
        let mut files = guide(&case("[\"example/asynchronous.rs:main\"]"));
        files.push((
            "docs/examples/example/asynchronous.rs",
            "// ANCHOR: main\n#[tokio::main]\nasync fn main() {}\n// ANCHOR_END: main\n".to_string(),
        ));
        let (_directory, _repository, inventory) = load(&files);
        assert_eq!(inventory.unwrap().cases()[1].program(), "#[tokio::main]\nasync fn main() {}\n");
    }

    #[test]
    fn test_inventory_load_unreferenced_case() {
        let unreferenced = "[[cases]]\nid = \"other\"\nsources = [\"example/main.rs:main\"]\n\
                            dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"run\"\n";
        assert_eq!(
            message(load(&guide(unreferenced)).2),
            "case `other`: no chapter, README or example target shows this case, so nobody can copy what it checks",
        );
    }

    #[test]
    fn test_inventory_load_expected_failure() {
        let failure = |passes_with: &str| {
            format!(
                "[[cases]]\nid = \"broken\"\nsources = [\"example/main.rs:main\"]\ndependencies = \"reference\"\n\
                 group = \"host\"\ncheck = \"expected-failure\"\nexpected-error = \"E0425\"\n\
                 passes-with = \"{passes_with}\"\nshown-in = [\"chapter.md\"]\n",
            )
        };
        let (_directory, _repository, inventory) = load(&guide(&failure("example")));
        assert_eq!(
            inventory.unwrap().cases()[1].check(),
            &Check::ExpectedFailure { expected_error: "E0425".to_string(), passes_with: "example".to_string() },
        );
        assert_eq!(message(load(&guide(&failure("nobody"))).2), "case `broken`: `passes-with` names no case `nobody`");
        assert_eq!(
            message(load(&guide(&failure("broken"))).2),
            "case `broken`: `passes-with` must name a case that runs or type-checks, and `broken` is \
             `expected-failure`",
        );
    }

    #[test]
    fn test_inventory_load_environment_required() {
        let case = "[[cases]]\nid = \"device\"\nsources = [\"example/main.rs:main\"]\ndependencies = \"xla\"\n\
                    group = \"xla-cpu\"\ncheck = \"environment-required\"\nenvironment = \"a GPU\"\n\
                    shown-in = [\"chapter.md\"]\n";
        let (_directory, _repository, inventory) = load(&guide(case));
        assert_eq!(
            inventory.unwrap().cases()[1].check(),
            &Check::EnvironmentRequired { environment: "a GPU".to_string(), type_check: true, manual: false },
        );

        // A manual launch and a portable type check are independent choices.
        let (_directory, _repository, inventory) = load(&guide(&format!("{case}manual = true\n")));
        assert_eq!(
            inventory.unwrap().cases()[1].check(),
            &Check::EnvironmentRequired { environment: "a GPU".to_string(), type_check: true, manual: true },
        );
        assert_eq!(
            message(load(&guide("manual = true\n")).2),
            "case `example`: `manual` applies only to `check = \"environment-required\"`",
        );
    }

    #[test]
    fn test_inventory_load_excerpt() {
        let excerpt = |region: &str, of: &str| {
            format!(
                "[[cases]]\nid = \"part\"\nsources = [\"{region}\"]\ncheck = \"excerpt\"\nof = \"{of}\"\n\
                 excerpted-in = [\"chapter.md\"]\n",
            )
        };
        let (_directory, _repository, inventory) = load(&guide(&excerpt("example/model.rs:model", "example")));
        assert_eq!(inventory.unwrap().cases()[1].check(), &Check::Excerpt { of: "example".to_string() });

        let mut files = guide(&excerpt("example/other.rs:part", "example"));
        files.push((
            "docs/examples/example/other.rs",
            "// ANCHOR: part\nfn other() {}\n// ANCHOR_END: part\n".to_string(),
        ));
        assert_eq!(
            message(load(&files).2),
            "case `part`: the excerpt does not occur in the assembled program of `example`. It starts with `fn \
             other() {}`",
        );

        // An excerpt names a program that a check builds.
        assert_eq!(
            message(load(&guide(&excerpt("example/model.rs:model", "nobody"))).2),
            "case `part`: `of` names no case `nobody`",
        );
        let pending = "[[cases]]\nid = \"later\"\nsources = [\"example/main.rs:main\"]\ncheck = \"pending\"\n\
                       reason = \"needs a GPU job\"\nshown-in = [\"chapter.md\"]\n";
        assert_eq!(
            message(load(&guide(&format!("{pending}{}", excerpt("example/main.rs:main", "later")))).2),
            "case `part`: `of` must name a checked program, and `later` is `pending`",
        );
    }

    #[test]
    fn test_inventory_load_excerpt_only_reference() {
        // A README can show just the model from a complete consumer that no chapter needs to reproduce.
        let mut files = guide(
            "[[cases]]\nid = \"part\"\nmarkdown = { path = \"README.md\", heading = \"Demo\", index = 1 }\n\
             check = \"excerpt\"\nof = \"example\"\n",
        );
        files[0].1 = files[0].1.replace("shown-in = [\"chapter.md\"]\n", "");
        files.push(("README.md", "# Demo\n\n```rust\nfn model() {}\n```\n".to_string()));
        let (_directory, _repository, inventory) = load(&files);
        let inventory = inventory.unwrap();
        assert_eq!(inventory.cases()[0].check(), &Check::Run);
        assert_eq!(inventory.cases()[1].check(), &Check::Excerpt { of: "example".to_string() });
    }

    #[test]
    fn test_inventory_load_example_target() {
        let target = "[[cases]]\nid = \"example-demo\"\nexample = \"demo\"\ngroup = \"host\"\ncheck = \"run\"\n";
        let (_directory, _repository, inventory) = load(&guide_with_example(target));
        let inventory = inventory.unwrap();
        let case = &inventory.cases()[1];
        assert_eq!(case.example_target(), Some("demo"));
        assert_eq!(case.program(), "//! Demo.\n\nfn main() {\n    demo();\n}\n");
        assert_eq!(case.excerpt(), "//! Demo.\n\nfn main() {\n    demo();\n}");
        assert_eq!(case.dependencies(), None);
        assert_eq!(inventory.cases()[0].example_target(), None);

        // An excerpt may come from the source of an example target.
        let excerpt = "[[cases]]\nid = \"part\"\nmarkdown = { path = \"README.md\", heading = \"Demo\", index = 1 }\n\
                       check = \"excerpt\"\nof = \"example-demo\"\n";
        let mut files = guide_with_example(&format!("{target}{excerpt}"));
        files.push(("README.md", "# Demo\n\n```rust\nfn main() {\n    demo();\n```\n".to_string()));
        let (_directory, _repository, inventory) = load(&files);
        assert_eq!(inventory.unwrap().cases()[2].check(), &Check::Excerpt { of: "example-demo".to_string() });

        assert_eq!(
            message(load(&guide_with_example(&target.replace("check", "dependencies = \"reference\"\ncheck"))).2),
            "case `example-demo`: `dependencies` does not apply to an example target, which builds with the manifest \
             of `ryft`",
        );
        assert_eq!(
            message(load(&guide_with_example(&target.replace("\"run\"", "\"check-only\"\nlibrary = true"))).2),
            "case `example-demo`: `library` does not apply to an example target",
        );
        assert_eq!(
            message(
                load(&guide_with_example(&target.replace(
                    "\"run\"",
                    "\"expected-failure\"\nexpected-error = \"E0308\"\npasses-with = \"example\""
                ),))
                .2,
            ),
            "case `example-demo`: an example target cannot be an expected failure",
        );
        assert_eq!(
            message(load(&guide_with_example(&target.replace("\"demo\"", "\"gone\""))).2),
            "case `example-demo`: `ryft` declares no example target `gone` with a `path`",
        );
        assert_eq!(
            message(
                load(&guide_with_example(&target.replace("example = \"demo\"\n", "dependencies = \"reference\"\n"))).2
            ),
            "case `example-demo`: missing `sources`, `markdown` or `example`",
        );

        // A guide snippet that names an example target would count as covering it without building it.
        assert_eq!(
            message(
                load(&guide_with_example(
                    &target
                        .replace("example = \"demo\"\n", "example = \"demo\"\nsources = [\"example/main.rs:main\"]\n"),
                ))
                .2,
            ),
            "case `example-demo`: has more than one of `sources`, `markdown` and `example`, and needs one of them",
        );
    }

    #[test]
    fn test_inventory_load_library() {
        let readme = "# Crate\n\n## Library\n\n```rust\npub fn one() -> u32 {\n    1\n}\n```\n\n## Program\n\n\
                      ```rust\nfn main() {}\n```\n\n## Public Program\n\n```rust\npub fn main() {}\n```\n";
        let record = |heading: &str, check: &str| {
            format!(
                "[[cases]]\nid = \"library\"\n\
                 markdown = {{ path = \"README.md\", heading = \"{heading}\", index = 1 }}\n\
                 dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"{check}\"\nlibrary = true\n",
            )
        };
        let load_record = |record: String| {
            let mut files = guide(&record);
            files.push(("README.md", readme.to_string()));
            load(&files)
        };
        let (_directory, _repository, inventory) = load_record(record("Library", "check-only"));
        assert!(inventory.unwrap().cases()[1].library());
        assert_eq!(
            message(load_record(record("Program", "check-only")).2),
            "case `library`: the library has 1 `main` functions and needs none",
        );
        assert_eq!(
            message(load_record(record("Public Program", "check-only")).2),
            "case `library`: the library has 1 `main` functions and needs none",
        );
        assert_eq!(
            message(load_record(record("Library", "run")).2),
            "case `library`: `library` applies only to `check = \"check-only\"` and `check = \"environment-required\"`",
        );
    }

    #[test]
    fn test_inventory_load_expected_output_text() {
        let readme = "# Crate\n\n## Example\n\n```rust\nfn main() {\n    println!(\"hi\");\n}\n```\n";
        let record = |extra: &str| {
            format!(
                "[[cases]]\nid = \"readme\"\nmarkdown = {{ path = \"README.md\", heading = \"Example\", index = 1 }}\n\
                 dependencies = \"reference\"\ngroup = \"host\"\n{extra}",
            )
        };
        let load_record = |extra: &str| {
            let mut files = guide(&record(extra));
            files.push(("README.md", readme.to_string()));
            files.push(("docs/examples/example/output.txt", "hi\n".to_string()));
            load(&files)
        };
        let (_directory, _repository, inventory) = load_record("check = \"run\"\nexpected-output-text = \"hi\\n\"\n");
        assert_eq!(inventory.unwrap().cases()[1].expected_output_text(), Some("hi\n"));
        assert_eq!(
            message(load_record("check = \"check-only\"\nexpected-output-text = \"hi\"\n").2),
            "case `readme`: `expected-output-text` applies only to `check = \"run\"`",
        );
        assert_eq!(
            message(
                load_record(
                    "check = \"run\"\nexpected-output = \"example/output.txt\"\nexpected-output-text = \"hi\"\n"
                )
                .2,
            ),
            "case `readme`: has both `expected-output` and `expected-output-text`, and may have one of them",
        );
        assert_eq!(
            message(load_record("check = \"run\"\nexpected-output = \"example/missing.txt\"\n").2),
            "case `readme`: expected output `example/missing.txt` does not exist",
        );
    }

    #[test]
    fn test_inventory_load_rustfmt_exemption() {
        let readme = "# Crate\n\n## Example\n\n```rust\nfn main() {}\n```\n";
        let markdown = "[[cases]]\nid = \"readme\"\n\
                        markdown = { path = \"README.md\", heading = \"Example\", index = 1 }\n\
                        dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"run\"\n";
        let load_record = |record: String| {
            let mut files = guide(&record);
            files.push(("README.md", readme.to_string()));
            load(&files)
        };
        let (_directory, _repository, inventory) =
            load_record(format!("{markdown}rustfmt-exemption = \"wrapped by hand\"\n"));
        assert_eq!(inventory.unwrap().cases()[1].rustfmt_exemption(), Some("wrapped by hand"));
        assert_eq!(
            message(load_record(format!("{markdown}rustfmt-exemption = \" \"\n")).2),
            "case `readme`: `rustfmt-exemption` must state why the README block is not formatted",
        );

        // A guide program is formatted at its source, so it cannot be exempt.
        let mut files = guide("");
        files[0].1.push_str("rustfmt-exemption = \"wrapped by hand\"\n");
        assert_eq!(message(load(&files).2), "case `example`: `rustfmt-exemption` applies only to a `markdown` program");
    }

    #[test]
    fn test_inventory_load_markdown_source() {
        let readme = "# Crate\n\n## Example\n\n```rust\nfn main() {\n    println!(\"hi\");\n}\n```\n";
        let markdown = "[[cases]]\nid = \"readme\"\nowner = \"crate-a\"\n\
                        markdown = { path = \"crates/a/README.md\", heading = \"Example\", index = 1 }\n\
                        dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"run\"\n";
        let mut files = guide(markdown);
        files.push(("crates/a/README.md", readme.to_string()));
        let (_directory, _repository, inventory) = load(&files);
        let inventory = inventory.unwrap();
        let case = &inventory.cases()[1];
        assert_eq!(case.program(), "fn main() {\n    println!(\"hi\");\n}\n");
        assert_eq!(case.excerpt(), "fn main() {\n    println!(\"hi\");\n}");
        assert_eq!(case.code_width(), WORKSPACE_CODE_WIDTH);

        let mut files = guide(&markdown.replace("index = 1", "index = 2"));
        files.push(("crates/a/README.md", readme.to_string()));
        assert_eq!(
            message(load(&files).2),
            "case `readme`: `crates/a/README.md` has 1 Rust blocks under the heading `Example`, so there is no block 2",
        );
        let mut files = guide(&markdown.replace("\"Example\"", "\"Usage\""));
        files.push(("crates/a/README.md", readme.to_string()));
        assert_eq!(message(load(&files).2), "case `readme`: `crates/a/README.md` has no heading `Usage`");
        let mut files = guide(markdown);
        files.push(("crates/a/README.md", format!("{readme}\n## Example\n")));
        assert_eq!(
            message(load(&files).2),
            "case `readme`: `crates/a/README.md` has 2 headings `Example`, so the block is ambiguous",
        );
        assert_eq!(message(load(&guide(markdown)).2), "case `readme`: `crates/a/README.md` does not exist");
    }

    #[test]
    fn test_inventory_load_dependency_set_errors() {
        let mut files = guide("");
        files[0].1 = files[0].1.replace("ryft-optimizers = {}", "ryft-optimizers = { path = \"../optimizers\" }");
        assert_eq!(message(load(&files).2), "dependency set `reference`: `ryft-optimizers`: unsupported keys path");

        let mut files = guide("");
        files[0].1 = files[0].1.replace("ryft-optimizers = {}", "ryft-optimizers = { default-features = \"no\" }");
        assert_eq!(
            message(load(&files).2),
            "dependency set `reference`: `ryft-optimizers`: `default-features` must be a boolean",
        );

        let mut files = guide("");
        files[0].1 = files[0].1.replace("ryft-optimizers = {}", "ryft-optimizers = { features = [1] }");
        assert_eq!(
            message(load(&files).2),
            "dependency set `reference`: `ryft-optimizers`: `features` must be an array of strings",
        );

        let mut files = guide("");
        files[0].1 = files[0].1.replace("ryft-optimizers = {}", "ryft-optimizers = 1");
        assert_eq!(
            message(load(&files).2),
            "dependency set `reference`: `ryft-optimizers`: must be a table such as `{ default-features = false }`",
        );

        let mut files = guide("");
        files[0].1 = format!("[dependency-sets]\nbroken = 1\n\n{}", files[0].1);
        assert_eq!(message(load(&files).2), "dependency set `broken`: must be a table of packages");
    }

    #[test]
    fn test_inventory_select() {
        let (_directory, _repository, inventory) = load(&guide(""));
        let inventory = inventory.unwrap();
        assert_eq!(inventory.select(&[]).unwrap().len(), 1);
        assert_eq!(inventory.select(&["example".to_string()]).unwrap()[0].identifier(), "example");
        assert_eq!(message(inventory.select(&["b".to_string(), "a".to_string()])), "no case named a, b");
    }

    #[test]
    fn test_inventory_select_group() {
        let other = "[[cases]]\nid = \"other\"\nsources = [\"example/main.rs:main\"]\ndependencies = \"xla\"\n\
                     group = \"xla-cpu\"\ncheck = \"run\"\nshown-in = [\"chapter.md\"]\n";
        let part = "[[cases]]\nid = \"part\"\nsources = [\"example/model.rs:model\"]\ncheck = \"excerpt\"\n\
                    of = \"example\"\nexcerpted-in = [\"chapter.md\"]\n";
        let (_directory, _repository, inventory) = load(&guide(&format!("{other}{part}")));
        let inventory = inventory.unwrap();
        let host = inventory.select_group(&[], Group::Host).unwrap();
        assert_eq!(host.len(), 1);
        assert_eq!(host[0].identifier(), "example");
        let xla = inventory.select_group(&["other".to_string()], Group::XlaCpu).unwrap();
        assert_eq!(xla.len(), 1);
        assert_eq!(xla[0].identifier(), "other");

        let mismatch = "case `other` belongs to group `xla-cpu` and cannot be selected for `host`";
        assert_eq!(message(inventory.select_group(&["other".to_string()], Group::Host)), mismatch);
        assert_eq!(
            message(inventory.select_group(&["example".to_string(), "other".to_string()], Group::Host)),
            mismatch,
        );
        assert_eq!(
            message(inventory.select_group(&["part".to_string()], Group::Host)),
            "case `part` has no group and cannot be selected for `host`",
        );
    }

    #[test]
    fn test_inventory_pending() {
        let pending = "[[cases]]\nid = \"later\"\n\
                       markdown = { path = \"README.md\", heading = \"Example\", index = 1 }\n\
                       check = \"pending\"\nreason = \"needs a GPU job\"\n";
        let mut files = guide(pending);
        files.push(("README.md", "# Example\n\n```rust\nlet x = 1;\n```\n".to_string()));
        let (_directory, _repository, inventory) = load(&files);
        let inventory = inventory.unwrap();
        assert_eq!(inventory.pending().iter().map(|case| case.identifier()).collect::<Vec<_>>(), ["later"]);
        assert_eq!(inventory.cases()[1].check(), &Check::Pending { reason: "needs a GPU job".to_string() });
    }

    #[test]
    fn test_inventory_dependency_entries() {
        let xla = "[[cases]]\nid = \"compiled\"\nsources = [\"example/main.rs:main\"]\ndependencies = \"xla\"\n\
                   group = \"xla-cpu\"\ncheck = \"check-only\"\nshown-in = [\"chapter.md\"]\n";
        let (_directory, _repository, inventory) = load(&guide(xla));
        let inventory = inventory.unwrap();
        let source = |package: &str| Ok(vec![format!("path = \"/checkout/{package}\"")]);
        assert_eq!(
            inventory.dependency_entries(&inventory.cases()[0], source).unwrap(),
            "[dependencies.ryft]\npath = \"/checkout/ryft\"\ndefault-features = false\n\n\
             [dependencies.ryft-optimizers]\npath = \"/checkout/ryft-optimizers\"\n",
        );
        assert_eq!(
            inventory.dependency_entries(&inventory.cases()[1], source).unwrap(),
            "[dependencies.ryft]\npath = \"/checkout/ryft\"\ndefault-features = false\n\
             features = [\"xla\", \"triton\"]\n",
        );
    }

    #[test]
    fn test_inventory_dependency_entries_version() {
        let mut files = guide("");
        files[0].1 = files[0].1.replace("ryft-optimizers = {}", "tempfile = { version = \"3.27.0\" }");
        let (_directory, _repository, inventory) = load(&files);
        let inventory = inventory.unwrap();
        let source = |package: &str| Ok(vec![format!("path = \"/checkout/{package}\"")]);
        assert_eq!(
            inventory.dependency_entries(&inventory.cases()[0], source).unwrap(),
            "[dependencies.ryft]\npath = \"/checkout/ryft\"\ndefault-features = false\n\n\
             [dependencies.tempfile]\nversion = \"3.27.0\"\n",
        );
        files[0].1 = files[0].1.replace("\"3.27.0\"", "3");
        assert_eq!(message(load(&files).2), "dependency set `reference`: `tempfile`: `version` must be a string");
    }

    #[test]
    fn test_inventory_displayed_dependency_entries() {
        let (_directory, _repository, inventory) = load(&guide(""));
        let inventory = inventory.unwrap();
        let development = Edition::Development { commit: "0123".to_string(), dirty: false };
        assert_eq!(
            inventory.displayed_dependency_entries(&inventory.cases()[0], &development).unwrap(),
            "[dependencies.ryft]\ngit = \"https://github.com/eaplatanios/ryft\"\nrev = \"0123\"\n\
             default-features = false\n\n[dependencies.ryft-optimizers]\n\
             git = \"https://github.com/eaplatanios/ryft\"\nrev = \"0123\"\n",
        );

        // A release book names the version of each package, which need not be the facade's.
        let release = Edition::Release(release(true));
        assert_eq!(
            inventory.displayed_dependency_entries(&inventory.cases()[0], &release).unwrap(),
            "[dependencies.ryft]\nversion = \"0.0.4\"\ndefault-features = false\n\n\
             [dependencies.ryft-optimizers]\nversion = \"0.0.2\"\n",
        );
    }

    #[test]
    fn test_inventory_validate_includes() {
        let (_directory, repository, inventory) = load(&guide(""));
        inventory.unwrap().validate_includes(&repository).unwrap();

        // An include that names a missing region fails before mdBook renders it as an empty block.
        let mut files = guide("");
        files[4].1 = files[4].1.replace("model.rs:model", "model.rs:modle");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_includes(&repository)),
            "docs/src/chapter.md: `example/model.rs` has no region `modle` (it has imports, model)",
        );

        // An include of a missing file fails.
        let mut files = guide("");
        files[4].1.push_str("\n```text\n{{#include ../examples/example/missing.txt}}\n```\n");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_includes(&repository)),
            "docs/src/chapter.md: included file `example/missing.txt` does not exist under `docs/examples`",
        );

        // Generated dependency entries must name a case.
        let mut files = guide("");
        files[4].1 = files[4].1.replace("generated/example.toml", "generated/other.toml");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_includes(&repository)),
            "docs/src/chapter.md: include of `generated/other.toml` names no case in `cases.toml`",
        );

        // An include outside `docs/examples` and `docs/generated` is rejected.
        let mut files = guide("");
        files[4].1.push_str("{{#include ../../README.md}}\n");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_includes(&repository)),
            "docs/src/chapter.md: include `../../README.md` must point into `docs/examples` or `docs/generated`",
        );

        // A line range escapes the region checks, so it is rejected.
        let mut files = guide("");
        files[4].1.push_str("{{#include ../examples/example/main.rs:2:4}}\n");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_includes(&repository)),
            "docs/src/chapter.md: `{{#include ../examples/example/main.rs:2:4}}` is not supported, because the guide \
             includes only whole files and named regions",
        );
    }

    #[test]
    fn test_inventory_validate_region_use() {
        let (_directory, repository, inventory) = load(&guide(""));
        inventory.unwrap().validate_region_use(&repository).unwrap();

        let mut files = guide("");
        files[1].1.push_str("// ANCHOR: stale\nfn stale() {}\n// ANCHOR_END: stale\n");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_region_use(&repository)),
            "docs/examples/example/model.rs: region `stale` is not used by any case or chapter",
        );
    }

    #[test]
    fn test_inventory_validate_copies() {
        let copy = |body: &str| {
            format!("# Crate\n\n## Example\n\n```rust\n{body}```\n\n## Other\n\n```rust\nfn unrelated() {{}}\n```\n")
        };
        let program = "use std::fmt;\nuse ryft::Array;\n\nfn model() {}\n\nfn main() {\n    model();\n}\n";
        let mut files = guide("");
        files[0]
            .1
            .push_str("copies = [{ path = \"crates/a/README.md\", heading = \"Example\", index = 1 }]\n");
        files.push(("crates/a/README.md", copy(program)));
        let (_directory, repository, inventory) = load(&files);
        let inventory = inventory.unwrap();
        inventory.validate_copies(&repository, false).unwrap();
        assert_eq!(inventory.validate_copies(&repository, true).unwrap(), Vec::<String>::new());

        // Line endings and a missing final newline are not differences.
        let readme = repository.root().join("crates/a/README.md");
        std::fs::write(&readme, copy(program).replace('\n', "\r\n")).unwrap();
        inventory.validate_copies(&repository, false).unwrap();

        // A stale copy fails and `sync` rewrites it in place, leaving the rest of the file alone.
        std::fs::write(&readme, copy(&program.replace("model();", "other();"))).unwrap();
        assert_eq!(
            message(inventory.validate_copies(&repository, false)),
            "case `example`: the Rust block 1 under `Example` in `crates/a/README.md` differs from the assembled \
             program, so run `ryft-docs sync` to rewrite it. The first difference is in line 7\n    assembled:     \
             model();\n    copy:     other();",
        );
        assert_eq!(inventory.validate_copies(&repository, true).unwrap(), ["crates/a/README.md"]);
        assert_eq!(std::fs::read_to_string(&readme).unwrap(), copy(program));
        inventory.validate_copies(&repository, false).unwrap();
    }

    #[test]
    fn test_inventory_validate_readmes() {
        let readme =
            "# Crate\n\n## Example\n\n```rust\nfn main() {}\n```\n\n## More\n\n```rust,ignore\nlet x = 1;\n```\n";
        let claim = |index: usize, heading: &str| {
            format!(
                "[[cases]]\nid = \"readme-{index}\"\n\
                 markdown = {{ path = \"crates/a/README.md\", heading = \"{heading}\", index = 1 }}\n\
                 check = \"pending\"\nreason = \"later\"\n",
            )
        };
        let readmes = "\n[[readmes]]\npath = \"crates/a/README.md\"\n";

        // Every Rust block is claimed exactly once.
        let mut files = guide(&format!("{}{}{readmes}", claim(1, "Example"), claim(2, "More")));
        files.push(("crates/a/README.md", readme.to_string()));
        let (_directory, repository, inventory) = load(&files);
        inventory.unwrap().validate_readmes(&repository).unwrap();

        // A block that no case claims fails, naming its line and heading.
        let mut files = guide(&format!("{}{readmes}", claim(1, "Example")));
        files.push(("crates/a/README.md", readme.to_string()));
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_readmes(&repository)),
            "crates/a/README.md: the Rust block at line 11 under `More` is not registered in `cases.toml`. Give it a \
             case with `markdown` or list it in the `copies` of the case it copies",
        );

        // A block that two cases claim fails.
        let mut files = guide(&format!("{}{}{}{readmes}", claim(1, "Example"), claim(2, "More"), claim(3, "More")));
        files.push(("crates/a/README.md", readme.to_string()));
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_readmes(&repository)),
            "crates/a/README.md: the Rust block at line 11 under `More` is claimed by several cases (readme-2, \
             readme-3)",
        );

        // A README listed twice or missing is an inventory error.
        let mut files = guide(&format!("{readmes}{readmes}"));
        files.push(("crates/a/README.md", readme.to_string()));
        assert_eq!(message(load(&files).2), "`cases.toml` lists the README `crates/a/README.md` twice");
        assert_eq!(
            message(load(&guide(readmes)).2),
            "`cases.toml` lists the README `crates/a/README.md`, which does not exist",
        );
    }

    #[test]
    fn test_inventory_validate_owners() {
        let (_directory, _repository, inventory) = load(&guide(""));
        let mut inventory = inventory.unwrap();
        let workspace = metadata(vec![package("ryft", json!({}), json!([]))]);
        inventory.validate_owners(&workspace).unwrap();
        inventory.cases[0].owner = Some("guide".to_string());
        inventory.validate_owners(&workspace).unwrap();
        inventory.cases[0].owner = Some("ryft".to_string());
        inventory.validate_owners(&workspace).unwrap();
        inventory.cases[0].owner = Some("ryft-nope".to_string());
        assert_eq!(
            message(inventory.validate_owners(&workspace)),
            "case `example`: owner `ryft-nope` is neither a workspace package nor `guide`",
        );

        // A doctest package must be a workspace package, even when a selected case skips the doctests.
        let (_directory, _repository, inventory) =
            load(&guide("\n[[doctests]]\npackage = \"ryft-nope\"\ngroup = \"host\"\n"));
        assert_eq!(
            message(inventory.unwrap().validate_owners(&workspace)),
            "doctests: `ryft-nope` is not a workspace package",
        );
    }

    #[test]
    fn test_inventory_validate_example_targets() {
        let workspace = example_workspace();
        assert_eq!(
            example_targets(&workspace).unwrap().into_iter().collect::<Vec<_>>(),
            [("kernels_cutile", &["cutile".to_string()][..]), ("models_import", &[][..])],
        );
        assert_eq!(message(example_targets(&metadata(Vec::new()))), "`cargo metadata` lists no package `ryft`");

        let extra = |identifier: &str| {
            format!(
                "[[cases]]\nid = \"{identifier}\"\nsources = [\"example/main.rs:main\"]\ndependencies = \"reference\"\n\
                 group = \"host\"\ncheck = \"run\"\nshown-in = [\"chapter.md\"]\n",
            )
        };
        let mut files = guide(&format!("{}{}", extra("second"), extra("third")));
        files[0].1 = format!("require-example-targets = true\n\n{}", files[0].1);
        let (_directory, _repository, inventory) = load(&files);
        let mut inventory = inventory.unwrap();
        assert!(inventory.require_example_targets());
        assert_eq!(
            message(inventory.validate_example_targets(&workspace)),
            "example target `kernels_cutile` of `ryft` has no case with `example = \"kernels_cutile\"`",
        );
        inventory.cases[0].source = ProgramSource::Example("kernels_cutile".to_string());
        inventory.cases[1].source = ProgramSource::Example("models_import".to_string());
        inventory.validate_example_targets(&workspace).unwrap();
        inventory.cases[2].source = ProgramSource::Example("gone".to_string());
        assert_eq!(
            message(inventory.validate_example_targets(&workspace)),
            "case `third`: `ryft` has no example target `gone`",
        );
    }

    #[test]
    fn test_contains_lines() {
        let program = "fn a() {\n    one();\n\n    if two() {\n        three();\n    }\n}\n";
        assert!(contains_lines(program, &["    one();", "", "    if two() {"]));
        assert!(!contains_lines(program, &[]));
        assert!(!contains_lines(program, &[""]));
        assert!(!contains_lines(program, &["two();"]));
        assert!(!contains_lines(program, &["    if two() {", "    one();"]));

        // A fragment may leave out the indentation that all of its lines share.
        assert!(contains_lines(program, &["one();", "", "if two() {", "    three();", "}"]));
        assert!(contains_lines(program, &["three();"]));

        // Lines that leave out different amounts, or that are indented further than the program, do not match.
        assert!(!contains_lines(program, &["if two() {", "three();"]));
        assert!(!contains_lines(program, &["        one();"]));

        // A fragment may open with the imports that its lines need, however the program groups them.
        let program = "use a::{b, c::{self, d as e}};\nuse f::g;\n\nfn h() {\n    one();\n    two();\n}\n";
        assert!(contains_lines(program, &["use a::b;", "use f::g;", "", "one();", "two();"]));
        assert!(contains_lines(program, &["use a::c;", "", "use a::c::d as e;", "", "two();"]));
        assert!(contains_lines(program, &["use a::{", "    b,", "    c,", "};", "one();"]));
        assert!(contains_lines(program, &["use f::g;"]));
        assert!(contains_lines(program, &["use f::g;", "", "fn h() {"]));

        // An import that the program lacks, lines that the program lacks and an unfinished statement do not match.
        assert!(!contains_lines(program, &["use a::d;", "", "one();"]));
        assert!(!contains_lines(program, &["use a::c::d;", "", "one();"]));
        assert!(!contains_lines(program, &["use a::b;", "", "three();"]));
        assert!(!contains_lines(program, &["use a::{", "    b,"]));
        assert!(!contains_lines(program, &["one();", "use a::b;"]));
    }

    #[test]
    fn test_contains_excerpt() {
        let program = concat!(
            "use a::{b, c};\n\nfn d() {\n    let (e, f) =\n        b::g(&h.i(), \"j  k\")?;\n",
            "    let l = c(|m| Ok(n(m, 1)?), o.p())?;\n}\n",
        );

        // Everything that occurs as lines is contained.
        assert!(contains_excerpt(program, &["use a::b;", "", "let (e, f) =", "    b::g(&h.i(), \"j  k\")?;"]));

        // A statement may be laid out differently from the program, in either direction.
        assert!(contains_excerpt(program, &["let (e, f) = b::g(&h.i(), \"j  k\")?;"]));
        assert!(contains_excerpt(program, &["let l = c(", "    |m| Ok(n(m, 1)?),", "    o.p(),", ")?;"]));
        assert!(contains_excerpt(program, &["use a::c;", "", "let l = c(|m| Ok(n(m, 1)?), o.p())?;"]));

        // Other tokens, other spaces in a string literal, a missing import and an empty fragment are not contained.
        assert!(!contains_excerpt(program, &["let (e, f) = b::g(&h.i(), \"j k\")?;"]));
        assert!(!contains_excerpt(program, &["let l = c(|m| Ok(n(m, 2)?), o.p())?;"]));
        assert!(!contains_excerpt(program, &["let l = c(|m| Ok(n(m, 1)?), o.p(),,)?;"]));
        assert!(!contains_excerpt(program, &["use a::q;", "", "let l = c(|m| Ok(n(m, 1)?), o.p())?;"]));
        assert!(!contains_excerpt(program, &["use a::{", "    b,"]));
        assert!(!contains_excerpt(program, &[]));
        assert!(!contains_excerpt(program, &[""]));
    }

    #[test]
    fn test_layout_tokens() {
        assert_eq!(
            layout_tokens("  let a_1 = b(\n    c,\n    [d, e,],\n);\n"),
            ["let", "a_1", "=", "b", "(", "c", ",", "[", "d", ",", "e", "]", ")", ";"]
        );
        assert_eq!(
            layout_tokens(r#"f("a  \" b", 'c') // d"#),
            ["f", "(", r#""a  \" b""#, ",", "'", "c", "'", ")", "/", "/", "d"]
        );
        assert_eq!(layout_tokens("\"open"), ["\"open"]);
        assert!(layout_tokens(" \n ").is_empty());
    }

    #[test]
    fn test_imported_paths() {
        assert_eq!(imported_paths("use a::b;"), ["a::b"]);
        assert_eq!(
            imported_paths("pub use a::{b, c::{self, d  as  e}, f::*,};"),
            ["a::b", "a::c", "a::c::d as e", "a::f::*"]
        );
        assert_eq!(
            import_statements(&["use a::{", "    b,", "};", "", "fn c() {", "    use d::e;", "}"]),
            ["use a::{b,};", "use d::e;"]
        );
    }

    #[test]
    fn test_chapters() {
        let (_directory, repository) = repository(&[
            ("docs/src/SUMMARY.md", "# Summary\n\n[Introduction](index.md)\n- [XOR](training/xor.md)\n"),
            ("docs/src/index.md", "# Introduction\n"),
            ("docs/src/training/xor.md", "# XOR\n"),
        ]);
        assert_eq!(chapters(&repository).unwrap(), ["index.md", "training/xor.md"]);

        std::fs::remove_file(repository.sources().join("training/xor.md")).unwrap();
        assert_eq!(message(chapters(&repository)), "`SUMMARY.md` lists `training/xor.md`, which does not exist");
    }

    #[test]
    fn test_dedent_includes() {
        let source = "\
// ANCHOR: imports
use ryft::Array;
// ANCHOR_END: imports

// ANCHOR: main
fn main() {
    // ANCHOR: arrays
    let x = Array::scalar(1.0f32);

    if x.rank() == 0 {
        println!(\"{x}\");
    }
    // ANCHOR_END: arrays
}
// ANCHOR_END: main
";
        let chapter = "\
# Chapter

```toml
{{#include ../../generated/example.toml}}
```

```rust
{{#include ../../examples/example/main.rs:imports}}

{{#include ../../examples/example/main.rs:main}}
```

The arrays, as `{{#include ../../examples/example/main.rs:arrays}}` would include them:

```rust
{{#include ../../examples/example/main.rs:arrays}}
```

```text
{{#include ../../examples/example/output.txt}}
```
";
        let (_directory, repository) =
            repository(&[("docs/examples/example/main.rs", source), ("docs/examples/example/output.txt", "    1\n")]);

        // Only the include of the region inside `main` is replaced. It loses the four spaces that its lines share,
        // keeps the indentation of the nested block and keeps its blank line empty. The regions at the first column,
        // the whole files and a directive within a sentence stay for mdBook, byte for byte.
        let arrays = "let x = Array::scalar(1.0f32);\n\nif x.rank() == 0 {\n    println!(\"{x}\");\n}";
        assert_eq!(
            dedent_includes(&repository, "part/chapter.md", chapter).unwrap(),
            chapter
                .replace("```rust\n{{#include ../../examples/example/main.rs:arrays}}", &format!("```rust\n{arrays}")),
        );

        // The line ending of the directive follows the region, and a region that does not exist is reported.
        assert_eq!(
            dedent_includes(&repository, "part/chapter.md", "{{#include ../../examples/example/main.rs:arrays}}\r\n")
                .unwrap(),
            format!("{arrays}\r\n"),
        );
        assert_eq!(
            message(dedent_includes(
                &repository,
                "part/chapter.md",
                "{{#include ../../examples/example/main.rs:absent}}"
            )),
            "docs/src/part/chapter.md: `example/main.rs` has no region `absent` (it has arrays, imports, main)",
        );
    }

    #[test]
    fn test_dedent() {
        assert_eq!(
            dedent("    let x = 1;\n\n    if x > 0 {\n        run();\n    }"),
            "let x = 1;\n\nif x > 0 {\n    run();\n}"
        );

        // A line of fewer spaces than the others share does not count, and it becomes empty.
        assert_eq!(dedent("        a\n  \n    b"), "    a\n\nb");

        // Text that starts at the first column, text without lines and blank text stay as they are.
        assert_eq!(dedent("fn main() {\n    run();\n}"), "fn main() {\n    run();\n}");
        assert_eq!(dedent(""), "");
        assert_eq!(dedent("  \n"), "  \n");
    }

    #[test]
    fn test_example_required_features() {
        let workspace = example_workspace();
        assert_eq!(example_required_features(&workspace, "kernels_cutile").unwrap(), ["cutile"]);
        assert_eq!(example_required_features(&workspace, "models_import").unwrap(), Vec::<String>::new());
        assert_eq!(
            message(example_required_features(&workspace, "elsewhere")),
            "`ryft` has no example target `elsewhere`",
        );
    }

    #[test]
    fn test_parse_regions() {
        let regions = parse_regions(
            "// ANCHOR: outer\nfn a() {}\n    // ANCHOR: inner\nfn b() {}\n// ANCHOR_END: inner\n\
             // ANCHOR_END: outer\n",
            "a.rs",
        )
        .unwrap();
        assert_eq!(regions["outer"], ["fn a() {}", "fn b() {}"]);
        assert_eq!(regions["inner"], ["fn b() {}"]);

        // A region that never ends, ends without a start or starts twice fails.
        assert_eq!(message(parse_regions("// ANCHOR: a\nfn a() {}\n", "a.rs")), "a.rs: region `a` never ends");
        assert_eq!(
            message(parse_regions("// ANCHOR_END: a\n", "a.rs")),
            "a.rs: region `a` ends without a matching start",
        );
        assert_eq!(
            message(parse_regions("// ANCHOR: a\n// ANCHOR_END: a\n// ANCHOR: a\n// ANCHOR_END: a\n", "a.rs")),
            "a.rs: region `a` starts more than once",
        );

        // Text that only resembles a marker stays in the region.
        let regions = parse_regions("// ANCHOR: a\n// ANCHOR a\n// ANCHORS: b\n// ANCHOR_END: a\n", "a.rs").unwrap();
        assert_eq!(regions["a"], ["// ANCHOR a", "// ANCHORS: b"]);
    }

    #[test]
    fn test_concatenate_regions() {
        let sources = ["a.rs:imports", "b.rs:imports", "b.rs:model", "a.rs:main"].map(str::to_string);
        let program = concatenate_regions(&sources, |source| Ok(format!("<{source}>"))).unwrap();
        assert_eq!(program, "<a.rs:imports>\n<b.rs:imports>\n\n<b.rs:model>\n\n<a.rs:main>\n");
    }

    #[test]
    fn test_declares_main() {
        assert!(declares_main("fn main() {"));
        assert!(declares_main("fn main () {"));
        assert!(declares_main("pub fn main() {"));
        assert!(declares_main("pub(crate) fn main() {"));
        assert!(declares_main("async fn main() {"));
        assert!(declares_main("pub async fn main() -> Result<(), Error> {"));
        assert!(!declares_main("fn mainly() {"));
        assert!(!declares_main("    fn main() {"));
        assert!(!declares_main("// fn main() {"));
    }

    #[test]
    fn test_copy_difference() {
        assert_eq!(copy_difference("a\nb\n", "a\r\nb"), None);
        assert_eq!(copy_difference("a\nb\n", "a\nc\n"), Some("line 2\n    assembled: b\n    copy: c".to_string()));
        assert_eq!(copy_difference("a\nb\n", "a\n"), Some("the line count (2 assembled, 1 copy)".to_string()));
    }
}
