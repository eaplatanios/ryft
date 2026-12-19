//! The case inventory in `docs/examples/cases.toml`, the source regions it names and the checks that need no build.
//!
//! A case is one executable variant of an example. It names the regions under `docs/examples` that make up its
//! program, or the Markdown block that holds it, and the dependency set that the guide advertises for it. Loading the
//! inventory assembles every program and rejects duplicate identifiers, unknown keys, missing files and regions,
//! ambiguous Markdown blocks and cases that nothing shows. The other validations here need the chapters, the READMEs
//! or Cargo's metadata, so each command calls the ones it needs.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::markdown::{self, MarkdownDocument, is_region_character};
use crate::{Error, Repository, files_under, normalize};

/// The workspace package whose `[[example]]` targets each need a case when `require-example-targets` is set.
pub(crate) const EXAMPLE_PACKAGE: &str = "ryft";

/// The width of guide programs. The book shows 86 columns of code, and the rest leaves room for the copy button.
pub(crate) const GUIDE_CODE_WIDTH: usize = 80;

/// The width of programs that live in a README, which follows the workspace formatting.
pub(crate) const WORKSPACE_CODE_WIDTH: usize = 120;

/// A group of cases that share compiled dependencies. The groups have different native inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Group {
    /// Cases that use the reference backend and must not pull in the native XLA stack.
    Host,

    /// Cases that enable the `xla` feature and run on the CPU.
    XlaCpu,
}

impl Group {
    /// Returns the name of this group as `cases.toml` spells it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::XlaCpu => "xla-cpu",
        }
    }

    /// Returns the group that `name` spells, if any.
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "host" => Some(Self::Host),
            "xla-cpu" => Some(Self::XlaCpu),
            _ => None,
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

    /// The program needs an `environment` that the checks do not have (e.g., a GPU, a dataset or several processes).
    /// It is type-checked unless `type_check` is `false`, and it is always reported as untested.
    EnvironmentRequired { environment: String, type_check: bool },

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

    /// Returns whether a case with this check is built as a consumer project.
    pub(crate) fn is_built(&self) -> bool {
        match self {
            Self::Run | Self::CheckOnly | Self::ExpectedFailure { .. } => true,
            Self::EnvironmentRequired { type_check, .. } => *type_check,
            Self::Excerpt { .. } | Self::Pending { .. } => false,
        }
    }
}

/// A fenced Rust block in a Markdown file, named by its path from the repository root, the heading it appears
/// under and its one-based position among the Rust blocks under that heading.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MarkdownBlock {
    path: String,
    heading: String,
    index: usize,
}

impl MarkdownBlock {
    /// Returns the path of the Markdown file from the repository root.
    pub(crate) fn path(&self) -> &str {
        &self.path
    }

    /// Reads the Markdown file and returns it with its parsed form and the zero-based line of the selected block.
    pub(crate) fn read(
        &self,
        repository: &Repository,
        context: &str,
    ) -> Result<(String, MarkdownDocument, usize), Error> {
        let path = repository.root().join(&self.path);
        if !path.is_file() {
            return Err(Error::check(format!("{context}: `{}` does not exist", self.path)));
        }
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        let document = MarkdownDocument::parse(&text);
        let line = document
            .rust_block(&self.heading, self.index)
            .map_err(|message| Error::check(format!("{context}: `{}` {message}", self.path)))?
            .opening_line();
        Ok((text, document, line))
    }

    /// Returns a description of this block for diagnostics.
    fn describe(&self) -> String {
        format!("Rust block {} under `{}` in `{}`", self.index, self.heading, self.path)
    }
}

/// Where a case's program comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProgramSource {
    /// Regions under `docs/examples`, written as `path:region` and concatenated in order.
    Regions(Vec<String>),

    /// One fenced Rust block of a Markdown file.
    Markdown(MarkdownBlock),

    /// The `[[example]]` target that the case's `example` key names, built in the workspace and not as a consumer.
    Example,
}

/// The options of one package in a dependency set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DependencyOptions {
    default_features: bool,
    features: Vec<String>,
    version: Option<String>,
}

/// A `cargo test --doc` run for one package and feature profile.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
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
#[derive(Clone, Debug)]
pub(crate) struct Case {
    id: String,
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
    example: Option<String>,
    program: String,
    excerpt: String,
}

impl Case {
    /// Validates one case record and assembles its program.
    fn from_record(
        repository: &Repository,
        record: CaseRecord,
        dependency_sets: &BTreeMap<String, Vec<(String, DependencyOptions)>>,
    ) -> Result<Self, Error> {
        let id = record.id.ok_or_else(|| Error::check("case `<missing id>`: missing `id`"))?;
        let context = format!("case `{id}`");
        let fail = |message: String| Err(Error::check(format!("{context}: {message}")));

        let Some(check_name) = record.check else {
            return fail("missing `check`".to_string());
        };
        let check_specific = [
            ("expected-error", record.expected_error.is_some(), "expected-failure"),
            ("passes-with", record.passes_with.is_some(), "expected-failure"),
            ("environment", record.environment.is_some(), "environment-required"),
            ("type-check", record.type_check.is_some(), "environment-required"),
            ("of", record.of.is_some(), "excerpt"),
            ("reason", record.reason.is_some(), "pending"),
        ];
        for (key, present, owner) in check_specific {
            if present && check_name != owner {
                return fail(format!("`{key}` applies only to `check = \"{owner}\"`"));
            }
        }
        let required = |value: Option<String>, key: &str| {
            value.ok_or_else(|| Error::check(format!("{context}: `check = \"{check_name}\"` needs `{key}`")))
        };
        let check = match check_name.as_str() {
            "run" => Check::Run,
            "check-only" => Check::CheckOnly,
            "expected-failure" => Check::ExpectedFailure {
                expected_error: required(record.expected_error, "expected-error")?,
                passes_with: required(record.passes_with, "passes-with")?,
            },
            "environment-required" => Check::EnvironmentRequired {
                environment: required(record.environment, "environment")?,
                type_check: record.type_check.unwrap_or(true),
            },
            "excerpt" => Check::Excerpt { of: required(record.of, "of")? },
            "pending" => Check::Pending { reason: required(record.reason, "reason")? },
            _ => {
                return fail(
                    "`check` must be `run`, `check-only`, `expected-failure`, `environment-required`, `excerpt` or \
                     `pending`"
                        .to_string(),
                );
            }
        };
        if matches!(&check, Check::ExpectedFailure { expected_error, .. } if expected_error.trim().is_empty()) {
            return fail("`expected-error` must not be empty".to_string());
        }
        if record.expected_output.is_some() && !matches!(check, Check::Run) {
            return fail("`expected-output` applies only to `check = \"run\"`".to_string());
        }
        if record.expected_output_text.is_some() && !matches!(check, Check::Run) {
            return fail("`expected-output-text` applies only to `check = \"run\"`".to_string());
        }
        if record.expected_output.is_some() && record.expected_output_text.is_some() {
            return fail("has both `expected-output` and `expected-output-text`, and may have one of them".to_string());
        }
        let library = record.library.unwrap_or(false);
        if library && !matches!(check, Check::CheckOnly | Check::EnvironmentRequired { .. }) {
            return fail("`library` applies only to `check-only` and `environment-required`".to_string());
        }

        // An example target builds with the manifest of its package, so it takes a group but no dependency set.
        let target = record.example.is_some() && record.sources.is_none() && record.markdown.is_none();
        if target && record.dependencies.is_some() {
            return fail(format!(
                "`dependencies` does not apply to an example target, which builds with the manifest of \
                 `{EXAMPLE_PACKAGE}`"
            ));
        }
        if target && library {
            return fail("`library` does not apply to an example target".to_string());
        }
        if target && matches!(check, Check::ExpectedFailure { .. }) {
            return fail("an example target cannot be an expected failure".to_string());
        }

        // A built case needs dependencies and a group. An excerpt or a pending case may name them for later.
        let builds = !matches!(check, Check::Excerpt { .. } | Check::Pending { .. });
        if builds && !target && record.dependencies.is_none() {
            return fail("missing `dependencies`".to_string());
        }
        if builds && record.group.is_none() {
            return fail("missing `group`".to_string());
        }
        if let Some(set) = &record.dependencies
            && !dependency_sets.contains_key(set)
        {
            return fail(format!("unknown dependency set `{set}`"));
        }
        let group = match record.group.as_deref() {
            None => None,
            Some(name) => match Group::from_name(name) {
                Some(group) => Some(group),
                None => return fail("`group` must be `host` or `xla-cpu`".to_string()),
            },
        };

        for chapter in record.shown_in.iter().chain(&record.excerpted_in) {
            if !repository.sources().join(chapter).is_file() {
                return fail(format!("`{chapter}` is not a chapter under docs/src"));
            }
        }
        if let Some(output) = &record.expected_output
            && !repository.examples().join(output).is_file()
        {
            return fail(format!("expected output `{output}` does not exist"));
        }

        let (source, program, excerpt) = match (record.sources, record.markdown) {
            (Some(_), Some(_)) => return fail("has both `sources` and `markdown`, and needs one of them".to_string()),
            (None, None) => match &record.example {
                Some(example) => {
                    let program = example_source(repository, example, &context)?;
                    let excerpt = program.trim_end_matches('\n').to_string();
                    (ProgramSource::Example, program, excerpt)
                }
                None => return fail("missing `sources`, `markdown` or `example`".to_string()),
            },
            (Some(sources), None) => {
                if sources.is_empty() {
                    return fail("`sources` is empty".to_string());
                }
                let program = assemble(&sources, |source| region(repository, source, &context))?;
                let excerpt = region(repository, sources.last().unwrap(), &context)?;
                (ProgramSource::Regions(sources), program, excerpt)
            }
            (None, Some(block)) => {
                let (_, document, line) = block.read(repository, &context)?;
                let text = document.blocks().iter().find(|candidate| candidate.opening_line() == line).unwrap().text();
                let program = format!("{}\n", text.trim_end_matches('\n'));
                let excerpt = text.trim_end_matches('\n').to_string();
                (ProgramSource::Markdown(block), program, excerpt)
            }
        };
        // A library is assembled as `src/lib.rs` and has no `main`. An example target may keep `main` in a module.
        let built = check.is_built() || matches!(check, Check::EnvironmentRequired { .. });
        if built && source != ProgramSource::Example {
            let mains = program.lines().filter(|line| line.starts_with("fn main(")).count();
            if library && mains != 0 {
                return fail(format!("the library has {mains} `main` functions and needs none"));
            }
            if !library && mains != 1 {
                return fail(format!("the assembled program has {mains} `main` functions and needs exactly one"));
            }
        }
        for copy in &record.copies {
            copy.read(repository, &context)?;
        }

        // Only a README program may differ from rustfmt, because its text lives in a README that the check reports
        // instead of rewriting. A guide program is formatted at its source.
        if let Some(reason) = &record.rustfmt_exemption {
            if !matches!(source, ProgramSource::Markdown(_)) {
                return fail("`rustfmt-exemption` applies only to a `markdown` program".to_string());
            }
            if reason.trim().is_empty() {
                return fail("`rustfmt-exemption` must state why the README block is not formatted".to_string());
            }
        }

        Ok(Self {
            id,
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
            example: record.example,
            program,
            excerpt,
        })
    }

    /// Returns the case identifier, which also names its consumer package and generated dependency entries.
    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    /// Returns the backend this case uses, if it names one.
    pub(crate) fn backend(&self) -> Option<&str> {
        self.backend.as_deref()
    }

    /// Returns the name of the dependency set. Every built case has one.
    pub(crate) fn dependencies(&self) -> Option<&str> {
        self.dependencies.as_deref()
    }

    /// Returns the group whose target directory this case shares. Every built case has one.
    pub(crate) fn group(&self) -> Option<Group> {
        self.group
    }

    /// Returns the check this case receives.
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
        match self.source {
            ProgramSource::Example => self.example.as_deref(),
            ProgramSource::Regions(_) | ProgramSource::Markdown(_) => None,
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

    /// Returns the last source region, which chapters that list this case in `excerpted-in` show.
    pub(crate) fn excerpt(&self) -> &str {
        &self.excerpt
    }

    /// Returns the width that the program must fit. Guide programs fit the book's code column.
    pub(crate) fn code_width(&self) -> usize {
        match self.source {
            ProgramSource::Regions(_) => GUIDE_CODE_WIDTH,
            ProgramSource::Markdown(_) | ProgramSource::Example => WORKSPACE_CODE_WIDTH,
        }
    }
}

/// The validated contents of `cases.toml`.
#[derive(Clone, Debug)]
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
            toml::from_str(text).map_err(|error| Error::check(format!("cases.toml: {error}")))?;

        let mut dependency_sets = BTreeMap::new();
        for (name, packages) in &record.dependency_sets {
            let context = format!("dependency set `{name}`");
            let Some(packages) = packages.as_table() else {
                return Err(Error::check(format!("{context}: must be a table of packages")));
            };
            let mut entries = Vec::new();
            for (package, options) in packages {
                entries.push((package.clone(), dependency_options(options, &format!("{context}: `{package}`"))?));
            }
            dependency_sets.insert(name.clone(), entries);
        }

        let mut cases: Vec<Case> = Vec::new();
        for record in record.cases {
            let case = Case::from_record(repository, record, &dependency_sets)?;
            if cases.iter().any(|other| other.id == case.id) {
                return Err(Error::check(format!("case `{}`: duplicate identifier", case.id)));
            }
            cases.push(case);
        }

        let mut readmes = Vec::new();
        for readme in record.readmes {
            if readmes.contains(&readme.path) {
                return Err(Error::check(format!("cases.toml lists the README `{}` twice", readme.path)));
            }
            if !repository.root().join(&readme.path).is_file() {
                return Err(Error::check(format!(
                    "cases.toml lists the README `{}`, which does not exist",
                    readme.path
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
            .filter(|identifier| !self.cases.iter().any(|case| &case.id == *identifier))
            .cloned()
            .collect::<BTreeSet<_>>();
        if !missing.is_empty() {
            return Err(Error::check(format!("no case named {}", missing.into_iter().collect::<Vec<_>>().join(", "))));
        }
        Ok(self.cases.iter().filter(|case| selected.contains(&case.id)).collect())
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
            return Err(Error::check(format!("case `{}`: has no dependency set", case.id)));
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

    /// Checks every include directive of every chapter against the sources, before mdBook runs.
    ///
    /// mdBook logs a missing file and renders a missing region as an empty block, and its build still succeeds. This
    /// check turns both into failures.
    pub(crate) fn validate_includes(&self, repository: &Repository) -> Result<(), Error> {
        for (chapter, path, name) in chapter_includes(repository)? {
            let context = format!("docs/src/{chapter}");
            if let Some(generated) = path.strip_prefix("generated/") {
                let identifier = Path::new(generated).file_stem().unwrap_or_default().to_string_lossy();
                if !self.cases.iter().any(|case| case.id == identifier) {
                    return Err(Error::check(format!("{context}: include of `{path}` names no case in cases.toml")));
                }
            } else if path.ends_with(".rs") {
                region(repository, &format!("{path}:{}", name.as_deref().unwrap_or("")), &context)?;
            } else if !repository.examples().join(&path).is_file() {
                return Err(Error::check(format!(
                    "{context}: included file `{path}` does not exist under docs/examples",
                )));
            }
        }
        Ok(())
    }

    /// Rejects regions that no case and no chapter uses, because a stale region is code nobody checks.
    pub(crate) fn validate_region_use(&self, repository: &Repository) -> Result<(), Error> {
        let mut used = BTreeSet::new();
        for case in &self.cases {
            if let ProgramSource::Regions(sources) = &case.source {
                for source in sources {
                    let (path, name) = source.split_once(':').unwrap_or((source, ""));
                    used.insert((path.to_string(), name.to_string()));
                }
            }
        }
        for (_, path, region) in chapter_includes(repository)? {
            if let Some(region) = region
                && !path.starts_with("generated/")
            {
                used.insert((path, region));
            }
        }
        let examples = repository.examples();
        for path in files_under(&examples, "rs")? {
            let relative = path.strip_prefix(&examples).unwrap().to_string_lossy().replace('\\', "/");
            for name in regions(repository, &path)?.keys() {
                if !used.contains(&(relative.clone(), name.clone())) {
                    return Err(Error::check(format!(
                        "docs/examples/{relative}: region `{name}` is not used by any case or chapter",
                    )));
                }
            }
        }
        Ok(())
    }

    /// Compares every static README copy with the assembled program. Line endings and a final newline may differ.
    pub(crate) fn validate_copies(&self, repository: &Repository) -> Result<(), Error> {
        for case in &self.cases {
            for copy in &case.copies {
                let context = format!("case `{}`", case.id);
                let (_, document, line) = copy.read(repository, &context)?;
                let block = document.blocks().iter().find(|block| block.opening_line() == line).unwrap();
                if let Some(difference) = copy_difference(&case.program, block.text()) {
                    return Err(Error::check(format!(
                        "{context}: the {} differs from the assembled program at {difference}. Run `ryft-docs sync` \
                         to rewrite it",
                        copy.describe(),
                    )));
                }
            }
        }
        Ok(())
    }

    /// Rewrites every static README copy that differs from its assembled program. Returns the rewritten files.
    pub(crate) fn synchronize_copies(&self, repository: &Repository) -> Result<Vec<String>, Error> {
        let mut rewritten = Vec::new();
        for case in &self.cases {
            for copy in &case.copies {
                let (text, document, line) = copy.read(repository, &format!("case `{}`", case.id))?;
                let block = document.blocks().iter().find(|block| block.opening_line() == line).unwrap();
                if copy_difference(&case.program, block.text()).is_none() {
                    continue;
                }
                let path = repository.root().join(copy.path());
                let updated = document.replace_block(&text, block, &case.program);
                std::fs::write(&path, updated).map_err(Error::io(&path))?;
                rewritten.push(copy.path().to_string());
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
                ProgramSource::Regions(_) | ProgramSource::Example => case.copies.iter().collect(),
            };
            for block in blocks {
                let (_, _, line) = block.read(repository, &format!("case `{}`", case.id))?;
                claims.entry((block.path.clone(), line)).or_default().push(&case.id);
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
                            "{readme}: {location} is not registered in cases.toml. Give it a case with `markdown` \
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

    /// Requires that every `owner` names a workspace package or `guide`.
    pub(crate) fn validate_owners(&self, packages: &BTreeMap<String, PathBuf>) -> Result<(), Error> {
        for case in &self.cases {
            if let Some(owner) = &case.owner
                && owner != "guide"
                && !packages.contains_key(owner)
            {
                return Err(Error::check(format!(
                    "case `{}`: owner `{owner}` is neither a workspace package nor `guide`",
                    case.id,
                )));
            }
        }
        Ok(())
    }

    /// Requires a case with `example = "<target>"` for every `[[example]]` target of `ryft` that `metadata` lists,
    /// and that every such case names an existing target. `metadata` is the JSON that
    /// `cargo metadata --no-deps --format-version 1` prints.
    pub(crate) fn validate_example_targets(&self, metadata: &str) -> Result<(), Error> {
        let targets = example_targets(metadata, EXAMPLE_PACKAGE)?;
        for target in targets.keys() {
            if !self.cases.iter().any(|case| case.example.as_deref() == Some(target.as_str())) {
                return Err(Error::check(format!(
                    "example target `{target}` of `{EXAMPLE_PACKAGE}` has no case with `example = \"{target}\"`",
                )));
            }
        }
        for case in &self.cases {
            if let Some(example) = &case.example
                && !targets.contains_key(example)
            {
                return Err(Error::check(format!(
                    "case `{}`: `{EXAMPLE_PACKAGE}` has no example target `{example}`",
                    case.id,
                )));
            }
        }
        Ok(())
    }

    /// Checks the relations between cases: neighbors of expected failures, the programs that excerpts come from, and
    /// that something shows or claims every case.
    fn validate_relations(&self) -> Result<(), Error> {
        let find = |identifier: &str| self.cases.iter().find(|case| case.id == identifier);
        for case in &self.cases {
            let context = format!("case `{}`", case.id);
            match &case.check {
                Check::ExpectedFailure { passes_with, .. } => match find(passes_with) {
                    None => {
                        return Err(Error::check(format!("{context}: `passes-with` names no case `{passes_with}`")));
                    }
                    Some(neighbor) if !matches!(neighbor.check, Check::Run | Check::CheckOnly) => {
                        return Err(Error::check(format!(
                            "{context}: `passes-with` must name a case that runs or type-checks, and `{passes_with}` \
                             is `{}`",
                            neighbor.check.name(),
                        )));
                    }
                    Some(_) => {}
                },
                Check::Excerpt { of } => match find(of) {
                    None => return Err(Error::check(format!("{context}: `of` names no case `{of}`"))),
                    Some(program) if !program.check.is_built() => {
                        return Err(Error::check(format!(
                            "{context}: `of` must name a checked program, and `{of}` is `{}`",
                            program.check.name(),
                        )));
                    }
                    Some(program) => {
                        let excerpt = case.program.trim_end_matches('\n').split('\n').collect::<Vec<_>>();
                        if !contains_lines(&program.program, &excerpt) {
                            return Err(Error::check(format!(
                                "{context}: the excerpt does not occur in the assembled program of `{of}`. It starts \
                                 with `{}`",
                                excerpt[0],
                            )));
                        }
                    }
                },
                Check::Run | Check::CheckOnly | Check::EnvironmentRequired { .. } | Check::Pending { .. } => {}
            }
            let neighbor_of_failure = self.cases.iter().any(
                |other| matches!(&other.check, Check::ExpectedFailure { passes_with, .. } if *passes_with == case.id),
            );
            let referenced = !case.shown_in.is_empty()
                || !case.excerpted_in.is_empty()
                || !case.copies.is_empty()
                || case.example.is_some()
                || matches!(case.source, ProgramSource::Markdown(_))
                || neighbor_of_failure;
            if !referenced {
                return Err(Error::check(format!(
                    "{context}: no chapter, README or example target shows this case, so nobody can copy what it \
                     checks",
                )));
            }
        }
        Ok(())
    }
}

/// Returns whether `program` contains `lines` as consecutive whole lines.
pub(crate) fn contains_lines(program: &str, lines: &[&str]) -> bool {
    let program = program.trim_end_matches('\n').split('\n').collect::<Vec<_>>();
    lines.len() <= program.len() && program.windows(lines.len()).any(|window| window == lines)
}

/// Returns the chapter paths listed in `SUMMARY.md`, relative to `docs/src`.
pub(crate) fn chapters(repository: &Repository) -> Result<Vec<String>, Error> {
    let path = repository.sources().join("SUMMARY.md");
    let listed = markdown::summary_chapters(&std::fs::read_to_string(&path).map_err(Error::io(&path))?);
    for chapter in &listed {
        if !repository.sources().join(chapter).is_file() {
            return Err(Error::check(format!("SUMMARY.md lists `{chapter}`, which does not exist")));
        }
    }
    Ok(listed)
}

/// Returns `(chapter, path, region)` for every include directive, where `path` is relative to `docs/examples` or
/// starts with `generated/`.
pub(crate) fn chapter_includes(repository: &Repository) -> Result<Vec<(String, String, Option<String>)>, Error> {
    let docs = repository.docs();
    let examples = repository.examples();
    let generated = docs.join("generated");
    let mut found = Vec::new();
    for chapter in chapters(repository)? {
        let chapter_path = repository.sources().join(&chapter);
        let text = std::fs::read_to_string(&chapter_path).map_err(Error::io(&chapter_path))?;
        for include in markdown::includes(&text) {
            let target = normalize(&chapter_path.parent().unwrap().join(include.path()));
            let region = include.region().map(str::to_string);
            if let Ok(relative) = target.strip_prefix(&generated) {
                found.push((chapter.clone(), format!("generated/{}", slash_path(relative)), region));
            } else if let Ok(relative) = target.strip_prefix(&examples) {
                found.push((chapter.clone(), slash_path(relative), region));
            } else {
                return Err(Error::check(format!(
                    "{chapter}: include `{}` must point into docs/examples or docs/generated",
                    include.path(),
                )));
            }
        }
    }
    Ok(found)
}

/// Returns the named regions of the example source at `path` as lists of lines, with all region markers removed.
pub(crate) fn regions(repository: &Repository, path: &Path) -> Result<BTreeMap<String, Vec<String>>, Error> {
    let text = std::fs::read_to_string(path).map_err(Error::io(path))?;
    let relative = path.strip_prefix(repository.root()).unwrap_or(path);
    parse_regions(&text).map_err(|message| Error::check(format!("{}: {message}", slash_path(relative))))
}

/// Returns where a README copy first differs from the program, or `None` when they agree up to line endings and
/// final newlines.
pub(crate) fn copy_difference(program: &str, copy: &str) -> Option<String> {
    let normalize = |text: &str| text.replace("\r\n", "\n").trim_end_matches('\n').to_string();
    let (program, copy) = (normalize(program), normalize(copy));
    if program == copy {
        return None;
    }
    let (program_lines, copy_lines) = (program.split('\n').collect::<Vec<_>>(), copy.split('\n').collect::<Vec<_>>());
    for (number, (expected, actual)) in program_lines.iter().zip(&copy_lines).enumerate() {
        if expected != actual {
            return Some(format!("line {}\n    assembled: {expected}\n    copy: {actual}", number + 1));
        }
    }
    Some(format!("its line count ({} assembled, {} in the copy)", program_lines.len(), copy_lines.len()))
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

/// One `[[cases]]` entry as written. Every key is optional here, so that a missing key fails with the case's name.
#[derive(Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
struct CaseRecord {
    id: Option<String>,
    owner: Option<String>,
    backend: Option<String>,
    sources: Option<Vec<String>>,
    markdown: Option<MarkdownBlock>,
    dependencies: Option<String>,
    group: Option<String>,
    check: Option<String>,
    expected_output: Option<String>,
    expected_output_text: Option<String>,
    library: Option<bool>,
    rustfmt_exemption: Option<String>,
    expected_error: Option<String>,
    passes_with: Option<String>,
    environment: Option<String>,
    type_check: Option<bool>,
    of: Option<String>,
    reason: Option<String>,
    example: Option<String>,
    #[serde(default)]
    shown_in: Vec<String>,
    #[serde(default)]
    excerpted_in: Vec<String>,
    #[serde(default)]
    copies: Vec<MarkdownBlock>,
}

/// Returns the regions of `text`. Regions may nest and overlap. Every marker line is left out of every region.
fn parse_regions(text: &str) -> Result<BTreeMap<String, Vec<String>>, String> {
    let mut opened: Vec<(String, Vec<String>)> = Vec::new();
    let mut closed = BTreeMap::new();
    for line in text.lines() {
        if let Some(name) = marker(line, "ANCHOR") {
            if opened.iter().any(|(open, _)| open == name) || closed.contains_key(name) {
                return Err(format!("region `{name}` starts more than once"));
            }
            opened.push((name.to_string(), Vec::new()));
        } else if let Some(name) = marker(line, "ANCHOR_END") {
            let Some(position) = opened.iter().position(|(open, _)| open == name) else {
                return Err(format!("region `{name}` ends without a matching start"));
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
        Some((name, _)) => Err(format!("region `{name}` never ends")),
        None => Ok(closed),
    }
}

/// Returns the region name of a `// ANCHOR: name` or `// ANCHOR_END: name` line.
fn marker<'o>(line: &'o str, keyword: &str) -> Option<&'o str> {
    let name = line.trim().strip_prefix("//")?.trim_start().strip_prefix(keyword)?.strip_prefix(':')?.trim();
    (!name.is_empty() && name.chars().all(is_region_character)).then_some(name)
}

/// Resolves `path:name` under `docs/examples` to the text of one region.
fn region(repository: &Repository, reference: &str, context: &str) -> Result<String, Error> {
    let (path_text, name) = reference.split_once(':').unwrap_or((reference, ""));
    let path = repository.examples().join(path_text);
    if !path.is_file() {
        return Err(Error::check(format!("{context}: `{path_text}` does not exist under docs/examples")));
    }
    if name.is_empty() {
        return Err(Error::check(format!(
            "{context}: `{reference}` must name a region, because a whole Rust file carries its region markers",
        )));
    }
    let found = regions(repository, &path)?;
    match found.get(name) {
        Some(lines) => Ok(lines.join("\n")),
        None => {
            let names = found.keys().cloned().collect::<Vec<_>>();
            let names = if names.is_empty() { "none".to_string() } else { names.join(", ") };
            Err(Error::check(format!("{context}: `{path_text}` has no region `{name}` (it has {names})")))
        }
    }
}

/// Concatenates source regions into one program that ends with a newline.
///
/// Regions are separated by a blank line. Adjacent regions named `imports` are joined without one, because rustfmt
/// expects one group of imports.
fn assemble(sources: &[String], mut region: impl FnMut(&str) -> Result<String, Error>) -> Result<String, Error> {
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

/// Returns the required features of the `[[example]]` target `target` of `ryft` in the JSON that `cargo metadata`
/// prints.
pub(crate) fn example_required_features(metadata: &str, target: &str) -> Result<Vec<String>, Error> {
    example_targets(metadata, EXAMPLE_PACKAGE)?
        .remove(target)
        .ok_or_else(|| Error::check(format!("`{EXAMPLE_PACKAGE}` has no example target `{target}`")))
}

/// Returns the source of the `[[example]]` target `target` of `ryft`, as its manifest names it. A target with several
/// files contributes only the file that holds `main`.
fn example_source(repository: &Repository, target: &str, context: &str) -> Result<String, Error> {
    let directory = repository.root().join("crates").join(EXAMPLE_PACKAGE);
    let path = directory.join("Cargo.toml");
    let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
    let manifest: toml::Table = toml::from_str(&text)
        .map_err(|error| Error::check(format!("crates/{EXAMPLE_PACKAGE}/Cargo.toml is not valid TOML: {error}")))?;
    let source = manifest
        .get("example")
        .and_then(toml::Value::as_array)
        .into_iter()
        .flatten()
        .find(|example| example.get("name").and_then(toml::Value::as_str) == Some(target))
        .and_then(|example| example.get("path").and_then(toml::Value::as_str))
        .ok_or_else(|| {
            Error::check(format!("{context}: `{EXAMPLE_PACKAGE}` declares no example target `{target}` with a `path`"))
        })?;
    let path = directory.join(source);
    std::fs::read_to_string(&path).map_err(Error::io(&path))
}

/// Returns the `[[example]]` targets of `package` in the JSON that `cargo metadata` prints, each with its required
/// features.
fn example_targets(metadata: &str, package: &str) -> Result<BTreeMap<String, Vec<String>>, Error> {
    let metadata: serde_json::Value = serde_json::from_str(metadata)
        .map_err(|error| Error::check(format!("`cargo metadata` printed invalid JSON: {error}")))?;
    let Some(record) = metadata["packages"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|record| record["name"].as_str() == Some(package))
    else {
        return Err(Error::check(format!("`cargo metadata` lists no package `{package}`")));
    };
    Ok(record["targets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|target| target["kind"].as_array().is_some_and(|kinds| kinds.iter().any(|kind| kind == "example")))
        .filter_map(|target| {
            let features = target["required-features"].as_array().into_iter().flatten();
            let features = features.filter_map(|feature| feature.as_str().map(str::to_string)).collect();
            target["name"].as_str().map(|name| (name.to_string(), features))
        })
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

/// Parses the options of one package in a dependency set.
fn dependency_options(options: &toml::Value, context: &str) -> Result<DependencyOptions, Error> {
    let Some(options) = options.as_table() else {
        return Err(Error::check(format!("{context}: must be a table such as `{{ default-features = false }}`")));
    };
    let unknown = options
        .keys()
        .filter(|key| !matches!(key.as_str(), "default-features" | "features" | "version"))
        .cloned()
        .collect::<Vec<_>>();
    if !unknown.is_empty() {
        return Err(Error::check(format!("{context}: unsupported keys {}", unknown.join(", "))));
    }
    let default_features = match options.get("default-features") {
        None => true,
        Some(toml::Value::Boolean(value)) => *value,
        Some(_) => return Err(Error::check(format!("{context}: `default-features` must be a boolean"))),
    };
    let mut features = Vec::new();
    if let Some(value) = options.get("features") {
        let invalid = || Error::check(format!("{context}: `features` must be an array of strings"));
        for feature in value.as_array().ok_or_else(invalid)? {
            features.push(feature.as_str().ok_or_else(invalid)?.to_string());
        }
    }

    // A package outside the workspace, such as `tempfile`, comes from crates.io with a version requirement.
    let version = match options.get("version") {
        None => None,
        Some(toml::Value::String(version)) => Some(version.clone()),
        Some(_) => return Err(Error::check(format!("{context}: `version` must be a string"))),
    };
    Ok(DependencyOptions { default_features, features, version })
}

#[cfg(test)]
pub(crate) mod tests {
    use pretty_assertions::assert_eq;
    use tempfile::TempDir;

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

    /// Returns the files of a small valid guide, with `cases` appended to the one valid case.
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

    /// Loads the inventory of `files`, keeping the directory alive alongside it.
    fn load(files: &[(&str, String)]) -> (TempDir, Repository, Result<Inventory, Error>) {
        let files = files.iter().map(|(path, text)| (*path, text.as_str())).collect::<Vec<_>>();
        let (directory, repository) = repository(&files);
        let inventory = Inventory::load(&repository);
        (directory, repository, inventory)
    }

    /// Returns the message of a check failure.
    fn message(result: Result<impl std::fmt::Debug, Error>) -> String {
        match result {
            Err(Error::Check { message }) => message,
            other => panic!("expected a check failure, got {other:?}"),
        }
    }

    #[test]
    fn test_group_name() {
        assert_eq!(Group::Host.name(), "host");
        assert_eq!(Group::XlaCpu.name(), "xla-cpu");
        assert_eq!(Group::from_name("xla-cpu"), Some(Group::XlaCpu));
        assert_eq!(Group::from_name("gpu"), None);
    }

    #[test]
    fn test_inventory_load() {
        let (_directory, _repository, inventory) = load(&guide(""));
        let inventory = inventory.unwrap();
        let case = &inventory.cases()[0];
        assert_eq!(case.id(), "example");
        assert_eq!(
            case.program(),
            "use std::fmt;\nuse ryft::Array;\n\nfn model() {}\n\nfn main() {\n    model();\n}\n"
        );
        assert_eq!(case.excerpt(), "fn main() {\n    model();\n}");
        assert_eq!(case.code_width(), GUIDE_CODE_WIDTH);
        assert_eq!(case.group(), Some(Group::Host));
        assert_eq!(case.check(), &Check::Run);
    }

    #[test]
    fn test_inventory_load_errors() {
        let duplicate = "[[cases]]\nid = \"example\"\nsources = [\"example/main.rs:main\"]\n\
            dependencies = \"reference\"\n\
                         group = \"host\"\ncheck = \"run\"\nshown-in = [\"chapter.md\"]\n";
        assert_eq!(message(load(&guide(duplicate)).2), "case `example`: duplicate identifier");

        let record = |extra: &str| {
            format!(
                "[[cases]]\nid = \"other\"\nsources = [\"example/main.rs:main\"]\nshown-in = [\"chapter.md\"]\n{extra}"
            )
        };
        let cases = [
            ("dependencies = \"reference\"\ngroup = \"host\"\n", "case `other`: missing `check`"),
            (
                "dependencies = \"nope\"\ngroup = \"host\"\ncheck = \"run\"\n",
                "case `other`: unknown dependency set `nope`",
            ),
            (
                "dependencies = \"reference\"\ngroup = \"gpu\"\ncheck = \"run\"\n",
                "case `other`: `group` must be `host` or `xla-cpu`",
            ),
            ("group = \"host\"\ncheck = \"run\"\n", "case `other`: missing `dependencies`"),
            (
                "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"maybe\"\n",
                "case `other`: `check` must be `run`, `check-only`, `expected-failure`, `environment-required`, \
                 `excerpt` or `pending`",
            ),
            (
                "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"expected-failure\"\n\
                    passes-with = \"example\"\n",
                "case `other`: `check = \"expected-failure\"` needs `expected-error`",
            ),
            (
                "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"run\"\nexpected-error = \"E0308\"\n",
                "case `other`: `expected-error` applies only to `check = \"expected-failure\"`",
            ),
            (
                "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"environment-required\"\n",
                "case `other`: `check = \"environment-required\"` needs `environment`",
            ),
            ("check = \"pending\"\n", "case `other`: `check = \"pending\"` needs `reason`"),
            ("check = \"excerpt\"\n", "case `other`: `check = \"excerpt\"` needs `of`"),
            (
                "dependencies = \"reference\"\ngroup = \"host\"\ncheck = \"check-only\"\nexpected-output = \"x.txt\"\n",
                "case `other`: `expected-output` applies only to `check = \"run\"`",
            ),
        ];
        for (extra, expected) in cases {
            assert_eq!(message(load(&guide(&record(extra))).2), expected);
        }

        // Unknown keys are typos, not extensions.
        let unknown = "[[cases]]\nid = \"other\"\nsource = []\n";
        assert!(message(load(&guide(unknown)).2).contains("unknown field `source`"));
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
            "case `other`: `example/gone.rs` does not exist under docs/examples",
        );
        assert_eq!(
            message(load(&guide(&case("[\"example/main.rs\"]"))).2),
            "case `other`: `example/main.rs` must name a region, because a whole Rust file carries its region markers",
        );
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
    fn test_inventory_load_excerpt() {
        let excerpt = |region: &str| {
            format!(
                "[[cases]]\nid = \"part\"\nsources = [\"{region}\"]\ncheck = \"excerpt\"\nof = \"example\"\n\
                 excerpted-in = [\"chapter.md\"]\n",
            )
        };
        let (_directory, _repository, inventory) = load(&guide(&excerpt("example/model.rs:model")));
        assert_eq!(inventory.unwrap().cases()[1].check(), &Check::Excerpt { of: "example".to_string() });

        let mut files = guide(&excerpt("example/other.rs:part"));
        files.push((
            "docs/examples/example/other.rs",
            "// ANCHOR: part\nfn other() {}\n// ANCHOR_END: part\n".to_string(),
        ));
        assert_eq!(
            message(load(&files).2),
            "case `part`: the excerpt does not occur in the assembled program of `example`. It starts with `fn \
                other() {}`",
        );
    }

    #[test]
    fn test_inventory_load_example_target() {
        let target = "[[cases]]\nid = \"example-demo\"\nexample = \"demo\"\ngroup = \"host\"\ncheck = \"run\"\n";
        let (_directory, _repository, inventory) = load(&guide_with_example(target));
        let inventory = inventory.unwrap();
        let case = &inventory.cases()[1];
        assert_eq!(case.example_target(), Some("demo"));
        assert_eq!(case.program(), "//! Demo.\n\nfn main() {\n    demo();\n}\n");
        assert_eq!(case.dependencies(), None);
        assert_eq!(inventory.cases()[0].example_target(), None);

        // An excerpt may come from the source of an example target.
        let excerpt = "[[cases]]\nid = \"part\"\nmarkdown = { path = \"README.md\", heading = \"Demo\", index = 1 }\n\
                       check = \"excerpt\"\nof = \"example-demo\"\n";
        let mut files = guide_with_example(&format!("{target}{excerpt}"));
        files.push(("README.md", "# Demo\n\n```rust\nfn main() {\n    demo();\n```\n".to_string()));
        let (_directory, _repository, inventory) = load(&files);
        assert_eq!(inventory.unwrap().cases()[2].check(), &Check::Excerpt { of: "example-demo".to_string() });

        let cases = [
            (
                target.replace("check", "dependencies = \"reference\"\ncheck"),
                "case `example-demo`: `dependencies` does not apply to an example target, which builds with the \
                 manifest of `ryft`",
            ),
            (
                target.replace("\"run\"", "\"check-only\"\nlibrary = true"),
                "case `example-demo`: `library` does not apply to an example target",
            ),
            (
                target
                    .replace("\"run\"", "\"expected-failure\"\nexpected-error = \"E0308\"\npasses-with = \"example\""),
                "case `example-demo`: an example target cannot be an expected failure",
            ),
            (
                target.replace("\"demo\"", "\"gone\""),
                "case `example-demo`: `ryft` declares no example target `gone` with a `path`",
            ),
            (
                target.replace("example = \"demo\"\n", "dependencies = \"reference\"\n"),
                "case `example-demo`: missing `sources`, `markdown` or `example`",
            ),
        ];
        for (record, expected) in cases {
            assert_eq!(message(load(&guide_with_example(&record)).2), expected);
        }
    }

    #[test]
    fn test_inventory_load_library() {
        let readme = "# Crate\n\n## Library\n\n```rust\npub fn one() -> u32 {\n    1\n}\n```\n\n## Program\n\n\
                      ```rust\nfn main() {}\n```\n";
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
            message(load_record(record("Library", "run")).2),
            "case `library`: `library` applies only to `check-only` and `environment-required`",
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
                .2
            ),
            "case `readme`: has both `expected-output` and `expected-output-text`, and may have one of them",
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
    fn test_inventory_pending() {
        let pending = "[[cases]]\nid = \"later\"\n\
            markdown = { path = \"README.md\", heading = \"Example\", index = 1 }\n\
                       check = \"pending\"\nreason = \"needs a GPU job\"\n";
        let mut files = guide(pending);
        files.push(("README.md", "# Example\n\n```rust\nlet x = 1;\n```\n".to_string()));
        let (_directory, _repository, inventory) = load(&files);
        let inventory = inventory.unwrap();
        assert_eq!(inventory.pending().iter().map(|case| case.id()).collect::<Vec<_>>(), ["later"]);
        assert_eq!(inventory.cases()[1].check(), &Check::Pending { reason: "needs a GPU job".to_string() });
    }

    #[test]
    fn test_inventory_select() {
        let (_directory, _repository, inventory) = load(&guide(""));
        let inventory = inventory.unwrap();
        assert_eq!(inventory.select(&[]).unwrap().len(), 1);
        assert_eq!(inventory.select(&["example".to_string()]).unwrap()[0].id(), "example");
        assert_eq!(message(inventory.select(&["b".to_string(), "a".to_string()])), "no case named a, b");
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
    fn test_inventory_dependency_set_errors() {
        let mut files = guide("");
        files[0].1 = files[0].1.replace("ryft-optimizers = {}", "ryft-optimizers = { path = \"../optimizers\" }");
        assert_eq!(message(load(&files).2), "dependency set `reference`: `ryft-optimizers`: unsupported keys path");
    }

    #[test]
    fn test_inventory_validate_includes() {
        let (_directory, repository, inventory) = load(&guide(""));
        inventory.unwrap().validate_includes(&repository).unwrap();

        // The Stage 0 break: an include names a region that does not exist.
        let mut files = guide("");
        files[4].1 = files[4].1.replace("model.rs:model", "model.rs:modle");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_includes(&repository)),
            "docs/src/chapter.md: `example/model.rs` has no region `modle` (it has imports, model)",
        );

        // The Stage 0 break: an include names a file that does not exist.
        let mut files = guide("");
        files[4].1.push_str("\n```text\n{{#include ../examples/example/missing.txt}}\n```\n");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_includes(&repository)),
            "docs/src/chapter.md: included file `example/missing.txt` does not exist under docs/examples",
        );

        // Generated dependency entries must name a case.
        let mut files = guide("");
        files[4].1 = files[4].1.replace("generated/example.toml", "generated/other.toml");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_includes(&repository)),
            "docs/src/chapter.md: include of `generated/other.toml` names no case in cases.toml",
        );

        // An include outside docs/examples and docs/generated is rejected.
        let mut files = guide("");
        files[4].1.push_str("{{#include ../../README.md}}\n");
        let (_directory, repository, inventory) = load(&files);
        assert_eq!(
            message(inventory.unwrap().validate_includes(&repository)),
            "chapter.md: include `../../README.md` must point into docs/examples or docs/generated",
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
        inventory.validate_copies(&repository).unwrap();
        assert_eq!(inventory.synchronize_copies(&repository).unwrap(), Vec::<String>::new());

        // Line endings and a missing final newline are not differences.
        let readme = repository.root().join("crates/a/README.md");
        std::fs::write(&readme, copy(program).replace('\n', "\r\n")).unwrap();
        inventory.validate_copies(&repository).unwrap();

        // A stale copy fails and `sync` rewrites it in place, leaving the rest of the file alone.
        std::fs::write(&readme, copy(&program.replace("model();", "other();"))).unwrap();
        assert_eq!(
            message(inventory.validate_copies(&repository)),
            "case `example`: the Rust block 1 under `Example` in `crates/a/README.md` differs from the assembled \
             program at line 7\n    assembled:     model();\n    copy:     other();. Run `ryft-docs sync` to \
             rewrite it",
        );
        assert_eq!(inventory.synchronize_copies(&repository).unwrap(), ["crates/a/README.md"]);
        assert_eq!(std::fs::read_to_string(&readme).unwrap(), copy(program));
        inventory.validate_copies(&repository).unwrap();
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
    fn test_inventory_validate_readmes() {
        let readme =
            "# Crate\n\n## Example\n\n```rust\nfn main() {}\n```\n\n## More\n\n```rust,ignore\nlet x = 1;\n```\n";
        let claim = |index: usize, heading: &str| {
            format!(
                "[[cases]]\nid = \"readme-{index}\"\n\
                    markdown = {{ path = \"crates/a/README.md\", heading = \"{heading}\", \
                 index = 1 }}\ncheck = \"pending\"\nreason = \"later\"\n",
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
            "crates/a/README.md: the Rust block at line 11 under `More` is not registered in cases.toml. Give it a \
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
        assert_eq!(message(load(&files).2), "cases.toml lists the README `crates/a/README.md` twice");
        assert_eq!(
            message(load(&guide(readmes)).2),
            "cases.toml lists the README `crates/a/README.md`, which does not exist",
        );
    }

    #[test]
    fn test_inventory_validate_owners() {
        let (_directory, _repository, inventory) = load(&guide(""));
        let mut inventory = inventory.unwrap();
        let packages = BTreeMap::from([("ryft".to_string(), PathBuf::from("/checkout/crates/ryft"))]);
        inventory.validate_owners(&packages).unwrap();
        inventory.cases[0].owner = Some("guide".to_string());
        inventory.validate_owners(&packages).unwrap();
        inventory.cases[0].owner = Some("ryft".to_string());
        inventory.validate_owners(&packages).unwrap();
        inventory.cases[0].owner = Some("ryft-nope".to_string());
        assert_eq!(
            message(inventory.validate_owners(&packages)),
            "case `example`: owner `ryft-nope` is neither a workspace package nor `guide`",
        );
    }

    #[test]
    fn test_inventory_validate_example_targets() {
        let metadata = r#"{"packages": [
            {"name": "ryft", "targets": [
                {"name": "ryft", "kind": ["lib"]},
                {"name": "kernels_cutile", "kind": ["example"], "required-features": ["cutile"]},
                {"name": "models_import", "kind": ["example"]}
            ]},
            {"name": "other", "targets": [{"name": "elsewhere", "kind": ["example"]}]}
        ]}"#;
        assert_eq!(
            example_targets(metadata, "ryft").unwrap().into_iter().collect::<Vec<_>>(),
            [("kernels_cutile".to_string(), vec!["cutile".to_string()]), ("models_import".to_string(), vec![])],
        );

        let mut files = guide("");
        files[0].1 = format!("require-example-targets = true\n\n{}", files[0].1);
        let (_directory, _repository, inventory) = load(&files);
        let mut inventory = inventory.unwrap();
        assert!(inventory.require_example_targets());
        assert_eq!(
            message(inventory.validate_example_targets(metadata)),
            "example target `kernels_cutile` of `ryft` has no case with `example = \"kernels_cutile\"`",
        );
        let mut covered = inventory.cases[0].clone();
        inventory.cases[0].example = Some("kernels_cutile".to_string());
        covered.example = Some("models_import".to_string());
        inventory.cases.push(covered.clone());
        inventory.validate_example_targets(metadata).unwrap();
        covered.example = Some("gone".to_string());
        inventory.cases.push(covered);
        assert_eq!(
            message(inventory.validate_example_targets(metadata)),
            "case `example`: `ryft` has no example target `gone`",
        );
    }

    #[test]
    fn test_example_required_features() {
        let metadata = r#"{"packages": [{"name": "ryft", "targets": [
            {"name": "kernels_cutile", "kind": ["example"], "required-features": ["cutile"]},
            {"name": "models_mlp", "kind": ["example"]}
        ]}]}"#;
        assert_eq!(example_required_features(metadata, "kernels_cutile").unwrap(), ["cutile"]);
        assert_eq!(example_required_features(metadata, "models_mlp").unwrap(), Vec::<String>::new());
        assert_eq!(
            message(example_required_features(metadata, "elsewhere")),
            "`ryft` has no example target `elsewhere`"
        );
    }

    #[test]
    fn test_inventory_doctests() {
        let doctests = "\n[[doctests]]\npackage = \"ryft-core\"\nfeatures = [\"serde\"]\ngroup = \"host\"\n";
        let (_directory, _repository, inventory) = load(&guide(doctests));
        let inventory = inventory.unwrap();
        let doctest = &inventory.doctests()[0];
        assert_eq!(doctest.package(), "ryft-core");
        assert_eq!(doctest.features(), ["serde"]);
        assert!(doctest.default_features());
        assert!(doctest.belongs_to(Group::Host));
        assert!(!doctest.belongs_to(Group::XlaCpu));
        assert_eq!(
            message(load(&guide(&doctests.replace("\"host\"", "\"gpu\""))).2),
            "doctests of `ryft-core`: `group` must be `host` or `xla-cpu`",
        );
    }

    #[test]
    fn test_parse_regions() {
        let regions = parse_regions(
            "// ANCHOR: outer\nfn a() {}\n    // ANCHOR: inner\nfn b() {}\n// ANCHOR_END: inner\n\
                // ANCHOR_END: outer\n",
        )
        .unwrap();
        assert_eq!(regions["outer"], ["fn a() {}", "fn b() {}"]);
        assert_eq!(regions["inner"], ["fn b() {}"]);

        // The Stage 0 break: a region that never ends.
        assert_eq!(parse_regions("// ANCHOR: a\nfn a() {}\n").err(), Some("region `a` never ends".to_string()));
        assert_eq!(
            parse_regions("// ANCHOR_END: a\n").err(),
            Some("region `a` ends without a matching start".to_string()),
        );
        assert_eq!(
            parse_regions("// ANCHOR: a\n// ANCHOR_END: a\n// ANCHOR: a\n// ANCHOR_END: a\n").err(),
            Some("region `a` starts more than once".to_string()),
        );

        // Text that only resembles a marker stays in the region.
        let regions = parse_regions("// ANCHOR: a\n// ANCHOR a\n// ANCHORS: b\n// ANCHOR_END: a\n").unwrap();
        assert_eq!(regions["a"], ["// ANCHOR a", "// ANCHORS: b"]);
    }

    #[test]
    fn test_assemble() {
        let sources = ["a.rs:imports", "b.rs:imports", "b.rs:model", "a.rs:main"].map(str::to_string);
        let program = assemble(&sources, |source| Ok(format!("<{source}>"))).unwrap();
        assert_eq!(program, "<a.rs:imports>\n<b.rs:imports>\n\n<b.rs:model>\n\n<a.rs:main>\n");
    }

    #[test]
    fn test_contains_lines() {
        let program = "fn a() {\n    one();\n    two();\n}\n";
        assert!(contains_lines(program, &["    one();", "    two();"]));
        assert!(!contains_lines(program, &["one();"]));
        assert!(!contains_lines(program, &["    two();", "    one();"]));
    }

    #[test]
    fn test_copy_difference() {
        assert_eq!(copy_difference("a\nb\n", "a\r\nb"), None);
        assert_eq!(copy_difference("a\nb\n", "a\nc\n"), Some("line 2\n    assembled: b\n    copy: c".to_string()));
        assert_eq!(copy_difference("a\nb\n", "a\n"), Some("its line count (2 assembled, 1 in the copy)".to_string()));
    }
}
