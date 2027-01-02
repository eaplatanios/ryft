//! The `check api` command, which builds and checks the API reference, and the API reference of a built site.
//!
//! `check api` reads the reviewed feature profile in `docs/api.toml` and compares it with the public library set that
//! `cargo metadata` reports and with the `documentation`, `homepage` and docs.rs settings of their manifests. It then
//! builds each rustdoc artifact with one Cargo invocation in its own target directory, so that rustdoc writes coherent
//! navigation, search and implementor indexes. It checks the warnings, the crate directories, the search index, the
//! links that rustdoc could not place and representative feature-gated pages of each artifact, measures its size and
//! writes a manifest beside it. It packages a complete artifact that passed as the archive that the site offers as a
//! download. Finally, it packages the publishable crates and compares the
//! files that each archive must carry with their sources. With `--docs-rs` it also documents each packaged library
//! alone, as docs.rs builds it, against a registry that it stages from the archives and the vendored dependencies.
//!
//! `build --api` calls [`add_reference`], which puts the Pages artifact under `api/` of the site with an entry page.
//! It takes the artifact that `check api` left in the work directory when that artifact was checked and built from the
//! same sources, and builds it otherwise, so that the site carries exactly the pages that were checked. A release book
//! carries no rustdoc, and [`add_release_reference`] gives it an entry page that leads to docs.rs instead.
//!
//! `main` calls [`rustdoc_wrapper`] first, because `check api` runs this executable as Cargo's rustdoc.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fmt::{Display, Formatter, Write as _};
use std::hash::{DefaultHasher, Hasher as _};
use std::io::{self, Read as _};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::book::{SITE_DIRECTORY, SITE_PREFIX};

use crate::html::encode;
use crate::process::{Measurement, directory_bytes, run, tail};
use crate::{
    Error, Metadata, MetadataPackage, Options, Release, Repository, copy_tree, files_under, group_digits, remove_tree,
    write_json,
};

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

/// The facade package, which the guide's programs import and the entry page of a reference therefore lists first.
pub(crate) const FACADE_PACKAGE: &str = "ryft";

/// The Git pathspecs of the guide's own files. No documented crate reads them, so their uncommitted changes leave an
/// artifact as it is, and a contributor who edits a chapter keeps the Pages artifact that is already built.
const GUIDE_PATHS: [&str; 5] = ["docs/src", "docs/examples", "docs/theme", "docs/book.toml", "docs/publication.toml"];

/// The file that holds the manifest of an artifact, beside the artifact's target directory and at the root of the
/// complete reference archive.
const MANIFEST_FILE: &str = "manifest.json";

/// The command that builds the complete reference in a checkout, as the entry page of the Pages artifact gives it.
const COMPLETE_REFERENCE_COMMAND: &str =
    "cargo run --locked -p ryft-docs -- check api --artifact complete --skip-packages";

/// The tag of the documentation prerelease that carries the complete reference archive of each published commit. The
/// deployment workflow in `.github/workflows/docs.yaml` attaches the archives to this tag, so change both together. A
/// release carries the archive of its own commit under its own tag instead.
const REFERENCE_RELEASE_TAG: &str = "documentation";

/// The start of the name of every complete reference archive, which the commit or the release tag completes.
pub(crate) const ARCHIVE_PREFIX: &str = "ryft-api-reference-";

/// The size that a release asset must stay under. GitHub requires each file of a release to be smaller than 2 GiB.
const RELEASE_ASSET_LIMIT_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// The address of docs.rs, under which each package's `documentation` URL is its name.
pub(crate) const DOCS_RS_URL: &str = "https://docs.rs";

/// The toolchain that `check api --docs-rs` documents each package archive with. docs.rs builds with a nightly
/// toolchain, which the feature labels that `--cfg docsrs` turns on need.
const DOCS_RS_TOOLCHAIN: &str = "nightly";

/// The text with which rustdoc's feature labels begin, such as "Available on crate feature `xla` only."
const FEATURE_LABEL: &str = "Available on";

/// The two rustdoc artifacts that `check api` builds from the same profile.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
/// isolated directories, checks their warnings, crates, gated pages, search indexes, broken links and sizes, packages
/// the complete artifact as a download and checks the package archives. With `--docs-rs` it also documents each
/// package archive alone, as docs.rs builds it.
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

        /// The archive of the complete artifact, or `None` when that artifact was not built or did not pass.
        archive: Option<ReferenceArchive>,

        /// What the package check found for each archive.
        packages: Vec<PackageResult>,

        /// What documenting each packaged library alone, as docs.rs builds it, found for each archive. It is empty
        /// without `--docs-rs`.
        docs_rs: Vec<PackageResult>,
    }

    let profile = Profile::load(repository)?;
    let metadata = repository.metadata()?;
    let edition = options.edition(repository)?;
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
            metadata,
            &environment,
            artifact,
            &directory,
            &mut measurements,
        ) {
            Ok(manifest) => {
                print_artifact(&manifest, &directory);
                let problems = manifest.problems.iter();
                failures.extend(problems.map(|problem| format!("{} artifact: {problem}", artifact.name())));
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
    // site is in the work directory, and then without the copy of the Pages artifact that `build --api` adds.
    let book = work_directory.join(SITE_DIRECTORY).join(SITE_PREFIX);
    let book_bytes = if book.is_dir() { Some(measure_book(&book)?) } else { None };
    if let Some(pages) = manifests.iter().find(|manifest| manifest.artifact == Artifact::Pages) {
        match budget_problem(pages.bytes, book_bytes, profile.budget_bytes) {
            Some(problem) => {
                println!("  FAILED  {problem}");
                failures.push(problem);
            }
            None => println!(
                "  ok  the Pages artifact ({} bytes) and {} stay within the budget of {} bytes",
                group_digits(pages.bytes),
                book_description(book_bytes),
                group_digits(profile.budget_bytes),
            ),
        }
    }

    // Only a complete artifact that passed its checks is offered as a download.
    let mut archive = None;
    if let Some(complete) = manifests.iter().find(|manifest| manifest.artifact == Artifact::Complete) {
        if complete.problems.is_empty() {
            let directory = work.join(Artifact::Complete.name());
            let archives = work.join("archive");
            match package_reference(
                repository,
                options,
                &profile,
                complete,
                edition.as_release(),
                &directory,
                &archives,
            ) {
                Ok(packaged) => {
                    println!(
                        "  ok  complete reference archive: {} bytes, SHA-256 {}, at {}",
                        group_digits(packaged.bytes),
                        packaged.sha256,
                        packaged.archive.display(),
                    );
                    archive = Some(packaged);
                }
                Err(error) => {
                    println!("  FAILED  complete reference archive: {error}");
                    failures.push(format!("complete reference archive: {error}"));
                }
            }
        } else {
            println!("  --  the complete artifact did not pass, so it is not packaged as a download");
        }
    }

    let mut packages = Vec::new();
    let mut packaged = false;
    if options.skip_packages() {
        println!("  --  package check skipped (`--skip-packages`)");
    } else {
        match validate_packages(repository, options, metadata, &environment, &work, &mut measurements) {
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
                packaged = true;
            }
            Err(error) => {
                println!("  FAILED  package check: {error}");
                failures.push(format!("package check: {error}"));
            }
        }
    }

    // Documenting the archives alone needs the archives, so it runs only after `cargo package` succeeded.
    let mut docs_rs = Vec::new();
    if options.docs_rs() && packaged {
        match document_packages(repository, options, &profile, metadata, &work, &mut measurements) {
            Ok(results) => {
                for result in &results {
                    if result.problems.is_empty() {
                        println!("  ok  {} documents alone as docs.rs builds it", result.archive);
                    } else {
                        println!(
                            "  FAILED  {} as docs.rs builds it:\n        {}",
                            result.archive,
                            result.problems.join("\n        "),
                        );
                        failures.extend(
                            result.problems.iter().map(|problem| format!("{} on docs.rs: {problem}", result.archive)),
                        );
                    }
                }
                docs_rs = results;
            }
            Err(error) => {
                println!("  FAILED  docs.rs build: {error}");
                failures.push(format!("docs.rs build: {error}"));
            }
        }
    } else if options.docs_rs() {
        println!("  --  the package archives were not built, so they are not documented as docs.rs builds them");
    }

    let report = ApiReport { commands: measurements, artifacts: manifests, book_bytes, archive, packages, docs_rs };
    options.write_report(&report)?;
    if failures.is_empty() {
        Ok(())
    } else {
        let count = if failures.len() == 1 { "1 problem".to_string() } else { format!("{} problems", failures.len()) };
        Err(Error::check(format!("`check api` found {count}:\n  {}", failures.join("\n  "))))
    }
}

/// Puts the Pages artifact at `destination`, which is `api/` of a built site, with an entry page, and returns the most
/// bytes that the whole site may hold.
///
/// The artifact is the one that `check api` left in the work directory, provided that its manifest records no problem
/// and the commit, uncommitted changes to the documented sources, toolchain, target, packages and features that the
/// sources have now. Otherwise this builds and checks the artifact as `check api` does, and fails when it has a
/// problem, so that a site never carries pages that were not checked. A publication build also offers the complete
/// reference archive of the same commit on the entry page.
pub(crate) fn add_reference(
    repository: &Repository,
    options: &Options,
    destination: &Path,
    measurements: &mut Vec<Measurement>,
) -> Result<u64, Error> {
    let profile = Profile::load(repository)?;
    let metadata = repository.metadata()?;
    let environment = BuildEnvironment::detect(repository, options)?;
    let directory = options.work_directory(repository)?.join("api").join(Artifact::Pages.name());
    let documentation = directory.join("target").join("doc");
    let packages = profile.packages.iter().filter(|package| Artifact::Pages.includes(package)).collect::<Vec<_>>();
    let mut reusable = None;
    let mut reason = "the work directory holds no manifest of an earlier build that this tool can read".to_string();
    if let Some(manifest) = Manifest::read(&directory)? {
        match manifest.mismatch(Artifact::Pages, &environment, &packages, &documentation)? {
            Some(mismatch) => reason = mismatch,
            None => reusable = Some(manifest),
        }
    }
    let manifest = match reusable {
        Some(manifest) => {
            println!("  ok  the Pages artifact that `check api` built documents these sources, so it is reused");
            manifest
        }
        None => {
            println!("  --  building the Pages artifact, because {reason}");
            let manifest = build_artifact(
                repository,
                options,
                &profile,
                metadata,
                &environment,
                Artifact::Pages,
                &directory,
                measurements,
            )?;
            print_artifact(&manifest, &directory);
            if !manifest.problems.is_empty() {
                return Err(Error::check(format!(
                    "the Pages artifact did not pass its checks:\n  {}",
                    manifest.problems.join("\n  "),
                )));
            }
            manifest
        }
    };

    remove_tree(destination)?;
    copy_tree(&documentation, destination)?;
    let download = options.publish().then(|| archive_url(&archive_stem(&manifest, None), REFERENCE_RELEASE_TAG));
    let index = destination.join("index.html");
    let page = index_page(repository, &profile, metadata, &manifest, download.as_deref());
    std::fs::write(&index, page).map_err(Error::io(&index))?;
    Ok(profile.budget_bytes)
}

/// Writes the entry page of the API reference of the release book at `destination`, which is `api/` of the book.
///
/// A release book carries no rustdoc, because the Pages artifact of every retained release would not fit in the site.
/// Its API links lead to the docs.rs pages of the released versions, and this page lists those pages for every public
/// library of `docs/api.toml` and offers the complete reference archive of the release.
pub(crate) fn add_release_reference(
    repository: &Repository,
    release: &Release,
    destination: &Path,
) -> Result<(), Error> {
    let profile = Profile::load(repository)?;
    remove_tree(destination)?;
    std::fs::create_dir_all(destination).map_err(Error::io(destination))?;
    let index = destination.join("index.html");
    let page = release_index_page(&profile, repository.metadata()?, release)?;
    std::fs::write(&index, page).map_err(Error::io(&index))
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
/// that rustdoc could not place. A waiting wrapper holds one of Cargo's job slots while it sleeps, so `check api` gives
/// Cargo at least one slot per documented crate.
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
    /// Reads and validates `docs/api.toml`, and requires that it lists the public libraries of the workspace and only
    /// features that they have.
    fn load(repository: &Repository) -> Result<Self, Error> {
        let path = repository.docs().join("api.toml");
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        let profile = Self::parse(&text)?;
        let problems = profile.compare(repository.metadata()?);
        if !problems.is_empty() {
            return Err(Error::check(format!(
                "`docs/api.toml` does not match the workspace:\n  {}",
                problems.join("\n  ")
            )));
        }
        Ok(profile)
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
            match (&package.reason, package.pages) {
                (Some(_), true) => problems.push(format!(
                    "package `{}` gives a `reason`, which only a package with `pages = false` takes",
                    package.name,
                )),
                (Some(reason), false) if reason.trim().is_empty() => {
                    problems.push(format!("package `{}` gives an empty `reason`", package.name))
                }
                (None, false) => problems.push(format!(
                    "package `{}` has `pages = false` and gives no `reason`, which the entry page of the API \
                     reference shows",
                    package.name,
                )),
                _ => {}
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
        let public = metadata
            .packages()
            .iter()
            .filter(|package| package.is_publishable() && package.library().is_some())
            .map(MetadataPackage::name)
            .collect::<BTreeSet<_>>();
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
            let workspace_package = metadata.package(&package.name).unwrap();
            for feature in &package.features {
                if !workspace_package.features().contains_key(feature) {
                    problems.push(format!("`{}` has no feature `{feature}`", package.name));
                }
            }
            problems.extend(package.compare_manifest(workspace_package));
            for (owner, excluded) in excluded_features(metadata, &package.name, &package.features) {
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

    /// Returns the `RUSTDOCFLAGS` value that denies the profile's lints. The builds use the pinned stable toolchain, so
    /// they never pass `--cfg docsrs`, which enables the nightly feature labels of every documented crate.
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

    /// Why the Pages artifact leaves the package out, as a sentence that the entry page of the API reference shows.
    /// A package with `pages = false` gives one, and no other package does.
    reason: Option<String>,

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

    /// Compares the manifest of this package, as `package` of `cargo metadata` describes it, with what its release
    /// needs, and returns every difference.
    ///
    /// The `documentation` URL must be the package's own page on docs.rs and the `homepage` must be the guide. Its
    /// `package.metadata.docs.rs` must build exactly the profile's features on top of the defaults, so that docs.rs
    /// shows what this reference shows, and must pass `--cfg docsrs`, which turns on the feature labels.
    fn compare_manifest(&self, package: &MetadataPackage) -> Vec<String> {
        let mut problems = Vec::new();
        let name = &self.name;
        let documentation = format!("{DOCS_RS_URL}/{name}");
        for (field, expected, actual) in [
            ("documentation", documentation.as_str(), package.documentation()),
            ("homepage", Repository::SITE_URL, package.homepage()),
        ] {
            match actual {
                None => problems.push(format!("`{name}` names no `{field}`, which must be `{expected}`")),
                Some(actual) if actual != expected => {
                    problems.push(format!("`{name}` names the `{field}` `{actual}` instead of `{expected}`"))
                }
                Some(_) => {}
            }
        }

        let Some(docs_rs) = package.docs_rs() else {
            problems.push(format!(
                "`{name}` has no `package.metadata.docs.rs`, which must list the features of `docs/api.toml`",
            ));
            return problems;
        };
        let strings = |key: &str| match &docs_rs[key] {
            serde_json::Value::Null => Some(Vec::new()),
            serde_json::Value::Array(values) => values.iter().map(|value| value.as_str()).collect(),
            _ => None,
        };
        match strings("features") {
            None => problems.push(format!("`{name}` has `package.metadata.docs.rs.features` that are not strings")),
            Some(features) => {
                let built = features.into_iter().collect::<BTreeSet<_>>();
                let profile = self.features.iter().map(String::as_str).collect::<BTreeSet<_>>();
                if built != profile {
                    problems.push(format!(
                        "`{name}` builds {} on docs.rs, and `docs/api.toml` lists {}",
                        feature_list(&built),
                        feature_list(&profile),
                    ));
                }
            }
        }
        for key in ["all-features", "no-default-features"] {
            if docs_rs[key] == serde_json::Value::Bool(true) {
                problems.push(format!(
                    "`{name}` sets `{key}` in `package.metadata.docs.rs`, which builds other features than those of \
                     `docs/api.toml`",
                ));
            }
        }
        let passes_docsrs = strings("rustdoc-args")
            .is_some_and(|arguments| arguments.windows(2).any(|pair| pair == ["--cfg", "docsrs"]));
        if !passes_docsrs {
            problems.push(format!(
                "`{name}` passes no `--cfg docsrs` in `package.metadata.docs.rs.rustdoc-args`, which the feature \
                 labels need",
            ));
        }
        problems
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

/// The facts about the build that every manifest records, and whether the working tree differs from `HEAD`.
struct BuildEnvironment {
    /// The commit of `HEAD`.
    commit: String,

    /// Whether the working tree differs from `HEAD` anywhere, which decides how `cargo package` runs.
    dirty: bool,

    /// A fingerprint of the uncommitted changes that an artifact can show, or `None` when the documented sources are
    /// those of `commit`. Changes to [`GUIDE_PATHS`] do not count.
    source_changes: Option<String>,

    /// The release of the pinned toolchain.
    toolchain: String,

    /// The host target of the pinned toolchain.
    target: String,
}

impl BuildEnvironment {
    /// Reads the commit, how the working tree differs from it, and the pinned toolchain and its host target.
    fn detect(repository: &Repository, options: &Options) -> Result<Self, Error> {
        let dirty = repository.is_dirty()?;
        let source_changes = if dirty { source_changes(repository, options)? } else { None };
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
            dirty,
            source_changes,
            toolchain: field("release:")?,
            target: field("host:")?,
        })
    }
}

/// The manifest written beside each artifact, whose documentation is in `target/doc` beside it. The `--report` file
/// and the complete reference archive include it.
///
/// It names no path, so that it reads the same in the work directory and in a downloaded archive.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    /// The artifact that the manifest describes.
    artifact: Artifact,

    /// The commit of `HEAD` when the artifact was built.
    commit: String,

    /// A fingerprint of the uncommitted changes to the documented sources when the artifact was built, or `None` when
    /// the artifact documents exactly `commit`.
    source_changes: Option<String>,

    /// The release of the pinned toolchain.
    toolchain: String,

    /// The host target of the pinned toolchain.
    target: String,

    /// The documented packages.
    packages: Vec<ManifestPackage>,

    /// The documented crates, as rustdoc names their directories.
    crates: Vec<String>,

    /// The sum of the sizes of the artifact's files.
    bytes: u64,

    /// The distinct warnings that the build reported.
    warnings: Vec<Warning>,

    /// The problems that the checks found. Only an artifact without problems is put into a site or an archive.
    problems: Vec<String>,
}

impl Manifest {
    /// Reads the manifest of the artifact in `directory`. Returns `None` when the directory holds no manifest, or one
    /// that an earlier version of this tool wrote in another form.
    fn read(directory: &Path) -> Result<Option<Self>, Error> {
        let path = directory.join(MANIFEST_FILE);
        match std::fs::read_to_string(&path) {
            Ok(text) => Ok(serde_json::from_str(&text).ok()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Error::io(&path)(error)),
        }
    }

    /// Returns why the artifact that this manifest describes cannot stand for a new build of `artifact`, or `None`
    /// when it can.
    ///
    /// It can when its checks found no problem, when it records the commit, uncommitted source changes, toolchain and
    /// target of `environment` and the profile features of `packages`, which are the packages that `artifact`
    /// documents now, and when `documentation` still holds the bytes that were measured.
    fn mismatch(
        &self,
        artifact: Artifact,
        environment: &BuildEnvironment,
        packages: &[&ProfilePackage],
        documentation: &Path,
    ) -> Result<Option<String>, Error> {
        let recorded = self.packages.iter().map(|package| (&package.name, &package.profile_features));
        let reason = if self.artifact != artifact {
            Some(format!("the manifest in its directory describes the {} artifact", self.artifact.name()))
        } else if !self.problems.is_empty() {
            Some("the checks of the earlier build found problems".to_string())
        } else if self.commit != environment.commit {
            Some(format!("the earlier build documents commit {} and `HEAD` is {}", self.commit, environment.commit))
        } else if self.source_changes != environment.source_changes {
            Some("the uncommitted changes to the documented sources differ from those of the earlier build".to_string())
        } else if (&self.toolchain, &self.target) != (&environment.toolchain, &environment.target) {
            Some(format!(
                "the earlier build used Rust {} for {} and the pinned toolchain is Rust {} for {}",
                self.toolchain, self.target, environment.toolchain, environment.target,
            ))
        } else if !recorded.eq(packages.iter().map(|package| (&package.name, &package.features))) {
            Some("the packages and features of the earlier build differ from `docs/api.toml`".to_string())
        } else if !documentation.is_dir() {
            Some("the documentation of the earlier build is gone".to_string())
        } else {
            let (bytes, _) = directory_bytes(documentation)?;
            (bytes != self.bytes).then(|| {
                format!(
                    "the documentation of the earlier build holds {} bytes and its manifest records {}",
                    group_digits(bytes),
                    group_digits(self.bytes),
                )
            })
        };
        Ok(reason)
    }
}

/// A documented package with the features of its profile and the features that Cargo resolved for it.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestPackage {
    /// The package name.
    name: String,

    /// The features that the profile adds to the package's defaults.
    profile_features: Vec<String>,

    /// The features that Cargo enabled for the package's library.
    resolved_features: Vec<String>,
}

/// The archive that offers the complete artifact as a download, with the checksum file beside it.
#[derive(Debug, Serialize)]
struct ReferenceArchive {
    /// The path of the archive.
    archive: PathBuf,

    /// The path of the checksum file, in the form that `sha256sum --check` and `shasum --check` read.
    checksum: PathBuf,

    /// The size of the archive.
    bytes: u64,

    /// The SHA-256 digest of the archive, in lowercase hexadecimal digits.
    sha256: String,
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
            .packages()
            .iter()
            .map(|package| (package.identifier(), package.name()))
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

/// Returns `features` as a phrase for a diagnostic, such as ``the features `a` and `b` `` or `no features`.
fn feature_list(features: &BTreeSet<&str>) -> String {
    let quoted = features.iter().map(|feature| format!("`{feature}`")).collect::<Vec<_>>();
    match quoted.as_slice() {
        [] => "no features".to_string(),
        [feature] => format!("the feature {feature}"),
        [rest @ .., last] => format!("the features {} and {last}", rest.join(", ")),
    }
}

/// Returns the excluded features and optional dependencies, as `(package, name)` pairs, that building the package
/// `name` of `metadata` with its defaults and `features` enables in any workspace package.
///
/// This follows Cargo's feature syntax through workspace dependencies. Dependencies from a registry have no excluded
/// features, so their own features are not followed.
fn excluded_features(metadata: &Metadata, name: &str, features: &[String]) -> BTreeSet<(String, String)> {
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
                    let Some(package) = metadata.package(&name) else { continue };
                    if default {
                        pending.push(Item::Feature(name.clone(), "default".to_string()));
                    }

                    if started.insert(name.clone()) {
                        for dependency in package.dependencies().iter().filter(|dependency| !dependency.optional()) {
                            pending.push(Item::Dependency(name.clone(), dependency.key().to_string()));
                        }
                    }
                }
                Item::Feature(name, feature) => {
                    let Some(package) = metadata.package(&name) else { continue };
                    if !enabled.insert((name.clone(), feature.clone())) {
                        continue;
                    }

                    for entry in package.features().get(&feature).into_iter().flatten() {
                        if let Some(dependency) = entry.strip_prefix("dep:") {
                            pending.push(Item::Dependency(name.clone(), dependency.to_string()));
                        } else if let Some((dependency, feature)) = entry.split_once('/') {
                            match dependency.strip_suffix('?') {
                                Some(dependency) => {
                                    weak.push((name.clone(), dependency.to_string(), feature.to_string()))
                                }
                                None => {
                                    pending.push(Item::Dependency(name.clone(), dependency.to_string()));
                                    if package.features().contains_key(dependency) {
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
                    let Some(package) = metadata.package(&name) else { continue };
                    if !dependencies.insert((name.clone(), key.clone())) {
                        continue;
                    }

                    for dependency in package.dependencies().iter().filter(|dependency| dependency.key() == key) {
                        pending.push(Item::Package(dependency.name().to_string(), dependency.uses_default_features()));
                        pending.extend(
                            dependency
                                .features()
                                .iter()
                                .map(|feature| Item::Feature(dependency.name().to_string(), feature.clone())),
                        );
                    }
                }
            }
        }

        // A feature of an optional dependency, written `dependency?/feature`, applies once something else enables the
        // dependency. A plain `dependency/feature` has already enabled it.
        for (name, key, feature) in std::mem::take(&mut weak) {
            if dependencies.contains(&(name.clone(), key.clone())) {
                let package = metadata.package(&name).unwrap();
                for dependency in package.dependencies().iter().filter(|dependency| dependency.key() == key) {
                    pending.push(Item::Feature(dependency.name().to_string(), feature.clone()));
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

/// Returns a fingerprint of the uncommitted changes outside [`GUIDE_PATHS`], or `None` when there are none.
///
/// The fingerprint covers the status of every changed path, the difference of every tracked file from `HEAD` and the
/// contents of every file that Git neither tracks nor ignores. Two builds of one commit with the same fingerprint read
/// the same sources.
fn source_changes(repository: &Repository, options: &Options) -> Result<Option<String>, Error> {
    let pathspecs = std::iter::once(".".to_string())
        .chain(GUIDE_PATHS.iter().map(|path| format!(":(exclude){path}")))
        .collect::<Vec<_>>();
    let mut command = Command::new("git");
    command
        .args(["status", "--porcelain", "--untracked-files=all", "-z", "--"])
        .args(&pathspecs)
        .current_dir(repository.root());
    let (code, status, stderr) = run(&mut command, options.timeout(), None)?;
    if code != 0 {
        return Err(Error::check(format!("`git status` failed:\n{stderr}")));
    }
    if status.is_empty() {
        return Ok(None);
    }
    let mut command = Command::new("git");
    command.args(["diff", "HEAD", "--binary", "--"]).args(&pathspecs).current_dir(repository.root());
    let (code, difference, stderr) = run(&mut command, options.timeout(), None)?;
    if code != 0 {
        return Err(Error::check(format!("`git diff` failed:\n{stderr}")));
    }
    let mut parts = vec![status.clone().into_bytes(), difference.into_bytes()];
    for path in untracked_paths(&status) {
        // Git lists a nested repository as one untracked directory, whose files this fingerprint does not follow.
        let path = repository.root().join(path);
        if path.is_file() {
            parts.push(std::fs::read(&path).map_err(Error::io(&path))?);
        }
    }
    Ok(Some(fingerprint(&parts)))
}

/// Returns the untracked paths that the output of `git status --porcelain -z` lists, relative to the repository root.
fn untracked_paths(status: &str) -> Vec<&str> {
    status.split('\0').filter_map(|entry| entry.strip_prefix("?? ")).collect()
}

/// Returns a fingerprint of `parts` as 16 hexadecimal digits. Each part counts with its length, so that moving bytes
/// from one part to the next changes the result.
///
/// The fingerprint tells apart the few states of one working tree. It is not a cryptographic digest, and another
/// release of Rust may compute another value, after which an artifact is built once more.
fn fingerprint(parts: &[Vec<u8>]) -> String {
    let mut hasher = DefaultHasher::new();
    for part in parts {
        hasher.write_usize(part.len());
        hasher.write(part);
    }
    format!("{:016x}", hasher.finish())
}

/// Maps the crate of each package of `metadata` in `names` to the crates of the other packages in `names` that it
/// depends on, directly or through other workspace packages.
///
/// The map over-approximates, because it follows every declared dependency, including optional dependencies that are
/// not enabled, build dependencies and dependencies for other platforms. That only makes the rustdoc wrapper wait
/// longer. A cycle through such a dependency makes two crates wait for each other until the wrapper fails.
fn documented_dependencies(metadata: &Metadata, names: &[&str]) -> BTreeMap<String, Vec<String>> {
    let mut order = BTreeMap::new();
    for name in names {
        let mut reached = BTreeSet::new();
        let mut pending = vec![*name];
        while let Some(current) = pending.pop() {
            let Some(package) = metadata.package(current) else { continue };
            for dependency in package.dependencies() {
                if metadata.package(dependency.name()).is_some() && reached.insert(dependency.name()) {
                    pending.push(dependency.name());
                }
            }
        }
        let crates = reached
            .into_iter()
            .filter(|dependency| names.contains(dependency) && dependency != name)
            .filter_map(|dependency| metadata.package(dependency).and_then(MetadataPackage::library))
            .collect();
        if let Some(library) = metadata.package(name).and_then(MetadataPackage::library) {
            order.insert(library, crates);
        }
    }
    order
}

/// Builds one artifact in `directory`, checks it and writes its manifest there. Returns the manifest, which lists the
/// problems found. An error means that no artifact could be built or measured.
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
) -> Result<Manifest, Error> {
    // Cargo's build cache stays, so that a rerun does not compile the dependencies again. The documentation output is
    // always removed, so that nothing from an earlier build or another profile survives in the artifact. The rustdoc
    // wrapper relies on this removal, because a directory left from an earlier build would end its wait too early. The
    // manifest goes first, so that a manifest only ever describes the documentation beside it.
    let target = directory.join("target");
    let documentation = target.join("doc");
    let manifest_path = directory.join(MANIFEST_FILE);
    match std::fs::remove_file(&manifest_path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(Error::io(&manifest_path)(error)),
        _ => {}
    }
    remove_tree(&documentation)?;
    std::fs::create_dir_all(&target).map_err(Error::io(&target))?;

    let packages = profile.packages.iter().filter(|package| artifact.includes(package)).collect::<Vec<_>>();
    let crates = packages
        .iter()
        .map(|package| metadata.package(&package.name).and_then(MetadataPackage::library).unwrap())
        .collect::<BTreeSet<_>>();
    let names = packages.iter().map(|package| package.name.as_str()).collect::<Vec<_>>();
    let order = serde_json::to_string(&documented_dependencies(metadata, &names)).unwrap();
    let wrapper = std::env::current_exe()
        .map_err(|error| Error::check(format!("could not locate this tool's executable: {error}")))?;

    // A rustdoc wrapper holds its job slot while it waits for a dependency. With fewer slots than documented crates,
    // waiting dependents can hold every slot while the dependency they wait for is still queued, which ends in the
    // wrapper's timeout. One slot per documented crate lets every rustdoc start, so the order always makes progress.
    let jobs = std::thread::available_parallelism().map_or(1, NonZeroUsize::get).max(crates.len());
    let mut command = Command::new("cargo");
    command
        .args(profile.cargo_arguments(artifact))
        .arg(format!("--jobs={jobs}"))
        .current_dir(repository.root());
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
    let broken_links = resolve_links(&documentation, artifact)?;
    problems.extend(compare_broken_links(&profile.known_broken_links, artifact, &broken_links));
    let (bytes, _) = directory_bytes(&documentation)?;
    let manifest = Manifest {
        artifact,
        commit: environment.commit.clone(),
        source_changes: environment.source_changes.clone(),
        toolchain: environment.toolchain.clone(),
        target: environment.target.clone(),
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
        problems,
    };
    write_json(&manifest_path, &manifest)?;
    Ok(manifest)
}

/// Prints what the artifact in `directory` contains and the problems that its checks found.
fn print_artifact(manifest: &Manifest, directory: &Path) {
    let status = if manifest.problems.is_empty() { "ok" } else { "FAILED" };
    println!(
        "  {status}  {} artifact: {} crates, {} bytes, {} distinct warnings, at {}",
        manifest.artifact.name(),
        manifest.crates.len(),
        group_digits(manifest.bytes),
        manifest.warnings.len(),
        directory.join("target").join("doc").display(),
    );
    println!("        crates: {}", manifest.crates.join(", "));
    println!("        manifest: {}", directory.join(MANIFEST_FILE).display());
    for problem in &manifest.problems {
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

/// Rustdoc repeats these tags millions of times. Omit optional quotes on simple HTML attribute values to leave
/// room for released guides on Pages. Stop at the first unfamiliar attribute in each opening tag.
fn compact_attributes(text: &mut String) -> bool {
    const TAGS: [&str; 6] = ["<a ", "<span ", "<h3 ", "<h4 ", "<div ", "<section "];
    const ATTRIBUTES: [&str; 3] = ["class=\"", "id=\"", "href=\""];

    let mut compact = String::new();
    let mut copied = 0;
    for (offset, _) in text.match_indices('<') {
        let tag = &text[offset..];
        let Some(mut rest) = TAGS.iter().find_map(|prefix| tag.strip_prefix(prefix)) else { continue };
        while let Some(quoted) = ATTRIBUTES.iter().find_map(|prefix| rest.strip_prefix(prefix)) {
            let Some((value, after)) = quoted.split_once('"') else { break };
            if !value.is_empty()
                && value.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"-_./#:%".contains(&byte))
                && after.starts_with(['>', ' '])
            {
                let start = text.len() - quoted.len();
                compact.push_str(&text[copied..start - 1]);
                compact.push_str(value);
                copied = start + value.len() + 1;
            }
            let Some(next) = after.strip_prefix(' ') else { break };
            rest = next;
        }
    }
    if copied == 0 {
        return false;
    }
    compact.push_str(&text[copied..]);
    *text = compact;
    true
}

/// Resolves the links in the blanket implementations of `itertools` and `tracing`, and returns every remaining link
/// whose target is an item path, as `(page, href)` pairs with the page relative to `documentation`.
///
/// When rustdoc resolves an item but cannot locate the documentation of its crate, it writes the item's path as the
/// link target, which no browser can follow. No valid link of rustdoc's output contains `::` before its fragment.
fn resolve_links(documentation: &Path, artifact: Artifact) -> Result<BTreeSet<(String, String)>, Error> {
    // The scan splits on `href="`, the only attribute quoting that rustdoc writes, instead of parsing each page with
    // `html::Page`, which found the same 15 broken links in the 756 MB Pages artifact but took nine times as long.
    let mut links = BTreeSet::new();
    for page in files_under(documentation, "html")? {
        let mut text = std::fs::read_to_string(&page).map_err(Error::io(&page))?;
        let resolved = resolve_blanket_links(&mut text);
        let relative = page.strip_prefix(documentation).unwrap().display().to_string();
        for link in text.split("href=\"").skip(1).filter_map(|rest| rest.split('"').next()) {
            // A fragment names an implementation by its signature, which may contain `::`.
            if link.split('#').next().is_some_and(|target| target.contains("::")) {
                links.insert((relative.clone(), link.to_string()));
            }
        }
        // The link scan above depends on rustdoc's original quoting.
        let compacted = artifact == Artifact::Pages && compact_attributes(&mut text);
        if resolved || compacted {
            std::fs::write(&page, &text).map_err(Error::io(&page))?;
        }
    }
    Ok(links)
}

/// With `--no-deps`, rustdoc includes blanket implementations but omits the trait pages that some of their links
/// point to. Resolve only the known links inside the corresponding implementations. Leave any others for the check.
fn resolve_blanket_links(text: &mut String) -> bool {
    let mut changed = false;
    let tracing = "https://docs.rs/tracing/latest/tracing/";
    for name in ["Itertools", "Instrument", "WithSubscriber"] {
        let Some((_, rest)) = text.split_once(&format!(r#"<section id="impl-{name}-for-T""#)) else { continue };
        let start = text.len() - rest.len();
        let implementation = rest.split(r#"<section id="impl-"#).next().unwrap();

        let mut resolved = String::new();
        let mut copied = 0;
        for (offset, prefix) in implementation.match_indices("href=\"") {
            let position = offset + prefix.len();
            let Some((target, _)) = implementation[position..].split_once('"') else { continue };
            let (base, page) = match (name, target) {
                // The method appears on this page only if rustdoc included it in the blanket implementation.
                ("Itertools", target) => {
                    let target = target.strip_prefix("crate::").unwrap_or(target);
                    let Some(method) = target.strip_prefix("Itertools::") else { continue };
                    if !implementation.contains(&format!(r#"<section id="method.{method}""#)) {
                        continue;
                    }

                    ("#method.", method)
                }
                ("Instrument", "crate::Span") => (tracing, "struct.Span.html"),
                ("Instrument", "super::Span::current()") => (tracing, "struct.Span.html#method.current"),
                ("WithSubscriber", "super::Subscriber") => (tracing, "trait.Subscriber.html"),
                ("WithSubscriber", "crate::dispatcher#setting-the-default-subscriber") => {
                    (tracing, "dispatcher/index.html#setting-the-default-subscriber")
                }
                _ => continue,
            };

            resolved.push_str(&implementation[copied..position]);
            resolved.push_str(base);
            resolved.push_str(page);
            copied = position + target.len();
        }

        if copied != 0 {
            resolved.push_str(&implementation[copied..]);
            text.replace_range(start..start + implementation.len(), &resolved);
            changed = true;
        }
    }

    changed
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

/// Returns the bytes of the built book at `book`, without the copy of the Pages artifact that `build --api` adds.
fn measure_book(book: &Path) -> Result<u64, Error> {
    let (total, _) = directory_bytes(book)?;
    let api = book.join("api");
    let (api, _) = if api.is_dir() { directory_bytes(&api)? } else { (0, 0) };
    Ok(total - api)
}

/// Describes the size of the book for the budget messages.
fn book_description(book: Option<u64>) -> String {
    book.map_or("a book that was not measured".to_string(), |bytes| format!("{} bytes of book", group_digits(bytes)))
}

/// Returns the problem when the Pages artifact and the book exceed the budget. Nothing is ever trimmed to fit.
fn budget_problem(pages: u64, book: Option<u64>, budget: u64) -> Option<String> {
    let total = pages + book.unwrap_or(0);
    (total > budget).then(|| {
        format!(
            "the Pages artifact ({} bytes) and {} exceed the budget of {} bytes by {} bytes",
            group_digits(pages),
            book_description(book),
            group_digits(budget),
            group_digits(total - budget),
        )
    })
}

/// Returns the entry page of the reference that `manifest` describes. Rustdoc writes no such page for several crates.
///
/// The page names the commit, lists each documented crate with the features that Cargo enabled for it, and names the
/// public libraries of `profile` that the artifact leaves out, each with its reason, a link to its source at the
/// commit and the command that builds the complete reference. With `download`, the URL of the complete reference
/// archive of the same commit, it offers that archive and the checksum file beside it.
fn index_page(
    repository: &Repository,
    profile: &Profile,
    metadata: &Metadata,
    manifest: &Manifest,
    download: Option<&str>,
) -> String {
    let commit = &manifest.commit;
    let changes = match manifest.source_changes {
        Some(_) => " The sources had uncommitted changes, so its pages can differ from that commit.",
        None => "",
    };
    let (guide, contents) = match manifest.artifact {
        Artifact::Pages => ("../index.html", "The crates below have pages on this site."),
        Artifact::Complete => (Repository::SITE_URL, "This archive documents every public library of Ryft."),
    };

    // The facade comes first, because it is what the guide's programs import.
    let mut documented = manifest.packages.iter().collect::<Vec<_>>();
    documented.sort_by_key(|package| package.name != FACADE_PACKAGE);
    let mut rows = String::new();
    for package in documented {
        let Some(described) = metadata.package(&package.name) else { continue };
        let library = described.library().unwrap_or_default();
        let features = match package.resolved_features.as_slice() {
            [] => "none".to_string(),
            features => features
                .iter()
                .map(|feature| format!("<code>{}</code>", encode(feature)))
                .collect::<Vec<_>>()
                .join(", "),
        };
        writeln!(
            rows,
            "<tr><td><a href=\"{library}/index.html\"><code>{library}</code></a></td>\
             <td><code>{}</code> {}</td><td>{features}</td></tr>",
            encode(&package.name),
            encode(described.version()),
        )
        .unwrap();
    }

    let left_out = profile
        .packages
        .iter()
        .filter(|package| !manifest.packages.iter().any(|documented| documented.name == package.name))
        .collect::<Vec<_>>();
    let mut coverage = String::new();
    if !left_out.is_empty() {
        coverage.push_str(
            "<h2 id=\"coverage\">Crates Without Pages Here</h2>\n\
             <p>Every build above includes these public libraries, so the items of the other crates that use them \
             are complete. Their own pages are left out, and a link to one of their items leads nowhere.</p>\n<ul>\n",
        );
        for package in &left_out {
            let directory = metadata
                .package(&package.name)
                .and_then(|described| described.directory().strip_prefix(repository.root()).ok())
                .map(|directory| directory.display().to_string())
                .unwrap_or_default();
            writeln!(
                coverage,
                "<li><code>{}</code>: {} Read <a href=\"{}/tree/{commit}/{}\">its source at this commit</a>.</li>",
                encode(&package.name),
                encode(package.reason.as_deref().unwrap_or_default().trim()),
                Repository::URL,
                encode(&directory),
            )
            .unwrap();
        }
        write!(
            coverage,
            "</ul>\n<p>The complete reference documents all {} public libraries. Build it in a checkout of this \
             commit with the following command, which prints where it wrote the pages.</p>\n\
             <pre><code>{COMPLETE_REFERENCE_COMMAND}</code></pre>\n",
            profile.packages.len(),
        )
        .unwrap();
        if let Some(download) = download {
            writeln!(
                coverage,
                "<p>Or download <a href=\"{download}\">the complete reference of this commit</a> and compare it with \
                 <a href=\"{download}.sha256\">its SHA-256 checksum</a>.</p>",
            )
            .unwrap();
        }
    }

    format!(
        "<!DOCTYPE html>\n\
         <html lang=\"en\">\n\
         <head>\n\
         <meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>Ryft API Reference</title>\n\
         <style>\n\
         :root {{ color-scheme: light dark; }}\n\
         body {{ margin: 0; font-family: system-ui, sans-serif; line-height: 1.5; }}\n\
         main {{ max-width: 56rem; margin: 0 auto; padding: 2rem 1.5rem 4rem; }}\n\
         code {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.9em; }}\n\
         pre {{ overflow-x: auto; padding: 0.75rem 1rem; border: 1px solid GrayText; border-radius: 4px; }}\n\
         table {{ width: 100%; border-collapse: collapse; }}\n\
         th, td {{ padding: 0.4rem 0.75rem; border-bottom: 1px solid GrayText; text-align: left; }}\n\
         td {{ vertical-align: top; }}\n\
         </style>\n\
         </head>\n\
         <body>\n\
         <main>\n\
         <h1>Ryft API Reference</h1>\n\
         <p id=\"revision\">This reference documents commit \
         <a href=\"{url}/commit/{commit}\"><code>{commit}</code></a> of Ryft, built with Rust \
         {toolchain}.{changes}</p>\n\
         <p>{contents} Start with <a href=\"{facade}/index.html\"><code>{facade}</code></a>, the facade used by most \
         programs in <a href=\"{guide}\">the Ryft guide</a>.</p>\n\
         <h2 id=\"crates\">Crates</h2>\n\
         <p>Each crate is documented with the features listed beside it, which are the ones that Cargo enabled in \
         this build. An item behind any other feature does not appear.</p>\n\
         <table>\n\
         <thead><tr><th>Crate</th><th>Package</th><th>Enabled Features</th></tr></thead>\n\
         <tbody>\n{rows}</tbody>\n\
         </table>\n\
         {coverage}\
         </main>\n\
         </body>\n\
         </html>\n",
        url = Repository::URL,
        toolchain = encode(&manifest.toolchain),
        facade = FACADE_PACKAGE,
    )
}

/// Returns the entry page of the API reference of a release book, which links to the docs.rs page of each public
/// library of `profile` at its released version and to the complete reference archive of the release.
fn release_index_page(profile: &Profile, metadata: &Metadata, release: &Release) -> Result<String, Error> {
    let mut packages = profile.packages.iter().collect::<Vec<_>>();
    packages.sort_by_key(|package| package.name != FACADE_PACKAGE);
    let mut rows = String::new();
    for package in packages {
        let library = metadata.package(&package.name).and_then(MetadataPackage::library);
        let (Some(library), Some(version)) = (library, release.packages().get(&package.name)) else {
            return Err(Error::check(format!("`{}` is not a publishable library of this release", package.name)));
        };
        let address = release.docs_rs_prefix(&library).unwrap();
        let features = match package.features.as_slice() {
            [] => "default features only".to_string(),
            features => {
                let features = features.iter().map(|feature| format!("<code>{}</code>", encode(feature)));
                format!("default features and {}", features.collect::<Vec<_>>().join(", "))
            }
        };
        writeln!(
            rows,
            "<tr><td><a href=\"{address}index.html\"><code>{library}</code></a></td>\
             <td><code>{}</code> {}</td><td>{features}</td></tr>",
            encode(&package.name),
            encode(version),
        )
        .unwrap();
    }
    let (version, tag, commit) = (encode(release.version()), release.tag(), &release.commit);
    let download = archive_url(&format!("{ARCHIVE_PREFIX}{tag}"), tag);
    Ok(format!(
        "<!DOCTYPE html>\n\
         <html lang=\"en\">\n\
         <head>\n\
         <meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>Ryft {version} API Reference</title>\n\
         <style>\n\
         :root {{ color-scheme: light dark; }}\n\
         body {{ margin: 0; font-family: system-ui, sans-serif; line-height: 1.5; }}\n\
         main {{ max-width: 56rem; margin: 0 auto; padding: 2rem 1.5rem 4rem; }}\n\
         code {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.9em; }}\n\
         table {{ width: 100%; border-collapse: collapse; }}\n\
         th, td {{ padding: 0.4rem 0.75rem; border-bottom: 1px solid GrayText; text-align: left; }}\n\
         td {{ vertical-align: top; }}\n\
         </style>\n\
         </head>\n\
         <body>\n\
         <main>\n\
         <h1>Ryft {version} API Reference</h1>\n\
         <p id=\"revision\">This reference belongs to Ryft {version}, released as tag \
         <a href=\"{url}/tree/{tag}\"><code>{tag}</code></a> at commit \
         <a href=\"{url}/commit/{commit}\"><code>{commit}</code></a>. Return to <a href=\"../index.html\">the guide of \
         this release</a>.</p>\n\
         <h2 id=\"crates\">Crates</h2>\n\
         <p>docs.rs documents each crate of this release on its own, with the features listed beside it. Each link \
         names the released version, so it shows the code that this release installs.</p>\n\
         <table>\n\
         <thead><tr><th>Crate</th><th>Package</th><th>Features on docs.rs</th></tr></thead>\n\
         <tbody>\n{rows}</tbody>\n\
         </table>\n\
         <h2 id=\"complete\">Complete Reference</h2>\n\
         <p>The complete reference documents every public library of this release together, so its links between \
         crates work without a network. Download <a href=\"{download}\">the complete reference of {tag}</a> and \
         compare it with <a href=\"{download}.sha256\">its SHA-256 checksum</a>.</p>\n\
         </main>\n\
         </body>\n\
         </html>\n",
        url = Repository::URL,
    ))
}

/// Returns the name, without its extensions, of the archive of the complete artifact that `manifest` describes. The
/// name carries the commit, and it says so when the documented sources had uncommitted changes. The archive of a
/// release carries the release tag instead.
fn archive_stem(manifest: &Manifest, release: Option<&Release>) -> String {
    if let Some(release) = release {
        return format!("{ARCHIVE_PREFIX}{}", release.tag());
    }
    let changes = if manifest.source_changes.is_some() { "-dirty" } else { "" };
    format!("{ARCHIVE_PREFIX}{}{changes}", manifest.commit)
}

/// Returns the URL that the archive named `stem` is published at as an asset of the release tagged `tag`.
pub(crate) fn archive_url(stem: &str, tag: &str) -> String {
    format!("{}/releases/download/{tag}/{stem}.tar.gz", Repository::URL)
}

/// Packages the complete artifact in `directory`, which `manifest` describes, as a gzip-compressed tar archive in
/// `archives`, with a checksum file beside it, named after `release` when one is given. Anything that `archives` held
/// before is removed.
///
/// The archive holds one directory, named like the archive, with the rustdoc output, an entry page and the manifest.
/// The system `tar` writes it, which keeps this tool free of a compression library for an archive of this size.
///
/// # Errors
///
/// Fails when the archive does not stay under [`RELEASE_ASSET_LIMIT_BYTES`], because the deployment could not attach
/// it to a release.
fn package_reference(
    repository: &Repository,
    options: &Options,
    profile: &Profile,
    manifest: &Manifest,
    release: Option<&Release>,
    directory: &Path,
    archives: &Path,
) -> Result<ReferenceArchive, Error> {
    let stem = archive_stem(manifest, release);
    let stage = archives.join("stage");
    let root = stage.join(&stem);
    remove_tree(archives)?;
    std::fs::create_dir_all(&root).map_err(Error::io(&root))?;

    // The archive root names every entry of the rustdoc output through a link, which `tar -h` follows, so that
    // staging does not copy the documentation.
    let documentation = directory.join("target").join("doc");
    for entry in std::fs::read_dir(&documentation).map_err(Error::io(&documentation))? {
        let entry = entry.map_err(Error::io(&documentation))?;
        link_or_copy(&entry.path(), &root.join(entry.file_name()))?;
    }
    let index = root.join("index.html");
    let page = index_page(repository, profile, repository.metadata()?, manifest, None);
    std::fs::write(&index, page).map_err(Error::io(&index))?;
    write_json(&root.join(MANIFEST_FILE), manifest)?;

    let archive = archives.join(format!("{stem}.tar.gz"));
    let mut command = Command::new("tar");
    command.arg("-czhf").arg(&archive).arg("-C").arg(&stage).arg(&stem);

    // The `tar` of macOS otherwise adds a file of extended attributes beside each entry.
    command.env("COPYFILE_DISABLE", "1");
    let (code, _, stderr) = run(&mut command, options.timeout(), None)?;
    if code != 0 {
        return Err(Error::check(format!("`tar` failed with exit code {code}:\n{}", tail(&stderr))));
    }
    remove_tree(&stage)?;

    let bytes = std::fs::metadata(&archive).map_err(Error::io(&archive))?.len();
    validate_asset_size(&archive, bytes)?;
    let sha256 = sha256(&archive, options)?;
    let checksum = archives.join(format!("{stem}.tar.gz.sha256"));
    std::fs::write(&checksum, format!("{sha256}  {stem}.tar.gz\n")).map_err(Error::io(&checksum))?;
    Ok(ReferenceArchive { archive, checksum, bytes, sha256 })
}

/// Requires that `archive`, which holds `bytes` bytes, stays under [`RELEASE_ASSET_LIMIT_BYTES`].
fn validate_asset_size(archive: &Path, bytes: u64) -> Result<(), Error> {
    if bytes >= RELEASE_ASSET_LIMIT_BYTES {
        return Err(Error::check(format!(
            "`{}` holds {} bytes, and a release asset must stay under {} bytes",
            archive.display(),
            group_digits(bytes),
            group_digits(RELEASE_ASSET_LIMIT_BYTES),
        )));
    }
    Ok(())
}

/// Makes `to` name the file or directory `from`, through a symbolic link where the platform has them and through a copy
/// elsewhere.
fn link_or_copy(from: &Path, to: &Path) -> Result<(), Error> {
    #[cfg(unix)]
    return std::os::unix::fs::symlink(from, to).map_err(Error::io(to));
    #[cfg(not(unix))]
    return if from.is_dir() {
        copy_tree(from, to)
    } else {
        std::fs::copy(from, to).map(|_| ()).map_err(Error::io(from))
    };
}

/// Returns the SHA-256 digest of the file at `path` in lowercase hexadecimal digits.
///
/// GNU systems provide `sha256sum` and macOS provides `shasum`, and both print the digest first. A reader verifies a
/// download with the same programs.
pub(crate) fn sha256(path: &Path, options: &Options) -> Result<String, Error> {
    let mut failures = Vec::new();
    for (program, arguments) in [("sha256sum", &[][..]), ("shasum", &["-a", "256"][..])] {
        let mut command = Command::new(program);
        command.args(arguments).arg(path);
        match run(&mut command, options.timeout(), None) {
            Ok((0, stdout, _)) => match stdout.split_whitespace().next() {
                Some(digest) if digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) => {
                    return Ok(digest.to_ascii_lowercase());
                }
                _ => failures.push(format!("`{program}` printed no SHA-256 digest")),
            },
            Ok((code, _, stderr)) => {
                failures.push(format!("`{program}` failed with exit code {code}: {}", stderr.trim()))
            }
            Err(error) => failures.push(error.to_string()),
        }
    }
    Err(Error::check(format!(
        "could not compute the SHA-256 digest of `{}`:\n  {}",
        path.display(),
        failures.join("\n  "),
    )))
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
    let packages = metadata.packages().iter().filter(|package| package.is_publishable()).collect::<Vec<_>>();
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
        command.args(["-p", package.name()]);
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
        let archive = format!("{}-{}", package.name(), package.version());
        let path = target.join("package").join(format!("{archive}.crate"));
        let readme = package.directory().join(package.readme().unwrap_or("README.md"));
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

/// Unpacks the `.crate` archive at `path` into `destination`, which then holds its top-level directory.
fn unpack_archive(path: &Path, destination: &Path) -> Result<(), Error> {
    let file = std::fs::File::open(path).map_err(Error::io(path))?;
    tar::Archive::new(flate2::read::GzDecoder::new(file)).unpack(destination).map_err(Error::io(path))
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

/// Documents each packaged library alone, as docs.rs builds it, and returns what each build found.
///
/// docs.rs builds a package from its archive, with the dependencies that the registry holds, the nightly toolchain and
/// no network access. The sibling packages at the workspace versions are not on crates.io before a release, so this
/// stages a registry of its own as a Cargo directory source. `cargo vendor` copies the locked third-party dependencies
/// into it, and each archive that [`validate_packages`] wrote is unpacked beside them with the digest of the archive,
/// which is the checksum that the lockfiles of the other archives record. Each library is then unpacked once more and
/// documented from there, offline and with its archive's lockfile, by `cargo doc --lib --no-deps` with the features and
/// rustdoc arguments of its packaged `package.metadata.docs.rs` and with `DOCS_RS` set. Its crate page must exist, and
/// so must each gated page of its profile entry, with the label that says which feature it needs. The output of each
/// build is kept as `docs-rs/doc/<package>`, against which `build --release --docs-rs-dir` resolves the docs.rs links
/// of a release book.
///
/// The builds run for the host target, which may differ from the target that docs.rs builds first, and with the
/// installed nightly toolchain, which may differ from the one that docs.rs uses.
fn document_packages(
    repository: &Repository,
    options: &Options,
    profile: &Profile,
    metadata: &Metadata,
    work: &Path,
    measurements: &mut Vec<Measurement>,
) -> Result<Vec<PackageResult>, Error> {
    let directory = work.join("docs-rs");
    let registry = directory.join("registry");
    let sources = directory.join("sources");
    let target = directory.join("target");
    let outputs = directory.join("doc");
    remove_tree(&registry)?;
    remove_tree(&sources)?;
    remove_tree(&outputs)?;
    std::fs::create_dir_all(&outputs).map_err(Error::io(&outputs))?;
    std::fs::create_dir_all(&sources).map_err(Error::io(&sources))?;

    let mut command = Command::new("rustdoc");
    command.arg("-V").env("RUSTUP_TOOLCHAIN", DOCS_RS_TOOLCHAIN);
    let (code, version, stderr) = run(&mut command, options.timeout(), None)?;
    if code != 0 {
        return Err(Error::check(format!("`rustdoc -V` of the `{DOCS_RS_TOOLCHAIN}` toolchain failed:\n{stderr}")));
    }
    println!("  --  documenting each package archive alone with {}", version.trim());

    // `cargo vendor` resolves the workspace lockfile, so the registry holds every locked third-party dependency of
    // every package, for every platform, and no workspace package.
    let mut command = Command::new("cargo");
    command
        .args(["vendor", "--locked", "--versioned-dirs"])
        .arg(&registry)
        .current_dir(repository.root());
    repository.apply_toolchain(&mut command)?;
    let (code, _, stderr) = run(&mut command, options.timeout(), Some((measurements, "cargo vendor")))?;
    if code != 0 {
        return Err(Error::check(format!("`cargo vendor` failed with exit code {code}:\n{}", tail(&stderr))));
    }
    let archives = work.join("package").join("package");
    let packages = metadata.packages().iter().filter(|package| package.is_publishable()).collect::<Vec<_>>();
    for package in &packages {
        let stem = format!("{}-{}", package.name(), package.version());
        let archive = archives.join(format!("{stem}.crate"));
        unpack_archive(&archive, &registry)?;
        let checksum = json!({ "files": {}, "package": sha256(&archive, options)? });
        write_json(&registry.join(&stem).join(".cargo-checksum.json"), &checksum)?;
    }

    let replace = "source.crates-io.replace-with = \"ryft-docs-staged\"".to_string();
    let staged = format!(
        "source.ryft-docs-staged.directory = {}",
        toml::Value::String(registry.to_string_lossy().into_owned()),
    );
    let mut results = Vec::new();
    for package in packages {
        let Some(library) = package.library() else { continue };
        let stem = format!("{}-{}", package.name(), package.version());
        unpack_archive(&archives.join(format!("{stem}.crate")), &sources)?;
        let source = sources.join(&stem);
        let manifest_path = source.join("Cargo.toml");
        let manifest = std::fs::read_to_string(&manifest_path).map_err(Error::io(&manifest_path))?;
        let manifest = toml::from_str::<toml::Table>(&manifest)
            .map_err(|error| Error::check(format!("the packaged `Cargo.toml` of {stem} is not valid TOML: {error}")))?;
        let settings = manifest
            .get("package")
            .and_then(|package| package.get("metadata"))
            .and_then(|metadata| metadata.get("docs"))
            .and_then(|docs| docs.get("rs"));
        let strings = |key: &str| -> Vec<String> {
            let values = settings.and_then(|settings| settings.get(key)).and_then(toml::Value::as_array);
            values.into_iter().flatten().filter_map(|value| value.as_str().map(String::from)).collect()
        };
        let flag =
            |key: &str| settings.and_then(|settings| settings.get(key)).and_then(toml::Value::as_bool).unwrap_or(false);

        // The documentation output is removed before every build, so that a crate page left by the build of another
        // package can neither pass a check nor give rustdoc a crate to link to.
        remove_tree(&target.join("doc"))?;
        let mut command = Command::new("cargo");
        command
            .args(["doc", "--lib", "--no-deps", "--offline", "--locked", "--message-format=json"])
            .args(["--config", &replace, "--config", &staged]);
        let features = strings("features");
        if !features.is_empty() {
            command.args(["--features", &features.join(",")]);
        }
        if flag("all-features") {
            command.arg("--all-features");
        }
        if flag("no-default-features") {
            command.arg("--no-default-features");
        }
        command
            .current_dir(&source)
            .env("RUSTUP_TOOLCHAIN", DOCS_RS_TOOLCHAIN)
            .env("CARGO_TARGET_DIR", &target)
            .env("CARGO_ENCODED_RUSTDOCFLAGS", strings("rustdoc-args").join("\u{1f}"))
            .env_remove("RUSTDOCFLAGS")
            .env("DOCS_RS", "1");
        let label = format!("cargo doc (docs.rs, {})", package.name());
        let (code, stdout, stderr) = run(&mut command, options.timeout(), Some((measurements, &label)))?;
        let diagnostics = Diagnostics::parse(&stdout, &stderr, metadata);
        let mut problems = Vec::new();
        if code != 0 {
            let mut message = format!("`cargo doc` failed with exit code {code}");
            for error in &diagnostics.errors {
                write!(message, "\n{error}").unwrap();
            }
            if diagnostics.errors.is_empty() {
                write!(message, "\n{}", tail(&stderr)).unwrap();
            }
            problems.push(message);
        } else {
            let documentation = target.join("doc");
            if !documentation.join(&library).join("index.html").is_file() {
                problems.push(format!("the documentation has no crate page `{library}/index.html`"));
            }
            let entry = profile.packages.iter().find(|entry| entry.name == package.name());
            for page in entry.into_iter().flat_map(|entry| &entry.gated_pages) {
                let path = documentation.join(page);
                match std::fs::read_to_string(&path) {
                    Err(_) => problems.push(format!("the documentation has no gated page `{page}`")),
                    Ok(text) if !text.contains(FEATURE_LABEL) => problems.push(format!(
                        "the gated page `{page}` does not say which feature it needs (`{FEATURE_LABEL}`)",
                    )),
                    Ok(_) => {}
                }
            }
        }
        let documentation = target.join("doc");
        if documentation.is_dir() {
            let output = outputs.join(package.name());
            std::fs::rename(&documentation, &output).map_err(Error::io(&documentation))?;
        }
        results.push(PackageResult { archive: stem, problems });
    }
    Ok(results)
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

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    #[cfg(unix)]
    use std::os::unix::ffi::OsStringExt;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::html::Page;
    use crate::inventory::tests::message;
    use crate::tests::{COMMIT, dependency, metadata, options, package, release};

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
        reason = "Its pages would not fit."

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

    /// Returns a workspace with the two profile packages, an unpublished library and a package without a library.
    /// Enabling `alpha/generate` enables the excluded `beta/generate-bindings` and its `bindgen` dependency. The
    /// docs.rs settings of both profile packages match [`PROFILE`].
    fn workspace() -> Vec<serde_json::Value> {
        let mut alpha = package(
            "alpha",
            json!({ "default": [], "extra": [], "generate": ["beta/generate-bindings"] }),
            json!([dependency("beta", false)]),
        );
        alpha["metadata"]["docs"]["rs"]["features"] = json!(["extra"]);
        let mut unpublished = package("internal", json!({}), json!([]));
        unpublished["publish"] = json!([]);
        let mut binary = package("binary", json!({}), json!([]));
        binary["targets"] = json!([{ "name": "binary", "kind": ["bin"] }]);
        vec![
            alpha,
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

    /// Returns the environment of a build of [`COMMIT`] with the given fingerprint of uncommitted source changes.
    fn environment(source_changes: Option<&str>) -> BuildEnvironment {
        BuildEnvironment {
            commit: COMMIT.to_string(),
            dirty: source_changes.is_some(),
            source_changes: source_changes.map(str::to_string),
            toolchain: "1.90.0".to_string(),
            target: "aarch64-apple-darwin".to_string(),
        }
    }

    /// Returns the manifest of an artifact of [`PROFILE`] that passed its checks in [`environment`] without source
    /// changes and holds `bytes` bytes.
    fn manifest(artifact: Artifact, bytes: u64) -> Manifest {
        let package = |name: &str, profile_features: &[&str], resolved_features: &[&str]| ManifestPackage {
            name: name.to_string(),
            profile_features: profile_features.iter().map(|feature| feature.to_string()).collect(),
            resolved_features: resolved_features.iter().map(|feature| feature.to_string()).collect(),
        };
        let mut packages = vec![package("alpha", &["extra"], &["default", "extra"])];
        let mut crates = vec!["alpha".to_string()];
        if artifact == Artifact::Complete {
            packages.push(package("beta", &[], &[]));
            crates.push("beta".to_string());
        }
        Manifest {
            artifact,
            commit: COMMIT.to_string(),
            source_changes: None,
            toolchain: "1.90.0".to_string(),
            target: "aarch64-apple-darwin".to_string(),
            packages,
            crates,
            bytes,
            warnings: vec![warning("unclosed HTML tag `Name`")],
            problems: Vec::new(),
        }
    }

    /// Writes a `.crate` archive named `alpha-0.1.0.crate` with a manifest and an empty library into `directory` and
    /// returns its path.
    fn crate_archive(directory: &Path) -> PathBuf {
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
        let path = directory.join("alpha-0.1.0.crate");
        std::fs::File::create(&path).unwrap().write_all(&compressed).unwrap();
        path
    }

    /// Runs Git in `root` with an identity of its own, so that a commit needs no configuration of the machine.
    fn git(root: &Path, arguments: &[&str]) {
        let mut command = Command::new("git");
        command
            .args(["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"])
            .args(arguments)
            .current_dir(root);
        let (code, _, stderr) = run(&mut command, Duration::from_secs(60), None).unwrap();
        assert_eq!((code, stderr.as_str()), (0, ""), "`git {}` failed", arguments.join(" "));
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
        assert_eq!(profile.packages[0].reason, None);
        assert_eq!(profile.packages[1].reason.as_deref(), Some("Its pages would not fit."));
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

        // Only a package without pages explains itself, and it must.
        let reason = "        reason = \"Its pages would not fit.\"\n";
        assert_eq!(
            message(
                Profile::parse(
                    &PROFILE.replace(reason, "").replace("pages = true", &format!("pages = true\n{reason}"))
                )
                .map(|_| ()),
            ),
            "`docs/api.toml` is not a valid profile:\n  \
             package `alpha` gives a `reason`, which only a package with `pages = false` takes\n  \
             package `beta` has `pages = false` and gives no `reason`, which the entry page of the API reference shows",
        );
        assert_eq!(
            message(Profile::parse(&PROFILE.replace("Its pages would not fit.", " ")).map(|_| ())),
            "`docs/api.toml` is not a valid profile:\n  package `beta` gives an empty `reason`",
        );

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
        packages[0]["metadata"]["docs"]["rs"]["features"] = json!(["missing"]);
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
        let mut packages = workspace();
        packages[0]["metadata"]["docs"]["rs"]["features"] = json!(["generate"]);
        let profile = Profile::parse(&PROFILE.replace("features = [\"extra\"]", "features = [\"generate\"]")).unwrap();
        assert_eq!(
            profile.compare(&metadata(packages)),
            [
                "`alpha` with its profile features enables `beta/bindgen`, which the API reference excludes",
                "`alpha` with its profile features enables `beta/generate-bindings`, which the API reference excludes",
            ],
        );

        // A manifest that does not match the profile, which `ProfilePackage::compare_manifest` covers in detail.
        let mut packages = workspace();
        packages[1]["metadata"]["docs"]["rs"]["features"] = json!(["generate-bindings"]);
        let profile = Profile::parse(PROFILE).unwrap();
        assert_eq!(
            profile.compare(&metadata(packages)),
            ["`beta` builds the feature `generate-bindings` on docs.rs, and `docs/api.toml` lists no features",],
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
    fn test_profile_package_compare_manifest() {
        let profile = Profile::parse(PROFILE).unwrap();
        let alpha = &profile.packages[0];
        let compare = |record: serde_json::Value| alpha.compare_manifest(&metadata(vec![record]).packages()[0]);
        assert_eq!(compare(workspace().remove(0)), Vec::<String>::new());

        // The facade inherits `https://docs.rs/ryft` from the workspace, which is the same rule.
        let mut record = workspace().remove(0);
        record["documentation"] = json!(null);
        record["homepage"] = json!("https://example.com/");
        record["metadata"]["docs"]["rs"] = json!({
            "features": ["other", "extra"],
            "all-features": true,
            "no-default-features": true,
            "rustdoc-args": ["--cfg", "other"],
        });
        assert_eq!(
            compare(record),
            [
                "`alpha` names no `documentation`, which must be `https://docs.rs/alpha`",
                "`alpha` names the `homepage` `https://example.com/` instead of `https://platanios.ai/ryft/`",
                "`alpha` builds the features `extra` and `other` on docs.rs, and `docs/api.toml` lists the feature \
                 `extra`",
                "`alpha` sets `all-features` in `package.metadata.docs.rs`, which builds other features than those of \
                 `docs/api.toml`",
                "`alpha` sets `no-default-features` in `package.metadata.docs.rs`, which builds other features than \
                 those of `docs/api.toml`",
                "`alpha` passes no `--cfg docsrs` in `package.metadata.docs.rs.rustdoc-args`, which the feature labels \
                 need",
            ],
        );

        // Settings that are not lists of strings, and a manifest without docs.rs settings.
        let mut record = workspace().remove(0);
        record["documentation"] = json!("https://docs.rs/ryft");
        record["metadata"]["docs"]["rs"] = json!({ "features": [1], "rustdoc-args": "--cfg docsrs" });
        assert_eq!(
            compare(record),
            [
                "`alpha` names the `documentation` `https://docs.rs/ryft` instead of `https://docs.rs/alpha`",
                "`alpha` has `package.metadata.docs.rs.features` that are not strings",
                "`alpha` passes no `--cfg docsrs` in `package.metadata.docs.rs.rustdoc-args`, which the feature labels \
                 need",
            ],
        );
        let mut record = workspace().remove(0);
        record["metadata"] = json!({ "release": { "shared-version": true } });
        assert_eq!(
            compare(record),
            ["`alpha` has no `package.metadata.docs.rs`, which must list the features of `docs/api.toml`"],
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
    fn test_artifact_selection_includes() {
        assert!(ArtifactSelection::Pages.includes(Artifact::Pages));
        assert!(!ArtifactSelection::Pages.includes(Artifact::Complete));
        assert!(!ArtifactSelection::Complete.includes(Artifact::Pages));
        assert!(ArtifactSelection::Complete.includes(Artifact::Complete));
        assert!(ArtifactSelection::Both.includes(Artifact::Pages));
        assert!(ArtifactSelection::Both.includes(Artifact::Complete));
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
    fn test_manifest_read() {
        let directory = tempfile::tempdir().unwrap();
        assert_eq!(Manifest::read(directory.path()).unwrap(), None);

        // A manifest reads back as it was written.
        let written = manifest(Artifact::Pages, 1_234);
        write_json(&directory.path().join(MANIFEST_FILE), &written).unwrap();
        assert_eq!(Manifest::read(directory.path()).unwrap(), Some(written));

        // A manifest of another form, as an earlier version of this tool wrote it, describes no reusable artifact.
        std::fs::write(directory.path().join(MANIFEST_FILE), r#"{"artifact":"pages","commit":"0123","dirty":false}"#)
            .unwrap();
        assert_eq!(Manifest::read(directory.path()).unwrap(), None);
    }

    #[test]
    fn test_manifest_mismatch() {
        let directory = tempfile::tempdir().unwrap();
        let documentation = directory.path().join("doc");
        std::fs::create_dir_all(documentation.join("alpha")).unwrap();
        std::fs::write(documentation.join("alpha").join("index.html"), "alpha").unwrap();
        let profile = Profile::parse(PROFILE).unwrap();
        let packages = profile.packages.iter().filter(|package| Artifact::Pages.includes(package)).collect::<Vec<_>>();
        let mismatch = |manifest: &Manifest, environment: &BuildEnvironment, packages: &[&ProfilePackage]| {
            manifest.mismatch(Artifact::Pages, environment, packages, &documentation).unwrap()
        };
        let built = manifest(Artifact::Pages, 5);
        assert_eq!(mismatch(&built, &environment(None), &packages), None);

        // Each fact that the manifest records must still hold.
        assert_eq!(
            mismatch(&manifest(Artifact::Complete, 5), &environment(None), &packages),
            Some("the manifest in its directory describes the complete artifact".to_string()),
        );
        let failed = Manifest { problems: vec!["a broken link".to_string()], ..manifest(Artifact::Pages, 5) };
        assert_eq!(
            mismatch(&failed, &environment(None), &packages),
            Some("the checks of the earlier build found problems".to_string()),
        );
        let later = BuildEnvironment { commit: "f".repeat(40), ..environment(None) };
        assert_eq!(
            mismatch(&built, &later, &packages),
            Some(format!("the earlier build documents commit {COMMIT} and `HEAD` is {}", "f".repeat(40))),
        );
        let changed = Some("the uncommitted changes to the documented sources differ from those of the earlier build");
        assert_eq!(mismatch(&built, &environment(Some("00000000000000aa")), &packages).as_deref(), changed);
        let edited = Manifest { source_changes: Some("00000000000000aa".to_string()), ..manifest(Artifact::Pages, 5) };
        assert_eq!(mismatch(&edited, &environment(Some("00000000000000aa")), &packages), None);
        assert_eq!(mismatch(&edited, &environment(Some("00000000000000bb")), &packages).as_deref(), changed);
        assert_eq!(mismatch(&edited, &environment(None), &packages).as_deref(), changed);
        let upgraded = BuildEnvironment { toolchain: "1.91.0".to_string(), ..environment(None) };
        assert_eq!(
            mismatch(&built, &upgraded, &packages),
            Some(
                "the earlier build used Rust 1.90.0 for aarch64-apple-darwin and the pinned toolchain is Rust 1.91.0 \
                 for aarch64-apple-darwin"
                    .to_string(),
            ),
        );

        // A profile that documents another package, or the same package with other features.
        let profile_changed = Some("the packages and features of the earlier build differ from `docs/api.toml`");
        let every_package = profile.packages.iter().collect::<Vec<_>>();
        assert_eq!(mismatch(&built, &environment(None), &every_package).as_deref(), profile_changed);
        let other = Profile::parse(&PROFILE.replace("features = [\"extra\"]", "features = [\"other\"]")).unwrap();
        assert_eq!(mismatch(&built, &environment(None), &[&other.packages[0]]).as_deref(), profile_changed);

        // Documentation that changed after it was measured, and documentation that is gone.
        assert_eq!(
            mismatch(&manifest(Artifact::Pages, 1_234), &environment(None), &packages),
            Some("the documentation of the earlier build holds 5 bytes and its manifest records 1,234".to_string()),
        );
        std::fs::remove_dir_all(&documentation).unwrap();
        assert_eq!(
            mismatch(&built, &environment(None), &packages),
            Some("the documentation of the earlier build is gone".to_string()),
        );
    }

    #[test]
    fn test_source_changes() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let repository = Repository::new(root.to_path_buf());
        let options = options(&["check", "api"]);
        std::fs::create_dir_all(root.join("crates/alpha/src")).unwrap();
        std::fs::create_dir_all(root.join("docs/src")).unwrap();
        std::fs::write(root.join("crates/alpha/src/lib.rs"), "//! Alpha.\n").unwrap();
        std::fs::write(root.join("docs/src/index.md"), "# Guide\n").unwrap();
        std::fs::write(root.join("docs/api.toml"), "budget-bytes = 1\n").unwrap();
        git(root, &["init", "--quiet"]);
        git(root, &["add", "--all"]);
        git(root, &["commit", "--quiet", "--message", "Initial"]);
        assert_eq!(source_changes(&repository, &options).unwrap(), None);

        // Changes to the guide's own files leave every documented source as the commit has it.
        std::fs::write(root.join("docs/src/index.md"), "# Guide\n\nMore.\n").unwrap();
        std::fs::write(root.join("docs/src/new.md"), "# New\n").unwrap();
        std::fs::write(root.join("docs/publication.toml"), "").unwrap();
        assert_eq!(source_changes(&repository, &options).unwrap(), None);

        // A changed source, another change to it and a file that Git does not track each give another fingerprint.
        // The profile is not one of the guide's own files, because it decides what an artifact documents.
        std::fs::write(root.join("crates/alpha/src/lib.rs"), "//! Alpha, changed.\n").unwrap();
        let changed = source_changes(&repository, &options).unwrap().unwrap();
        assert_eq!(changed.len(), 16);
        assert_eq!(source_changes(&repository, &options).unwrap().as_ref(), Some(&changed));
        std::fs::write(root.join("crates/alpha/src/lib.rs"), "//! Alpha, changed again.\n").unwrap();
        let changed_again = source_changes(&repository, &options).unwrap().unwrap();
        assert_ne!(changed_again, changed);
        std::fs::write(root.join("crates/alpha/src/new.rs"), "//! New.\n").unwrap();
        let untracked = source_changes(&repository, &options).unwrap().unwrap();
        assert_ne!(untracked, changed_again);
        std::fs::write(root.join("crates/alpha/src/new.rs"), "//! New, changed.\n").unwrap();
        assert_ne!(source_changes(&repository, &options).unwrap().unwrap(), untracked);
        git(root, &["add", "--all"]);
        git(root, &["commit", "--quiet", "--message", "Change"]);
        assert_eq!(source_changes(&repository, &options).unwrap(), None);
        std::fs::write(root.join("docs/api.toml"), "budget-bytes = 2\n").unwrap();
        assert!(source_changes(&repository, &options).unwrap().is_some());
    }

    #[test]
    fn test_untracked_paths() {
        let status = " M crates/alpha/src/lib.rs\0?? crates/alpha/src/new.rs\0?? notes with spaces.txt\0A  staged.rs\0";
        assert_eq!(untracked_paths(status), ["crates/alpha/src/new.rs", "notes with spaces.txt"]);
        assert_eq!(untracked_paths(""), Vec::<&str>::new());
    }

    #[test]
    fn test_fingerprint() {
        let parts = [b"status".to_vec(), b"difference".to_vec()];
        assert_eq!(fingerprint(&parts), fingerprint(&parts));
        assert_eq!(fingerprint(&parts).len(), 16);

        // The same bytes split at another place are other parts.
        assert_ne!(fingerprint(&parts), fingerprint(&[b"statusdiff".to_vec(), b"erence".to_vec()]));
        assert_ne!(fingerprint(&parts), fingerprint(&[b"status".to_vec(), b"difference".to_vec(), Vec::new()]));
    }

    #[test]
    fn test_feature_list() {
        assert_eq!(feature_list(&BTreeSet::new()), "no features");
        assert_eq!(feature_list(&BTreeSet::from(["xla"])), "the feature `xla`");
        assert_eq!(feature_list(&BTreeSet::from(["xla", "zarr"])), "the features `xla` and `zarr`");
        assert_eq!(
            feature_list(&BTreeSet::from(["cuda-12", "xla", "zarr"])),
            "the features `cuda-12`, `xla` and `zarr`"
        );
    }

    #[test]
    fn test_excluded_features() {
        // A weak feature applies only once something else enables the optional dependency.
        let metadata = metadata(vec![
            package(
                "alpha",
                json!({ "default": [], "weak": ["beta?/generate-bindings"], "strong": ["dep:beta"] }),
                json!([dependency("beta", true)]),
            ),
            package("beta", json!({ "default": [], "generate-bindings": [] }), json!([])),
        ]);
        assert_eq!(excluded_features(&metadata, "alpha", &["weak".to_string()]), BTreeSet::new());
        assert_eq!(
            excluded_features(&metadata, "alpha", &["weak".to_string(), "strong".to_string()]),
            BTreeSet::from([("beta".to_string(), "generate-bindings".to_string())]),
        );
    }

    #[test]
    fn test_excluded_features_development_dependencies() {
        let mut development = dependency("beta", false);
        development["kind"] = json!("dev");
        development["features"] = json!(["generate-bindings"]);
        let metadata = metadata(vec![
            package("alpha", json!({ "default": [] }), json!([development])),
            package("beta", json!({ "default": [], "generate-bindings": [] }), json!([])),
        ]);
        assert_eq!(excluded_features(&metadata, "alpha", &[]), BTreeSet::new());
    }

    #[test]
    fn test_excluded_features_dependency_forms() {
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
        assert_eq!(excluded_features(&metadata, "alpha", &[]), BTreeSet::new());
        assert_eq!(
            excluded_features(&metadata, "alpha", &["generate".to_string()]),
            BTreeSet::from([("beta".to_string(), "generate-bindings".to_string())]),
        );
        assert_eq!(
            excluded_features(&metadata, "alpha", &["strong".to_string()]),
            BTreeSet::from([("alpha".to_string(), "bindgen".to_string())]),
        );
    }

    #[test]
    fn test_documented_dependencies() {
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
            documented_dependencies(&metadata, &["alpha-core", "gamma", "delta", "epsilon"]),
            BTreeMap::from([
                ("alpha_core".to_string(), vec!["delta_renamed".to_string(), "gamma".to_string()]),
                ("delta_renamed".to_string(), Vec::new()),
                ("epsilon".to_string(), Vec::new()),
                ("gamma".to_string(), Vec::new()),
            ]),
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
            ["unexpected documentation directory `stale`"],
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
    fn test_compact_attributes() {
        let mut text =
            r#"<h3 class="code-header"><a class="trait" href="trait.A.html">A</a></h3><span class="kw-2">let</span>"#
                .to_string();
        assert!(compact_attributes(&mut text));
        assert_eq!(
            text,
            r#"<h3 class=code-header><a class=trait href=trait.A.html>A</a></h3><span class=kw-2>let</span>"#
        );
        assert!(!compact_attributes(&mut text));

        let mut text = concat!(
            r#"<section id="method.read" class="method"><div class="docblock">"#,
            r#"<a class="src rightside" href="../src/lib.rs.html#12-30">Source</a>"#,
            r##"<a href="#method.read" title="Read a value">Read</a></div></section>"##,
        )
        .to_string();
        let original = Page::parse(&text);
        assert!(compact_attributes(&mut text));
        assert!(text.contains("<section id=method.read class=method><div class=docblock>"));
        assert!(text.contains(r#"<a class="src rightside" href=../src/lib.rs.html#12-30>"#));
        let compact = Page::parse(&text);
        assert_eq!(compact.links(), original.links());
        assert_eq!(compact.identifiers(), original.identifiers());

        let other = concat!(
            r#"<a class="src rightside"><span class=""><h4 class="a=b"><p class="block">&lt;a class="fn"&gt;"#,
            r#"<a href="a b"><a href="a&amp;b"><a href="a?x=1"><a title="A" href="a"><a href="a"/>"#,
        );
        let mut text = other.to_string();
        assert!(!compact_attributes(&mut text));
        assert_eq!(text, other);
    }

    #[test]
    fn test_resolve_links() {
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

        let index = documentation.join("alpha/index.html");
        let original = std::fs::read_to_string(&index).unwrap();
        let complete = resolve_links(documentation, Artifact::Complete).unwrap();
        assert_eq!(std::fs::read_to_string(&index).unwrap(), original);

        // A fragment may contain `::`, a link that repeats is found once and only HTML pages are read.
        let pages = resolve_links(documentation, Artifact::Pages).unwrap();
        assert_eq!(pages, complete);
        assert!(std::fs::read_to_string(&index).unwrap().contains("href=struct.Item.html>"));
        assert_eq!(
            pages,
            BTreeSet::from([
                ("alpha/index.html".to_string(), "beta::Item".to_string()),
                ("alpha/nested/index.html".to_string(), "Self::insert".to_string()),
            ]),
        );
    }

    #[test]
    fn test_resolve_blanket_links_itertools() {
        let mut page = String::from(concat!(
            r#"<section id="impl-Itertools-for-T"><a href="Itertools::merge">a</a>"#,
            r#"<a href="crate::Itertools::merge">b</a><section id="method.merge"></section>"#,
            r#"<a href="Itertools::missing">c</a></section><section id="impl-Other-for-T">"#,
            r#"<section id="method.missing"></section><a href="Itertools::merge">d</a></section>"#,
        ));
        assert!(resolve_blanket_links(&mut page));
        assert_eq!(
            page,
            concat!(
                r##"<section id="impl-Itertools-for-T"><a href="#method.merge">a</a>"##,
                r##"<a href="#method.merge">b</a><section id="method.merge"></section>"##,
                r#"<a href="Itertools::missing">c</a></section><section id="impl-Other-for-T">"#,
                r#"<section id="method.missing"></section><a href="Itertools::merge">d</a></section>"#,
            ),
        );
        assert!(!resolve_blanket_links(&mut page));
    }

    #[test]
    fn test_resolve_blanket_links_tracing() {
        let mut page = concat!(
            r#"<a href="crate::Span">Span</a>"#,
            r#"<section id="impl-Instrument-for-T" class="impl">"#,
            r#"<a href="crate::Span">Span</a><a href="super::Span::current()">current</a>"#,
            r#"<a href="crate::Other">Other</a>"#,
            r#"</section><section id="impl-WithSubscriber-for-T" class="impl">"#,
            r#"<a href="super::Subscriber">Subscriber</a><a href="super::Subscriber">Subscriber</a>"#,
            r#"<a href="crate::dispatcher#setting-the-default-subscriber">default</a></section>"#,
        )
        .to_string();
        assert!(resolve_blanket_links(&mut page));

        // Links outside of the implementations and to other items stay the same.
        assert_eq!(
            page,
            concat!(
                r#"<a href="crate::Span">Span</a>"#,
                r#"<section id="impl-Instrument-for-T" class="impl">"#,
                r#"<a href="https://docs.rs/tracing/latest/tracing/struct.Span.html">Span</a>"#,
                r#"<a href="https://docs.rs/tracing/latest/tracing/struct.Span.html#method.current">current</a>"#,
                r#"<a href="crate::Other">Other</a>"#,
                r#"</section><section id="impl-WithSubscriber-for-T" class="impl">"#,
                r#"<a href="https://docs.rs/tracing/latest/tracing/trait.Subscriber.html">Subscriber</a>"#,
                r#"<a href="https://docs.rs/tracing/latest/tracing/trait.Subscriber.html">Subscriber</a>"#,
                r#"<a href="https://docs.rs/tracing/latest/tracing/dispatcher/index.html#setting-the-default-subscriber">"#,
                "default</a></section>",
            ),
        );
        assert!(!resolve_blanket_links(&mut page));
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
            "unexpected broken link `beta::Item0` in `alpha/index.html`, whose target is an item path",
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
    fn test_index_page() {
        let repository = Repository::new(PathBuf::from("/repository"));
        let profile = Profile::parse(PROFILE).unwrap();
        let workspace = metadata(workspace());
        let download = archive_url(&archive_stem(&manifest(Artifact::Complete, 5), None), REFERENCE_RELEASE_TAG);
        let pages = index_page(&repository, &profile, &workspace, &manifest(Artifact::Pages, 5), Some(&download));
        let page = Page::parse(&pages);
        assert_eq!(page.duplicate_identifiers(), Vec::<String>::new());
        assert_eq!(
            page.links(),
            [
                "https://github.com/eaplatanios/ryft/commit/0123456789abcdef0123456789abcdef01234567",
                "ryft/index.html",
                "../index.html",
                "alpha/index.html",
                "https://github.com/eaplatanios/ryft/tree/0123456789abcdef0123456789abcdef01234567/beta",
                "https://github.com/eaplatanios/ryft/releases/download/documentation/\
                 ryft-api-reference-0123456789abcdef0123456789abcdef01234567.tar.gz",
                "https://github.com/eaplatanios/ryft/releases/download/documentation/\
                 ryft-api-reference-0123456789abcdef0123456789abcdef01234567.tar.gz.sha256",
            ],
        );
        assert!(pages.contains(
            "<tr><td><a href=\"alpha/index.html\"><code>alpha</code></a></td><td><code>alpha</code> 0.1.0</td>\
             <td><code>default</code>, <code>extra</code></td></tr>",
        ));
        assert!(pages.contains("<li><code>beta</code>: Its pages would not fit. Read <a href="));
        assert!(pages.contains("The complete reference documents all 2 public libraries."));
        assert!(pages.contains(&format!("<pre><code>{COMPLETE_REFERENCE_COMMAND}</code></pre>")));
        assert!(!pages.contains("uncommitted changes"));

        // Without a download, as in a preview, the page offers only the local build.
        let preview = index_page(&repository, &profile, &workspace, &manifest(Artifact::Pages, 5), None);
        assert!(preview.contains(COMPLETE_REFERENCE_COMMAND) && !preview.contains("releases/download"));

        // The complete reference leaves no crate out, links to the public guide and says when its sources had changes.
        let complete =
            Manifest { source_changes: Some("00000000000000aa".to_string()), ..manifest(Artifact::Complete, 5) };
        let complete = index_page(&repository, &profile, &workspace, &complete, None);
        assert!(complete.contains("<td><code>beta</code> 0.1.0</td><td>none</td>"));
        assert!(complete.contains("href=\"https://platanios.ai/ryft/\""));
        assert!(complete.contains("built with Rust 1.90.0. The sources had uncommitted changes, so its pages can"));
        assert!(!complete.contains("Crates Without Pages Here"));
    }

    #[test]
    fn test_index_page_facade_first() {
        let profile = PROFILE.replace("name = \"beta\"", "name = \"ryft\"").replace(
            "pages = false\n        reason = \"Its pages would not fit.\"",
            "features = [\"a<b\"]\n        pages = true",
        );
        let profile = Profile::parse(&profile).unwrap();
        let mut facade = package("ryft", json!({}), json!([]));
        facade["targets"] = json!([{ "name": "ryft", "kind": ["lib"] }]);
        let workspace = metadata(vec![package("alpha", json!({}), json!([])), facade]);
        let mut built = manifest(Artifact::Pages, 5);
        built.packages.push(ManifestPackage {
            name: "ryft".to_string(),
            profile_features: vec!["a<b".to_string()],
            resolved_features: vec!["a<b".to_string()],
        });
        let page = index_page(&Repository::new(PathBuf::from("/repository")), &profile, &workspace, &built, None);

        // The facade is listed first although the manifest lists it last, and text is escaped.
        let facade = page.find("<td><a href=\"ryft/index.html\">").unwrap();
        assert!(facade < page.find("<td><a href=\"alpha/index.html\">").unwrap());
        assert!(page.contains("<td><code>a&lt;b</code></td>"));
        assert!(!page.contains("Crates Without Pages Here"));
    }

    #[test]
    fn test_release_index_page() {
        let profile = PROFILE.replace("name = \"beta\"", "name = \"ryft\"");
        let profile = Profile::parse(&profile).unwrap();
        let mut facade = package("ryft", json!({}), json!([]));
        facade["version"] = json!("0.0.4");
        let mut optimizers = package("ryft-optimizers", json!({}), json!([]));
        optimizers["version"] = json!("0.0.2");
        let alpha = package("alpha", json!({}), json!([]));
        let workspace = metadata(vec![alpha, facade.clone(), optimizers.clone()]);
        let release = Release::new(&workspace, COMMIT, false, false).unwrap();
        let text = release_index_page(&profile, &workspace, &release).unwrap();
        let page = Page::parse(&text);
        assert_eq!(page.duplicate_identifiers(), Vec::<String>::new());

        // The facade comes first, and every crate page and download names the release.
        assert_eq!(
            page.links(),
            [
                "https://github.com/eaplatanios/ryft/tree/v0.0.4",
                "https://github.com/eaplatanios/ryft/commit/0123456789abcdef0123456789abcdef01234567",
                "../index.html",
                "https://docs.rs/ryft/0.0.4/ryft/index.html",
                "https://docs.rs/alpha/0.1.0/alpha/index.html",
                "https://github.com/eaplatanios/ryft/releases/download/v0.0.4/ryft-api-reference-v0.0.4.tar.gz",
                "https://github.com/eaplatanios/ryft/releases/download/v0.0.4/ryft-api-reference-v0.0.4.tar.gz.sha256",
            ],
        );
        assert!(text.contains("<title>Ryft 0.0.4 API Reference</title>"));
        assert!(text.contains("<td><code>alpha</code> 0.1.0</td><td>default features and <code>extra</code></td>"));
        assert!(text.contains("<td><code>ryft</code> 0.0.4</td><td>default features only</td>"));

        // A public library that the release does not publish has no docs.rs page.
        let workspace = metadata(vec![facade, optimizers, package("other", json!({}), json!([]))]);
        let release = Release::new(&workspace, COMMIT, false, false).unwrap();
        assert_eq!(
            message(release_index_page(&profile, &workspace, &release)),
            "`alpha` is not a publishable library of this release",
        );
    }

    #[test]
    fn test_archive_stem() {
        assert_eq!(
            archive_stem(&manifest(Artifact::Complete, 5), None),
            "ryft-api-reference-0123456789abcdef0123456789abcdef01234567",
        );
        let changed =
            Manifest { source_changes: Some("00000000000000aa".to_string()), ..manifest(Artifact::Complete, 5) };
        assert_eq!(archive_stem(&changed, None), "ryft-api-reference-0123456789abcdef0123456789abcdef01234567-dirty");

        // The archive of a release is named after its tag.
        assert_eq!(archive_stem(&changed, Some(&release(false))), "ryft-api-reference-v0.0.4");
    }

    #[test]
    fn test_archive_url() {
        assert_eq!(
            archive_url("ryft-api-reference-0123", REFERENCE_RELEASE_TAG),
            "https://github.com/eaplatanios/ryft/releases/download/documentation/ryft-api-reference-0123.tar.gz",
        );
        assert_eq!(
            archive_url("ryft-api-reference-v0.0.4", "v0.0.4"),
            "https://github.com/eaplatanios/ryft/releases/download/v0.0.4/ryft-api-reference-v0.0.4.tar.gz",
        );
    }

    #[test]
    fn test_package_reference() {
        let work = tempfile::tempdir().unwrap();
        let directory = work.path().join("complete");
        let documentation = directory.join("target").join("doc");
        std::fs::create_dir_all(documentation.join("alpha")).unwrap();
        std::fs::write(documentation.join("alpha").join("index.html"), "alpha").unwrap();
        std::fs::write(documentation.join("crates.js"), "window.ALL_CRATES = [\"alpha\"];").unwrap();
        let archives = work.path().join("archive");
        std::fs::create_dir_all(&archives).unwrap();
        std::fs::write(archives.join("ryft-api-reference-stale.tar.gz"), "stale").unwrap();
        let repository = Repository::new(PathBuf::from("/repository"));
        assert!(repository.metadata.set(metadata(workspace())).is_ok());
        let profile = Profile::parse(PROFILE).unwrap();
        let built = manifest(Artifact::Complete, 5);
        let options = options(&["check", "api"]);
        let packaged = package_reference(&repository, &options, &profile, &built, None, &directory, &archives).unwrap();

        // The archive of an earlier commit and the staging directory are gone.
        let stem = "ryft-api-reference-0123456789abcdef0123456789abcdef01234567";
        assert_eq!(packaged.archive, archives.join(format!("{stem}.tar.gz")));
        assert_eq!(packaged.checksum, archives.join(format!("{stem}.tar.gz.sha256")));
        let mut names =
            std::fs::read_dir(&archives).unwrap().map(|entry| entry.unwrap().file_name()).collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, [format!("{stem}.tar.gz").as_str(), format!("{stem}.tar.gz.sha256").as_str()]);
        assert_eq!(packaged.bytes, std::fs::metadata(&packaged.archive).unwrap().len());
        assert_eq!(packaged.sha256, sha256(&packaged.archive, &options).unwrap());
        assert_eq!(
            std::fs::read_to_string(&packaged.checksum).unwrap(),
            format!("{}  {stem}.tar.gz\n", packaged.sha256),
        );

        // The archive holds the files themselves under one directory, with the manifest and an entry page.
        let files = read_archive(&packaged.archive).unwrap();
        assert_eq!(
            files.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                format!("{stem}/alpha/index.html").as_str(),
                format!("{stem}/crates.js").as_str(),
                format!("{stem}/index.html").as_str(),
                format!("{stem}/manifest.json").as_str(),
            ],
        );
        assert_eq!(files[&format!("{stem}/alpha/index.html")], b"alpha");
        let recorded: Manifest = serde_json::from_slice(&files[&format!("{stem}/manifest.json")]).unwrap();
        assert_eq!(recorded, built);
        let index = String::from_utf8(files[&format!("{stem}/index.html")].clone()).unwrap();
        assert!(index.contains("This archive documents every public library of Ryft."));
    }

    #[test]
    fn test_validate_asset_size() {
        let archive = Path::new("/work/api/archive/ryft-api-reference-0123.tar.gz");
        validate_asset_size(archive, 0).unwrap();
        validate_asset_size(archive, RELEASE_ASSET_LIMIT_BYTES - 1).unwrap();
        assert_eq!(
            message(validate_asset_size(archive, RELEASE_ASSET_LIMIT_BYTES)),
            "`/work/api/archive/ryft-api-reference-0123.tar.gz` holds 2,147,483,648 bytes, and a release asset must \
             stay under 2,147,483,648 bytes",
        );
    }

    #[test]
    fn test_sha256() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("text");
        std::fs::write(&path, "abc").unwrap();
        assert_eq!(
            sha256(&path, &options(&["check", "api"])).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        );
        assert!(message(sha256(&directory.path().join("missing"), &options(&["check", "api"]))).starts_with(&format!(
            "could not compute the SHA-256 digest of `{}`:",
            directory.path().join("missing").display()
        )));
    }

    #[test]
    fn test_read_archive() {
        let directory = tempfile::tempdir().unwrap();
        assert_eq!(
            read_archive(&crate_archive(directory.path())).unwrap(),
            BTreeMap::from([
                ("alpha-0.1.0/Cargo.toml".to_string(), b"[package]\n".to_vec()),
                ("alpha-0.1.0/src/lib.rs".to_string(), Vec::new()),
            ]),
        );
    }

    #[test]
    fn test_unpack_archive() {
        let directory = tempfile::tempdir().unwrap();
        let archive = crate_archive(directory.path());
        let destination = directory.path().join("registry");
        unpack_archive(&archive, &destination).unwrap();
        assert_eq!(std::fs::read(destination.join("alpha-0.1.0/Cargo.toml")).unwrap(), b"[package]\n");
        assert_eq!(std::fs::read(destination.join("alpha-0.1.0/src/lib.rs")).unwrap(), b"");

        let missing = directory.path().join("missing.crate");
        assert!(matches!(unpack_archive(&missing, &destination), Err(Error::Io { path, .. }) if path == missing));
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
        let order = OsString::from(
            serde_json::to_string(&documented_dependencies(&metadata, &["alpha-core", "beta"])).unwrap(),
        );
        let directory = tempfile::tempdir().unwrap();
        let arguments = ["--edition", "2024", "--crate-name", "alpha_core", "src/lib.rs", "-o"]
            .into_iter()
            .map(OsString::from)
            .chain([directory.path().as_os_str().to_owned()])
            .collect::<Vec<_>>();

        // The dependency's directory appears while the wrapper waits, well before the deadline.
        let dependency = directory.path().join("beta_lib");
        let started = Instant::now();
        let creator = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            std::fs::create_dir(dependency).unwrap();
        });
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
}
