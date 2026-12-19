//! Building the book and checking what it delivers, and the `build` and `tools` commands.
//!
//! The book is built from a staged copy of `docs/` into a clean destination under the deployed `/ryft/` prefix. The
//! checks then read the rendered HTML back, because that is what a reader copies. mdBook renders a missing region as an
//! empty block and still succeeds, so a successful `mdbook build` alone establishes little. With `--api`, the build
//! also puts the Pages API reference under `api/`, so that the link check resolves the guide's API links against the
//! pages that are published.
//!
//! With `--publish`, the build produces the site that `main` deploys. The staged `SUMMARY.md` then lists only the
//! chapters of the [`Publication`], which leaves out placeholders and the chapters that `docs/publication.toml`
//! withholds, and the tracked files stay as they are.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::api::add_reference;
use crate::html::{CodeBlock, Page};
use crate::inventory::{Check, Inventory, chapters, contains_lines, dedent, dedent_includes};
use crate::markdown::{PLACEHOLDER, columns, publication_summary};
use crate::process::{COMMAND_TIMEOUT, Measurement, directory_bytes, run};
use crate::{
    Error, Options, Repository, copy_tree, files_under, first_difference, group_digits, normalize,
    normalize_line_endings, percent_decode, remove_tree, write_json,
};

/// The pinned versions of the book tools, which `tools` compares with the installed versions. The install command in
/// this crate's README and the version notice in [`KNOWN_WARNINGS`] repeat them, so all three change together.
const PINNED_TOOLS: [(&str, &str); 2] = [("mdbook", "0.5.4"), ("mdbook-katex", "0.10.0")];

/// The warnings that `mdbook build` prints and the build tolerates.
///
/// The locked build of mdbook-katex 0.10.0 compiles against the mdBook 0.5.3 libraries and warns about any other patch
/// release. The two agree on the preprocessor interface. Every other warning fails the build.
const KNOWN_WARNINGS: [&str; 1] =
    ["This mdbook-katex was built against mdbook v0.5.3, but we are being called from mdbook v0.5.4"];

/// The directory under the work directory that holds the built site, whose pages are under [`SITE_PREFIX`].
pub(crate) const SITE_DIRECTORY: &str = "site";

/// The path prefix that the site is deployed at.
pub(crate) const SITE_PREFIX: &str = "ryft";

/// The chapter that mdBook renders as the entry page of the site, which every build publishes.
const ENTRY_CHAPTER: &str = "index.md";

/// The file at the root of the site that names the commit that the site documents, for programs. The deployment
/// workflow in `.github/workflows/docs.yaml` reads it to tell which commit a server delivers.
const REVISION_FILE: &str = "revision.json";

/// The reason that a publication build gives for leaving out a placeholder chapter.
const PLACEHOLDER_REASON: &str = "it is a placeholder";

/// The widest line that the book's code column shows.
///
/// mdBook's content column is 750 pixels wide and shows 86 columns of code. Guide programs are formatted to 80 columns,
/// which leaves room for the copy button. Nothing else that a page shows in a code block may pass 86, because the block
/// would then scroll sideways. Program output is the one exception, since the program decides its width.
const COLUMN_WIDTH: usize = 86;

/// The anchors of the shared `backend` tab group, which are also the names of the two backends. Every page that offers
/// both backends has a heading with each.
const BACKEND_ANCHORS: [&str; 2] = ["reference", "xla"];

/// Prints the install command of the pinned tools and checks the installed versions.
pub(crate) fn validate_tools(options: &Options) -> Result<(), Error> {
    let pins = PINNED_TOOLS.iter().map(|(name, version)| format!("{name}@{version}")).collect::<Vec<_>>().join(" ");
    println!("install with: cargo install --locked --root {} {pins}", options.tools().display());
    for (name, version) in PINNED_TOOLS {
        let mut command = Command::new(tool(options, name)?);
        command.arg("--version");
        let (code, stdout, _) = run(&mut command, COMMAND_TIMEOUT, None)?;
        let reported = match stdout.split_whitespace().last() {
            Some(reported) if code == 0 => reported.trim_start_matches('v').to_string(),
            _ => "unknown".to_string(),
        };
        if reported != version {
            return Err(Error::check(format!(
                "`{name}` reports version {reported}, and this guide is pinned to {version}",
            )));
        }
        println!("  ok  {name} {version}");
    }
    Ok(())
}

/// The chapters that a build publishes and the chapters that it leaves out.
///
/// An ordinary build publishes every chapter that `SUMMARY.md` lists, so that a contributor sees the whole plan. A
/// publication build leaves out the chapters that are still placeholders and the chapters that `docs/publication.toml`
/// withholds.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Publication {
    /// The published chapters, relative to `docs/src`, in the order of `SUMMARY.md`.
    published: Vec<String>,

    /// Each chapter that the build leaves out, with the reason.
    left_out: BTreeMap<String, String>,

    /// The chapters that are still placeholders, whether or not the build leaves them out.
    placeholders: Vec<String>,
}

impl Publication {
    /// Reads `SUMMARY.md`, the chapters that it lists and `docs/publication.toml`. With `publish`, the placeholders and
    /// the withheld chapters are left out.
    ///
    /// # Errors
    ///
    /// Fails when `docs/publication.toml` is not valid, whether or not `publish` is set, so that a stale record
    /// surfaces in every build and not first in the deployment. A record must name a chapter that `SUMMARY.md` lists
    /// once, that is written and that is not the entry page, and it must give a reason.
    pub(crate) fn load(repository: &Repository, publish: bool) -> Result<Self, Error> {
        /// The contents of `docs/publication.toml`.
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct PublicationRecord {
            /// The chapters that a publication build leaves out although they are written.
            #[serde(default)]
            withheld: Vec<WithheldRecord>,
        }

        /// One withheld chapter.
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct WithheldRecord {
            /// The chapter, relative to `docs/src`, as `SUMMARY.md` names it.
            chapter: String,

            /// Why the chapter is not published yet.
            reason: String,
        }

        let listed = chapters(repository)?;
        if !listed.iter().any(|chapter| chapter == ENTRY_CHAPTER) {
            return Err(Error::check(format!("`SUMMARY.md` does not list the entry page `{ENTRY_CHAPTER}`")));
        }
        let mut placeholders = Vec::new();
        for chapter in &listed {
            let path = repository.sources().join(chapter);
            if std::fs::read_to_string(&path).map_err(Error::io(&path))?.contains(PLACEHOLDER) {
                placeholders.push(chapter.clone());
            }
        }

        let path = repository.docs().join("publication.toml");
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        let record: PublicationRecord = toml::from_str(&text)
            .map_err(|error| Error::check(format!("`docs/publication.toml` is not valid: {error}")))?;
        let mut withheld = BTreeMap::new();
        for WithheldRecord { chapter, reason } in record.withheld {
            let problem = if !listed.contains(&chapter) {
                Some("which `SUMMARY.md` does not list")
            } else if chapter == ENTRY_CHAPTER {
                Some("which is the entry page that every site needs")
            } else if placeholders.contains(&chapter) {
                Some("which is a placeholder that is left out anyway, so remove the record")
            } else if reason.trim().is_empty() {
                Some("and gives no reason")
            } else if withheld.contains_key(&chapter) {
                Some("which an earlier record already withholds")
            } else {
                None
            };
            if let Some(problem) = problem {
                return Err(Error::check(format!("`docs/publication.toml` withholds `{chapter}`, {problem}")));
            }
            withheld.insert(chapter, reason.trim().to_string());
        }

        let mut left_out = BTreeMap::new();
        if publish {
            if placeholders.iter().any(|chapter| chapter == ENTRY_CHAPTER) {
                return Err(Error::check(format!(
                    "the entry page `{ENTRY_CHAPTER}` is a placeholder, and every published site needs it",
                )));
            }
            left_out = withheld;
            left_out.extend(placeholders.iter().map(|chapter| (chapter.clone(), PLACEHOLDER_REASON.to_string())));
        }
        let published = listed.into_iter().filter(|chapter| !left_out.contains_key(chapter)).collect();
        Ok(Self { published, left_out, placeholders })
    }

    /// Returns the published chapters, relative to `docs/src`, in the order of `SUMMARY.md`.
    pub(crate) fn published(&self) -> &[String] {
        &self.published
    }
}

/// Builds the book, optionally with the Pages API reference, checks what it delivers and returns the site root.
///
/// With `--publish`, the working tree must match `HEAD` unless `--allow-dirty` is given, because the site names the
/// commit that it documents and a reader takes its contents for that commit.
pub(crate) fn build(repository: &Repository, options: &Options) -> Result<PathBuf, Error> {
    /// The `--report` contents of `build`.
    #[derive(Serialize)]
    struct BookReport {
        commands: Vec<Measurement>,
        site_bytes: u64,
        site_disk_bytes: u64,
    }

    /// The contents of [`REVISION_FILE`].
    #[derive(Serialize)]
    struct Revision<'o> {
        /// The commit of `HEAD` when the site was built.
        commit: &'o str,

        /// Whether the working tree differed from that commit.
        dirty: bool,
    }

    let commit = repository.revision()?;
    let dirty = repository.is_dirty()?;
    if options.publish() && dirty && !options.allow_dirty() {
        return Err(Error::check(format!(
            "the working tree differs from commit {commit}, so a site built from it must not be published. Commit or \
             remove the changes that `git status` lists, or pass `--allow-dirty` to preview the publication build",
        )));
    }
    let publication = Publication::load(repository, options.publish())?;
    let mut measurements = Vec::new();
    let (site, inventory) = build_book(repository, options, &publication, &mut measurements)?;
    let root = site.join(SITE_PREFIX);
    write_json(&root.join(REVISION_FILE), &Revision { commit, dirty })?;

    // The checks of the book alone run first, because the API reference can take minutes to build.
    validate_delivered_text(repository, &site, &inventory, &publication)?;
    validate_identifiers(&site)?;
    validate_not_found_page(&site)?;
    validate_search_index(&site, &publication)?;
    validate_revision(&root.join("index.html"), commit)?;
    let mut budget = None;
    if options.api() {
        let reference = root.join("api");
        budget = Some(add_reference(repository, options, &reference, &mut measurements)?);
        validate_revision(&reference.join("index.html"), commit)?;
    }
    validate_links(repository, &site, &publication)?;
    validate_placeholders(&publication, options.reject_placeholders())?;

    let (apparent, allocated) = directory_bytes(&site)?;
    if let Some(budget) = budget
        && apparent > budget
    {
        return Err(Error::check(format!(
            "the site holds {} bytes, which exceeds `budget-bytes` in `docs/api.toml` ({}) by {} bytes",
            group_digits(apparent),
            group_digits(budget),
            group_digits(apparent - budget),
        )));
    }
    println!(
        "  ok  site at {} ({} bytes in files, {} bytes on disk)",
        root.display(),
        group_digits(apparent),
        group_digits(allocated),
    );
    options.write_report(&BookReport { commands: measurements, site_bytes: apparent, site_disk_bytes: allocated })?;
    Ok(site)
}

/// Returns the path of an installed book tool.
fn tool(options: &Options, name: &str) -> Result<PathBuf, Error> {
    let path = options.tools().join("bin").join(name);
    if !path.is_file() {
        return Err(Error::check(format!(
            "`{name}` is not installed under `{}`, so run `ryft-docs tools` for the install command",
            options.tools().display(),
        )));
    }
    Ok(path)
}

/// Builds the chapters of `publication` from a staged copy into a clean destination. Returns the site root and the
/// inventory.
fn build_book(
    repository: &Repository,
    options: &Options,
    publication: &Publication,
    measurements: &mut Vec<Measurement>,
) -> Result<(PathBuf, Inventory), Error> {
    let inventory = Inventory::load(repository)?;
    inventory.validate_includes(repository)?;
    inventory.validate_region_use(repository)?;
    validate_tools(options)?;
    let work = options.work_directory(repository)?;
    let stage = work.join("stage");
    let site = work.join(SITE_DIRECTORY);
    remove_tree(&stage)?;
    remove_tree(&site)?;
    let docs = repository.docs();
    let book_manifest = docs.join("book.toml");
    std::fs::create_dir_all(&stage).map_err(Error::io(&stage))?;
    std::fs::copy(&book_manifest, stage.join("book.toml")).map_err(Error::io(&book_manifest))?;
    for name in ["src", "examples", "theme"] {
        if docs.join(name).is_dir() {
            copy_tree(&docs.join(name), &stage.join(name))?;
        }
    }

    // A region from inside a function is staged without the indentation of that function.
    for chapter in chapters(repository)? {
        let path = stage.join("src").join(&chapter);
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        let staged = dedent_includes(repository, &chapter, &text)?;
        if staged != text {
            std::fs::write(&path, staged).map_err(Error::io(&path))?;
        }
    }

    // mdBook renders the chapters that the summary lists, so the staged summary decides what is published. The file of
    // a chapter that is left out stays in the staged sources, and mdBook ignores it.
    if !publication.left_out.is_empty() {
        let summary = stage.join("src").join("SUMMARY.md");
        let text = std::fs::read_to_string(&summary).map_err(Error::io(&summary))?;
        let left_out = publication.left_out.keys().map(String::as_str).collect();
        std::fs::write(&summary, publication_summary(&text, &left_out)?).map_err(Error::io(&summary))?;
    }

    // The entry page names the commit that the site documents, in markup that needs no script.
    let entry = stage.join("src").join(ENTRY_CHAPTER);
    let mut text = std::fs::read_to_string(&entry).map_err(Error::io(&entry))?;
    text.push_str(&revision_notice(repository.revision()?, repository.is_dirty()?));
    std::fs::write(&entry, text).map_err(Error::io(&entry))?;

    // The logos have one home in `assets/logos`. The staged theme gets the mark as its favicon, which mdBook picks up
    // by name, and the logo that the entry page and the sidebar show.
    let logos = repository.root().join("assets").join("logos");
    let theme = stage.join("theme");
    let theme_logos = theme.join("logos");
    std::fs::create_dir_all(&theme_logos).map_err(Error::io(&theme_logos))?;
    let mark = logos.join("ryft-mark.svg");
    std::fs::copy(&mark, theme.join("favicon.svg")).map_err(Error::io(&mark))?;
    let logo = logos.join("ryft.svg");
    std::fs::copy(&logo, theme_logos.join("ryft.svg")).map_err(Error::io(&logo))?;

    // The displayed dependency entries carry the revision being documented, so they are generated for each build and
    // never tracked.
    let generated = stage.join("generated");
    std::fs::create_dir_all(&generated).map_err(Error::io(&generated))?;
    for case in inventory.cases().iter().filter(|case| case.dependencies().is_some()) {
        let entries = inventory.displayed_dependency_entries(case, repository.revision()?)?;
        let path = generated.join(format!("{}.toml", case.identifier()));
        std::fs::write(&path, entries).map_err(Error::io(&path))?;
    }

    let destination = site.join(SITE_PREFIX);
    let tools = options.tools().join("bin");
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(tools).chain(std::env::split_paths(&path)))
        .map_err(|error| Error::check(format!("cannot extend `PATH` with the tools directory: {error}")))?;
    let mut command = Command::new(tool(options, "mdbook")?);
    command.arg("build").arg(&stage).arg("--dest-dir").arg(&destination).env("PATH", path);
    let (code, stdout, stderr) = run(&mut command, COMMAND_TIMEOUT, Some((measurements, "mdbook build")))?;
    let log = format!("{stdout}{stderr}");
    if code != 0 {
        return Err(Error::check(format!("`mdbook build` failed:\n{log}")));
    }
    let problems = log
        .lines()
        .filter(|line| has_word(line, "WARN") || has_word(line, "ERROR"))
        .filter(|line| !KNOWN_WARNINGS.iter().any(|known| line.contains(known)))
        .collect::<Vec<_>>();
    if !problems.is_empty() {
        return Err(Error::check(format!("`mdbook build` reported problems:\n{}", problems.join("\n"))));
    }

    // mdBook copies the stylesheet named in `additional-css` and nothing beside it, so the fonts it refers to are
    // copied here. Every font the stylesheet names in WOFF2 form must then exist.
    let katex = destination.join("theme").join("katex");
    copy_tree(&theme.join("katex").join("fonts"), &katex.join("fonts"))?;
    for stylesheet in std::fs::read_dir(&katex).map_err(Error::io(&katex))? {
        let stylesheet = stylesheet.map_err(Error::io(&katex))?.path();
        if stylesheet.extension().is_none_or(|extension| extension != "css") {
            continue;
        }
        let text = std::fs::read_to_string(&stylesheet).map_err(Error::io(&stylesheet))?;
        for font in stylesheet_fonts(&text) {
            if !katex.join(font).is_file() {
                return Err(Error::check(format!(
                    "theme/katex: the stylesheet names `{font}`, which is not in the site",
                )));
            }
        }
    }
    copy_tree(&theme_logos, &destination.join("theme").join("logos"))?;
    Ok((site, inventory))
}

/// Returns the Markdown that the staged entry page ends with, which names the commit that the site documents and says
/// so when the working tree differed from it.
fn revision_notice(commit: &str, dirty: bool) -> String {
    let changes = if dirty {
        " The working tree had uncommitted changes when this site was built, so the site can differ from that commit."
    } else {
        ""
    };
    format!(
        "\n\n<p class=\"guide-revision\">This guide documents commit \
         <a href=\"{}/commit/{commit}\"><code>{commit}</code></a> of Ryft.{changes}</p>\n",
        Repository::URL,
    )
}

/// Compares the code that a reader can copy from the built HTML of the published chapters with the assembled programs
/// and manifests.
fn validate_delivered_text(
    repository: &Repository,
    site: &Path,
    inventory: &Inventory,
    publication: &Publication,
) -> Result<(), Error> {
    let root = site.join(SITE_PREFIX);
    let checked = inventory.cases().iter().filter(|case| !matches!(case.check(), Check::Pending { .. }));
    let programs = checked.map(|case| case.program()).collect::<Vec<_>>();
    let mut outputs = BTreeSet::new();
    let mut expected_outputs = HashMap::new();
    for case in inventory.cases() {
        if let Some(output) = case.expected_output() {
            let path = repository.examples().join(output);
            let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
            outputs.insert(normalize_line_endings(&text));
            expected_outputs.insert(case.identifier(), text);
        }
    }
    for chapter in publication.published() {
        let path = root.join(Path::new(chapter).with_extension("html"));
        if !path.is_file() {
            let relative = path.strip_prefix(site).unwrap_or(&path);
            return Err(Error::check(format!("{chapter}: mdBook did not produce `{}`", relative.display())));
        }
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        if text.contains("{{#") {
            return Err(Error::check(format!(
                "{chapter}: the rendered page still contains an unresolved `{{{{#...}}}}` directive",
            )));
        }
        let page = Page::parse(&text);
        validate_page_blocks(chapter, &page, &programs, &outputs)?;

        let mut backends = BTreeSet::new();
        for case in inventory.cases() {
            if case.shown_in().contains(chapter) {
                backends.insert(case.backend());
                validate_block(chapter, &page, case.identifier(), "complete program", case.program(), "rust", false)?;
                let entries = inventory.displayed_dependency_entries(case, repository.revision()?)?;
                validate_block(chapter, &page, case.identifier(), "dependency entries", &entries, "toml", true)?;
            } else if case.excerpted_in().contains(chapter) {
                // The page shows a region from inside a function without the indentation of that function.
                let excerpt = dedent(case.excerpt());
                validate_block(chapter, &page, case.identifier(), "excerpt", &excerpt, "rust", false)?;
            } else {
                continue;
            }
            if let Some(output) = expected_outputs.get(case.identifier()) {
                validate_block(chapter, &page, case.identifier(), "expected output", output, "text", true)?;
            }
        }
        validate_backend_tabs(chapter, &page, &backends)?;
    }
    let is_published = |chapter: &&String| publication.published().contains(chapter);
    let delivered = inventory
        .cases()
        .iter()
        .filter(|case| case.shown_in().iter().chain(case.excerpted_in()).any(|chapter| is_published(&chapter)));
    let shown = delivered.clone().flat_map(|case| case.shown_in().iter().chain(case.excerpted_in()));
    let shown = shown.filter(is_published).collect::<BTreeSet<_>>();
    println!("  ok  delivered text in {} chapters matches {} cases", shown.len(), delivered.count());
    Ok(())
}

/// Checks that the code blocks of one page have no region markers, no hidden lines and no line wider than the column
/// except in program output, and that every Rust block is taken from a checked program.
fn validate_page_blocks(
    chapter: &str,
    page: &Page,
    programs: &[&str],
    outputs: &BTreeSet<String>,
) -> Result<(), Error> {
    if page.has_hidden_lines() {
        return Err(Error::check(format!(
            "{chapter}: a Rust block hides lines, so the visible code differs from the copied code",
        )));
    }
    for block in page.blocks() {
        if block.text().contains("ANCHOR") {
            return Err(Error::check(format!("{chapter}: a rendered code block contains a region marker")));
        }
        let text = normalize_line_endings(block.text());
        let widest = widest_line(&text);
        let width = columns(widest);
        if width > COLUMN_WIDTH {
            if !outputs.contains(&text) {
                return Err(Error::check(format!(
                    "{chapter}: a code block has a line of {width} columns, and the column shows {COLUMN_WIDTH}:\n\
                     {widest}",
                )));
            }
            println!("  --  {chapter}: a line of program output is {width} columns wide and will scroll");
        }
        if !block.is_language("rust") {
            continue;
        }
        let lines = text.split('\n').collect::<Vec<_>>();
        if lines == [""] {
            return Err(Error::check(format!(
                "{chapter}: a Rust block rendered empty, which is what a missing region produces",
            )));
        }
        if !programs.iter().any(|program| contains_lines(program, &lines)) {
            return Err(Error::check(format!(
                "{chapter}: a Rust block matches no checked program. Register its source in `cases.toml` or use a \
                 non-Rust language tag for pseudocode. The block starts with `{}`",
                lines[0],
            )));
        }
    }
    Ok(())
}

/// Requires one rendered block of `language` on the page whose text equals `expected`.
///
/// A complete program must appear exactly once. Dependency entries and expected output may be shared by several cases
/// on a page, so `repeatable` only requires that they appear.
///
/// # Parameters
///
///   - `case`: the identifier of the case that the block belongs to.
///   - `description`: what the block shows (e.g., "complete program"), as the error names it.
fn validate_block(
    chapter: &str,
    page: &Page,
    case: &str,
    description: &str,
    expected: &str,
    language: &str,
    repeatable: bool,
) -> Result<(), Error> {
    let expected = normalize_line_endings(expected);
    let candidates = page.blocks().iter().filter(|block| block.is_language(language)).collect::<Vec<_>>();
    let matches = candidates.iter().filter(|block| normalize_line_endings(block.text()) == expected).count();
    if matches == 1 || (matches > 0 && repeatable) {
        return Ok(());
    }
    if matches > 1 {
        return Err(Error::check(format!(
            "{chapter}: the {description} of case `{case}` appears {matches} times and should appear once",
        )));
    }
    let Some(closest) = closest_block(&candidates, &expected) else {
        return Err(Error::check(format!(
            "{chapter}: no copy target matches the {description} of case `{case}`, because the page has no \
             `{language}` block",
        )));
    };
    Err(Error::check(format!(
        "{chapter}: no copy target matches the {description} of case `{case}`. A reader who copies the block would not \
         get the program that was tested. The closest `{language}` block first differs in {}",
        first_difference(&expected, &normalize_line_endings(closest.text()), ["expected", "rendered"]),
    )))
}

/// Requires the shared `backend` tab group and a heading for each backend on a page that shows cases of both backends.
/// `backends` holds the backend of every case that the page shows.
///
/// Links rely on the anchors, and `theme/guide.js` relies on the group, so every such page uses the same ones.
fn validate_backend_tabs(chapter: &str, page: &Page, backends: &BTreeSet<Option<&str>>) -> Result<(), Error> {
    if !BACKEND_ANCHORS.iter().all(|anchor| backends.contains(&Some(*anchor))) {
        return Ok(());
    }
    for anchor in BACKEND_ANCHORS {
        if !page.identifiers().contains(anchor) {
            return Err(Error::check(format!(
                "{chapter}: a page that offers both backends needs a heading with the anchor `#{anchor}`",
            )));
        }
    }
    if !page.tab_keys().contains("backend") {
        return Err(Error::check(format!(
            "{chapter}: wrap the backend sections in `<div class=\"tabs\" data-tabs-key=\"backend\">`",
        )));
    }
    Ok(())
}

/// Resolves every local link of every page from the page's own depth, including its fragment, and every repository
/// `blob`, `tree` and `edit` link against this checkout. The links of `a`, `img`, `link` and `script` elements count,
/// so an image that does not resolve fails like any other link.
///
/// The pages of the API reference are rustdoc's and are checked by `check api`. Only its entry page, which this tool
/// writes, is read here. A link to a chapter that `publication` leaves out is reported with every other such link,
/// because a publication build with placeholders tends to have several.
fn validate_links(repository: &Repository, site: &Path, publication: &Publication) -> Result<(), Error> {
    let root = site.join(SITE_PREFIX);
    let api = root.join("api");
    let repository_prefix = format!("{}/", Repository::URL);
    let mut pages: HashMap<PathBuf, Page> = HashMap::new();
    let mut unverified = BTreeSet::new();
    let mut left_out = BTreeSet::new();
    let mut checked = 0;
    for path in files_under(&root, "html")? {
        let name = path.file_name().unwrap();
        if (path.starts_with(&api) && path != api.join("index.html")) || name == "print.html" || name == "toc.html" {
            continue;
        }
        let page = parse_cached(&mut pages, &path)?;
        let links = page.links().to_vec();
        let base = page.base().map(str::to_string);
        let relative = path.strip_prefix(&root).unwrap().display().to_string();
        for link in links {
            let (scheme, network_location, link_path, fragment) = split_url(&link);
            if matches!(scheme, Some("http" | "https")) {
                if let Some(rest) = link.strip_prefix(&repository_prefix)
                    && let Some(file) =
                        ["blob/main/", "tree/main/", "edit/main/"].iter().find_map(|prefix| rest.strip_prefix(prefix))
                {
                    let file = file.split(['#', '?']).next().unwrap();
                    if !file.is_empty() && !repository.root().join(percent_decode(file)).exists() {
                        return Err(Error::check(format!(
                            "{relative}: `{link}` names a path that is not in this checkout",
                        )));
                    }
                }
                continue;
            }
            if scheme.is_some() || network_location {
                continue;
            }
            let target_path = percent_decode(link_path);
            let target = if let Some(absolute) = target_path.strip_prefix('/') {
                if !target_path.starts_with(&format!("/{SITE_PREFIX}/")) {
                    return Err(Error::check(format!(
                        "{relative}: absolute link `{link}` leaves the `/{SITE_PREFIX}/` prefix",
                    )));
                }
                site.join(absolute)
            } else if target_path.is_empty() {
                // A heading's link to itself. mdBook writes these on the 404 page too, which has a `<base>`.
                path.clone()
            } else if let Some(base) = &base {
                site.join(base.trim_matches('/')).join(&target_path)
            } else {
                path.parent().unwrap().join(&target_path)
            };
            let mut target = normalize(&target);
            if target.is_dir() {
                target = target.join("index.html");
            }
            if target.starts_with(&api) && !api.is_dir() {
                unverified.insert(link);
                continue;
            }
            if !target.is_file() {
                let chapter = target.strip_prefix(&root).ok().map(|target| target.with_extension("md"));
                let chapter = chapter.map(|chapter| chapter.to_string_lossy().replace('\\', "/"));
                if let Some((chapter, reason)) =
                    chapter.and_then(|chapter| publication.left_out.get_key_value(&chapter))
                {
                    left_out.insert(format!(
                        "{relative}: `{link}` leads to `{chapter}`, which is left out because {reason}"
                    ));
                    continue;
                }
                return Err(Error::check(format!(
                    "{relative}: `{link}` resolves to `{}`, which does not exist",
                    target.strip_prefix(site).unwrap_or(&target).display(),
                )));
            }

            // Compare the exact spelling, because the deployed file system is case sensitive and macOS is not.
            let parent = target.parent().unwrap();
            let mut spelled = false;
            for entry in std::fs::read_dir(parent).map_err(Error::io(parent))? {
                if Some(entry.map_err(Error::io(parent))?.file_name().as_os_str()) == target.file_name() {
                    spelled = true;
                    break;
                }
            }
            if !spelled {
                return Err(Error::check(format!("{relative}: `{link}` differs from the file name only by case")));
            }
            let fragment = percent_decode(fragment);
            if !fragment.is_empty()
                && target.extension().is_some_and(|extension| extension == "html")
                && !parse_cached(&mut pages, &target)?.identifiers().contains(&fragment)
            {
                return Err(Error::check(format!(
                    "{relative}: `{link}` names the fragment `#{fragment}`, which `{}` does not define",
                    target.file_name().unwrap().display(),
                )));
            }
            checked += 1;
        }
    }
    if !left_out.is_empty() {
        return Err(Error::check(format!(
            "published pages link to chapters that this build leaves out. Write the chapter, remove the link, or \
             withhold the linking chapter in `docs/publication.toml`:\n  {}",
            left_out.into_iter().collect::<Vec<_>>().join("\n  "),
        )));
    }
    println!("  ok  {checked} local links resolve");
    if !unverified.is_empty() {
        println!("  --  {} API links are unverified because the site has no `api/` directory:", unverified.len());
        for link in unverified {
            println!("        {link}");
        }
    }
    Ok(())
}

/// Requires that no page except `print.html`, which joins every chapter, gives one `id` to two elements. A fragment
/// reaches only the first of them, so a second heading of the same name would have no working link.
///
/// The pages of the API reference are rustdoc's, so they are not read.
fn validate_identifiers(site: &Path) -> Result<(), Error> {
    let root = site.join(SITE_PREFIX);
    let mut problems = Vec::new();
    for path in files_under(&root, "html")? {
        if path.starts_with(root.join("api")) || path.file_name().unwrap() == "print.html" {
            continue;
        }
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        let page = Page::parse(&text);
        if !page.duplicate_identifiers().is_empty() {
            problems.push(format!(
                "{}: more than one element has the `id` {}",
                path.strip_prefix(&root).unwrap().display(),
                page.duplicate_identifiers().iter().map(|id| format!("`{id}`")).collect::<Vec<_>>().join(", "),
            ));
        }
    }
    if !problems.is_empty() {
        return Err(Error::check(format!(
            "pages repeat element identifiers, so give the headings different names:\n  {}",
            problems.join("\n  "),
        )));
    }
    println!("  ok  no page repeats an element identifier");
    Ok(())
}

/// Requires the page that GitHub Pages serves for a missing path, with a `base` under the deployed prefix. The server
/// shows that page at the missing path, whatever its depth, so its relative links work only through the `base`.
fn validate_not_found_page(site: &Path) -> Result<(), Error> {
    let path = site.join(SITE_PREFIX).join("404.html");
    if !path.is_file() {
        return Err(Error::check("mdBook did not produce `404.html`, which Pages serves for a missing path"));
    }
    let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
    let expected = format!("/{SITE_PREFIX}/");
    match Page::parse(&text).base() {
        Some(base) if base == expected => {
            println!("  ok  `404.html` resolves its links from `{expected}`");
            Ok(())
        }
        Some(base) => Err(Error::check(format!(
            "`404.html` has the base `{base}` and the site is deployed at `{expected}`, so set `site-url` in \
             `docs/book.toml`",
        ))),
        None => Err(Error::check(format!(
            "`404.html` has no `base` element, so its links break below the top level. Set `site-url` to \
             `{expected}` in `docs/book.toml`",
        ))),
    }
}

/// Requires that the search index lists every published chapter and no chapter that `publication` leaves out.
fn validate_search_index(site: &Path, publication: &Publication) -> Result<(), Error> {
    let root = site.join(SITE_PREFIX);
    let mut indexes = Vec::new();
    for entry in std::fs::read_dir(&root).map_err(Error::io(&root))? {
        let name = entry.map_err(Error::io(&root))?.file_name().to_string_lossy().into_owned();
        if name.starts_with("searchindex") && name.ends_with(".js") {
            indexes.push(name);
        }
    }
    let [index] = indexes.as_slice() else {
        return Err(Error::check(format!(
            "the site has {} search index files and must have one, named `searchindex-<hash>.js`",
            indexes.len(),
        )));
    };
    let path = root.join(index);
    let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
    let Some(pages) = search_index_pages(&text) else {
        return Err(Error::check(format!(
            "`{index}` holds no `doc_urls` list, so it does not have the form that the pinned mdBook writes",
        )));
    };
    let page = |chapter: &str| Path::new(chapter).with_extension("html").to_string_lossy().replace('\\', "/");
    let missing = publication.published().iter().filter(|chapter| !pages.contains(page(chapter).as_str()));
    let missing = missing.map(|chapter| format!("`{chapter}`")).collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(Error::check(format!("the search index does not list {}", missing.join(", "))));
    }
    let left_out = publication.left_out.keys().filter(|chapter| pages.contains(page(chapter).as_str()));
    let left_out = left_out.map(|chapter| format!("`{chapter}`")).collect::<Vec<_>>();
    if !left_out.is_empty() {
        return Err(Error::check(format!(
            "the search index lists {}, which this build leaves out",
            left_out.join(", "),
        )));
    }
    println!("  ok  the search index lists the {} published chapters", publication.published().len());
    Ok(())
}

/// Returns the pages that the `doc_urls` list of a search index names, without their fragments, or `None` when the
/// text holds no such list.
fn search_index_pages(index: &str) -> Option<BTreeSet<&str>> {
    let (_, rest) = index.split_once("\"doc_urls\":[")?;
    let (urls, _) = rest.split_once(']')?;
    let urls = urls.split(',').map(|url| url.trim().trim_matches('"')).filter(|url| !url.is_empty());
    Some(urls.map(|url| url.split_once('#').map_or(url, |(page, _)| page)).collect())
}

/// Requires that the rendered page at `path` links to `commit`, so that a reader of the entry page of the site or of
/// the API reference sees which commit it documents without running a script.
fn validate_revision(path: &Path, commit: &str) -> Result<(), Error> {
    let text = std::fs::read_to_string(path).map_err(Error::io(path))?;
    let link = format!("{}/commit/{commit}", Repository::URL);
    if !Page::parse(&text).links().contains(&link) {
        return Err(Error::check(format!(
            "`{}` does not link to commit {commit}, which it documents",
            path.file_name().unwrap().display(),
        )));
    }
    Ok(())
}

/// Reports the planned chapters that are not written yet and the chapters that `publication` leaves out. Fails on a
/// placeholder when `reject` is set, for a book that must be complete.
fn validate_placeholders(publication: &Publication, reject: bool) -> Result<(), Error> {
    let total = publication.published.len() + publication.left_out.len();
    let placeholders = &publication.placeholders;
    if reject && !placeholders.is_empty() {
        return Err(Error::check(format!(
            "{} of {total} chapters are placeholders and must be written: {}",
            placeholders.len(),
            placeholders.join(", "),
        )));
    }
    if !publication.left_out.is_empty() {
        let withheld = publication.left_out.iter().filter(|(chapter, _)| !placeholders.contains(chapter));
        println!(
            "  --  the published book leaves out {} of {total} chapters, of which {} are placeholders",
            publication.left_out.len(),
            publication.left_out.len() - withheld.clone().count(),
        );
        for (chapter, reason) in withheld {
            println!("        {chapter} is withheld because {reason}");
        }
    } else if !placeholders.is_empty() {
        println!("  --  {} of {total} chapters are placeholders", placeholders.len());
    }
    Ok(())
}

/// Returns whether `word` occurs in `line` with no word character on either side.
fn has_word(line: &str, word: &str) -> bool {
    line.match_indices(word).any(|(start, _)| {
        let before = line[..start].chars().next_back();
        let after = line[start + word.len()..].chars().next();
        !before.is_some_and(|character| character.is_alphanumeric() || character == '_')
            && !after.is_some_and(|character| character.is_alphanumeric() || character == '_')
    })
}

/// Returns the font paths that a stylesheet names as `url(fonts/....woff2)`.
fn stylesheet_fonts(stylesheet: &str) -> Vec<&str> {
    stylesheet
        .split("url(")
        .skip(1)
        .filter_map(|rest| rest.split(')').next())
        .filter(|url| url.starts_with("fonts/") && url.ends_with(".woff2"))
        .collect()
}

/// Returns the first of the widest lines of `text`.
fn widest_line(text: &str) -> &str {
    let mut widest = "";
    for line in text.split('\n') {
        if columns(line) > columns(widest) {
            widest = line;
        }
    }
    widest
}

/// Returns the first candidate that shares the most distinct lines with `expected`.
fn closest_block<'o>(candidates: &[&'o CodeBlock], expected: &str) -> Option<&'o CodeBlock> {
    let expected = expected.split('\n').collect::<BTreeSet<_>>();
    let mut closest: Option<(&CodeBlock, usize)> = None;
    for candidate in candidates {
        let shared = candidate.text().split('\n').collect::<BTreeSet<_>>().intersection(&expected).count();
        if closest.is_none_or(|(_, best)| shared > best) {
            closest = Some((candidate, shared));
        }
    }
    closest.map(|(block, _)| block)
}

/// Returns the parsed page at `path`, parsing it once.
fn parse_cached<'o>(pages: &'o mut HashMap<PathBuf, Page>, path: &Path) -> Result<&'o Page, Error> {
    if !pages.contains_key(path) {
        let text = std::fs::read_to_string(path).map_err(Error::io(path))?;
        pages.insert(path.to_path_buf(), Page::parse(&text));
    }
    Ok(&pages[path])
}

/// Splits a URL into its scheme, whether it has a network location, its path and its fragment, and drops the query.
///
/// The scheme is the text before the first `:` when it starts with a letter and holds only letters, digits, `+`, `-`
/// and `.`. A network location follows a `//` and ends at the next `/`, where the path starts.
fn split_url(link: &str) -> (Option<&str>, bool, &str, &str) {
    let (rest, fragment) = link.split_once('#').unwrap_or((link, ""));
    let rest = rest.split_once('?').map_or(rest, |(path, _)| path);
    let scheme = rest.split_once(':').map(|(scheme, _)| scheme).filter(|scheme| {
        scheme.starts_with(|character: char| character.is_ascii_alphabetic())
            && scheme.chars().all(|character| character.is_ascii_alphanumeric() || "+-.".contains(character))
    });
    let rest = scheme.map_or(rest, |scheme| &rest[scheme.len() + 1..]);
    match rest.strip_prefix("//") {
        Some(location) => (scheme, true, location.find('/').map_or("", |start| &location[start..]), fragment),
        None => (scheme, false, rest, fragment),
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use tempfile::TempDir;

    use crate::inventory::tests::{message, repository};

    use super::*;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    const SUMMARY: &str = "\
# Summary

[Introduction](index.md)

# Getting Started

- [Installation](installation.md)
- [Quickstart](quickstart.md)

# Reference

- [Later](later.md)
";

    /// Returns a repository with the chapters of [`SUMMARY`], of which `later.md` is a placeholder, and with
    /// `publication` as its `docs/publication.toml`.
    fn book(publication: &str) -> (TempDir, Repository) {
        repository(&[
            ("docs/src/SUMMARY.md", SUMMARY),
            ("docs/src/index.md", "# Introduction\n"),
            ("docs/src/installation.md", "# Installation\n"),
            ("docs/src/quickstart.md", "# Quickstart\n"),
            ("docs/src/later.md", &format!("# Later\n\n{PLACEHOLDER}\n")),
            ("docs/publication.toml", publication),
        ])
    }

    /// Returns a publication of `published` that leaves out each chapter of `left_out`, given with its reason.
    fn publication(published: &[&str], left_out: &[(&str, &str)]) -> Publication {
        Publication {
            published: published.iter().map(|chapter| chapter.to_string()).collect(),
            left_out: left_out.iter().map(|(chapter, reason)| (chapter.to_string(), reason.to_string())).collect(),
            placeholders: Vec::new(),
        }
    }

    /// Returns a page with one block of each given language and text.
    fn page(blocks: &[(&str, &str)]) -> Page {
        let html = blocks
            .iter()
            .map(|(language, text)| format!("<pre><code class=\"language-{language}\">{text}</code></pre>"))
            .collect::<String>();
        Page::parse(&html)
    }

    /// Writes `pages` under the site prefix of a fresh directory, which is the site root.
    fn site(pages: &[(&str, &str)]) -> TempDir {
        let directory = tempfile::tempdir().unwrap();
        for (path, html) in pages {
            let path = directory.path().join(SITE_PREFIX).join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, html).unwrap();
        }
        directory
    }

    #[test]
    fn test_publication_load() {
        // An ordinary build publishes every listed chapter, placeholders included.
        let (_root, repository) = book("# Nothing is withheld.\n");
        let everything = Publication::load(&repository, false).unwrap();
        assert_eq!(everything.published(), ["index.md", "installation.md", "quickstart.md", "later.md"]);
        assert_eq!(everything.left_out, BTreeMap::new());
        assert_eq!(everything.placeholders, ["later.md"]);

        // A publication build leaves out the placeholder.
        let published = Publication::load(&repository, true).unwrap();
        assert_eq!(published.published(), ["index.md", "installation.md", "quickstart.md"]);
        assert_eq!(published.left_out, BTreeMap::from([("later.md".to_string(), PLACEHOLDER_REASON.to_string())]));

        // A withheld chapter is left out of a publication build only, with its reason.
        let withheld = "[[withheld]]\nchapter = \"quickstart.md\"\nreason = \" it awaits a review \"\n";
        let (_root, repository) = book(withheld);
        assert_eq!(Publication::load(&repository, false).unwrap(), everything);
        let published = Publication::load(&repository, true).unwrap();
        assert_eq!(published.published(), ["index.md", "installation.md"]);
        assert_eq!(
            published.left_out,
            BTreeMap::from([
                ("later.md".to_string(), PLACEHOLDER_REASON.to_string()),
                ("quickstart.md".to_string(), "it awaits a review".to_string()),
            ]),
        );
    }

    #[test]
    fn test_publication_load_invalid() {
        // Every record is validated in an ordinary build too, so that a stale one does not wait for the deployment.
        let load = |publication: &str| {
            let (_root, repository) = book(publication);
            message(Publication::load(&repository, false))
        };
        let record =
            |chapter: &str, reason: &str| format!("[[withheld]]\nchapter = \"{chapter}\"\nreason = \"{reason}\"\n");
        assert_eq!(
            load(&record("missing.md", "it awaits a review")),
            "`docs/publication.toml` withholds `missing.md`, which `SUMMARY.md` does not list",
        );
        assert_eq!(
            load(&record("index.md", "it awaits a review")),
            "`docs/publication.toml` withholds `index.md`, which is the entry page that every site needs",
        );
        assert_eq!(
            load(&record("later.md", "it awaits a review")),
            "`docs/publication.toml` withholds `later.md`, which is a placeholder that is left out anyway, so remove \
             the record",
        );
        assert_eq!(
            load(&record("quickstart.md", " ")),
            "`docs/publication.toml` withholds `quickstart.md`, and gives no reason",
        );
        assert_eq!(
            load(&[record("quickstart.md", "it awaits a review"), record("quickstart.md", "again")].concat()),
            "`docs/publication.toml` withholds `quickstart.md`, which an earlier record already withholds",
        );
        assert!(
            load("[[withheld]]\nchapter = \"quickstart.md\"\n").starts_with("`docs/publication.toml` is not valid:")
        );
        assert!(load("withheld = [\"quickstart.md\"]\n").starts_with("`docs/publication.toml` is not valid:"));

        // The file is required, so that a renamed or deleted list does not publish what it withheld.
        let (root, repository) = book("");
        std::fs::remove_file(root.path().join("docs/publication.toml")).unwrap();
        assert!(matches!(Publication::load(&repository, false), Err(Error::Io { .. })));
    }

    #[test]
    fn test_publication_load_entry_page() {
        let (_root, unlisted) = repository(&[
            ("docs/src/SUMMARY.md", "- [Guide](guide.md)\n"),
            ("docs/src/guide.md", "# Guide\n"),
            ("docs/publication.toml", ""),
        ]);
        assert_eq!(
            message(Publication::load(&unlisted, false)),
            "`SUMMARY.md` does not list the entry page `index.md`",
        );

        // A preview may show an unwritten entry page, and a published site may not.
        let (_root, unwritten) = repository(&[
            ("docs/src/SUMMARY.md", "[Introduction](index.md)\n"),
            ("docs/src/index.md", &format!("# Introduction\n\n{PLACEHOLDER}\n")),
            ("docs/publication.toml", ""),
        ]);
        assert_eq!(Publication::load(&unwritten, false).unwrap().published(), ["index.md"]);
        assert_eq!(
            message(Publication::load(&unwritten, true)),
            "the entry page `index.md` is a placeholder, and every published site needs it",
        );
    }

    #[test]
    fn test_revision_notice() {
        assert_eq!(
            revision_notice(COMMIT, false),
            "\n\n<p class=\"guide-revision\">This guide documents commit \
             <a href=\"https://github.com/eaplatanios/ryft/commit/0123456789abcdef0123456789abcdef01234567\">\
             <code>0123456789abcdef0123456789abcdef01234567</code></a> of Ryft.</p>\n",
        );
        assert!(revision_notice(COMMIT, true).ends_with(
            "</a> of Ryft. The working tree had uncommitted changes when this site was built, so the site can differ \
             from that commit.</p>\n",
        ));
    }

    #[test]
    fn test_validate_page_blocks() {
        let program = "use ryft::Array;\n\nfn main() {\n    let x = 1;\n}\n";
        let programs = [program];
        let output = format!("step 0: {}", "x".repeat(90));
        let outputs = BTreeSet::from([output.clone()]);

        // Complete programs, excerpts and other languages pass.
        let fine =
            page(&[("rust", "fn main() {\n    let x = 1;\n}"), ("text", "anything"), ("toml", "[dependencies]")]);
        validate_page_blocks("a.md", &fine, &programs, &outputs).unwrap();

        // Program output may be wide. It is reported, not rejected.
        validate_page_blocks("a.md", &page(&[("text", &output)]), &programs, &outputs).unwrap();

        // A Rust block that no checked program contains, as when someone pastes it into a chapter by hand.
        assert!(matches!(
            validate_page_blocks("a.md", &page(&[("rust", "fn pasted() {}")]), &programs, &outputs),
            Err(Error::Check { message }) if message == "a.md: a Rust block matches no checked program. Register its \
                source in `cases.toml` or use a non-Rust language tag for pseudocode. The block starts with \
                `fn pasted() {}`",
        ));

        // Lines past the column fail, counted in characters.
        let wide = format!("{}é", "x".repeat(COLUMN_WIDTH));
        assert!(matches!(
            validate_page_blocks("a.md", &page(&[("text", &wide)]), &programs, &outputs),
            Err(Error::Check { message })
                if message == format!("a.md: a code block has a line of 87 columns, and the column shows 86:\n{wide}"),
        ));
        let fits = format!("{}é", "x".repeat(COLUMN_WIDTH - 1));
        validate_page_blocks("a.md", &page(&[("text", &fits)]), &programs, &outputs).unwrap();

        // An empty Rust block is what a missing region renders as.
        assert!(matches!(
            validate_page_blocks("a.md", &page(&[("rust", "")]), &programs, &outputs),
            Err(Error::Check { message })
                if message == "a.md: a Rust block rendered empty, which is what a missing region produces",
        ));
        assert!(matches!(
            validate_page_blocks("a.md", &page(&[("rust", "// ANCHOR: main")]), &programs, &outputs),
            Err(Error::Check { message }) if message == "a.md: a rendered code block contains a region marker",
        ));
        let hidden = Page::parse("<pre><code class=\"language-rust\"><span class=\"boring\">x\n</span></code></pre>");
        assert!(matches!(
            validate_page_blocks("a.md", &hidden, &programs, &outputs),
            Err(Error::Check { message })
                if message == "a.md: a Rust block hides lines, so the visible code differs from the copied code",
        ));
    }

    #[test]
    fn test_validate_block() {
        let program = "fn main() {\n    run();\n}";
        let entries = "[dependencies.ryft]\nversion = \"1\"";
        let shown = page(&[("rust", program), ("toml", entries), ("toml", entries)]);
        validate_block("a.md", &shown, "example", "complete program", program, "rust", false).unwrap();

        // Line endings and final newlines do not matter.
        validate_block(
            "a.md",
            &shown,
            "example",
            "complete program",
            "fn main() {\r\n    run();\r\n}\n",
            "rust",
            false,
        )
        .unwrap();

        // Dependency entries may be shared by several cases, while a complete program must appear once.
        validate_block("a.md", &shown, "example", "dependency entries", entries, "toml", true).unwrap();
        assert!(matches!(
            validate_block("a.md", &shown, "example", "dependency entries", entries, "toml", false),
            Err(Error::Check { message })
                if message == "a.md: the dependency entries of case `example` appears 2 times and should appear once",
        ));

        // A mismatch names the first line that differs in the closest block.
        assert!(matches!(
            validate_block("a.md", &shown, "example", "complete program", "fn main() {\n    walk();\n}", "rust", false),
            Err(Error::Check { message }) if message == "a.md: no copy target matches the complete program of case \
                `example`. A reader who copies the block would not get the program that was tested. The closest \
                `rust` block first differs in line 2\n    expected:     walk();\n    rendered:     run();",
        ));
        assert!(matches!(
            validate_block("a.md", &shown, "example", "expected output", "done", "text", true),
            Err(Error::Check { message }) if message == "a.md: no copy target matches the expected output of case \
                `example`, because the page has no `text` block",
        ));
    }

    #[test]
    fn test_validate_backend_tabs() {
        let both = BTreeSet::from([Some("reference"), Some("xla")]);
        let tabs = Page::parse(
            "<div class=\"tabs\" data-tabs-key=\"backend\"><h3 id=\"reference\"></h3><h3 id=\"xla\"></h3></div>",
        );
        validate_backend_tabs("a.md", &tabs, &both).unwrap();

        // A page that shows one backend needs no tab group.
        validate_backend_tabs("a.md", &Page::default(), &BTreeSet::from([Some("xla"), None])).unwrap();

        assert!(matches!(
            validate_backend_tabs("a.md", &Page::parse("<h3 id=\"reference\"></h3>"), &both),
            Err(Error::Check { message })
                if message == "a.md: a page that offers both backends needs a heading with the anchor `#xla`",
        ));
        assert!(matches!(
            validate_backend_tabs("a.md", &Page::parse("<h3 id=\"reference\"></h3><h3 id=\"xla\"></h3>"), &both),
            Err(Error::Check { message })
                if message == "a.md: wrap the backend sections in `<div class=\"tabs\" data-tabs-key=\"backend\">`",
        ));
    }

    #[test]
    fn test_validate_links() {
        let (_root, repository) = repository(&[("README.md", "readme"), ("docs/book.toml", "")]);
        let directory = site(&[
            (
                "index.html",
                "<h1 id=\"top\"></h1>\
                 <a href=\"#top\"></a>\
                 <a href=\"nested/page.html#section%20one\"></a>\
                 <a href=\"/ryft/nested\"></a>\
                 <a href=\"https://github.com/eaplatanios/ryft/blob/main/README.md#license\"></a>\
                 <a href=\"https://github.com/eaplatanios/ryft/tree/main/docs\"></a>\
                 <a href=\"https://github.com/eaplatanios/ryft/edit/main/docs/book.toml\"></a>\
                 <a href=\"https://example.com/missing.html\"></a>\
                 <a href=\"mailto:someone@example.com\"></a>\
                 <a href=\"api/ryft/index.html\"></a>",
            ),
            ("nested/index.html", "<a href=\"page.html\"></a>"),
            ("nested/page.html", "<h2 id=\"section one\"></h2><a href=\"../index.html\"></a>"),
            (
                "404.html",
                "<base href=\"/ryft/\"><h1 id=\"top\"></h1><a href=\"nested/page.html\"></a><a href=\"#top\"></a>",
            ),
            ("print.html", "<a href=\"missing.html\"></a>"),
        ]);
        validate_links(&repository, directory.path(), &Publication::default()).unwrap();
    }

    #[test]
    fn test_validate_links_broken() {
        let (_root, repository) = repository(&[("README.md", "readme")]);

        let directory = site(&[("index.html", "<a href=\"/other/page.html\"></a>")]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &Publication::default()),
            Err(Error::Check { message })
                if message == "index.html: absolute link `/other/page.html` leaves the `/ryft/` prefix",
        ));

        let directory = site(&[("index.html", "<a href=\"missing.html\"></a>")]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &Publication::default()),
            Err(Error::Check { message })
                if message == "index.html: `missing.html` resolves to `ryft/missing.html`, which does not exist",
        ));

        let directory = site(&[("index.html", "<a href=\"page.html#absent\"></a>"), ("page.html", "")]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &Publication::default()),
            Err(Error::Check { message })
                if message == "index.html: `page.html#absent` names the fragment `#absent`, which `page.html` does \
                    not define",
        ));

        // The deployed file system is case sensitive. A case-insensitive one, as macOS uses by default, finds the file,
        // so the spelling check rejects the link instead.
        let directory = site(&[("index.html", "<a href=\"Page.html\"></a>"), ("page.html", "")]);
        let expected = if directory.path().join(SITE_PREFIX).join("Page.html").is_file() {
            "index.html: `Page.html` differs from the file name only by case"
        } else {
            "index.html: `Page.html` resolves to `ryft/Page.html`, which does not exist"
        };
        assert!(matches!(
            validate_links(&repository, directory.path(), &Publication::default()),
            Err(Error::Check { message }) if message == expected,
        ));
    }

    #[test]
    fn test_validate_links_image() {
        let (_root, repository) = repository(&[("README.md", "readme")]);
        let directory =
            site(&[("index.html", "<img src=\"images/mesh.svg\" alt=\"A mesh\">"), ("images/mesh.svg", "")]);
        validate_links(&repository, directory.path(), &Publication::default()).unwrap();

        // An image that does not resolve fails like a link.
        let directory = site(&[("nested/page.html", "<img src=\"../images/mesh.svg\" alt=\"A mesh\">")]);
        assert_eq!(
            message(validate_links(&repository, directory.path(), &Publication::default())),
            "nested/page.html: `../images/mesh.svg` resolves to `ryft/images/mesh.svg`, which does not exist",
        );
    }

    #[test]
    fn test_validate_links_left_out() {
        let (_root, repository) = repository(&[("README.md", "readme")]);
        let left_out = publication(
            &["index.md", "nested/page.md"],
            &[("later.md", "it is a placeholder"), ("nested/held.md", "it awaits a review")],
        );
        let directory = site(&[
            ("index.html", "<a href=\"later.html\"></a><a href=\"nested/page.html\"></a>"),
            ("nested/page.html", "<a href=\"held.html#section\"></a><a href=\"../later.html\"></a>"),
        ]);

        // Every such link is named, with the reason that its target is left out.
        assert_eq!(
            message(validate_links(&repository, directory.path(), &left_out)),
            "published pages link to chapters that this build leaves out. Write the chapter, remove the link, or \
             withhold the linking chapter in `docs/publication.toml`:\n  \
             index.html: `later.html` leads to `later.md`, which is left out because it is a placeholder\n  \
             nested/page.html: `../later.html` leads to `later.md`, which is left out because it is a placeholder\n  \
             nested/page.html: `held.html#section` leads to `nested/held.md`, which is left out because it awaits a \
             review",
        );

        // A build that publishes every chapter reports the first missing target as it always did.
        assert_eq!(
            message(validate_links(&repository, directory.path(), &Publication::default())),
            "index.html: `later.html` resolves to `ryft/later.html`, which does not exist",
        );
    }

    #[test]
    fn test_validate_links_api_index() {
        // Rustdoc's pages are not read, so their links may point anywhere. The entry page of the reference is.
        let (_root, repository) = repository(&[("README.md", "readme")]);
        let directory = site(&[
            ("index.html", "<a href=\"api/index.html\"></a><a href=\"api/ryft/index.html#structs\"></a>"),
            ("api/index.html", "<a href=\"../index.html\"></a><a href=\"ryft/index.html\"></a>"),
            ("api/ryft/index.html", "<h2 id=\"structs\"></h2><a href=\"missing.html\"></a>"),
        ]);
        validate_links(&repository, directory.path(), &Publication::default()).unwrap();

        let directory = site(&[("api/index.html", "<a href=\"ryft_mlir/index.html\"></a>")]);
        assert_eq!(
            message(validate_links(&repository, directory.path(), &Publication::default())),
            "api/index.html: `ryft_mlir/index.html` resolves to `ryft/api/ryft_mlir/index.html`, which does not exist",
        );
    }

    #[test]
    fn test_validate_identifiers() {
        let directory = site(&[
            ("index.html", "<h2 id=\"setup\"></h2><h2 id=\"use\"></h2>"),
            ("print.html", "<h2 id=\"setup\"></h2><h2 id=\"setup\"></h2>"),
            ("api/ryft/index.html", "<h2 id=\"setup\"></h2><h2 id=\"setup\"></h2>"),
        ]);
        validate_identifiers(directory.path()).unwrap();

        let directory = site(&[
            ("index.html", "<h2 id=\"setup\"></h2><h2 id=\"setup\"></h2>"),
            ("nested/page.html", "<h2 id=\"a\"></h2><h3 id=\"b\"></h3><h2 id=\"b\"></h2><h2 id=\"a\"></h2>"),
        ]);
        assert_eq!(
            message(validate_identifiers(directory.path())),
            "pages repeat element identifiers, so give the headings different names:\n  \
             index.html: more than one element has the `id` `setup`\n  \
             nested/page.html: more than one element has the `id` `b`, `a`",
        );
    }

    #[test]
    fn test_validate_not_found_page() {
        validate_not_found_page(site(&[("404.html", "<head><base href=\"/ryft/\"></head>")]).path()).unwrap();
        assert_eq!(
            message(validate_not_found_page(site(&[("index.html", "")]).path())),
            "mdBook did not produce `404.html`, which Pages serves for a missing path",
        );
        assert_eq!(
            message(validate_not_found_page(site(&[("404.html", "<head><base href=\"/\"></head>")]).path())),
            "`404.html` has the base `/` and the site is deployed at `/ryft/`, so set `site-url` in `docs/book.toml`",
        );
        assert_eq!(
            message(validate_not_found_page(site(&[("404.html", "<head></head>")]).path())),
            "`404.html` has no `base` element, so its links break below the top level. Set `site-url` to `/ryft/` in \
             `docs/book.toml`",
        );
    }

    #[test]
    fn test_validate_search_index() {
        let index = "window.search = Object.assign(window.search, JSON.parse('{\"doc_urls\":[\
                     \"index.html#introduction\",\"nested/page.html#page\",\"nested/page.html#section\"],\
                     \"index\":{}}'));";
        let published = publication(&["index.md", "nested/page.md"], &[("later.md", "it is a placeholder")]);
        let directory = site(&[("searchindex-f900f010.js", index), ("searcher-09f2665d.js", "")]);
        validate_search_index(directory.path(), &published).unwrap();

        // A published chapter that the index does not list, and a listed chapter that is left out.
        let wider = publication(&["index.md", "nested/page.md", "nested/other.md", "next.md"], &[]);
        assert_eq!(
            message(validate_search_index(directory.path(), &wider)),
            "the search index does not list `nested/other.md`, `next.md`",
        );
        let narrower = publication(&["index.md"], &[("nested/page.md", "it awaits a review")]);
        assert_eq!(
            message(validate_search_index(directory.path(), &narrower)),
            "the search index lists `nested/page.md`, which this build leaves out",
        );

        // No index, two indexes and an index of another form.
        assert_eq!(
            message(validate_search_index(site(&[("index.html", "")]).path(), &published)),
            "the site has 0 search index files and must have one, named `searchindex-<hash>.js`",
        );
        let directory = site(&[("searchindex-1.js", index), ("searchindex-2.js", index)]);
        assert_eq!(
            message(validate_search_index(directory.path(), &published)),
            "the site has 2 search index files and must have one, named `searchindex-<hash>.js`",
        );
        let directory = site(&[("searchindex-1.js", "window.search = {};")]);
        assert_eq!(
            message(validate_search_index(directory.path(), &published)),
            "`searchindex-1.js` holds no `doc_urls` list, so it does not have the form that the pinned mdBook writes",
        );
    }

    #[test]
    fn test_search_index_pages() {
        assert_eq!(
            search_index_pages("{\"doc_urls\":[\"index.html#a\", \"index.html#b\",\"nested/page.html\"],\"x\":[]}"),
            Some(BTreeSet::from(["index.html", "nested/page.html"])),
        );
        assert_eq!(search_index_pages("{\"doc_urls\":[]}"), Some(BTreeSet::new()));
        assert_eq!(search_index_pages("{\"urls\":[]}"), None);
        assert_eq!(search_index_pages("{\"doc_urls\":[\"index.html#a\""), None);
    }

    #[test]
    fn test_validate_revision() {
        let directory = site(&[
            ("index.html", &format!("<a href=\"{}/commit/{COMMIT}\"><code>{COMMIT}</code></a>", Repository::URL)),
            (
                "stale.html",
                &format!("<a href=\"{}/commit/{}\"></a><code>{COMMIT}</code>", Repository::URL, "f".repeat(40)),
            ),
        ]);
        let root = directory.path().join(SITE_PREFIX);
        validate_revision(&root.join("index.html"), COMMIT).unwrap();

        // The commit must be a link, and a link to another commit does not count.
        assert_eq!(
            message(validate_revision(&root.join("stale.html"), COMMIT)),
            "`stale.html` does not link to commit 0123456789abcdef0123456789abcdef01234567, which it documents",
        );
    }

    #[test]
    fn test_validate_links_repository() {
        let (_root, repository) = repository(&[("README.md", "readme")]);
        let blob = format!("{}/blob/main/missing.md", Repository::URL);
        let tree = format!("{}/tree/main/missing", Repository::URL);
        let edit = format!("{}/edit/main/missing.md", Repository::URL);

        let directory = site(&[("index.html", &format!("<a href=\"{blob}\"></a>"))]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &Publication::default()),
            Err(Error::Check { message })
                if message == format!("index.html: `{blob}` names a path that is not in this checkout"),
        ));

        let directory = site(&[("index.html", &format!("<a href=\"{tree}\"></a>"))]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &Publication::default()),
            Err(Error::Check { message })
                if message == format!("index.html: `{tree}` names a path that is not in this checkout"),
        ));

        let directory = site(&[("index.html", &format!("<a href=\"{edit}\"></a>"))]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &Publication::default()),
            Err(Error::Check { message })
                if message == format!("index.html: `{edit}` names a path that is not in this checkout"),
        ));
    }

    #[test]
    fn test_validate_placeholders() {
        let (_root, repository) = book("");
        let preview = Publication::load(&repository, false).unwrap();
        validate_placeholders(&preview, false).unwrap();
        assert_eq!(
            message(validate_placeholders(&preview, true)),
            "1 of 4 chapters are placeholders and must be written: later.md",
        );

        // A publication build leaves the placeholder out, and a book that must be complete still rejects it.
        let published = Publication::load(&repository, true).unwrap();
        validate_placeholders(&published, false).unwrap();
        assert_eq!(
            message(validate_placeholders(&published, true)),
            "1 of 4 chapters are placeholders and must be written: later.md",
        );
        validate_placeholders(&publication(&["index.md"], &[]), true).unwrap();
    }

    #[test]
    fn test_has_word() {
        assert!(has_word("2026-12-18 WARN (mdbook): something", "WARN"));
        assert!(has_word("[ERROR] failed", "ERROR"));
        assert!(!has_word("WARNING: something", "WARN"));
        assert!(!has_word("no_ERROR here", "ERROR"));
    }

    #[test]
    fn test_stylesheet_fonts() {
        let stylesheet = "src:url(fonts/KaTeX_AMS-Regular.woff2) format(\"woff2\"),url(fonts/KaTeX_AMS-Regular.woff) \
                          format(\"woff\");background:url(images/x.png)";
        assert_eq!(stylesheet_fonts(stylesheet), ["fonts/KaTeX_AMS-Regular.woff2"]);
    }

    #[test]
    fn test_widest_line() {
        assert_eq!(widest_line("ab\nabc\nxyz\na"), "abc");
    }

    #[test]
    fn test_closest_block() {
        let page = page(&[("rust", "x\ny"), ("rust", "a\nb\nc"), ("rust", "a\nb\nd")]);
        let candidates = page.blocks().iter().collect::<Vec<_>>();
        assert_eq!(closest_block(&candidates, "a\nb\nz").unwrap().text(), "a\nb\nc");
        assert!(closest_block(&[], "a").is_none());
    }

    #[test]
    fn test_split_url() {
        assert_eq!(split_url("https://example.com/a/b#c"), (Some("https"), true, "/a/b", "c"));
        assert_eq!(split_url("../training/xor.html#xla"), (None, false, "../training/xor.html", "xla"));
        assert_eq!(split_url("#example"), (None, false, "", "example"));
        assert_eq!(split_url("//cdn.example.com/x.js"), (None, true, "/x.js", ""));
        assert_eq!(split_url("mailto:someone@example.com"), (Some("mailto"), false, "someone@example.com", ""));
        assert_eq!(split_url("/ryft/index.html?search=a"), (None, false, "/ryft/index.html", ""));
        assert_eq!(split_url("page.html#a:b"), (None, false, "page.html", "a:b"));
    }
}
