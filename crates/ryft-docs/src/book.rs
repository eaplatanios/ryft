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
//!
//! With `--release` or `--release-preview`, the build makes the book of the release [`Edition`] under
//! `/ryft/v<version>/`, from the same chapters as a publication build. Its dependency entries name the released
//! versions, its API links lead to the docs.rs pages of those versions, and its `api/` holds only an entry page. The
//! book is then copied to `<work>/release/v<version>/` with a manifest and a chapter list, and packaged as a release
//! asset.
//!
//! With `--versions`, the development site also carries the released books that `docs/versions.toml` retains, each
//! under `/ryft/v<version>/`, with the manifest and index of the versions that the version selector reads (see the
//! `versions` module). The budget check then covers the whole assembled site.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::api::{DOCS_RS_URL, add_reference, add_release_reference, sha256};
use crate::html::{CodeBlock, Page};
use crate::inventory::{Check, Inventory, chapters, contains_lines, dedent, dedent_includes};
use crate::markdown::{PLACEHOLDER, columns, edition_text, publication_summary, rewrite_api_links};
use crate::process::{Measurement, directory_bytes, run, tail};
use crate::versions::{self, RELEASE_MANIFEST_FILE, ReleaseManifest, VERSIONS_INDEX_FILE, Versions, bundle_name};
use crate::{
    Edition, Error, Options, Release, Repository, copy_tree, files_under, first_difference, group_digits, normalize,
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

/// The directory under the work directory that holds the staged sources, the site and the output of a release build.
const RELEASE_DIRECTORY: &str = "release";

/// The file at the root of every book that lists the pages of its chapters, so that a program can tell whether a
/// chapter exists in that book.
const CHAPTERS_FILE: &str = "chapters.json";

/// The contents of [`CHAPTERS_FILE`].
#[derive(Serialize)]
struct ChapterList<'o> {
    /// The page of each published chapter, relative to the book root, in the order of `SUMMARY.md`.
    chapters: &'o [String],
}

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
        let (code, stdout, _) = run(&mut command, options.timeout(), None)?;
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
/// commit that it documents and a reader takes its contents for that commit. With `--release` or `--release-preview`,
/// this builds the release book of the publication's chapters, checks it and packages it.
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

        /// The released version, which only a release book names.
        #[serde(skip_serializing_if = "Option::is_none")]
        version: Option<&'o str>,

        /// The release tag, which only a release book names.
        #[serde(skip_serializing_if = "Option::is_none")]
        tag: Option<&'o str>,

        /// The path that the book is deployed at, with its slashes. The version selector reads it to tell which page
        /// of the book it is on.
        site_root: String,
    }

    let edition = options.edition(repository)?;
    let release = edition.as_release();
    let commit = edition.commit();
    let dirty = edition.dirty();
    if options.publish() && dirty && !options.allow_dirty() {
        return Err(Error::check(format!(
            "the working tree differs from commit {commit}, so a site built from it must not be published. Commit or \
             remove the changes that `git status` lists, or pass `--allow-dirty` to preview the publication build",
        )));
    }
    // A release book is published, so it leaves out what a publication build leaves out.
    let publication = Publication::load(repository, options.publish() || release.is_some())?;
    let versions = options.versions().map(Versions::load).transpose()?;
    let other_versions = versions.as_ref().is_some_and(|versions| !versions.is_empty());
    let mut measurements = Vec::new();
    let (site, inventory) = build_book(repository, options, &edition, &publication, other_versions, &mut measurements)?;
    let prefix = edition.site_root();
    let root = site.join(&prefix);
    let revision = Revision {
        commit,
        dirty,
        version: release.map(Release::version),
        tag: release.map(Release::tag),
        site_root: format!("/{prefix}/"),
    };
    write_json(&root.join(REVISION_FILE), &revision)?;
    let chapters = chapter_pages(&publication);
    write_json(&root.join(CHAPTERS_FILE), &ChapterList { chapters: &chapters })?;

    // The checks of the book alone run first, because the API reference can take minutes to build.
    validate_delivered_text(repository, &site, &edition, &inventory, &publication)?;
    validate_identifiers(&site, &prefix)?;
    validate_not_found_page(&site, &prefix)?;
    validate_search_index(&site, &prefix, &publication)?;
    validate_revision(&root.join("index.html"), commit)?;
    let mut budget = None;
    if let Some(release) = release {
        let reference = root.join("api");
        add_release_reference(repository, release, &reference)?;
        validate_revision(&reference.join("index.html"), commit)?;
        validate_release_text(&root)?;
    } else if options.api() {
        let reference = root.join("api");
        budget = Some(add_reference(repository, options, &reference, &mut measurements)?);
        validate_revision(&reference.join("index.html"), commit)?;
    }

    // The released books are inserted after the checks of the development book, which they would otherwise fail, and
    // before the budget check, which covers the whole site.
    let mut inserted = Vec::new();
    if let Some(versions) = &versions {
        inserted = versions::assemble(options, &root, &prefix, versions, commit, &chapters)?;
    }
    validate_links(repository, &site, &edition, &publication, options.docs_rs_directory(), &inserted)?;
    validate_placeholders(&publication, options.reject_placeholders())?;

    let (apparent, allocated) = directory_bytes(&site)?;
    if let Some(budget) = budget
        && apparent > budget
    {
        let retire = match versions.as_ref().and_then(Versions::oldest) {
            Some(oldest) => format!(
                ". Retire the oldest released book, version {oldest}, by removing its entry from the list of versions",
            ),
            None => String::new(),
        };
        return Err(Error::check(format!(
            "the site holds {} bytes, which exceeds `budget-bytes` in `docs/api.toml` ({}) by {} bytes{retire}",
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
    if let Some(release) = release {
        package_release(repository, options, release, &root, &publication)?;
    }
    options.write_report(&BookReport { commands: measurements, site_bytes: apparent, site_disk_bytes: allocated })?;
    Ok(site)
}

/// Copies the checked release book at `root`, with its chapter list, to `<work>/release/v<version>/` with a manifest,
/// and packages that directory as `ryft-guide-v<version>.tar.gz` with a checksum file beside it. Returns the directory.
///
/// The archive holds one directory named after the tag, so that the deployment can extract it under `/ryft/`. The
/// system `tar` writes it, as it writes the archive of the complete API reference.
fn package_release(
    repository: &Repository,
    options: &Options,
    release: &Release,
    root: &Path,
    publication: &Publication,
) -> Result<PathBuf, Error> {
    let directory = options.work_directory(repository)?.join(RELEASE_DIRECTORY);
    let output = directory.join(release.tag());
    remove_tree(&output)?;
    copy_tree(root, &output)?;
    let manifest = ReleaseManifest {
        version: release.version().to_string(),
        tag: release.tag().to_string(),
        commit: release.commit.clone(),
        dirty: release.dirty,
        preview: release.preview(),
        toolchain: repository.toolchain()?.to_string(),
        packages: release.packages().clone(),
        chapters: chapter_pages(publication),
    };
    write_json(&output.join(RELEASE_MANIFEST_FILE), &manifest)?;

    let name = bundle_name(release.tag());
    let archive = directory.join(&name);
    let mut command = Command::new("tar");
    command.arg("-czf").arg(&archive).arg("-C").arg(&directory).arg(release.tag());

    // The `tar` of macOS otherwise adds a file of extended attributes beside each entry.
    command.env("COPYFILE_DISABLE", "1");
    let (code, _, stderr) = run(&mut command, options.timeout(), None)?;
    if code != 0 {
        return Err(Error::check(format!("`tar` failed with exit code {code}:\n{}", tail(&stderr))));
    }
    let digest = sha256(&archive, options)?;
    let checksum = directory.join(format!("{name}.sha256"));
    std::fs::write(&checksum, format!("{digest}  {name}\n")).map_err(Error::io(&checksum))?;
    let bytes = std::fs::metadata(&archive).map_err(Error::io(&archive))?.len();
    println!(
        "  ok  release book at {}, packaged as {} ({} bytes, SHA-256 {digest})",
        output.display(),
        archive.display(),
        group_digits(bytes),
    );
    Ok(output)
}

/// Returns the page of each published chapter, relative to the book root, in the order of `SUMMARY.md`.
fn chapter_pages(publication: &Publication) -> Vec<String> {
    let page = |chapter: &String| Path::new(chapter).with_extension("html").to_string_lossy().replace('\\', "/");
    publication.published().iter().map(page).collect()
}

/// Returns the `book.toml` of a release book, which is deployed at `/<site_root>/` and offers no link that edits a
/// chapter on `main`, because the chapters of a release are those of its tag.
fn release_book_manifest(text: &str, site_root: &str) -> Result<String, Error> {
    let mut manifest: toml::Table =
        toml::from_str(text).map_err(|error| Error::check(format!("`docs/book.toml` is not valid TOML: {error}")))?;
    let Some(html) = manifest.get_mut("output").and_then(|output| output.get_mut("html")) else {
        return Err(Error::check("`docs/book.toml` has no `[output.html]` table"));
    };
    let Some(html) = html.as_table_mut() else {
        return Err(Error::check("`docs/book.toml` has an `output.html` that is not a table"));
    };
    html.insert("site-url".to_string(), toml::Value::String(format!("/{site_root}/")));
    html.remove("edit-url-template");
    Ok(toml::to_string(&manifest).unwrap())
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

/// Builds the chapters of `publication` from a staged copy into a clean destination, as the book of `edition`. Returns
/// the site root and the inventory. With `other_versions`, the entry page links to the index of the other versions.
///
/// A release book is staged and built under `<work>/release`, so that it leaves the development site in place.
fn build_book(
    repository: &Repository,
    options: &Options,
    edition: &Edition,
    publication: &Publication,
    other_versions: bool,
    measurements: &mut Vec<Measurement>,
) -> Result<(PathBuf, Inventory), Error> {
    let inventory = Inventory::load(repository)?;
    inventory.validate_includes(repository)?;
    inventory.validate_region_use(repository)?;
    validate_tools(options)?;
    let mut work = options.work_directory(repository)?;
    if edition.as_release().is_some() {
        work = work.join(RELEASE_DIRECTORY);
    }
    let stage = work.join("stage");
    let site = work.join(SITE_DIRECTORY);
    remove_tree(&stage)?;
    remove_tree(&site)?;
    let docs = repository.docs();
    let book_manifest = docs.join("book.toml");
    std::fs::create_dir_all(&stage).map_err(Error::io(&stage))?;
    std::fs::copy(&book_manifest, stage.join("book.toml")).map_err(Error::io(&book_manifest))?;
    if edition.as_release().is_some() {
        let path = stage.join("book.toml");
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        std::fs::write(&path, release_book_manifest(&text, &edition.site_root())?).map_err(Error::io(&path))?;
    }
    for name in ["src", "examples", "theme"] {
        if docs.join(name).is_dir() {
            copy_tree(&docs.join(name), &stage.join(name))?;
        }
    }

    // A region from inside a function is staged without the indentation of that function. Each chapter keeps the
    // prose of this edition, and a release book sends its API links to docs.rs.
    for chapter in chapters(repository)? {
        let path = stage.join("src").join(&chapter);
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        let location = format!("docs/src/{chapter}");
        let mut staged = edition_text(&dedent_includes(repository, &chapter, &text)?, edition.name(), &location)?;
        if let Some(release) = edition.as_release() {
            let depth = Path::new(&chapter).components().count() - 1;
            staged = rewrite_api_links(&staged, depth, &location, |library| release.docs_rs_prefix(library))?;
        }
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

    // The entry page names the commit that the site documents, and the other versions, in markup that needs no script.
    let entry = stage.join("src").join(ENTRY_CHAPTER);
    let mut text = std::fs::read_to_string(&entry).map_err(Error::io(&entry))?;
    text.push_str(&revision_notice(edition, other_versions));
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

    // The displayed dependency entries carry the revision or release being documented, so they are generated for each
    // build and never tracked.
    let generated = stage.join("generated");
    std::fs::create_dir_all(&generated).map_err(Error::io(&generated))?;
    for case in inventory.cases().iter().filter(|case| case.dependencies().is_some()) {
        let entries = inventory.displayed_dependency_entries(case, edition)?;
        let path = generated.join(format!("{}.toml", case.identifier()));
        std::fs::write(&path, entries).map_err(Error::io(&path))?;
    }

    let destination = site.join(edition.site_root());
    let tools = options.tools().join("bin");
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(tools).chain(std::env::split_paths(&path)))
        .map_err(|error| Error::check(format!("cannot extend `PATH` with the tools directory: {error}")))?;
    let mut command = Command::new(tool(options, "mdbook")?);
    command.arg("build").arg(&stage).arg("--dest-dir").arg(&destination).env("PATH", path);
    let (code, stdout, stderr) = run(&mut command, options.timeout(), Some((measurements, "mdbook build")))?;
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
/// so when the working tree differed from it. A release book also names its version and tag, and a preview says that
/// the tag may not exist yet. With `other_versions`, the development book links to the index of the released books,
/// which a reader without a script reaches only from here.
fn revision_notice(edition: &Edition, other_versions: bool) -> String {
    let commit = edition.commit();
    let changes = if edition.dirty() {
        " The working tree had uncommitted changes when this site was built, so the site can differ from that commit."
    } else {
        ""
    };
    let url = Repository::URL;
    let commit_link = format!("<a href=\"{url}/commit/{commit}\"><code>{commit}</code></a>");
    match edition.as_release() {
        None => {
            let versions = if other_versions {
                format!(" <a href=\"{VERSIONS_INDEX_FILE}\">Other versions</a> of this guide document the releases.")
            } else {
                String::new()
            };
            let notice = format!("This guide documents commit {commit_link} of Ryft.{changes}{versions}");
            format!("\n\n<p class=\"guide-revision\">{notice}</p>\n")
        }
        Some(release) => {
            let (version, tag) = (release.version(), release.tag());
            let preview = if release.preview() {
                " This is a preview built before the release, so the tag may not exist yet."
            } else {
                ""
            };
            format!(
                "\n\n<p class=\"guide-revision\">This guide documents Ryft {version}, released as tag \
                 <a href=\"{url}/tree/{tag}\"><code>{tag}</code></a> at commit {commit_link}.{preview}{changes}</p>\n",
            )
        }
    }
}

/// Compares the code that a reader can copy from the built HTML of the published chapters with the assembled programs
/// and manifests.
fn validate_delivered_text(
    repository: &Repository,
    site: &Path,
    edition: &Edition,
    inventory: &Inventory,
    publication: &Publication,
) -> Result<(), Error> {
    let root = site.join(edition.site_root());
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
                let entries = inventory.displayed_dependency_entries(case, edition)?;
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
///
/// A release book carries no rustdoc, so it must have no relative link into `api/` other than the entry page. Each of
/// its docs.rs links to a Ryft package must name the released version, and with `docs_rs`, the per-package output of
/// `check api --docs-rs`, it must lead to a page and fragment that exist there.
///
/// The directories of the `inserted` release books, named by tag, are skipped, because each book was checked when it
/// was built and its links leave the development book. Links into them, such as those of the index of versions, are
/// still resolved.
fn validate_links(
    repository: &Repository,
    site: &Path,
    edition: &Edition,
    publication: &Publication,
    docs_rs: Option<&Path>,
    inserted: &[String],
) -> Result<(), Error> {
    let prefix = edition.site_root();
    let root = site.join(&prefix);
    let api = root.join("api");
    let repository_prefix = format!("{}/", Repository::URL);
    let mut pages: HashMap<PathBuf, Page> = HashMap::new();
    let mut unverified = BTreeSet::new();
    let mut left_out = BTreeSet::new();
    let mut checked = 0;
    let mut docs_rs_links = 0;
    for path in files_under(&root, "html")? {
        let name = path.file_name().unwrap();
        if (path.starts_with(&api) && path != api.join("index.html"))
            || name == "print.html"
            || name == "toc.html"
            || inserted.iter().any(|tag| path.starts_with(root.join(tag)))
        {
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
                if let Some(release) = edition.as_release()
                    && validate_docs_rs_link(&relative, &link, release, docs_rs, &mut pages)?
                {
                    docs_rs_links += 1;
                }
                continue;
            }
            if scheme.is_some() || network_location {
                continue;
            }
            let target_path = percent_decode(link_path);
            let target = if let Some(absolute) = target_path.strip_prefix('/') {
                if !target_path.starts_with(&format!("/{prefix}/")) {
                    return Err(Error::check(format!(
                        "{relative}: absolute link `{link}` leaves the `/{prefix}/` prefix",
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
            if edition.as_release().is_some() && target.starts_with(&api) && target != api.join("index.html") {
                return Err(Error::check(format!(
                    "{relative}: `{link}` leads into `api/`, and a release book carries only the entry page of the API \
                     reference there. Link to the item with a relative `api/<crate>/` link, which the release build \
                     sends to docs.rs",
                )));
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
    if let Some(release) = edition.as_release() {
        match docs_rs {
            Some(directory) => println!(
                "  ok  {docs_rs_links} docs.rs links name the versions of {} and resolve in `{}`",
                release.tag(),
                directory.display(),
            ),
            None => println!(
                "  --  {docs_rs_links} docs.rs links name the versions of {}, and without `--docs-rs-dir` their pages \
                 and fragments are unverified",
                release.tag(),
            ),
        }
    }
    if !unverified.is_empty() {
        println!("  --  {} API links are unverified because the site has no `api/` directory:", unverified.len());
        for link in unverified {
            println!("        {link}");
        }
    }
    Ok(())
}

/// Checks the docs.rs link `link` of the page `relative` in a release book, and returns whether it leads to a page of a
/// publishable package of `release`. Links to other packages and to docs.rs itself are not checked.
///
/// A link to a package must name its released version, because `latest` follows the newest release and not the one
/// that the book documents. With `docs_rs`, which holds the rustdoc output of each package under its name as
/// `check api --docs-rs` writes it, the page that the link names after the version must exist there, and so must its
/// fragment. A link to the crate overview, `https://docs.rs/crate/<package>/<version>`, is checked for its version
/// only.
fn validate_docs_rs_link(
    relative: &str,
    link: &str,
    release: &Release,
    docs_rs: Option<&Path>,
    pages: &mut HashMap<PathBuf, Page>,
) -> Result<bool, Error> {
    let Some(rest) = link.strip_prefix(&format!("{DOCS_RS_URL}/")) else {
        return Ok(false);
    };
    let (rest, fragment) = rest.split_once('#').unwrap_or((rest, ""));
    let rest = rest.split_once('?').map_or(rest, |(path, _)| path);
    let (overview, rest) = match rest.strip_prefix("crate/") {
        Some(rest) => (true, rest),
        None => (false, rest),
    };
    let mut segments = rest.splitn(3, '/');
    let package = segments.next().unwrap_or_default();
    let Some(expected) = release.packages().get(package) else {
        return Ok(false);
    };
    let version = segments.next().unwrap_or_default();
    if version != expected {
        let named = if version.is_empty() { "no version".to_string() } else { format!("the version `{version}`") };
        return Err(Error::check(format!(
            "{relative}: `{link}` names {named} of `{package}`, which release {} has at {expected}",
            release.tag(),
        )));
    }
    let Some(directory) = docs_rs.filter(|_| !overview) else {
        return Ok(true);
    };
    let path = percent_decode(segments.next().unwrap_or_default());
    let mut target = normalize(&directory.join(package).join(&path));
    if path.is_empty() || path.ends_with('/') || target.is_dir() {
        target = target.join("index.html");
    }
    if !target.is_file() {
        return Err(Error::check(format!(
            "{relative}: `{link}` leads to `{}`, which the docs.rs-style build of `{package}` did not write",
            target.strip_prefix(directory).unwrap_or(&target).display(),
        )));
    }
    let fragment = percent_decode(fragment);
    if !fragment.is_empty() && !parse_cached(pages, &target)?.identifiers().contains(&fragment) {
        return Err(Error::check(format!(
            "{relative}: `{link}` names the fragment `#{fragment}`, which `{}` does not define in the docs.rs-style \
             build of `{package}`",
            target.strip_prefix(directory).unwrap_or(&target).display(),
        )));
    }
    Ok(true)
}

/// Requires that no code block of a release book at `root` pins a Ryft crate to a Git revision, because a reader of a
/// release must install the released packages.
fn validate_release_text(root: &Path) -> Result<(), Error> {
    let git = format!("git = \"{}\"", Repository::URL);
    for path in files_under(root, "html")? {
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        let page = Page::parse(&text);
        let pinned = page.blocks().iter().find(|block| {
            block.text().contains(&git) || block.text().lines().any(|line| line.trim_start().starts_with("rev = \""))
        });
        if let Some(block) = pinned {
            return Err(Error::check(format!(
                "{}: a code block of the release book pins Ryft to a Git revision, and a release book must name the \
                 released versions:\n{}",
                path.strip_prefix(root).unwrap_or(&path).display(),
                block.text(),
            )));
        }
    }
    println!("  ok  no code block of the release book pins Ryft to a Git revision");
    Ok(())
}

/// Requires that no page except `print.html`, which joins every chapter, gives one `id` to two elements. A fragment
/// reaches only the first of them, so a second heading of the same name would have no working link.
///
/// The pages of the API reference are rustdoc's, so they are not read. `prefix` is the path of the book in `site`.
fn validate_identifiers(site: &Path, prefix: &str) -> Result<(), Error> {
    let root = site.join(prefix);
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
/// `prefix` is the path of the book in `site`, which is also the path that it is deployed at.
fn validate_not_found_page(site: &Path, prefix: &str) -> Result<(), Error> {
    let path = site.join(prefix).join("404.html");
    if !path.is_file() {
        return Err(Error::check("mdBook did not produce `404.html`, which Pages serves for a missing path"));
    }
    let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
    let expected = format!("/{prefix}/");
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

/// Requires that the search index lists every published chapter and no chapter that `publication` leaves out. `prefix`
/// is the path of the book in `site`.
fn validate_search_index(site: &Path, prefix: &str, publication: &Publication) -> Result<(), Error> {
    let root = site.join(prefix);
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
    use crate::tests::{COMMIT, options, release};

    use super::*;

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

    /// Returns the development edition of [`COMMIT`] with a clean tree.
    fn development() -> Edition {
        Edition::Development { commit: COMMIT.to_string(), dirty: false }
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
            revision_notice(&development(), false),
            "\n\n<p class=\"guide-revision\">This guide documents commit \
             <a href=\"https://github.com/eaplatanios/ryft/commit/0123456789abcdef0123456789abcdef01234567\">\
             <code>0123456789abcdef0123456789abcdef01234567</code></a> of Ryft.</p>\n",
        );
        let dirty = Edition::Development { commit: COMMIT.to_string(), dirty: true };
        assert!(revision_notice(&dirty, false).ends_with(
            "</a> of Ryft. The working tree had uncommitted changes when this site was built, so the site can differ \
             from that commit.</p>\n",
        ));

        // A release names its version and tag, and a preview says that the tag may not exist yet.
        assert_eq!(
            revision_notice(&Edition::Release(release(false)), false),
            "\n\n<p class=\"guide-revision\">This guide documents Ryft 0.0.4, released as tag \
             <a href=\"https://github.com/eaplatanios/ryft/tree/v0.0.4\"><code>v0.0.4</code></a> at commit \
             <a href=\"https://github.com/eaplatanios/ryft/commit/0123456789abcdef0123456789abcdef01234567\">\
             <code>0123456789abcdef0123456789abcdef01234567</code></a>.</p>\n",
        );
        assert!(
            revision_notice(&Edition::Release(release(true)), false)
                .ends_with("</a>. This is a preview built before the release, so the tag may not exist yet.</p>\n",)
        );

        // The development book links to the index of the other versions when the site retains any. A release book
        // cannot know the later versions, so it leaves that to the version selector.
        assert!(revision_notice(&development(), true).ends_with(
            "</a> of Ryft. <a href=\"versions.html\">Other versions</a> of this guide document the releases.</p>\n",
        ));
        assert_eq!(
            revision_notice(&Edition::Release(release(false)), true),
            revision_notice(&Edition::Release(release(false)), false),
        );
    }

    #[test]
    fn test_release_book_manifest() {
        let manifest = "[book]\ntitle = \"Ryft\"\n\n[output.html]\nsite-url = \"/ryft/\"\n\
                        edit-url-template = \"https://github.com/eaplatanios/ryft/edit/main/docs/{path}\"\n\
                        additional-js = [\"theme/guide.js\"]\n\n[output.html.playground]\nrunnable = false\n";
        let release = toml::from_str::<toml::Table>(&release_book_manifest(manifest, "ryft/v0.0.4").unwrap()).unwrap();
        let html = &release["output"]["html"];
        assert_eq!(html["site-url"].as_str(), Some("/ryft/v0.0.4/"));
        assert!(html.get("edit-url-template").is_none());
        assert_eq!(html["additional-js"][0].as_str(), Some("theme/guide.js"));
        assert_eq!(html["playground"]["runnable"].as_bool(), Some(false));
        assert_eq!(release["book"]["title"].as_str(), Some("Ryft"));

        assert_eq!(
            message(release_book_manifest("[book]\n", "ryft/v0.0.4")),
            "`docs/book.toml` has no `[output.html]` table",
        );
        assert!(message(release_book_manifest("[book", "ryft/v0.0.4")).starts_with("`docs/book.toml` is not valid"));
    }

    #[test]
    fn test_chapter_pages() {
        assert_eq!(
            chapter_pages(&publication(&["index.md", "getting-started/installation.md"], &[("later.md", "")])),
            ["index.html", "getting-started/installation.html"],
        );
    }

    #[test]
    fn test_package_release() {
        let (_root, repository) = repository(&[("rust-toolchain.toml", "[toolchain]\nchannel = \"1.2.3\"\n")]);
        let work = tempfile::tempdir().unwrap();
        let options = options(&["build", "--release-preview", "--work-dir", work.path().to_str().unwrap()]);
        let chapters = "{\n  \"chapters\": [\n    \"index.html\",\n    \"getting-started/installation.html\"\n  ]\n}\n";
        let directory = site(&[
            ("index.html", "<h1>Ryft</h1>"),
            ("getting-started/installation.html", ""),
            ("chapters.json", chapters),
        ]);
        let release = release(true);
        let root = directory.path().join("ryft");
        let published = publication(&["index.md", "getting-started/installation.md"], &[]);
        let output = package_release(&repository, &options, &release, &root, &published).unwrap();
        let base = work.path().canonicalize().unwrap().join("release");
        assert_eq!(output, base.join("v0.0.4"));
        assert_eq!(std::fs::read_to_string(output.join("index.html")).unwrap(), "<h1>Ryft</h1>");
        assert_eq!(std::fs::read_to_string(output.join("chapters.json")).unwrap(), chapters);
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(output.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(
            manifest,
            serde_json::json!({
                "version": "0.0.4",
                "tag": "v0.0.4",
                "commit": COMMIT,
                "dirty": false,
                "preview": true,
                "toolchain": "1.2.3",
                "packages": { "ryft": "0.0.4", "ryft-optimizers": "0.0.2" },
                "chapters": ["index.html", "getting-started/installation.html"],
            }),
        );

        // The archive holds the book under the tag, and the checksum file names it.
        let archive = base.join("ryft-guide-v0.0.4.tar.gz");
        let file = std::fs::File::open(&archive).unwrap();
        let mut entries = tar::Archive::new(flate2::read::GzDecoder::new(file))
            .entries()
            .unwrap()
            .map(|entry| entry.unwrap().path().unwrap().to_string_lossy().trim_end_matches('/').to_string())
            .collect::<Vec<_>>();
        entries.sort();
        assert_eq!(
            entries,
            [
                "v0.0.4",
                "v0.0.4/chapters.json",
                "v0.0.4/getting-started",
                "v0.0.4/getting-started/installation.html",
                "v0.0.4/index.html",
                "v0.0.4/manifest.json",
            ],
        );
        assert_eq!(
            std::fs::read_to_string(base.join("ryft-guide-v0.0.4.tar.gz.sha256")).unwrap(),
            format!("{}  ryft-guide-v0.0.4.tar.gz\n", sha256(&archive, &options).unwrap()),
        );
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
        validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]).unwrap();
    }

    #[test]
    fn test_validate_links_broken() {
        let (_root, repository) = repository(&[("README.md", "readme")]);

        let directory = site(&[("index.html", "<a href=\"/other/page.html\"></a>")]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]),
            Err(Error::Check { message })
                if message == "index.html: absolute link `/other/page.html` leaves the `/ryft/` prefix",
        ));

        let directory = site(&[("index.html", "<a href=\"missing.html\"></a>")]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]),
            Err(Error::Check { message })
                if message == "index.html: `missing.html` resolves to `ryft/missing.html`, which does not exist",
        ));

        let directory = site(&[("index.html", "<a href=\"page.html#absent\"></a>"), ("page.html", "")]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]),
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
            validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]),
            Err(Error::Check { message }) if message == expected,
        ));
    }

    #[test]
    fn test_validate_links_image() {
        let (_root, repository) = repository(&[("README.md", "readme")]);
        let directory =
            site(&[("index.html", "<img src=\"images/mesh.svg\" alt=\"A mesh\">"), ("images/mesh.svg", "")]);
        validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]).unwrap();

        // An image that does not resolve fails like a link.
        let directory = site(&[("nested/page.html", "<img src=\"../images/mesh.svg\" alt=\"A mesh\">")]);
        assert_eq!(
            message(validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[])),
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
            message(validate_links(&repository, directory.path(), &development(), &left_out, None, &[])),
            "published pages link to chapters that this build leaves out. Write the chapter, remove the link, or \
             withhold the linking chapter in `docs/publication.toml`:\n  \
             index.html: `later.html` leads to `later.md`, which is left out because it is a placeholder\n  \
             nested/page.html: `../later.html` leads to `later.md`, which is left out because it is a placeholder\n  \
             nested/page.html: `held.html#section` leads to `nested/held.md`, which is left out because it awaits a \
             review",
        );

        // A build that publishes every chapter reports the first missing target as it always did.
        assert_eq!(
            message(validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[])),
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
        validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]).unwrap();

        let directory = site(&[("api/index.html", "<a href=\"ryft_mlir/index.html\"></a>")]);
        assert_eq!(
            message(validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[])),
            "api/index.html: `ryft_mlir/index.html` resolves to `ryft/api/ryft_mlir/index.html`, which does not exist",
        );
    }

    #[test]
    fn test_validate_links_inserted() {
        // An inserted release book links outside the development book and is skipped, but links into it resolve.
        let (_root, repository) = repository(&[("README.md", "readme")]);
        let pages = [
            ("index.html", "<a href=\"versions.html\"></a>"),
            ("versions.html", "<tr id=\"v0.0.4\"><td><a href=\"v0.0.4/index.html\"></a></td></tr>"),
            ("v0.0.4/index.html", "<a href=\"/ryft/elsewhere.html\"></a><a href=\"missing.html\"></a>"),
        ];
        let directory = site(&pages);
        let inserted = ["v0.0.4".to_string()];
        validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &inserted)
            .unwrap();
        assert_eq!(
            message(validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[])),
            "v0.0.4/index.html: `/ryft/elsewhere.html` resolves to `ryft/elsewhere.html`, which does not exist",
        );
        std::fs::remove_file(directory.path().join("ryft/v0.0.4/index.html")).unwrap();
        assert_eq!(
            message(validate_links(
                &repository,
                directory.path(),
                &development(),
                &Publication::default(),
                None,
                &inserted
            )),
            "versions.html: `v0.0.4/index.html` resolves to `ryft/v0.0.4/index.html`, which does not exist",
        );
    }

    #[test]
    fn test_validate_links_release() {
        // A release book is deployed under its tag, links to docs.rs at the released versions and keeps only the entry
        // page of the API reference.
        let (_root, repository) = repository(&[("README.md", "readme")]);
        let edition = Edition::Release(release(true));
        let directory = site(&[
            (
                "v0.0.4/index.html",
                "<a href=\"/ryft/v0.0.4/api/\"></a>\
                 <a href=\"https://docs.rs/ryft/0.0.4/ryft/index.html\"></a>\
                 <a href=\"https://docs.rs/about/metadata\"></a>\
                 <a href=\"https://docs.rs/serde/latest/serde/\"></a>",
            ),
            ("v0.0.4/api/index.html", "<a href=\"../index.html\"></a>"),
        ]);
        validate_links(&repository, directory.path(), &edition, &Publication::default(), None, &[]).unwrap();

        let directory = site(&[("v0.0.4/index.html", "<a href=\"/ryft/index.html\"></a>")]);
        assert_eq!(
            message(validate_links(&repository, directory.path(), &edition, &Publication::default(), None, &[])),
            "index.html: absolute link `/ryft/index.html` leaves the `/ryft/v0.0.4/` prefix",
        );
        let directory = site(&[
            ("v0.0.4/guide/page.html", "<a href=\"../api/ryft/index.html\"></a>"),
            ("v0.0.4/api/index.html", ""),
        ]);
        assert_eq!(
            message(validate_links(&repository, directory.path(), &edition, &Publication::default(), None, &[])),
            "guide/page.html: `../api/ryft/index.html` leads into `api/`, and a release book carries only the entry \
             page of the API reference there. Link to the item with a relative `api/<crate>/` link, which the release \
             build sends to docs.rs",
        );
        let directory = site(&[("v0.0.4/index.html", "<a href=\"https://docs.rs/ryft/latest/ryft/\"></a>")]);
        assert_eq!(
            message(validate_links(&repository, directory.path(), &edition, &Publication::default(), None, &[])),
            "index.html: `https://docs.rs/ryft/latest/ryft/` names the version `latest` of `ryft`, which release \
             v0.0.4 has at 0.0.4",
        );
    }

    #[test]
    fn test_validate_docs_rs_link() {
        let release = release(false);
        let docs_rs = tempfile::tempdir().unwrap();
        let page = docs_rs.path().join("ryft-optimizers").join("ryft_optimizers").join("struct.Adam.html");
        std::fs::create_dir_all(page.parent().unwrap()).unwrap();
        std::fs::write(&page, "<h2 id=\"method.new\"></h2>").unwrap();
        std::fs::write(page.parent().unwrap().join("index.html"), "").unwrap();
        let mut pages = HashMap::new();
        let mut check = |link: &str, directory: Option<&Path>| {
            validate_docs_rs_link("a.html", link, &release, directory, &mut pages)
        };
        let directory = Some(docs_rs.path());
        let adam = "https://docs.rs/ryft-optimizers/0.0.2/ryft_optimizers/struct.Adam.html";
        assert!(check(&format!("{adam}#method.new"), directory).unwrap());
        assert!(check("https://docs.rs/ryft-optimizers/0.0.2/ryft_optimizers/", directory).unwrap());
        assert!(check("https://docs.rs/crate/ryft/0.0.4", directory).unwrap());
        assert!(!check("https://docs.rs/about/metadata", directory).unwrap());
        assert!(!check("https://docs.rs/serde/latest/serde/", directory).unwrap());
        assert!(!check("https://example.com/ryft/0.0.4", directory).unwrap());

        // Without the build output only the version is checked.
        assert!(check("https://docs.rs/ryft/0.0.4/ryft/missing.html#gone", None).unwrap());

        assert_eq!(
            message(check("https://docs.rs/ryft-optimizers", None)),
            "a.html: `https://docs.rs/ryft-optimizers` names no version of `ryft-optimizers`, which release v0.0.4 \
             has at 0.0.2",
        );
        assert_eq!(
            message(check("https://docs.rs/crate/ryft/0.0.3", None)),
            "a.html: `https://docs.rs/crate/ryft/0.0.3` names the version `0.0.3` of `ryft`, which release v0.0.4 has \
             at 0.0.4",
        );
        assert_eq!(
            message(check("https://docs.rs/ryft-optimizers/0.0.2/ryft_optimizers/struct.Sgd.html", directory)),
            "a.html: `https://docs.rs/ryft-optimizers/0.0.2/ryft_optimizers/struct.Sgd.html` leads to \
             `ryft-optimizers/ryft_optimizers/struct.Sgd.html`, which the docs.rs-style build of `ryft-optimizers` did \
             not write",
        );
        assert_eq!(
            message(check(&format!("{adam}#method.old"), directory)),
            format!(
                "a.html: `{adam}#method.old` names the fragment `#method.old`, which \
                 `ryft-optimizers/ryft_optimizers/struct.Adam.html` does not define in the docs.rs-style build of \
                 `ryft-optimizers`",
            ),
        );
    }

    #[test]
    fn test_validate_release_text() {
        let directory = site(&[(
            "index.html",
            "<pre><code class=\"language-toml\">[dependencies.ryft]\nversion = \"0.0.4\"</code></pre>\
             <p>git = \"https://github.com/eaplatanios/ryft\" in prose</p>",
        )]);
        validate_release_text(&directory.path().join(SITE_PREFIX)).unwrap();

        let directory = site(&[(
            "nested/page.html",
            "<pre><code class=\"language-toml\">[dependencies.ryft]\n\
             git = &quot;https://github.com/eaplatanios/ryft&quot;\nrev = &quot;0123&quot;</code></pre>",
        )]);
        assert_eq!(
            message(validate_release_text(&directory.path().join(SITE_PREFIX))),
            "nested/page.html: a code block of the release book pins Ryft to a Git revision, and a release book must \
             name the released versions:\n[dependencies.ryft]\ngit = \"https://github.com/eaplatanios/ryft\"\n\
             rev = \"0123\"",
        );
    }

    #[test]
    fn test_validate_identifiers() {
        let directory = site(&[
            ("index.html", "<h2 id=\"setup\"></h2><h2 id=\"use\"></h2>"),
            ("print.html", "<h2 id=\"setup\"></h2><h2 id=\"setup\"></h2>"),
            ("api/ryft/index.html", "<h2 id=\"setup\"></h2><h2 id=\"setup\"></h2>"),
        ]);
        validate_identifiers(directory.path(), SITE_PREFIX).unwrap();

        let directory = site(&[
            ("index.html", "<h2 id=\"setup\"></h2><h2 id=\"setup\"></h2>"),
            ("nested/page.html", "<h2 id=\"a\"></h2><h3 id=\"b\"></h3><h2 id=\"b\"></h2><h2 id=\"a\"></h2>"),
        ]);
        assert_eq!(
            message(validate_identifiers(directory.path(), SITE_PREFIX)),
            "pages repeat element identifiers, so give the headings different names:\n  \
             index.html: more than one element has the `id` `setup`\n  \
             nested/page.html: more than one element has the `id` `b`, `a`",
        );
    }

    #[test]
    fn test_validate_not_found_page_release() {
        let directory = site(&[("v0.0.4/404.html", "<head><base href=\"/ryft/v0.0.4/\"></head>")]);
        validate_not_found_page(directory.path(), "ryft/v0.0.4").unwrap();
        let directory = site(&[("v0.0.4/404.html", "<head><base href=\"/ryft/\"></head>")]);
        assert_eq!(
            message(validate_not_found_page(directory.path(), "ryft/v0.0.4")),
            "`404.html` has the base `/ryft/` and the site is deployed at `/ryft/v0.0.4/`, so set `site-url` in \
             `docs/book.toml`",
        );
    }

    #[test]
    fn test_validate_not_found_page() {
        validate_not_found_page(site(&[("404.html", "<head><base href=\"/ryft/\"></head>")]).path(), SITE_PREFIX)
            .unwrap();
        assert_eq!(
            message(validate_not_found_page(site(&[("index.html", "")]).path(), SITE_PREFIX)),
            "mdBook did not produce `404.html`, which Pages serves for a missing path",
        );
        assert_eq!(
            message(validate_not_found_page(
                site(&[("404.html", "<head><base href=\"/\"></head>")]).path(),
                SITE_PREFIX
            )),
            "`404.html` has the base `/` and the site is deployed at `/ryft/`, so set `site-url` in `docs/book.toml`",
        );
        assert_eq!(
            message(validate_not_found_page(site(&[("404.html", "<head></head>")]).path(), SITE_PREFIX)),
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
        validate_search_index(directory.path(), SITE_PREFIX, &published).unwrap();

        // A published chapter that the index does not list, and a listed chapter that is left out.
        let wider = publication(&["index.md", "nested/page.md", "nested/other.md", "next.md"], &[]);
        assert_eq!(
            message(validate_search_index(directory.path(), SITE_PREFIX, &wider)),
            "the search index does not list `nested/other.md`, `next.md`",
        );
        let narrower = publication(&["index.md"], &[("nested/page.md", "it awaits a review")]);
        assert_eq!(
            message(validate_search_index(directory.path(), SITE_PREFIX, &narrower)),
            "the search index lists `nested/page.md`, which this build leaves out",
        );

        // No index, two indexes and an index of another form.
        assert_eq!(
            message(validate_search_index(site(&[("index.html", "")]).path(), SITE_PREFIX, &published)),
            "the site has 0 search index files and must have one, named `searchindex-<hash>.js`",
        );
        let directory = site(&[("searchindex-1.js", index), ("searchindex-2.js", index)]);
        assert_eq!(
            message(validate_search_index(directory.path(), SITE_PREFIX, &published)),
            "the site has 2 search index files and must have one, named `searchindex-<hash>.js`",
        );
        let directory = site(&[("searchindex-1.js", "window.search = {};")]);
        assert_eq!(
            message(validate_search_index(directory.path(), SITE_PREFIX, &published)),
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
            validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]),
            Err(Error::Check { message })
                if message == format!("index.html: `{blob}` names a path that is not in this checkout"),
        ));

        let directory = site(&[("index.html", &format!("<a href=\"{tree}\"></a>"))]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]),
            Err(Error::Check { message })
                if message == format!("index.html: `{tree}` names a path that is not in this checkout"),
        ));

        let directory = site(&[("index.html", &format!("<a href=\"{edit}\"></a>"))]);
        assert!(matches!(
            validate_links(&repository, directory.path(), &development(), &Publication::default(), None, &[]),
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
