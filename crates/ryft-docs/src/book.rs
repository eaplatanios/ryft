//! Building the book and checking what it delivers, and the `build` and `tools` commands.
//!
//! The book is built from a staged copy of `docs/` into a clean destination under the deployed `/ryft/` prefix. The
//! checks then read the rendered HTML back, because that is what a reader copies. mdBook renders a missing region as an
//! empty block and still succeeds, so a successful `mdbook build` alone establishes little. With `--api`, the build
//! also adds the rustdoc of a few host-only crates under `api/`, so that the link check can resolve the guide's API
//! links.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::html::{CodeBlock, Page};
use crate::inventory::{Case, Check, Inventory, chapters, contains_lines};
use crate::markdown::{PLACEHOLDER, columns};
use crate::process::{COMMAND_TIMEOUT, Measurement, directory_bytes, run, tail};
use crate::{
    Error, Options, Repository, copy_tree, files_under, first_difference, group_digits, normalize,
    normalize_line_endings, percent_decode, remove_tree,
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

/// The packages of the host-only rustdoc subset that `build --api` adds to the site.
const SUBSET_PACKAGES: [&str; 5] = ["ryft", "ryft-core", "ryft-kernels", "ryft-macros", "ryft-optimizers"];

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

/// Builds the book, optionally with the host-only API subset, checks what it delivers and returns the site root.
pub(crate) fn build(repository: &Repository, options: &Options) -> Result<PathBuf, Error> {
    /// The `--report` contents of `build`.
    #[derive(Serialize)]
    struct BookReport {
        commands: Vec<Measurement>,
        site_bytes: u64,
        site_disk_bytes: u64,
    }

    let mut measurements = Vec::new();
    let (site, inventory) = build_book(repository, options, &mut measurements)?;
    if options.api() {
        build_subset(repository, options, &site, &mut measurements)?;
    }

    validate_delivered_text(repository, &site, &inventory)?;
    validate_links(repository, &site)?;
    validate_placeholders(repository, options.reject_placeholders())?;

    let (apparent, allocated) = directory_bytes(&site)?;
    println!(
        "  ok  site at {} ({} bytes in files, {} bytes on disk)",
        site.join(SITE_PREFIX).display(),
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

/// Builds the book from a staged copy into a clean destination. Returns the site root and the inventory.
fn build_book(
    repository: &Repository,
    options: &Options,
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
        let entries = displayed_dependencies(repository, &inventory, case)?;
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

// TODO(eaplatanios): Copy the Pages artifact of `check api` into the site instead, once the site is deployed.
/// Builds rustdoc for the host-only crates under `api/` of the site.
///
/// This is a prototype of the layout, not the Pages profile. It lets the link check resolve the guide's API links.
fn build_subset(
    repository: &Repository,
    options: &Options,
    site: &Path,
    measurements: &mut Vec<Measurement>,
) -> Result<(), Error> {
    let target = options.work_directory(repository)?.join("target").join("api");
    let mut command = Command::new("cargo");
    command.args(["doc", "--locked", "--lib", "--no-deps", "--no-default-features"]);
    for package in SUBSET_PACKAGES {
        command.args(["-p", package]);
    }
    command
        .current_dir(repository.root())
        .env("CARGO_TARGET_DIR", &target)
        .env("RUSTDOCFLAGS", "-D rustdoc::broken_intra_doc_links");
    repository.apply_toolchain(&mut command)?;
    let (code, _, stderr) = run(&mut command, options.timeout(), Some((measurements, "cargo doc")))?;
    if code != 0 {
        return Err(Error::check(format!("`cargo doc` failed with exit code {code}:\n{}", tail(&stderr))));
    }
    let destination = site.join(SITE_PREFIX).join("api");
    remove_tree(&destination)?;
    copy_tree(&target.join("doc"), &destination)
}

/// Returns the dependency entries that the guide shows for `case`. Every Ryft crate is pinned to the same full
/// revision.
fn displayed_dependencies(repository: &Repository, inventory: &Inventory, case: &Case) -> Result<String, Error> {
    let revision = repository.revision()?;
    inventory.dependency_entries(case, |_| {
        Ok(vec![format!("git = \"{}\"", Repository::URL), format!("rev = \"{revision}\"")])
    })
}

/// Compares the code that a reader can copy from the built HTML with the assembled programs and manifests.
fn validate_delivered_text(repository: &Repository, site: &Path, inventory: &Inventory) -> Result<(), Error> {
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
    for chapter in chapters(repository)? {
        let path = root.join(Path::new(&chapter).with_extension("html"));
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
        validate_page_blocks(&chapter, &page, &programs, &outputs)?;

        let mut backends = BTreeSet::new();
        for case in inventory.cases() {
            if case.shown_in().contains(&chapter) {
                backends.insert(case.backend());
                validate_block(&chapter, &page, case.identifier(), "complete program", case.program(), "rust", false)?;
                let entries = displayed_dependencies(repository, inventory, case)?;
                validate_block(&chapter, &page, case.identifier(), "dependency entries", &entries, "toml", true)?;
            } else if case.excerpted_in().contains(&chapter) {
                validate_block(&chapter, &page, case.identifier(), "excerpt", case.excerpt(), "rust", false)?;
            } else {
                continue;
            }
            if let Some(output) = expected_outputs.get(case.identifier()) {
                validate_block(&chapter, &page, case.identifier(), "expected output", output, "text", true)?;
            }
        }
        validate_backend_tabs(&chapter, &page, &backends)?;
    }
    let delivered = inventory.cases().iter().filter(|case| case.shown_in().len() + case.excerpted_in().len() > 0);
    let shown = delivered.clone().flat_map(|case| case.shown_in().iter().chain(case.excerpted_in()));
    let shown = shown.collect::<BTreeSet<_>>();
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
/// `blob`, `tree` and `edit` link against this checkout.
fn validate_links(repository: &Repository, site: &Path) -> Result<(), Error> {
    let root = site.join(SITE_PREFIX);
    let api = root.join("api");
    let repository_prefix = format!("{}/", Repository::URL);
    let mut pages: HashMap<PathBuf, Page> = HashMap::new();
    let mut unverified = BTreeSet::new();
    let mut checked = 0;
    for path in files_under(&root, "html")? {
        let name = path.file_name().unwrap();
        if path.starts_with(&api) || name == "print.html" || name == "toc.html" {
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
    println!("  ok  {checked} local links resolve");
    if !unverified.is_empty() {
        println!("  --  {} API links are unverified because the site has no `api/` directory:", unverified.len());
        for link in unverified {
            println!("        {link}");
        }
    }
    Ok(())
}

/// Reports the planned chapters that are not written yet, and fails on them when `reject` is set because the site is to
/// be published.
fn validate_placeholders(repository: &Repository, reject: bool) -> Result<(), Error> {
    let listed = chapters(repository)?;
    let mut unwritten = Vec::new();
    for chapter in &listed {
        let path = repository.sources().join(chapter);
        if std::fs::read_to_string(&path).map_err(Error::io(&path))?.contains(PLACEHOLDER) {
            unwritten.push(chapter.as_str());
        }
    }
    if unwritten.is_empty() {
        return Ok(());
    }
    if reject {
        return Err(Error::check(format!(
            "{} of {} chapters are placeholders and must not be published: {}",
            unwritten.len(),
            listed.len(),
            unwritten.join(", "),
        )));
    }
    println!("  --  {} of {} chapters are placeholders", unwritten.len(), listed.len());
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

    use crate::inventory::tests::repository;

    use super::*;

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
        validate_links(&repository, directory.path()).unwrap();
    }

    #[test]
    fn test_validate_links_broken() {
        let (_root, repository) = repository(&[("README.md", "readme")]);

        let directory = site(&[("index.html", "<a href=\"/other/page.html\"></a>")]);
        assert!(matches!(
            validate_links(&repository, directory.path()),
            Err(Error::Check { message })
                if message == "index.html: absolute link `/other/page.html` leaves the `/ryft/` prefix",
        ));

        let directory = site(&[("index.html", "<a href=\"missing.html\"></a>")]);
        assert!(matches!(
            validate_links(&repository, directory.path()),
            Err(Error::Check { message })
                if message == "index.html: `missing.html` resolves to `ryft/missing.html`, which does not exist",
        ));

        let directory = site(&[("index.html", "<a href=\"page.html#absent\"></a>"), ("page.html", "")]);
        assert!(matches!(
            validate_links(&repository, directory.path()),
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
            validate_links(&repository, directory.path()),
            Err(Error::Check { message }) if message == expected,
        ));
    }

    #[test]
    fn test_validate_links_repository() {
        let (_root, repository) = repository(&[("README.md", "readme")]);
        let blob = format!("{}/blob/main/missing.md", Repository::URL);
        let tree = format!("{}/tree/main/missing", Repository::URL);
        let edit = format!("{}/edit/main/missing.md", Repository::URL);

        let directory = site(&[("index.html", &format!("<a href=\"{blob}\"></a>"))]);
        assert!(matches!(
            validate_links(&repository, directory.path()),
            Err(Error::Check { message })
                if message == format!("index.html: `{blob}` names a path that is not in this checkout"),
        ));

        let directory = site(&[("index.html", &format!("<a href=\"{tree}\"></a>"))]);
        assert!(matches!(
            validate_links(&repository, directory.path()),
            Err(Error::Check { message })
                if message == format!("index.html: `{tree}` names a path that is not in this checkout"),
        ));

        let directory = site(&[("index.html", &format!("<a href=\"{edit}\"></a>"))]);
        assert!(matches!(
            validate_links(&repository, directory.path()),
            Err(Error::Check { message })
                if message == format!("index.html: `{edit}` names a path that is not in this checkout"),
        ));
    }

    #[test]
    fn test_validate_placeholders() {
        let unwritten = format!("# Later\n\n{PLACEHOLDER}\n");
        let (_root, repository) = repository(&[
            ("docs/src/SUMMARY.md", "- [Intro](intro.md)\n- [Later](later.md)\n"),
            ("docs/src/intro.md", "# Intro\n\nWritten.\n"),
            ("docs/src/later.md", &unwritten),
        ]);
        validate_placeholders(&repository, false).unwrap();
        assert!(matches!(
            validate_placeholders(&repository, true),
            Err(Error::Check { message })
                if message == "1 of 2 chapters are placeholders and must not be published: later.md",
        ));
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
