//! Building the book and checking what it delivers, and the `build` and `tools` commands.
//!
//! The book is built from a staged copy of `docs/` into a clean destination under the deployed `/ryft/` prefix. The
//! checks then read the rendered HTML back, because that is what a reader copies. mdBook renders a missing region as an
//! empty block and still succeeds, so a successful `mdbook build` alone establishes little.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde::Serialize;

use crate::html::{CodeBlock, Page};
use crate::inventory::{Case, Check, Inventory, chapters, contains_lines};
use crate::markdown::{PLACEHOLDER, columns};
use crate::process::{Measurement, directory_bytes, run};
use crate::{Error, Options, Repository, copy_tree, normalize, percent_decode, remove_tree};

/// The pinned versions of the book tools. `tools` compares the installed versions with these.
const TOOLS: [(&str, &str); 2] = [("mdbook", "0.5.4"), ("mdbook-katex", "0.10.0")];

/// Warnings that `mdbook build` may print.
///
/// The locked build of mdbook-katex 0.10.0 compiles against the mdBook 0.5.3 libraries and warns about any other patch
/// release. The two agree on the preprocessor interface. Every other warning fails the build.
const KNOWN_WARNINGS: [&str; 1] =
    ["This mdbook-katex was built against mdbook v0.5.3, but we are being called from mdbook v0.5.4"];

/// The path prefix that the site is deployed at.
pub(crate) const SITE_PREFIX: &str = "ryft";

/// The widest line that the book's code column shows.
///
/// mdBook's content column is 750 pixels wide and shows 86 columns of code. Guide programs are formatted to 80
/// columns, which leaves room for the copy button. Nothing else that a page shows in a code block may pass 86, because
/// the block would then scroll sideways. Program output is the one exception, since the program decides its width.
const COLUMN_WIDTH: usize = 86;

/// The anchors of the shared `backend` tab group. Every page that offers both backends has a heading with each.
const BACKEND_ANCHORS: [&str; 2] = ["reference", "xla"];

/// The `--report` contents of `build`.
#[derive(Serialize)]
struct BookReport {
    commands: Vec<Measurement>,
    site_bytes: u64,
    site_disk_bytes: u64,
}

/// Prints the install command of the pinned tools and checks the installed versions.
pub(crate) fn check_tools(options: &Options) -> Result<(), Error> {
    let pins = TOOLS.iter().map(|(name, version)| format!("{name}@{version}")).collect::<Vec<_>>().join(" ");
    println!("install with: cargo install --locked --root {} {pins}", options.tools().display());
    for (name, version) in TOOLS {
        let mut command = Command::new(tool(options, name)?);
        command.arg("--version");
        let (code, stdout, _) = run(&mut command, Duration::from_secs(600), None)?;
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
    let mut measurements = Vec::new();
    let (site, inventory) = build_book(repository, options, &mut measurements)?;
    if options.api() {
        crate::api::build_subset(repository, options, &site, &mut measurements)?;
    }
    check_delivered_text(repository, &site, &inventory)?;
    check_links(repository, &site)?;
    check_placeholders(repository, options)?;
    let (apparent, allocated) = directory_bytes(&site)?;
    println!(
        "  ok  site at {} ({} bytes in files, {} bytes on disk)",
        site.join(SITE_PREFIX).display(),
        grouped(apparent),
        grouped(allocated),
    );
    options.write_report(&BookReport { commands: measurements, site_bytes: apparent, site_disk_bytes: allocated })?;
    Ok(site)
}

/// Returns the path of an installed book tool.
fn tool(options: &Options, name: &str) -> Result<PathBuf, Error> {
    let path = options.tools().join("bin").join(name);
    if !path.is_file() {
        return Err(Error::check(format!(
            "`{name}` is not installed under {}. Run `ryft-docs tools` for the install command.",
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
    check_tools(options)?;
    let work = options.work_directory(repository)?;
    let stage = work.join("stage");
    let site = work.join("site");
    remove_tree(&stage)?;
    remove_tree(&site)?;
    let docs = repository.docs();
    std::fs::create_dir_all(&stage).map_err(Error::io(&stage))?;
    std::fs::copy(docs.join("book.toml"), stage.join("book.toml")).map_err(Error::io(&docs.join("book.toml")))?;
    for name in ["src", "examples", "theme"] {
        if docs.join(name).is_dir() {
            copy_tree(&docs.join(name), &stage.join(name))?;
        }
    }

    // The logos have one home in `assets/logos`. The staged theme gets the mark as its favicon, which mdBook picks up
    // by name, and the logo that the entry page and the sidebar show.
    let logos = repository.root().join("assets").join("logos");
    let theme = stage.join("theme");
    std::fs::create_dir_all(theme.join("logos")).map_err(Error::io(&theme))?;
    std::fs::copy(logos.join("ryft-mark.svg"), theme.join("favicon.svg")).map_err(Error::io(&logos))?;
    std::fs::copy(logos.join("ryft.svg"), theme.join("logos").join("ryft.svg")).map_err(Error::io(&logos))?;

    // The displayed dependency entries carry the revision being documented, so they are generated for each build and
    // never tracked.
    let generated = stage.join("generated");
    std::fs::create_dir_all(&generated).map_err(Error::io(&generated))?;
    for case in inventory.cases().iter().filter(|case| case.dependencies().is_some()) {
        let entries = displayed_dependencies(repository, &inventory, case)?;
        let path = generated.join(format!("{}.toml", case.id()));
        std::fs::write(&path, entries).map_err(Error::io(&path))?;
    }

    let destination = site.join(SITE_PREFIX);
    let tools = options.tools().join("bin");
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(tools).chain(std::env::split_paths(&path)))
        .map_err(|error| Error::check(format!("cannot extend `PATH` with the tools directory: {error}")))?;
    let mut command = Command::new(tool(options, "mdbook")?);
    command.arg("build").arg(&stage).arg("--dest-dir").arg(&destination).env("PATH", path);
    let (code, stdout, stderr) = run(&mut command, Duration::from_secs(600), Some((measurements, "mdbook build")))?;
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
                    "theme/katex: the stylesheet names `{font}`, which is not in the site"
                )));
            }
        }
    }
    copy_tree(&theme.join("logos"), &destination.join("theme").join("logos"))?;
    Ok((site, inventory))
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
fn check_delivered_text(repository: &Repository, site: &Path, inventory: &Inventory) -> Result<(), Error> {
    let root = site.join(SITE_PREFIX);
    let checked = inventory.cases().iter().filter(|case| !matches!(case.check(), Check::Pending { .. }));
    let programs = checked.map(|case| case.program()).collect::<Vec<_>>();
    let mut outputs = BTreeSet::new();
    let mut expected_outputs = HashMap::new();
    for case in inventory.cases() {
        if let Some(output) = case.expected_output() {
            let path = repository.examples().join(output);
            let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
            outputs.insert(normalized(&text));
            expected_outputs.insert(case.id().to_string(), text);
        }
    }
    for chapter in chapters(repository)? {
        let path = root.join(Path::new(&chapter).with_extension("html"));
        if !path.is_file() {
            let relative = path.strip_prefix(site).unwrap_or(&path);
            return Err(Error::check(format!("{chapter}: mdBook did not produce {}", relative.display())));
        }
        let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
        if text.contains("{{#") {
            return Err(Error::check(format!(
                "{chapter}: the rendered page still contains an unresolved `{{{{#...}}}}` directive",
            )));
        }
        let page = Page::parse(&text);
        check_page_blocks(&chapter, &page, &programs, &outputs)?;

        let mut backends = BTreeSet::new();
        for case in inventory.cases() {
            if case.shown_in().contains(&chapter) {
                backends.insert(case.backend());
                require_block(&page, &chapter, case, "complete program", case.program(), "rust", false)?;
                let entries = displayed_dependencies(repository, inventory, case)?;
                require_block(&page, &chapter, case, "dependency entries", &entries, "toml", true)?;
            } else if case.excerpted_in().contains(&chapter) {
                require_block(&page, &chapter, case, "excerpt", case.excerpt(), "rust", false)?;
            } else {
                continue;
            }
            if let Some(output) = expected_outputs.get(case.id()) {
                require_block(&page, &chapter, case, "expected output", output, "text", true)?;
            }
        }

        // A page that offers both backends uses the same two anchors as every other such page, inside a tab group with
        // the shared `backend` key. Links rely on the anchors, and `theme/guide.js` on the group.
        if backends.contains(&Some("reference")) && backends.contains(&Some("xla")) {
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
        }
    }
    let shown = inventory
        .cases()
        .iter()
        .flat_map(|case| case.shown_in().iter().chain(case.excerpted_in()))
        .collect::<BTreeSet<_>>();
    println!("  ok  delivered text in {} chapters matches {} cases", shown.len(), inventory.cases().len());
    Ok(())
}

/// Checks the code blocks of one page: no region markers, no hidden lines, no line wider than the column except in
/// program output, and every Rust block taken from a checked program.
fn check_page_blocks(chapter: &str, page: &Page, programs: &[&str], outputs: &BTreeSet<String>) -> Result<(), Error> {
    if page.hidden_lines() {
        return Err(Error::check(format!(
            "{chapter}: a Rust block hides lines, so the visible code differs from the copied code",
        )));
    }
    for block in page.blocks() {
        if block.text().contains("ANCHOR") {
            return Err(Error::check(format!("{chapter}: a rendered code block contains a region marker")));
        }
        let text = normalized(block.text());
        let widest = widest_line(&text);
        if columns(widest) > COLUMN_WIDTH && outputs.contains(&text) {
            println!("  --  {chapter}: a line of program output is {} columns wide and will scroll", columns(widest));
        } else if columns(widest) > COLUMN_WIDTH {
            return Err(Error::check(format!(
                "{chapter}: a code block has a line of {} columns, and the column shows {COLUMN_WIDTH}:\n{widest}",
                columns(widest),
            )));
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
                "{chapter}: a Rust block matches no checked program. Register its source in cases.toml or use a \
                 non-Rust language tag for pseudocode. The block starts with `{}`",
                lines[0],
            )));
        }
    }
    Ok(())
}

/// Requires one rendered block of `language` whose text equals `expected`.
///
/// A complete program must appear exactly once. Dependency entries and expected output may be shared by several cases
/// on a page, so `repeatable` only requires that they appear.
fn require_block(
    page: &Page,
    chapter: &str,
    case: &Case,
    what: &str,
    expected: &str,
    language: &str,
    repeatable: bool,
) -> Result<(), Error> {
    let expected = normalized(expected);
    let candidates = page.blocks().iter().filter(|block| block.is_language(language)).collect::<Vec<_>>();
    let matches = candidates.iter().filter(|block| normalized(block.text()) == expected).count();
    if matches == 1 || (matches > 0 && repeatable) {
        return Ok(());
    }
    if matches > 1 {
        return Err(Error::check(format!(
            "{chapter}: the {what} of case `{}` appears {matches} times and should appear once",
            case.id(),
        )));
    }
    let detail = match closest_block(&candidates, &expected) {
        None => "there is no block in that language".to_string(),
        Some(block) => first_difference(&expected, &normalized(block.text())),
    };
    Err(Error::check(format!(
        "{chapter}: no copy target matches the {what} of case `{}`. A reader who copies the block would not get the \
         program that was tested. The closest `{language}` block first differs at {detail}",
        case.id(),
    )))
}

/// Resolves every local link of every page from the page's own depth, including its fragment.
fn check_links(repository: &Repository, site: &Path) -> Result<(), Error> {
    let root = site.join(SITE_PREFIX);
    let api = root.join("api");
    let mut pages: HashMap<PathBuf, Page> = HashMap::new();
    let mut unverified = BTreeSet::new();
    let mut checked = 0;
    for path in crate::files_under(&root, "html")? {
        let name = path.file_name().unwrap();
        if path.starts_with(&api) || name == "print.html" || name == "toc.html" {
            continue;
        }
        let page = parse_cached(&mut pages, &path)?.clone();
        let relative = path.strip_prefix(&root).unwrap().display().to_string();
        for link in page.links() {
            let (scheme, network_location, link_path, fragment) = split_url(link);
            if matches!(scheme, Some("http" | "https")) {
                let repository_prefix = format!("{}/", Repository::URL);
                if let Some(rest) = link.strip_prefix(&repository_prefix)
                    && let Some(file) =
                        ["blob/main/", "tree/main/", "edit/main/"].iter().find_map(|prefix| rest.strip_prefix(prefix))
                {
                    let file = file.split(['#', '?']).next().unwrap();
                    if !file.is_empty() && !repository.root().join(percent_decode(file)).exists() {
                        return Err(Error::check(format!(
                            "{relative}: `{link}` names a path that is not in this checkout"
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
            } else if let Some(base) = page.base() {
                site.join(base.trim_matches('/')).join(&target_path)
            } else {
                path.parent().unwrap().join(&target_path)
            };
            let mut target = normalize(&target);
            if target.is_dir() {
                target = target.join("index.html");
            }
            if target.starts_with(&api) && !api.is_dir() {
                unverified.insert(link.clone());
                continue;
            }
            let shown = || target.strip_prefix(site).unwrap_or(&target).display().to_string();
            if !target.is_file() {
                return Err(Error::check(format!(
                    "{relative}: `{link}` resolves to {}, which does not exist",
                    shown()
                )));
            }

            // Compare the exact spelling, because the deployed file system is case sensitive and macOS is not.
            let parent = target.parent().unwrap();
            let spelled = std::fs::read_dir(parent)
                .map_err(Error::io(parent))?
                .filter_map(Result::ok)
                .any(|entry| Some(entry.file_name().as_os_str()) == target.file_name());
            if !spelled {
                return Err(Error::check(format!("{relative}: `{link}` differs from the file name only by case")));
            }
            let fragment = percent_decode(fragment);
            if !fragment.is_empty()
                && target.extension().is_some_and(|extension| extension == "html")
                && !parse_cached(&mut pages, &target)?.identifiers().contains(&fragment)
            {
                return Err(Error::check(format!(
                    "{relative}: `{link}` names the fragment `#{fragment}`, which {} does not define",
                    target.file_name().unwrap().display(),
                )));
            }
            checked += 1;
        }
    }
    println!("  ok  {checked} local links resolve");
    if !unverified.is_empty() {
        println!("  --  {} API links are unverified because the site has no api/ directory:", unverified.len());
        for link in unverified {
            println!("        {link}");
        }
    }
    Ok(())
}

/// Reports the planned chapters that are not written yet, and fails on them when the site is to be published.
fn check_placeholders(repository: &Repository, options: &Options) -> Result<(), Error> {
    let listed = chapters(repository)?;
    let mut unwritten = Vec::new();
    for chapter in &listed {
        let path = repository.sources().join(chapter);
        if std::fs::read_to_string(&path).map_err(Error::io(&path))?.contains(PLACEHOLDER) {
            unwritten.push(chapter.as_str());
        }
    }
    if !unwritten.is_empty() && options.reject_placeholders() {
        return Err(Error::check(format!(
            "{} chapters are placeholders and must not be published: {}",
            unwritten.len(),
            unwritten.join(", "),
        )));
    }
    if !unwritten.is_empty() {
        println!("  --  {} of {} chapters are placeholders", unwritten.len(), listed.len());
    }
    Ok(())
}

/// Returns the parsed page at `path`, parsing it once.
fn parse_cached<'o>(pages: &'o mut HashMap<PathBuf, Page>, path: &Path) -> Result<&'o Page, Error> {
    if !pages.contains_key(path) {
        let text = std::fs::read_to_string(path).map_err(Error::io(path))?;
        pages.insert(path.to_path_buf(), Page::parse(&text));
    }
    Ok(&pages[path])
}

/// Returns `text` with `\r\n` line endings replaced and its final newlines removed.
fn normalized(text: &str) -> String {
    text.replace("\r\n", "\n").trim_end_matches('\n').to_string()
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

/// Describes where two texts first differ, line by line.
fn first_difference(expected: &str, actual: &str) -> String {
    let (expected_lines, actual_lines) =
        (expected.split('\n').collect::<Vec<_>>(), actual.split('\n').collect::<Vec<_>>());
    for (number, (left, right)) in expected_lines.iter().zip(&actual_lines).enumerate() {
        if left != right {
            return format!("line {}\n    expected: {left}\n    rendered: {right}", number + 1);
        }
    }
    format!("line count ({} expected, {} rendered)", expected_lines.len(), actual_lines.len())
}

/// Returns whether `word` occurs in `line` with no word character on either side.
fn has_word(line: &str, word: &str) -> bool {
    let is_word = |character: char| character.is_alphanumeric() || character == '_';
    line.match_indices(word).any(|(start, _)| {
        let before = line[..start].chars().next_back();
        let after = line[start + word.len()..].chars().next();
        !before.is_some_and(is_word) && !after.is_some_and(is_word)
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

/// Splits a URL into its scheme, whether it has a network location, its path and its fragment, as Python's
/// `urllib.parse.urlsplit` does for the links that mdBook writes. The query is dropped.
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

/// Formats a number with `,` between groups of three digits.
fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut grouped = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// Returns a page with one block of each given language and text.
    fn page(blocks: &[(&str, &str)]) -> Page {
        let html = blocks
            .iter()
            .map(|(language, text)| format!("<pre><code class=\"language-{language}\">{text}</code></pre>"))
            .collect::<String>();
        Page::parse(&html)
    }

    /// Returns the message of a check failure.
    fn message(result: Result<(), Error>) -> String {
        match result {
            Err(Error::Check { message }) => message,
            other => panic!("expected a check failure, got {other:?}"),
        }
    }

    const PROGRAM: &str = "use ryft::Array;\n\nfn main() {\n    let x = 1;\n}\n";

    #[test]
    fn test_check_page_blocks() {
        let outputs = BTreeSet::from([format!("step 0: {}", "x".repeat(90))]);
        let programs = [PROGRAM];

        // Complete programs, excerpts and other languages pass.
        let fine =
            page(&[("rust", "fn main() {\n    let x = 1;\n}"), ("text", "anything"), ("toml", "[dependencies]")]);
        check_page_blocks("a.md", &fine, &programs, &outputs).unwrap();

        // Program output may be wide. It is reported, not rejected.
        let output = format!("step 0: {}", "x".repeat(90));
        check_page_blocks("a.md", &page(&[("text", &output)]), &programs, &outputs).unwrap();

        // The Stage 0 break: a Rust block pasted from no tested program.
        assert_eq!(
            message(check_page_blocks("a.md", &page(&[("rust", "fn pasted() {}")]), &programs, &outputs)),
            "a.md: a Rust block matches no checked program. Register its source in cases.toml or use a non-Rust \
             language tag for pseudocode. The block starts with `fn pasted() {}`",
        );

        // Lines past the column fail, counted in characters.
        let wide = format!("{}é", "x".repeat(86));
        assert_eq!(
            message(check_page_blocks("a.md", &page(&[("text", &wide)]), &programs, &outputs)),
            format!("a.md: a code block has a line of 87 columns, and the column shows 86:\n{wide}"),
        );
        let fits = format!("{}é", "x".repeat(85));
        check_page_blocks("a.md", &page(&[("text", &fits)]), &programs, &outputs).unwrap();

        // An empty Rust block is what a missing region renders as.
        assert_eq!(
            message(check_page_blocks("a.md", &page(&[("rust", "")]), &programs, &outputs)),
            "a.md: a Rust block rendered empty, which is what a missing region produces",
        );
        assert_eq!(
            message(check_page_blocks("a.md", &page(&[("rust", "// ANCHOR: main")]), &programs, &outputs)),
            "a.md: a rendered code block contains a region marker",
        );
        let hidden = Page::parse("<pre><code class=\"language-rust\"><span class=\"boring\">x\n</span></code></pre>");
        assert_eq!(
            message(check_page_blocks("a.md", &hidden, &programs, &outputs)),
            "a.md: a Rust block hides lines, so the visible code differs from the copied code",
        );
    }

    #[test]
    fn test_first_difference() {
        assert_eq!(first_difference("a\nb", "a\nc"), "line 2\n    expected: b\n    rendered: c");
        assert_eq!(first_difference("a\nb", "a"), "line count (2 expected, 1 rendered)");
    }

    #[test]
    fn test_closest_block() {
        let blocks = page(&[("rust", "x\ny"), ("rust", "a\nb\nc"), ("rust", "a\nb\nd")]);
        let candidates = blocks.blocks().iter().collect::<Vec<_>>();
        assert_eq!(closest_block(&candidates, "a\nb\nz").unwrap().text(), "a\nb\nc");
        assert_eq!(closest_block(&[], "a"), None);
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
    fn test_split_url() {
        assert_eq!(split_url("https://example.com/a/b#c"), (Some("https"), true, "/a/b", "c"));
        assert_eq!(split_url("../training/xor.html#xla"), (None, false, "../training/xor.html", "xla"));
        assert_eq!(split_url("#example"), (None, false, "", "example"));
        assert_eq!(split_url("//cdn.example.com/x.js"), (None, true, "/x.js", ""));
        assert_eq!(split_url("mailto:someone@example.com"), (Some("mailto"), false, "someone@example.com", ""));
        assert_eq!(split_url("/ryft/index.html?search=a"), (None, false, "/ryft/index.html", ""));
        assert_eq!(split_url("page.html#a:b"), (None, false, "page.html", "a:b"));
    }

    #[test]
    fn test_grouped() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(1_234), "1,234");
        assert_eq!(grouped(1_234_567), "1,234,567");
    }

    #[test]
    fn test_widest_line() {
        assert_eq!(widest_line("ab\nabc\nxyz\na"), "abc");
    }
}
