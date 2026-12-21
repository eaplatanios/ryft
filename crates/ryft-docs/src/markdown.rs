//! Reading the Markdown sources of the guide and of package READMEs.
//!
//! This module reads only the parts of Markdown that the checks need, which are ATX headings, fenced code blocks, the
//! chapter list of `SUMMARY.md`, mdBook include directives and the placeholder of an unwritten chapter. Setext headings
//! and indented code blocks are not recognized, because neither the guide nor the READMEs use them for code. It also
//! rewrites staged chapters for an edition of the book, which keeps the prose of that edition and, for a release, sends
//! API links to docs.rs.

use std::collections::BTreeSet;

use crate::Error;

/// The whole body of a chapter that is planned and not written yet. `SUMMARY.md` lists such a chapter so that the
/// sidebar of a preview shows the planned structure. A publication build leaves it out.
pub(crate) const PLACEHOLDER: &str = "TODO(eaplatanios): Write this.";

/// The editions that a prose marker may name, as [`Edition::name`](crate::Edition::name) spells them.
const EDITIONS: [&str; 2] = [crate::Edition::DEVELOPMENT, crate::Edition::RELEASE];

/// The marker line that ends a block of prose that only one edition of the book shows. The block starts with a line
/// `<!-- edition: <name> -->`.
const EDITION_CLOSING: &str = "<!-- /edition -->";

/// The most spaces that may indent a fence or a heading. CommonMark reads a line indented by four or more spaces as
/// indented code.
const MAXIMUM_INDENTATION: usize = 3;

/// A fenced code block of a Markdown document.
#[derive(Debug)]
pub(crate) struct FencedBlock {
    info: String,
    indentation: usize,
    opening_line: usize,
    closing_line: Option<usize>,
    text: String,
}

impl FencedBlock {
    /// Returns the zero-based line of the opening fence.
    pub(crate) fn opening_line(&self) -> usize {
        self.opening_line
    }

    /// Returns the content of the block without its fences, its fence indentation and a final newline.
    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    /// Returns whether the info string marks this block as Rust (e.g., `rust`, `rust,ignore` or `rust no_run`).
    pub(crate) fn is_rust(&self) -> bool {
        self.info.split(|character: char| character == ',' || character.is_whitespace()).next() == Some("rust")
    }
}

/// The headings and fenced code blocks of one Markdown document.
#[derive(Debug)]
pub(crate) struct MarkdownDocument {
    lines: Vec<String>,
    headings: Vec<Heading>,
    blocks: Vec<FencedBlock>,
}

impl MarkdownDocument {
    /// Parses `text`. Lines end at `\n`, and a `\r` before it is not part of the line.
    pub(crate) fn parse(text: &str) -> Self {
        // The document keeps each line with its `\r`, so that `replace_block` can preserve every line ending.
        let lines = text.split('\n').map(str::to_string).collect::<Vec<_>>();
        let stripped = lines.iter().map(|line| line.strip_suffix('\r').unwrap_or(line)).collect::<Vec<_>>();
        let mut headings = Vec::new();
        let mut blocks = Vec::new();
        let mut index = 0;
        while index < stripped.len() {
            let line = stripped[index];
            if let Some((indentation, character, length, info)) = opening_fence(line) {
                let mut closing_line = None;
                let mut content = Vec::new();
                for (candidate_index, candidate) in stripped.iter().enumerate().skip(index + 1) {
                    let removable = candidate.len() - candidate.trim_start_matches(' ').len();
                    let rest = &candidate[removable..];
                    let run = rest.len() - rest.trim_start_matches(character).len();
                    if removable <= MAXIMUM_INDENTATION && run >= length && rest[run..].trim().is_empty() {
                        closing_line = Some(candidate_index);
                        break;
                    }
                    content.push(&candidate[removable.min(indentation)..]);
                }
                // An unclosed fence runs to the end of the document. A final empty line there is the newline that ends
                // the file and not part of the block.
                if closing_line.is_none() && content.last() == Some(&"") {
                    content.pop();
                }
                blocks.push(FencedBlock {
                    info: info.to_string(),
                    indentation,
                    opening_line: index,
                    closing_line,
                    text: content.join("\n"),
                });
                index = closing_line.map_or(stripped.len(), |line| line + 1);
                continue;
            }
            if let Some((level, text)) = heading(line) {
                headings.push(Heading { level, text, line: index });
            }
            index += 1;
        }
        Self { lines, headings, blocks }
    }

    /// Returns the fenced code blocks in document order.
    pub(crate) fn blocks(&self) -> &[FencedBlock] {
        &self.blocks
    }

    /// Returns the `index`-th (one-based) Rust block in the section under the heading whose text is `heading`.
    ///
    /// The section runs from the heading to the next heading of the same or a higher level, so it includes the Rust
    /// blocks of its subsections. A heading that occurs more than once is ambiguous and fails. Every error message
    /// starts with `location`, which names the document (e.g., `` case `x`: `README.md` ``).
    pub(crate) fn rust_block(&self, heading: &str, index: usize, location: &str) -> Result<&FencedBlock, Error> {
        if index == 0 {
            return Err(Error::check(format!("{location} selects block 0, and blocks are counted from 1")));
        }
        let matches = self.headings.iter().filter(|candidate| candidate.text == heading).collect::<Vec<_>>();
        let start = match matches.as_slice() {
            [] => return Err(Error::check(format!("{location} has no heading `{heading}`"))),
            [start] => *start,
            _ => {
                return Err(Error::check(format!(
                    "{location} has {} headings `{heading}`, so the block is ambiguous",
                    matches.len(),
                )));
            }
        };
        let end = self
            .headings
            .iter()
            .find(|candidate| candidate.line > start.line && candidate.level <= start.level)
            .map_or(self.lines.len(), |candidate| candidate.line);
        let blocks = self
            .blocks
            .iter()
            .filter(|block| block.opening_line > start.line && block.opening_line < end && block.is_rust())
            .collect::<Vec<_>>();
        blocks.get(index - 1).copied().ok_or_else(|| {
            Error::check(format!(
                "{location} has {} Rust blocks under the heading `{heading}`, so there is no block {index}",
                blocks.len(),
            ))
        })
    }

    /// Returns the heading whose section contains the given zero-based line, if any.
    pub(crate) fn heading_before(&self, line: usize) -> Option<&str> {
        self.headings.iter().rev().find(|heading| heading.line < line).map(|heading| heading.text.as_str())
    }

    /// Returns the document with the content of `block` replaced by `text`, keeping its fences and indentation.
    ///
    /// Every line outside the content keeps its own line ending, and so does the final newline of the document, even
    /// after a fence that is never closed. The new lines end with `\r\n` when the opening fence does, and with `\n`
    /// otherwise.
    pub(crate) fn replace_block(&self, block: &FencedBlock, text: &str) -> String {
        let carriage_return = if self.lines[block.opening_line].ends_with('\r') { "\r" } else { "" };
        let indentation = " ".repeat(block.indentation);
        let content = text.trim_end_matches('\n').split('\n').map(|line| {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() { carriage_return.to_string() } else { format!("{indentation}{line}{carriage_return}") }
        });

        // An unclosed fence runs to the end of the document. The empty line after the final newline stays after the new
        // content, so that the document still ends with a newline.
        let end = block.closing_line.unwrap_or_else(|| match self.lines.last() {
            Some(last) if last.is_empty() => self.lines.len() - 1,
            _ => self.lines.len(),
        });
        let lines = self.lines[..=block.opening_line]
            .iter()
            .cloned()
            .chain(content)
            .chain(self.lines[end..].iter().cloned())
            .collect::<Vec<_>>();
        lines.join("\n")
    }
}

/// An mdBook `{{#include path}}` or `{{#include path:region}}` directive.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Include {
    path: String,
    region: Option<String>,
}

impl Include {
    /// Returns the included path, relative to the chapter.
    pub(crate) fn path(&self) -> &str {
        &self.path
    }

    /// Returns the included region, if the directive names one.
    pub(crate) fn region(&self) -> Option<&str> {
        self.region.as_deref()
    }
}

/// Returns the include directives of a chapter in order.
///
/// The guide includes only whole files and named regions, so every other mdBook directive fails, including a line range
/// such as `{{#include file.rs:2:10}}`, `{{#rustdoc_include}}` and `{{#playground}}`. mdBook would resolve those, and
/// the checks of includes and region use would never see them. A directive escaped as `\{{#...}}` is text. Every error
/// message starts with `location`, which names the chapter.
pub(crate) fn includes(text: &str, location: &str) -> Result<Vec<Include>, Error> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("{{") {
        let escaped = rest[..start].ends_with('\\');
        rest = &rest[start + 2..];
        let Some(directive) = rest.trim_start().strip_prefix('#') else {
            continue;
        };
        if escaped {
            continue;
        }
        let include = directive.strip_prefix("include").and_then(include_directive);
        match include {
            Some(include) => found.push(include),
            None => {
                let body = rest.find("}}").map_or_else(|| rest.lines().next().unwrap_or_default(), |end| &rest[..end]);
                return Err(Error::check(format!(
                    "{location}: `{{{{{body}}}}}` is not supported, because the guide includes only whole files and \
                     named regions",
                )));
            }
        }
    }
    Ok(found)
}

/// Returns the chapter paths that `SUMMARY.md` links to, relative to its directory, in order.
pub(crate) fn summary_chapters(summary: &str) -> Vec<String> {
    let mut chapters = Vec::new();
    let mut rest = summary;
    while let Some(start) = rest.find("](") {
        rest = &rest[start + 2..];
        let Some(end) = rest.find(')') else {
            break;
        };
        let target = &rest[..end];
        if !target.is_empty() && !target.contains('#') && target.ends_with(".md") {
            chapters.push(target.to_string());
        }
    }
    chapters
}

/// Returns `summary` without the lines of the chapters in `left_out`, which are paths as [`summary_chapters`] returns
/// them, and without each part title that no text follows any longer. Runs of blank lines become one blank line.
///
/// The first line of text is the title of the summary when it is a heading, and it always stays.
///
/// # Errors
///
/// Fails when a chapter that stays is nested under a chapter that is left out, because mdBook would then attach it to
/// another parent or reject the summary.
pub(crate) fn publication_summary(summary: &str, left_out: &BTreeSet<&str>) -> Result<String, Error> {
    let indentation = |line: &str| line.len() - line.trim_start().len();
    let mut kept = Vec::new();
    let mut removed_parent: Option<(usize, String)> = None;
    for line in summary.lines() {
        let chapter = summary_chapters(line).into_iter().next();
        let is_left_out = chapter.as_deref().is_some_and(|chapter| left_out.contains(chapter));
        if !line.trim().is_empty()
            && let Some((parent_indentation, parent)) = &removed_parent
        {
            if indentation(line) <= *parent_indentation {
                removed_parent = None;
            } else if let Some(chapter) = chapter.as_deref().filter(|_| !is_left_out) {
                return Err(Error::check(format!(
                    "`SUMMARY.md` nests `{chapter}`, which is published, under `{parent}`, which is left out",
                )));
            }
        }
        if is_left_out {
            if removed_parent.is_none() {
                removed_parent = chapter.map(|chapter| (indentation(line), chapter));
            }
            continue;
        }
        kept.push(line);
    }

    // mdBook would read the first part title as the title of the summary if that title were gone.
    let is_title = |line: &str| line.starts_with("# ");
    let summary_title = kept.iter().position(|line| !line.trim().is_empty());
    let mut lines: Vec<&str> = Vec::new();
    for (index, line) in kept.iter().enumerate() {
        let mut part = kept[index + 1..].iter().take_while(|line| !is_title(line));
        if is_title(line) && Some(index) != summary_title && part.all(|line| line.trim().is_empty()) {
            continue;
        }
        if line.trim().is_empty() && lines.last().is_none_or(|last| last.trim().is_empty()) {
            continue;
        }
        lines.push(line);
    }
    while lines.last().is_some_and(|line| line.trim().is_empty()) {
        lines.pop();
    }
    Ok(lines.join("\n") + "\n")
}

/// Returns `text` as the book of the edition named `edition` shows it.
///
/// A block that starts with a line `<!-- edition: development -->` or `<!-- edition: release -->` and ends with a line
/// `<!-- /edition -->` holds prose that only that edition shows. The other edition drops the block, and both drop the
/// marker lines, so a chapter without markers stays as it is. Markers inside fenced code blocks are text. Every error
/// message starts with `location`, which names the chapter.
///
/// # Errors
///
/// Fails on a marker of an unknown edition, on a marker that is not spelled exactly as above, on a block inside another
/// block, on a closing marker without a block and on a block that is not closed.
pub(crate) fn edition_text(text: &str, edition: &str, location: &str) -> Result<String, Error> {
    let fenced = fenced_lines(text);
    let mut open: Option<(&str, usize)> = None;
    let mut kept = Vec::new();
    for (index, line) in text.split('\n').enumerate() {
        let marker = line.trim();
        let is_marker = !fenced[index]
            && marker.strip_prefix("<!--").is_some_and(|rest| {
                let rest = rest.trim_start();
                rest.starts_with("edition") || rest.starts_with("/edition")
            });
        if !is_marker {
            if open.is_none_or(|(name, _)| name == edition) {
                kept.push(line);
            }
            continue;
        }
        let number = index + 1;
        if marker == EDITION_CLOSING {
            if open.take().is_none() {
                return Err(Error::check(format!(
                    "{location}: line {number} closes an edition block that is not open"
                )));
            }
            continue;
        }
        let Some(name) = marker.strip_prefix("<!-- edition: ").and_then(|rest| rest.strip_suffix(" -->")) else {
            return Err(Error::check(format!(
                "{location}: line {number} is not an edition marker of the form `<!-- edition: <name> -->` or \
                 `{EDITION_CLOSING}`: {marker}",
            )));
        };
        if !EDITIONS.contains(&name) {
            return Err(Error::check(format!(
                "{location}: line {number} names the edition `{name}`, and the editions are {}",
                EDITIONS.map(|edition| format!("`{edition}`")).join(" and "),
            )));
        }
        if let Some((_, start)) = open {
            return Err(Error::check(format!(
                "{location}: line {number} opens an edition block inside the one that line {start} opens",
            )));
        }
        open = Some((name, number));
    }
    if let Some((name, start)) = open {
        return Err(Error::check(format!(
            "{location}: the `{name}` edition block that line {start} opens is not closed with `{EDITION_CLOSING}`",
        )));
    }
    Ok(kept.join("\n"))
}

/// Returns `text` with each relative link to a crate page of the site's API reference replaced by an absolute address.
///
/// A link counts when it starts after `(`, `<`, a quote, whitespace or the start of a line, and consists of `depth`
/// times `../`, `api/`, a crate directory and a slash, which is how a chapter `depth` directories below the book root
/// reaches `api/`. `prefix` maps the crate directory to the address that replaces everything up to and including that
/// slash, so the path and fragment of the item stay. Other links, such as one to `api/index.html`, and fenced code
/// blocks stay as they are. Every error message starts with `location`, which names the chapter.
///
/// # Errors
///
/// Fails on a link to a crate directory that `prefix` maps to nothing.
pub(crate) fn rewrite_api_links(
    text: &str,
    depth: usize,
    location: &str,
    prefix: impl Fn(&str) -> Option<String>,
) -> Result<String, Error> {
    let fenced = fenced_lines(text);
    let parent = "../".repeat(depth);
    let mut lines = Vec::new();
    for (index, line) in text.split('\n').enumerate() {
        if fenced[index] {
            lines.push(line.to_string());
            continue;
        }
        let mut rewritten = String::new();
        let mut rest = line;
        while let Some(position) = rest.find("api/") {
            let (before, after) = rest.split_at(position);
            let path = &after["api/".len()..];
            let length = path.find(|character: char| !character.is_ascii_alphanumeric() && character != '_');
            let crate_name = &path[..length.unwrap_or(path.len())];
            let start = before.len().saturating_sub(parent.len());
            let matches = before.ends_with(&parent)
                && before[..start].chars().next_back().is_none_or(|character| "(<\"' \t".contains(character))
                && !crate_name.is_empty()
                && path[crate_name.len()..].starts_with('/');
            if !matches {
                rewritten.push_str(&rest[..position + 4]);
                rest = &rest[position + 4..];
                continue;
            }
            let Some(address) = prefix(crate_name) else {
                return Err(Error::check(format!(
                    "{location}: line {} links to the API pages of `{crate_name}`, which is not a publishable library, \
                     so the release has no docs.rs page for it",
                    index + 1,
                )));
            };
            rewritten.push_str(&before[..start]);
            rewritten.push_str(&address);
            rest = &path[crate_name.len() + 1..];
        }
        rewritten.push_str(rest);
        lines.push(rewritten);
    }
    Ok(lines.join("\n"))
}

/// Returns, for each line of `text` as `split('\n')` yields them, whether it belongs to a fenced code block, fences
/// included.
fn fenced_lines(text: &str) -> Vec<bool> {
    let count = text.split('\n').count();
    let mut fenced = vec![false; count];
    for block in MarkdownDocument::parse(text).blocks() {
        let end = block.closing_line.unwrap_or(count - 1);
        fenced[block.opening_line..=end].fill(true);
    }
    fenced
}

/// Returns the number of columns of a line as the book shows it, counting each character as one column.
pub(crate) fn columns(line: &str) -> usize {
    line.chars().count()
}

/// Returns whether `character` may appear in a region name.
pub(crate) fn is_region_character(character: char) -> bool {
    character.is_alphanumeric() || character == '_' || character == '-'
}

/// An ATX heading of a Markdown document, with its zero-based line.
#[derive(Debug, PartialEq, Eq)]
struct Heading {
    level: usize,
    text: String,
    line: usize,
}

/// Returns the indentation, fence character, fence length and info string of an opening fence.
fn opening_fence(line: &str) -> Option<(usize, char, usize, &str)> {
    let indentation = line.len() - line.trim_start_matches(' ').len();
    if indentation > MAXIMUM_INDENTATION {
        return None;
    }
    let rest = &line[indentation..];
    let character = rest.chars().next().filter(|character| *character == '`' || *character == '~')?;
    let length = rest.len() - rest.trim_start_matches(character).len();
    if length < 3 {
        return None;
    }
    let info = rest[length..].trim();

    // A backtick fence cannot have a backtick in its info string, or it would be inline code.
    if character == '`' && info.contains('`') {
        return None;
    }
    Some((indentation, character, length, info))
}

/// Returns the level and text of an ATX heading line.
fn heading(line: &str) -> Option<(usize, String)> {
    let indentation = line.len() - line.trim_start_matches(' ').len();
    if indentation > MAXIMUM_INDENTATION {
        return None;
    }
    let rest = &line[indentation..];
    let level = rest.len() - rest.trim_start_matches('#').len();
    if !(1..=6).contains(&level) {
        return None;
    }
    let text = &rest[level..];
    if !text.is_empty() && !text.starts_with([' ', '\t']) {
        return None;
    }
    let mut text = text.trim();

    // A closing sequence of `#` characters is not part of the heading when a space precedes it.
    let without_closing = text.trim_end_matches('#');
    if without_closing.is_empty() || without_closing.ends_with([' ', '\t']) {
        text = without_closing.trim_end();
    }
    Some((level, text.to_string()))
}

/// Parses the rest of an include directive after its `{{#include`, or returns `None` for a form the guide does not use.
fn include_directive(text: &str) -> Option<Include> {
    let trimmed = text.trim_start();
    if trimmed.len() == text.len() {
        return None;
    }
    let path_length =
        trimmed.find(|character: char| character.is_whitespace() || character == '}' || character == ':')?;
    let path = &trimmed[..path_length];
    if path.is_empty() {
        return None;
    }
    let mut rest = &trimmed[path_length..];
    let mut region = None;
    if let Some(after) = rest.strip_prefix(':') {
        let length = after.find(|character: char| !is_region_character(character)).unwrap_or(after.len());
        let name = &after[..length];

        // mdBook reads a number after the colon as a line, so a region name must not be one.
        if name.is_empty() || name.parse::<usize>().is_ok() {
            return None;
        }
        region = Some(name.to_string());
        rest = &after[length..];
    }
    rest.trim_start().starts_with("}}").then(|| Include { path: path.to_string(), region })
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::inventory::tests::message;

    use super::*;

    const README: &str = "\
# Crate

Intro.

## Example

```toml
[dependencies]
```

```rust
fn main() {}
```

### Details

  ```rust,no_run
  let x = 1;

  let y = 2;
  ```

## Example Two

~~~rust
fn other() {}
~~~

## Repeated

```rust
// one
```

## Repeated

```text
not rust
```
";

    #[test]
    fn test_fenced_block_is_rust() {
        let document = MarkdownDocument::parse(
            "```rust\n```\n```rust,ignore\n```\n```rust no_run\n```\n```rustdoc\n```\n```\n```\n",
        );
        let rust = document.blocks().iter().map(FencedBlock::is_rust).collect::<Vec<_>>();
        assert_eq!(rust, [true, true, true, false, false]);
    }

    #[test]
    fn test_markdown_document_parse() {
        let document = MarkdownDocument::parse(README);
        let infos = document.blocks().iter().map(|block| block.info.as_str()).collect::<Vec<_>>();
        assert_eq!(infos, ["toml", "rust", "rust,no_run", "rust", "rust", "text"]);
        assert_eq!(document.blocks()[2].text(), "let x = 1;\n\nlet y = 2;");
        assert_eq!(document.blocks()[3].text(), "fn other() {}");
    }

    #[test]
    fn test_markdown_document_parse_ignores_headings_in_fences() {
        let document = MarkdownDocument::parse("```text\n# not a heading\n```\n# Heading #\n");
        assert_eq!(document.headings, [Heading { level: 1, text: "Heading".to_string(), line: 3 }]);
    }

    #[test]
    fn test_markdown_document_parse_unclosed_fence() {
        let document = MarkdownDocument::parse("```rust\nfn main() {}\n");
        assert_eq!(document.blocks()[0].text(), "fn main() {}");
        assert_eq!(document.blocks()[0].closing_line, None);
    }

    #[test]
    fn test_markdown_document_parse_fences() {
        // A backtick in the info string of a backtick fence makes the line inline code.
        let document = MarkdownDocument::parse("``` a`b\ntext\n```\n");
        assert_eq!(document.blocks()[0].info, "");
        assert_eq!(document.blocks()[0].text(), "");

        // A fence indented by more than three spaces is indented code and opens no block.
        assert!(MarkdownDocument::parse("    ```rust\nfn main() {}\n    ```\n").blocks().is_empty());

        // A closing fence may be longer than the opening one.
        let document = MarkdownDocument::parse("```rust\nfn main() {}\n`````\nafter\n");
        assert_eq!(document.blocks()[0].closing_line, Some(2));
        assert_eq!(document.blocks()[0].text(), "fn main() {}");

        // Only the opening fence character closes a block.
        let document = MarkdownDocument::parse("~~~rust\n```\n~~~\n");
        assert_eq!(document.blocks()[0].closing_line, Some(2));
        assert_eq!(document.blocks()[0].text(), "```");
    }

    #[test]
    fn test_markdown_document_rust_block() {
        let document = MarkdownDocument::parse(README);
        assert_eq!(document.rust_block("Example", 1, "`README.md`").unwrap().text(), "fn main() {}");

        // A section includes its subsections and stops at the next heading of the same level.
        assert_eq!(document.rust_block("Example", 2, "`README.md`").unwrap().text(), "let x = 1;\n\nlet y = 2;");
        assert_eq!(
            message(document.rust_block("Example", 3, "`README.md`")),
            "`README.md` has 2 Rust blocks under the heading `Example`, so there is no block 3",
        );
        assert_eq!(document.rust_block("Example Two", 1, "`README.md`").unwrap().text(), "fn other() {}");
    }

    #[test]
    fn test_markdown_document_rust_block_errors() {
        let document = MarkdownDocument::parse(README);
        assert_eq!(message(document.rust_block("Missing", 1, "`README.md`")), "`README.md` has no heading `Missing`");
        assert_eq!(
            message(document.rust_block("Repeated", 1, "`README.md`")),
            "`README.md` has 2 headings `Repeated`, so the block is ambiguous",
        );
        assert_eq!(
            message(document.rust_block("Example", 0, "`README.md`")),
            "`README.md` selects block 0, and blocks are counted from 1",
        );
        assert_eq!(
            message(document.rust_block("Crate", 9, "`README.md`")),
            "`README.md` has 4 Rust blocks under the heading `Crate`, so there is no block 9",
        );
    }

    #[test]
    fn test_markdown_document_heading_before() {
        let document = MarkdownDocument::parse(README);
        assert_eq!(document.heading_before(document.blocks()[2].opening_line()), Some("Details"));
        assert_eq!(document.heading_before(0), None);
    }

    #[test]
    fn test_markdown_document_replace_block() {
        let document = MarkdownDocument::parse(README);
        let block = document.rust_block("Example", 2, "`README.md`").unwrap();
        assert_eq!(
            document.replace_block(block, "let z = 3;\n\nlet w = 4;\n"),
            README.replace("let x = 1;\n\n  let y = 2;", "let z = 3;\n\n  let w = 4;"),
        );

        // Every line keeps its own line ending, and the new lines end like the opening fence.
        let mixed = "# A\n\n```rust\r\nold\r\n```\nafter\r\n";
        let document = MarkdownDocument::parse(mixed);
        let block = document.rust_block("A", 1, "`README.md`").unwrap();
        assert_eq!(
            document.replace_block(block, "new\n\nlines\n"),
            "# A\n\n```rust\r\nnew\r\n\r\nlines\r\n```\nafter\r\n"
        );

        // The final newline after a fence that is never closed stays.
        let unclosed = "# A\n\n```rust\nold\n";
        let document = MarkdownDocument::parse(unclosed);
        let block = document.rust_block("A", 1, "`README.md`").unwrap();
        assert_eq!(document.replace_block(block, "new\n"), "# A\n\n```rust\nnew\n");
        let document = MarkdownDocument::parse("# A\n\n```rust\nold");
        let block = document.rust_block("A", 1, "`README.md`").unwrap();
        assert_eq!(document.replace_block(block, "new\n"), "# A\n\n```rust\nnew");
    }

    #[test]
    fn test_includes() {
        let chapter = "\
```rust
{{#include ../../examples/xor/model.rs:imports}}

{{ #include  ../../generated/xor.toml }}
{{#include ../../examples/xor/output.txt}}
\\{{#include escaped.rs:2:10}}
let format = format!(\"{{}}\");
```";
        assert_eq!(
            includes(chapter, "docs/src/chapter.md").unwrap(),
            [
                Include { path: "../../examples/xor/model.rs".to_string(), region: Some("imports".to_string()) },
                Include { path: "../../generated/xor.toml".to_string(), region: None },
                Include { path: "../../examples/xor/output.txt".to_string(), region: None },
            ],
        );
    }

    #[test]
    fn test_includes_unsupported_forms() {
        let location = "docs/src/chapter.md";
        assert_eq!(
            message(includes("{{#include ../examples/a.rs:2:10}}", location)),
            "docs/src/chapter.md: `{{#include ../examples/a.rs:2:10}}` is not supported, because the guide includes \
             only whole files and named regions",
        );
        assert_eq!(
            message(includes("{{#include ../examples/a.rs:2}}", location)),
            "docs/src/chapter.md: `{{#include ../examples/a.rs:2}}` is not supported, because the guide includes only \
             whole files and named regions",
        );
        assert_eq!(
            message(includes("{{#include ../examples/a.rs:}}", location)),
            "docs/src/chapter.md: `{{#include ../examples/a.rs:}}` is not supported, because the guide includes only \
             whole files and named regions",
        );
        assert_eq!(
            message(includes("{{#rustdoc_include ../examples/a.rs:main}}", location)),
            "docs/src/chapter.md: `{{#rustdoc_include ../examples/a.rs:main}}` is not supported, because the guide \
             includes only whole files and named regions",
        );
        assert_eq!(
            message(includes("{{#playground ../examples/a.rs}}", location)),
            "docs/src/chapter.md: `{{#playground ../examples/a.rs}}` is not supported, because the guide includes \
             only whole files and named regions",
        );
        assert_eq!(
            message(includes("{{#title Training}}", location)),
            "docs/src/chapter.md: `{{#title Training}}` is not supported, because the guide includes only whole files \
             and named regions",
        );
    }

    #[test]
    fn test_summary_chapters() {
        let summary = "# Summary\n\n[Introduction](index.md)\n\n- [XOR](training/xor.md)\n- [Part](a.md#part)\n";
        assert_eq!(summary_chapters(summary), ["index.md", "training/xor.md"]);
    }

    #[test]
    fn test_publication_summary() {
        let summary = "\
# Summary

[Introduction](index.md)

# Getting Started

- [Installation](getting-started/installation.md)
- [Quickstart](getting-started/quickstart.md)

# Arrays

- [Creating Arrays](arrays/creating-arrays.md)
  - [From Buffers](arrays/from-buffers.md)

# Reference

- [API Reference](reference/api-reference.md)
";
        assert_eq!(publication_summary(summary, &BTreeSet::new()).unwrap(), summary);

        // A part that loses every chapter loses its title, in the middle and at the end. A nested chapter goes with its
        // parent when both are left out.
        let left_out = BTreeSet::from([
            "getting-started/quickstart.md",
            "arrays/creating-arrays.md",
            "arrays/from-buffers.md",
            "reference/api-reference.md",
        ]);
        assert_eq!(
            publication_summary(summary, &left_out).unwrap(),
            "# Summary\n\n[Introduction](index.md)\n\n# Getting Started\n\n\
             - [Installation](getting-started/installation.md)\n",
        );

        // A nested chapter alone is left out without its parent.
        assert_eq!(
            publication_summary(summary, &BTreeSet::from(["arrays/from-buffers.md", "reference/api-reference.md"]))
                .unwrap(),
            "# Summary\n\n[Introduction](index.md)\n\n# Getting Started\n\n\
             - [Installation](getting-started/installation.md)\n- [Quickstart](getting-started/quickstart.md)\n\n\
             # Arrays\n\n- [Creating Arrays](arrays/creating-arrays.md)\n",
        );
    }

    #[test]
    fn test_publication_summary_title() {
        // The title of the summary stays although no chapter follows it before the first part.
        let summary = "# Summary\n\n# First\n\n- [One](one.md)\n\n# Second\n\n- [Two](two.md)\n";
        assert_eq!(
            publication_summary(summary, &BTreeSet::from(["one.md"])).unwrap(),
            "# Summary\n\n# Second\n\n- [Two](two.md)\n",
        );
        assert_eq!(publication_summary(summary, &BTreeSet::from(["one.md", "two.md"])).unwrap(), "# Summary\n");
    }

    #[test]
    fn test_publication_summary_published_child() {
        let summary = "- [Parent](parent.md)\n\n  - [Child](parent/child.md)\n- [Other](other.md)\n";
        assert!(matches!(
            publication_summary(summary, &BTreeSet::from(["parent.md"])),
            Err(Error::Check { message }) if message == "`SUMMARY.md` nests `parent/child.md`, which is published, \
                under `parent.md`, which is left out",
        ));

        // A chapter at the level of a chapter that is left out is not nested under it.
        assert_eq!(
            publication_summary(summary, &BTreeSet::from(["parent.md", "parent/child.md"])).unwrap(),
            "- [Other](other.md)\n",
        );
    }

    #[test]
    fn test_edition_text() {
        let text = "Intro.\n\n<!-- edition: development -->\nThe entries name a commit.\n<!-- /edition -->\n\
                    <!-- edition: release -->\nThe entries name a version.\n\n```text\n<!-- /edition -->\n```\n\
                    <!-- /edition -->\n\nOutro.\n";
        assert_eq!(
            edition_text(text, "development", "a.md").unwrap(),
            "Intro.\n\nThe entries name a commit.\n\nOutro.\n",
        );
        assert_eq!(
            edition_text(text, "release", "a.md").unwrap(),
            "Intro.\n\nThe entries name a version.\n\n```text\n<!-- /edition -->\n```\n\nOutro.\n",
        );

        // A chapter without markers stays as it is, and a marker in a code block is text.
        let plain = "# Title\r\n\n```html\n<!-- edition: draft -->\n```\n";
        assert_eq!(edition_text(plain, "release", "a.md").unwrap(), plain);
    }

    #[test]
    fn test_edition_text_errors() {
        let error = |text: &str| message(edition_text(text, "development", "a.md"));
        assert_eq!(
            error("a\n<!-- edition: draft -->\nb\n<!-- /edition -->\n"),
            "a.md: line 2 names the edition `draft`, and the editions are `development` and `release`",
        );
        assert_eq!(
            error("<!--edition: release-->\nb\n"),
            "a.md: line 1 is not an edition marker of the form `<!-- edition: <name> -->` or `<!-- /edition -->`: \
             <!--edition: release-->",
        );
        assert_eq!(
            error("<!-- edition: release -->\n<!-- edition: development -->\n<!-- /edition -->\n"),
            "a.md: line 2 opens an edition block inside the one that line 1 opens",
        );
        assert_eq!(error("a\n<!-- /edition -->\n"), "a.md: line 2 closes an edition block that is not open");
        assert_eq!(
            error("a\n<!-- edition: release -->\nb\n"),
            "a.md: the `release` edition block that line 2 opens is not closed with `<!-- /edition -->`",
        );
    }

    #[test]
    fn test_rewrite_api_links() {
        let prefix = |name: &str| (name == "ryft_xla").then(|| "https://docs.rs/ryft-xla/0.0.4/ryft_xla/".to_string());
        let text = "See [`Session`](../api/ryft_xla/sessions/struct.Session.html#method.new) and \
                    [the index](../api/index.html).\n\
                    [session]: ../api/ryft_xla/sessions/index.html\n\
                    <a href=\"../api/ryft_xla/\">x</a> `../api/ryft_xla/x.html` ../../api/ryft_xla/y.html\n\
                    ```text\n../api/ryft_xla/z.html\n```\n";
        assert_eq!(
            rewrite_api_links(text, 1, "a.md", prefix).unwrap(),
            "See [`Session`](https://docs.rs/ryft-xla/0.0.4/ryft_xla/sessions/struct.Session.html#method.new) and \
             [the index](../api/index.html).\n\
             [session]: https://docs.rs/ryft-xla/0.0.4/ryft_xla/sessions/index.html\n\
             <a href=\"https://docs.rs/ryft-xla/0.0.4/ryft_xla/\">x</a> `../api/ryft_xla/x.html` \
             ../../api/ryft_xla/y.html\n```text\n../api/ryft_xla/z.html\n```\n",
        );

        // The entry page is at the book root, and a chapter there links without `../`.
        assert_eq!(
            rewrite_api_links("[a](api/ryft_xla/fn.a.html) é api/ryft_xla/b.html", 0, "index.md", prefix).unwrap(),
            "[a](https://docs.rs/ryft-xla/0.0.4/ryft_xla/fn.a.html) é https://docs.rs/ryft-xla/0.0.4/ryft_xla/b.html",
        );
        assert_eq!(
            message(rewrite_api_links("x\n[a](../api/ryft_docs/fn.a.html)", 1, "a.md", prefix)),
            "a.md: line 2 links to the API pages of `ryft_docs`, which is not a publishable library, so the release \
             has no docs.rs page for it",
        );
    }

    #[test]
    fn test_fenced_lines() {
        assert_eq!(fenced_lines("a\n```\nb\n```\nc"), [false, true, true, true, false]);
        assert_eq!(fenced_lines("a\n~~~\nb\n"), [false, true, true, true]);
    }

    #[test]
    fn test_columns() {
        assert_eq!(columns("abc"), 3);
        assert_eq!(columns("x₂ −1"), 5);
    }

    #[test]
    fn test_is_region_character() {
        assert!(is_region_character('a'));
        assert!(is_region_character('7'));
        assert!(is_region_character('_'));
        assert!(is_region_character('-'));
        assert!(!is_region_character(':'));
        assert!(!is_region_character(' '));
        assert!(!is_region_character('}'));
    }
}
