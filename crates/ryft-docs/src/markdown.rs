//! Reading the Markdown sources of the guide and of package READMEs.
//!
//! This module reads only the parts of Markdown that the checks need: ATX headings, fenced code blocks, the chapter
//! list of `SUMMARY.md`, mdBook include directives and the placeholder of an unwritten chapter. Setext headings and
//! indented code blocks are not recognized, because neither the guide nor the READMEs use them for code.

/// The whole body of a chapter that is planned and not written yet. `SUMMARY.md` lists such a chapter so that the
/// sidebar shows the planned structure.
pub(crate) const PLACEHOLDER: &str = "TODO(eaplatanios): Write this.";

/// A heading of a Markdown document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Heading {
    level: usize,
    text: String,
    line: usize,
}

/// A fenced code block of a Markdown document.
#[derive(Clone, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug)]
pub(crate) struct MarkdownDocument {
    lines: Vec<String>,
    headings: Vec<Heading>,
    blocks: Vec<FencedBlock>,
}

impl MarkdownDocument {
    /// Parses `text`. Lines end at `\n`, and a `\r` before it is not part of the line.
    pub(crate) fn parse(text: &str) -> Self {
        let lines =
            text.split('\n').map(|line| line.strip_suffix('\r').unwrap_or(line).to_string()).collect::<Vec<_>>();
        let mut headings = Vec::new();
        let mut blocks = Vec::new();
        let mut index = 0;
        while index < lines.len() {
            let line = &lines[index];
            if let Some((indentation, character, length, info)) = opening_fence(line) {
                let mut closing_line = None;
                let mut content = Vec::new();
                for (candidate_index, candidate) in lines.iter().enumerate().skip(index + 1) {
                    if is_closing_fence(candidate, character, length) {
                        closing_line = Some(candidate_index);
                        break;
                    }
                    let removable = candidate.len() - candidate.trim_start_matches(' ').len();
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
                index = closing_line.map_or(lines.len(), |line| line + 1);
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
    /// blocks of its subsections. A heading that occurs more than once is ambiguous and fails.
    pub(crate) fn rust_block(&self, heading: &str, index: usize) -> Result<&FencedBlock, String> {
        let matches = self.headings.iter().filter(|candidate| candidate.text == heading).collect::<Vec<_>>();
        let start = match matches.as_slice() {
            [] => return Err(format!("has no heading `{heading}`")),
            [start] => *start,
            _ => return Err(format!("has {} headings `{heading}`, so the block is ambiguous", matches.len())),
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
        if index == 0 {
            return Err("selects block 0, and blocks are counted from 1".to_string());
        }
        blocks.get(index - 1).copied().ok_or_else(|| {
            format!("has {} Rust blocks under the heading `{heading}`, so there is no block {index}", blocks.len())
        })
    }

    /// Returns the heading whose section contains the given zero-based line, if any.
    pub(crate) fn heading_before(&self, line: usize) -> Option<&str> {
        self.headings.iter().rev().find(|heading| heading.line < line).map(|heading| heading.text.as_str())
    }

    /// Returns the document with the content of `block` replaced by `text`, keeping its fences and indentation.
    ///
    /// The document keeps its line endings. A document that uses `\r\n` anywhere gets `\r\n` on the new lines.
    pub(crate) fn replace_block(&self, original: &str, block: &FencedBlock, text: &str) -> String {
        let newline = if original.contains("\r\n") { "\r\n" } else { "\n" };
        let indentation = " ".repeat(block.indentation);
        let content = text.trim_end_matches('\n').split('\n').map(|line| {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() { String::new() } else { format!("{indentation}{line}") }
        });
        let end = block.closing_line.unwrap_or(self.lines.len());
        let lines = self.lines[..=block.opening_line]
            .iter()
            .cloned()
            .chain(content)
            .chain(self.lines[end..].iter().cloned())
            .collect::<Vec<_>>();
        lines.join(newline)
    }
}

/// An mdBook `{{#include path}}` or `{{#include path:region}}` directive.
#[derive(Clone, Debug, PartialEq, Eq)]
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
pub(crate) fn includes(text: &str) -> Vec<Include> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("{{") {
        rest = &rest[start + 2..];
        if let Some(include) = include_directive(rest) {
            found.push(include);
        }
    }
    found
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

/// Returns the number of columns of a line as the book shows it, counting each character as one column.
pub(crate) fn columns(line: &str) -> usize {
    line.chars().count()
}

/// Returns the indentation, fence character, fence length and info string of an opening fence.
fn opening_fence(line: &str) -> Option<(usize, char, usize, &str)> {
    let indentation = line.len() - line.trim_start_matches(' ').len();
    if indentation > 3 {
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

/// Returns whether `line` closes a fence of `length` characters `character`.
fn is_closing_fence(line: &str, character: char, length: usize) -> bool {
    let indentation = line.len() - line.trim_start_matches(' ').len();
    let rest = &line[indentation..];
    let run = rest.len() - rest.trim_start_matches(character).len();
    indentation <= 3 && run >= length && rest[run..].trim().is_empty()
}

/// Returns the level and text of an ATX heading line.
fn heading(line: &str) -> Option<(usize, String)> {
    let indentation = line.len() - line.trim_start_matches(' ').len();
    if indentation > 3 {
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

/// Parses the rest of an include directive after its opening `{{`.
fn include_directive(text: &str) -> Option<Include> {
    let text = text.trim_start().strip_prefix("#include")?;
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
        if length == 0 {
            return None;
        }
        region = Some(after[..length].to_string());
        rest = &after[length..];
    }
    rest.trim_start().starts_with("}}").then(|| Include { path: path.to_string(), region })
}

/// Returns whether `character` may appear in a region name.
pub(crate) fn is_region_character(character: char) -> bool {
    character.is_alphanumeric() || character == '_' || character == '-'
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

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
    fn test_markdown_document_parse() {
        let document = MarkdownDocument::parse(README);
        let infos = document.blocks().iter().map(|block| block.info.clone()).collect::<Vec<_>>();
        assert_eq!(infos, ["toml", "rust", "rust,no_run", "rust", "rust", "text"]);
        assert_eq!(document.blocks()[2].text(), "let x = 1;\n\nlet y = 2;");
        assert_eq!(document.blocks()[3].text(), "fn other() {}");
        assert!(document.blocks()[2].is_rust());
        assert!(!document.blocks()[0].is_rust());
        assert_eq!(document.heading_before(document.blocks()[2].opening_line()), Some("Details"));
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
    fn test_markdown_document_rust_block() {
        let document = MarkdownDocument::parse(README);
        assert_eq!(document.rust_block("Example", 1).unwrap().text(), "fn main() {}");

        // A section includes its subsections and stops at the next heading of the same level.
        assert_eq!(document.rust_block("Example", 2).unwrap().text(), "let x = 1;\n\nlet y = 2;");
        assert_eq!(
            document.rust_block("Example", 3).err(),
            Some("has 2 Rust blocks under the heading `Example`, so there is no block 3".to_string()),
        );
        assert_eq!(document.rust_block("Example Two", 1).unwrap().text(), "fn other() {}");
    }

    #[test]
    fn test_markdown_document_rust_block_errors() {
        let document = MarkdownDocument::parse(README);
        assert_eq!(document.rust_block("Missing", 1).err(), Some("has no heading `Missing`".to_string()));
        assert_eq!(
            document.rust_block("Repeated", 1).err(),
            Some("has 2 headings `Repeated`, so the block is ambiguous".to_string()),
        );
        assert_eq!(
            document.rust_block("Example", 0).err(),
            Some("selects block 0, and blocks are counted from 1".to_string()),
        );
        assert_eq!(
            document.rust_block("Crate", 9).err(),
            Some("has 4 Rust blocks under the heading `Crate`, so there is no block 9".to_string()),
        );
    }

    #[test]
    fn test_markdown_document_replace_block() {
        let document = MarkdownDocument::parse(README);
        let block = document.rust_block("Example", 2).unwrap();
        let replaced = document.replace_block(README, block, "let z = 3;\n\nlet w = 4;\n");
        assert!(replaced.contains("  ```rust,no_run\n  let z = 3;\n\n  let w = 4;\n  ```\n"));
        assert_eq!(replaced.len(), README.len());
        let reparsed = MarkdownDocument::parse(&replaced);
        assert_eq!(reparsed.rust_block("Example", 2).unwrap().text(), "let z = 3;\n\nlet w = 4;");

        // A document with Windows line endings keeps them.
        let windows = "# A\r\n\r\n```rust\r\nold\r\n```\r\n";
        let document = MarkdownDocument::parse(windows);
        let replaced = document.replace_block(windows, document.rust_block("A", 1).unwrap(), "new\nlines\n");
        assert_eq!(replaced, "# A\r\n\r\n```rust\r\nnew\r\nlines\r\n```\r\n");
    }

    #[test]
    fn test_includes() {
        let chapter = "\
```rust
{{#include ../../examples/xor/model.rs:imports}}

{{ #include  ../../generated/xor.toml }}
{{#include ../../examples/xor/output.txt}}
{{#title Not an include}}
{{#include ../bad.rs:}}
```";
        assert_eq!(
            includes(chapter),
            [
                Include { path: "../../examples/xor/model.rs".to_string(), region: Some("imports".to_string()) },
                Include { path: "../../generated/xor.toml".to_string(), region: None },
                Include { path: "../../examples/xor/output.txt".to_string(), region: None },
            ],
        );
    }

    #[test]
    fn test_summary_chapters() {
        let summary = "# Summary\n\n[Introduction](index.md)\n\n- [XOR](training/xor.md)\n- [Part](a.md#part)\n";
        assert_eq!(summary_chapters(summary), ["index.md", "training/xor.md"]);
    }

    #[test]
    fn test_columns() {
        assert_eq!(columns("abc"), 3);
        assert_eq!(columns("x₂ −1"), 5);
    }
}
