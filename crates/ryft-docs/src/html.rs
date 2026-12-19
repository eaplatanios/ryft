//! Reading the pages that mdBook renders, and escaping the text of the pages that this tool writes.
//!
//! The checks need the code blocks, element identifiers, links and tab groups of a page, which a small tokenizer
//! recovers. It reads start and end tags with their attributes, text, comments and declarations, decodes character
//! references, and treats the content of `script` and `style` elements as raw text. It does not build a tree, so it
//! accepts any markup that mdBook writes.

use std::collections::HashSet;

/// A code block of a rendered page, which is the text of a `code` element inside a `pre` element.
#[derive(Clone, Debug)]
pub(crate) struct CodeBlock {
    classes: Vec<String>,
    text: String,
}

impl CodeBlock {
    /// Returns the decoded text of the block, as a reader copies it.
    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    /// Returns whether the block carries the class `language-<language>`.
    pub(crate) fn is_language(&self, language: &str) -> bool {
        self.classes.iter().any(|class| class.strip_prefix("language-") == Some(language))
    }
}

/// The code blocks, element identifiers, repeated identifiers, links, base, tab groups and hidden lines of one rendered
/// page.
#[derive(Clone, Debug, Default)]
pub(crate) struct Page {
    blocks: Vec<CodeBlock>,
    identifiers: HashSet<String>,
    duplicate_identifiers: Vec<String>,
    links: Vec<String>,
    base: Option<String>,
    tab_keys: HashSet<String>,
    has_hidden_lines: bool,
}

impl Page {
    /// Parses a rendered page.
    pub(crate) fn parse(html: &str) -> Self {
        let mut page = Self::default();
        let mut in_pre = false;
        let mut current: Option<CodeBlock> = None;
        let mut position = 0;
        while position < html.len() {
            let rest = &html[position..];
            let Some(offset) = rest.find('<') else {
                record_text(&mut current, rest);
                break;
            };
            record_text(&mut current, &rest[..offset]);
            let markup = &rest[offset..];
            position += offset;
            if let Some(comment) = markup.strip_prefix("<!--") {
                position += "<!--".len() + comment.find("-->").map_or(comment.len(), |end| end + "-->".len());
            } else if markup.starts_with("<!") || markup.starts_with("<?") {
                position += markup.find('>').map_or(markup.len(), |end| end + 1);
            } else if let Some(end_tag) = markup.strip_prefix("</") {
                let length = end_tag.find('>').map_or(end_tag.len(), |end| end + 1);
                let name = tag_name(end_tag);
                position += "</".len() + length;
                match name.as_str() {
                    "code" => {
                        if let Some(block) = current.take() {
                            page.blocks.push(block);
                        }
                    }
                    "pre" => in_pre = false,
                    _ => {}
                }
            } else if markup[1..].starts_with(|character: char| character.is_ascii_alphabetic()) {
                let (name, attributes, length) = parse_start_tag(&markup[1..]);
                position += "<".len() + length;
                page.record_start_tag(&name, &attributes, in_pre, &mut current);
                if name == "pre" {
                    in_pre = true;
                }
                if name == "script" || name == "style" {
                    let closing = format!("</{name}");
                    let raw = &html[position..];
                    position += raw.to_ascii_lowercase().find(&closing).unwrap_or(raw.len());
                }
            } else {
                record_text(&mut current, "<");
                position += 1;
            }
        }
        page
    }

    /// Returns the code blocks in page order.
    pub(crate) fn blocks(&self) -> &[CodeBlock] {
        &self.blocks
    }

    /// Returns the `id` attributes and `a` element names of the page, which fragments can address.
    pub(crate) fn identifiers(&self) -> &HashSet<String> {
        &self.identifiers
    }

    /// Returns the `id` values that an earlier element of the page already carries, in page order and each once. A
    /// fragment reaches only the first element with an identifier, so a repeated one hides a link target.
    pub(crate) fn duplicate_identifiers(&self) -> &[String] {
        &self.duplicate_identifiers
    }

    /// Returns the `href` and `src` values of `a`, `img`, `link` and `script` elements in page order.
    pub(crate) fn links(&self) -> &[String] {
        &self.links
    }

    /// Returns the `href` of the page's `base` element, if any.
    pub(crate) fn base(&self) -> Option<&str> {
        self.base.as_deref()
    }

    /// Returns the `data-tabs-key` values of the page's tab groups.
    pub(crate) fn tab_keys(&self) -> &HashSet<String> {
        &self.tab_keys
    }

    /// Returns whether a code block hides lines, which mdBook marks with a span of class `boring`.
    pub(crate) fn has_hidden_lines(&self) -> bool {
        self.has_hidden_lines
    }

    /// Records a start tag.
    fn record_start_tag(
        &mut self,
        name: &str,
        attributes: &[(String, String)],
        in_pre: bool,
        current: &mut Option<CodeBlock>,
    ) {
        let attribute = |key: &str| attributes.iter().find(|(name, _)| name == key).map(|(_, value)| value.as_str());
        let classes = attribute("class").unwrap_or("").split_whitespace().map(str::to_string).collect::<Vec<_>>();
        if let Some(identifier) = attribute("id").filter(|identifier| !identifier.is_empty())
            && !self.identifiers.insert(identifier.to_string())
            && !self.duplicate_identifiers.iter().any(|duplicate| duplicate == identifier)
        {
            self.duplicate_identifiers.push(identifier.to_string());
        }
        if name == "a"
            && let Some(anchor) = attribute("name").filter(|anchor| !anchor.is_empty())
        {
            self.identifiers.insert(anchor.to_string());
        }
        if name == "base"
            && let Some(href) = attribute("href").filter(|href| !href.is_empty())
        {
            self.base = Some(href.to_string());
        }
        if name == "div" && classes.iter().any(|class| class == "tabs") {
            self.tab_keys.insert(attribute("data-tabs-key").unwrap_or("").to_string());
        }
        if matches!(name, "a" | "img" | "link" | "script") {
            for key in ["href", "src"] {
                if let Some(link) = attribute(key).filter(|link| !link.is_empty()) {
                    self.links.push(link.to_string());
                }
            }
        }
        if name == "span" && current.is_some() && classes.iter().any(|class| class == "boring") {
            self.has_hidden_lines = true;
        }
        if name == "code" && in_pre {
            *current = Some(CodeBlock { classes, text: String::new() });
        }
    }
}

/// Records text, which belongs to the open code block if there is one.
fn record_text(current: &mut Option<CodeBlock>, text: &str) {
    if let Some(block) = current {
        block.text.push_str(&decode(text));
    }
}

/// Returns the lowercase tag name at the start of `text`.
fn tag_name(text: &str) -> String {
    text.chars()
        .take_while(|character| !character.is_whitespace() && *character != '>' && *character != '/')
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Parses a start tag after its `<`. Returns the lowercase name, the attributes with lowercase names and decoded
/// values, and the length of the tag including its closing `>`. A tag that is not closed extends to the end of `text`.
fn parse_start_tag(text: &str) -> (String, Vec<(String, String)>, usize) {
    let name = tag_name(text);
    let mut attributes = Vec::new();
    let bytes = text.as_bytes();
    let mut position = name.len();
    loop {
        while position < bytes.len() && (bytes[position].is_ascii_whitespace() || bytes[position] == b'/') {
            position += 1;
        }
        if position >= bytes.len() {
            return (name, attributes, text.len());
        }
        if bytes[position] == b'>' {
            return (name, attributes, position + 1);
        }
        let start = position;
        while position < bytes.len()
            && !matches!(bytes[position], b'=' | b'>' | b'/')
            && !bytes[position].is_ascii_whitespace()
        {
            position += 1;
        }
        let key = text[start..position].to_ascii_lowercase();
        while position < bytes.len() && bytes[position].is_ascii_whitespace() {
            position += 1;
        }
        let mut value = String::new();
        if position < bytes.len() && bytes[position] == b'=' {
            position += 1;
            while position < bytes.len() && bytes[position].is_ascii_whitespace() {
                position += 1;
            }
            if position < bytes.len() && (bytes[position] == b'"' || bytes[position] == b'\'') {
                let quote = bytes[position];
                let end = text[position + 1..].find(quote as char).map_or(text.len(), |end| position + 1 + end);
                value = decode(&text[position + 1..end]);
                position = (end + 1).min(text.len());
            } else {
                let start = position;
                while position < bytes.len() && bytes[position] != b'>' && !bytes[position].is_ascii_whitespace() {
                    position += 1;
                }
                value = decode(&text[start..position]);
            }
        }
        attributes.push((key, value));
    }
}

/// Escapes `text` for element content and for a quoted attribute value.
pub(crate) fn encode(text: &str) -> String {
    let mut encoded = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '&' => encoded.push_str("&amp;"),
            '<' => encoded.push_str("&lt;"),
            '>' => encoded.push_str("&gt;"),
            '"' => encoded.push_str("&quot;"),
            '\'' => encoded.push_str("&#39;"),
            character => encoded.push(character),
        }
    }
    encoded
}

/// Decodes the character references of `text`. Unknown named references stay as they are.
fn decode(text: &str) -> String {
    let mut decoded = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        decoded.push_str(&rest[..start]);
        rest = &rest[start..];
        let reference = rest[1..].find(';').map(|end| &rest[1..end + 1]);
        let character = reference.and_then(|reference| match reference {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some('\u{a0}'),
            _ => {
                let number = reference.strip_prefix('#')?;
                let code = match number.strip_prefix(['x', 'X']) {
                    Some(hexadecimal) => u32::from_str_radix(hexadecimal, 16).ok()?,
                    None => number.parse().ok()?,
                };
                char::from_u32(code)
            }
        });
        match (reference, character) {
            (Some(reference), Some(character)) => {
                decoded.push(character);
                rest = &rest[reference.len() + 2..];
            }
            _ => {
                decoded.push('&');
                rest = &rest[1..];
            }
        }
    }
    decoded.push_str(rest);
    decoded
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_page_parse() {
        let page = Page::parse(
            r##"<!DOCTYPE HTML>
<html lang="en">
<head>
<base href="/ryft/">
<link rel="stylesheet" href="theme/guide.css">
<script src="theme/guide.js"></script>
<script>if (a < b && "</div>") {}</script>
<style>pre > code { color: red; }</style>
</head>
<body>
<!-- <a href="commented.html" id="commented"> -->
<main>
<h2 id="example"><a class="header" href="#example">Example</a></h2>
<a name="legacy"></a>
<div class="tabs" data-tabs-key="backend">
<pre><code class="language-rust">fn main() {
    let x = Vec::&lt;u8&gt;::new(); // &quot;quoted&quot; &amp; &#39;single&#39; &#x2014;
}</code></pre>
<pre><code class="language-text hljs">a &unknown; b</code></pre>
</div>
<code>inline</code>
<pre><code class="language-rust"><span class="boring">use hidden;
</span>fn shown() {}</code></pre>
<img src='images/logo.svg' alt=x>
</main>
</body>
</html>
"##,
        );
        assert_eq!(page.blocks().len(), 3);
        assert_eq!(
            page.blocks()[0].text(),
            "fn main() {\n    let x = Vec::<u8>::new(); // \"quoted\" & 'single' \u{2014}\n}",
        );
        assert!(page.blocks()[0].is_language("rust"));
        assert!(!page.blocks()[0].is_language("rus"));
        assert!(page.blocks()[1].is_language("text"));
        assert_eq!(page.blocks()[1].text(), "a &unknown; b");
        assert_eq!(page.blocks()[2].text(), "use hidden;\nfn shown() {}");
        assert!(page.has_hidden_lines());
        assert_eq!(page.base(), Some("/ryft/"));
        assert_eq!(page.identifiers(), &HashSet::from(["example".to_string(), "legacy".to_string()]));
        assert_eq!(page.duplicate_identifiers(), Vec::<String>::new());
        assert_eq!(page.tab_keys(), &HashSet::from(["backend".to_string()]));
        assert_eq!(page.links(), ["theme/guide.css", "theme/guide.js", "#example", "images/logo.svg"]);
    }

    #[test]
    fn test_page_parse_without_hidden_lines() {
        let page = Page::parse(
            "<pre><code class=\"language-rust\"><span class=\"hljs not-boring\">fn a() {}</span></code></pre>\
             <span class=\"boring\">outside a block</span>",
        );
        assert!(!page.has_hidden_lines());
        assert_eq!(page.blocks()[0].text(), "fn a() {}");
    }

    #[test]
    fn test_page_parse_duplicate_identifiers() {
        // An anchor may carry its identifier as `id` and as `name`. An identifier that three elements carry is
        // reported once, and an empty one never.
        let page = Page::parse(
            "<h2 id=\"setup\">Setup</h2><a id=\"legacy\" name=\"legacy\"></a><h2 id=\"setup\">Setup</h2>\
             <p id=\"\"></p><p id=\"\"></p><h3 id=\"notes\">Notes</h3><div id=\"notes\"></div><h2 id=\"setup\"></h2>",
        );
        assert_eq!(page.duplicate_identifiers(), ["setup", "notes"]);
    }

    #[test]
    fn test_parse_start_tag() {
        assert_eq!(
            parse_start_tag("A HREF=a&amp;b data-x = 'y' hidden>rest"),
            (
                "a".to_string(),
                vec![
                    ("href".to_string(), "a&b".to_string()),
                    ("data-x".to_string(), "y".to_string()),
                    ("hidden".to_string(), String::new()),
                ],
                35,
            ),
        );
        assert_eq!(parse_start_tag("br/>rest"), ("br".to_string(), Vec::new(), 4));

        // A tag that is not closed extends to the end of the text, including an unterminated quoted value.
        assert_eq!(
            parse_start_tag("img src=\"logo.svg"),
            ("img".to_string(), vec![("src".to_string(), "logo.svg".to_string())], 17),
        );
    }

    #[test]
    fn test_encode() {
        assert_eq!(encode("a <b> & \"c\" 'd'"), "a &lt;b&gt; &amp; &quot;c&quot; &#39;d&#39;");
        assert_eq!(decode(&encode("Vec<&'static str>")), "Vec<&'static str>");
    }

    #[test]
    fn test_decode() {
        assert_eq!(decode("a &lt;b&gt; &amp;amp; &#65;&#x42; &bogus; & end"), "a <b> &amp; AB &bogus; & end");
    }
}
