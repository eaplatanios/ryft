use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::TokenStream;
use quote::{ToTokens, quote, quote_spanned};
use ra_ap_rustc_lexer::{FrontmatterAllowed, TokenKind, tokenize};
use sha2::{Digest, Sha256};
use syn::parse::Parser;
use syn::punctuated::Punctuated;

/// Expands an ordered sequence of sources into a digest and the file dependencies that produced it.
pub(super) fn sources_sha256(input: TokenStream, call_site: Option<&Path>) -> syn::Result<TokenStream> {
    let sources = Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated.parse2(input)?;
    let mut sources = sources.into_iter().peekable();
    let rust = sources.next_if(
        |source| matches!(source, syn::Expr::Path(path) if path.attrs.is_empty() && path.path.is_ident("rust")),
    );

    let mut paths = Vec::new();
    let mut unresolved_path = None;
    let mut hasher = Sha256::new();
    for source in sources {
        // Nested macros reach us before expansion. Resolve each file relative to the invocation just as `include_str!`
        // does, and keep its original path for the compiler to track.
        let source = match source {
            syn::Expr::Lit(syn::ExprLit { attrs, lit: syn::Lit::Str(literal) }) if attrs.is_empty() => literal.value(),
            syn::Expr::Macro(syn::ExprMacro { attrs, mac }) if attrs.is_empty() && mac.path.is_ident("include_str") => {
                let path = mac.parse_body::<syn::LitStr>()?;
                let name = path.value();
                let span = path.span();
                paths.push(path);
                let mut file = PathBuf::from(&name);
                if file.is_relative() {
                    let Some(directory) = call_site.and_then(Path::parent) else {
                        unresolved_path.get_or_insert(span);
                        continue;
                    };
                    file = directory.join(file);
                }
                fs::read_to_string(file)
                    .map_err(|error| syn::Error::new(span, format!("cannot read source `{name}`: {error}")))?
            }
            _ => return Err(syn::Error::new_spanned(source, "expected a string literal or `include_str!(\"path\")`")),
        };

        let normalized = source.replace("\r\n", "\n");
        if rust.is_some() {
            // Each token is non-empty, so a zero length unambiguously ends this input.
            for token in production_tokens(&normalized) {
                hasher.update((token.len() as u64).to_le_bytes());
                hasher.update(token.as_bytes());
            }
            hasher.update(0u64.to_le_bytes());
        } else {
            let prefix = production_prefix(&normalized);
            hasher.update((prefix.len() as u64).to_le_bytes());
            hasher.update(prefix.as_bytes());
        }
    }

    // RustRover can expand a macro without a source file. A named constant lets the IDE resolve the result as `&str`
    // while forcing rustc to diagnose the first unresolved path during constant evaluation, even in unused code.
    let digest = if let Some(span) = unresolved_path {
        quote_spanned! { span =>
            const DIGEST: &str = ::core::panic!("cannot resolve a relative path without a source file");
            DIGEST
        }
    } else {
        hex::encode(hasher.finalize()).into_token_stream()
    };

    // Reading a file in a procedural macro does not register it with rustc. Anonymous constants keep the dependency
    // even for files that are not Rust modules, without including their contents in the binary.
    Ok(quote!({
        #(const _: &str = ::core::include_str!(#paths);)*
        #digest
    }))
}

/// Collects the original spellings of Rust tokens up to the first top-level test module.
fn production_tokens(source: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut depth = 0usize;
    let mut attribute = 0;
    let mut before_test = None;
    let mut start = 0;
    let mut end = 0;
    for token in tokenize(source, FrontmatterAllowed::No) {
        end += token.len as usize;
        if matches!(token.kind, TokenKind::Whitespace | TokenKind::LineComment { .. } | TokenKind::BlockComment { .. })
        {
            start = end;
            continue;
        }

        // The lexer splits compound punctuation into single characters. Keep adjacent operators such as `&&` distinct
        // from `& &`. The overlapping pairs also cover `<<=`, `>>=`, `...` and `..=`.
        if token.len == 1
            && let Some(pair) = source.get(end - 1..=end)
            && (matches!(pair, "&&" | "||" | "<<" | ">>" | "->" | "=>" | ".." | ".=" | "::")
                || matches!(pair, "==" | "!=" | "<=" | ">=")
                || matches!(pair, "+=" | "-=" | "*=" | "/=" | "%=" | "^=" | "&=" | "|="))
        {
            continue;
        }

        // Inspect attributes only at file scope. A test-only helper must not hide production items after it.
        let spelling = &source[start..end];
        match spelling {
            "#" if depth == 0 => attribute = tokens.len(),
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => {
                depth = depth.saturating_sub(1);
                if depth == 0
                    && spelling == "]"
                    && matches!(
                        &tokens[attribute..],
                        ["#", "[", "cfg", "(", "test", ")"] | ["#", "[", "cfg", "(", "all", "(", "test", ",", ..]
                    )
                {
                    before_test.get_or_insert(attribute);
                }
            }
            "mod"
                if depth == 0
                    && let Some(prefix) = before_test =>
            {
                tokens.truncate(prefix);
                break;
            }
            "pub" => {}
            _ if depth == 0 => before_test = None,
            _ => {}
        }
        tokens.push(spelling);
        start = end;
    }
    tokens
}

/// Returns the normalized source up to the first test module, retaining the original whitespace and comments.
fn production_prefix(source: &str) -> &str {
    // Inputs can also be source fragments or version strings, so treat them as ordinary tokens without frontmatter.
    // Token lengths are byte counts, which lets us slice the original source without reconstructing its formatting.
    let mut tokens = tokenize(source, FrontmatterAllowed::No);
    let mut offset = 0;
    let mut before_test = None;
    while let Some(token) = tokens.next() {
        let start = offset;
        offset += token.len as usize;

        // Only a `#` token can start an attribute. Markers inside comments and literals are part of those tokens.
        if before_test.is_none() && token.kind != TokenKind::Pound {
            continue;
        }

        // A whitespace token can span several blank lines and include indentation on the following line.
        if token.kind == TokenKind::Whitespace && source[start..offset].bytes().all(|byte| byte == b'\n') {
            continue;
        }
        if start > 0 && source.as_bytes()[start - 1] != b'\n' {
            before_test = None;
            continue;
        }

        let remaining = &source[start..];
        if let Some(prefix) = before_test {
            if matches!(token.kind, TokenKind::LineComment { .. }) {
                continue;
            }

            // Match the supported visibility prefixes for both inline and external modules of any name. Stop at the
            // saved attribute so the digest excludes the entire test module declaration.
            if ["mod ", "pub mod ", "pub(crate) mod ", "pub(super) mod "]
                .iter()
                .any(|visibility| remaining.starts_with(visibility))
            {
                return &source[..prefix];
            }
        }

        if !remaining.starts_with("#[") {
            before_test = None;
            continue;
        }
        let Some((line, _)) = remaining.split_once('\n') else { break };

        // Save the first test attribute until we know whether it applies to a module or a helper.
        if line == "#[cfg(test)]" || (line.starts_with("#[cfg(all(test,") && line.ends_with("))]")) {
            before_test.get_or_insert(start);
        } else if before_test.is_none() {
            continue;
        }

        // An intervening attribute must occupy a single line. Count nested brackets so a helper following the outer
        // bracket on the same line cannot make an unrelated module look like the test module.
        let end = start + line.len();
        let mut depth = 0;
        for token in tokens.by_ref() {
            offset += token.len as usize;
            match token.kind {
                TokenKind::OpenBracket => depth += 1,
                TokenKind::CloseBracket => depth -= 1,
                _ => {}
            }

            if depth == 0 || offset >= end {
                break;
            }
        }

        if depth != 0 || offset != end {
            before_test = None;
        }
    }

    source
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use super::*;

    /// Checks that a misleading marker preserves production code up to the next real test module.
    fn assert_production_prefix(source: &str) {
        assert_eq!(production_prefix(source), source);
        let with_tests = format!("{source}#[cfg(test)]\nmod tests {{}}");
        assert_eq!(production_prefix(&with_tests), source);
    }

    #[test]
    fn test_sources_sha256() {
        for (input, expected) in [
            (quote!(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (quote!(""), "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc"),
            (quote!("// β\n"), "0569682352b4cc3424857bc241f4227a496904a6b09412e5290b2023cddd7610"),
            (quote!("fn alpha() {}\n", "beta",), "50328e04cf612570ede5b3b3038e442dbcf12ecf981295c636b7657e8bcba799"),
        ] {
            let expansion = sources_sha256(input, None).unwrap();
            assert_eq!(expansion.to_string(), quote!({ #expected }).to_string());
        }
    }

    #[test]
    fn test_sources_sha256_files() {
        let absolute = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        let source = include_str!("../Cargo.toml").replace("\r\n", "\n");
        let mut hasher = Sha256::new();
        hasher.update((source.len() as u64).to_le_bytes());
        hasher.update(source.as_bytes());
        let digest = hex::encode(hasher.finalize());

        // The expansion must register the original path even when the file is outside the module tree.
        for (path, call_site) in [("../Cargo.toml", Some(Path::new("src/lib.rs"))), (absolute, None)] {
            let expansion = sources_sha256(quote!(include_str!(#path)), call_site).unwrap();
            let expected = quote!({
                const _: &str = ::core::include_str!(#path);
                #digest
            });
            assert_eq!(expansion.to_string(), expected.to_string());
        }
    }

    #[test]
    fn test_sources_sha256_source_boundaries() {
        let digest = sources_sha256(quote!("ab", "cd"), None).unwrap().to_string();
        assert_ne!(digest, sources_sha256(quote!("cd", "ab"), None).unwrap().to_string());
        assert_ne!(digest, sources_sha256(quote!("a", "bcd"), None).unwrap().to_string());

        // A file containing only a test module still contributes an empty length prefix.
        let empty = sources_sha256(quote!(""), None).unwrap();
        let tests = sources_sha256(quote!("#[cfg(test)]\nmod tests {}\n"), None).unwrap();
        assert_eq!(tests.to_string(), empty.to_string());
    }

    #[test]
    fn test_sources_sha256_line_endings() {
        // Normalize the bytes and their length together, preserving the lone carriage return before `z`.
        let windows =
            format!("\r\n{}\r\n\r\n{}\rz\r\n#[cfg(test)]\r\nmod tests {{}}\r\n", "x".repeat(95), "y".repeat(95));
        let unix = format!("\n{}\n\n{}\rz\n", "x".repeat(95), "y".repeat(95));
        let expected = "ea59ac35d6bd613b3f5ac53dcdf1ae25061bb16fc30adbdc07b5430a64127ad0";
        for source in [windows, unix] {
            let result = sources_sha256(quote!(#source), None).unwrap();
            assert_eq!(result.to_string(), quote!({ #expected }).to_string());
        }
    }

    #[test]
    fn test_sources_sha256_rust() {
        let source = r##"fn name() -> &'static str { r#"a  // b"# }"##;
        let formatted = indoc! {r##"
            //! Module documentation.
            /// Function documentation.
            fn /* nested /* comment */ */ name() -> &'static str {
                r#"a  // b"# // Keep the literal intact.
            }

            # [ cfg( test ) ] // Still the test boundary.
            /* Comment. */ pub(crate) mod tests {}
        "##};
        let expected = "050507c19662a2723e0c20db1d7dab613c4299027dc206f47dca4fc3428b4276";
        for input in [source, formatted] {
            let expansion = sources_sha256(quote!(rust, #input), None).unwrap();
            assert_eq!(expansion.to_string(), quote!({ #expected }).to_string());
        }

        // Whitespace inside a literal, a token boundary, and the order and boundaries of files all matter.
        for (left, right) in [
            (quote!(rust, #source), quote!(rust, r##"fn name() -> &'static str { r#"a // b"# }"##)),
            (quote!(rust, "a b"), quote!(rust, "ab")),
            (quote!(rust, "a && b"), quote!(rust, "a & &b")),
            (quote!(rust, "a", "b"), quote!(rust, "b", "a")),
            (quote!(rust, "a", "b"), quote!(rust, "a b")),
        ] {
            assert_ne!(
                sources_sha256(left, None).unwrap().to_string(),
                sources_sha256(right, None).unwrap().to_string(),
            );
        }
    }

    #[test]
    fn test_sources_sha256_relative_paths_without_source_file() {
        let expansion = sources_sha256(quote!(rust, include_str!("a.rs"), "version", include_str!("b.rs")), None);
        let expected = quote!({
            const _: &str = ::core::include_str!("a.rs");
            const _: &str = ::core::include_str!("b.rs");
            const DIGEST: &str = ::core::panic!("cannot resolve a relative path without a source file");
            DIGEST
        });
        assert_eq!(expansion.unwrap().to_string(), expected.to_string());
    }

    #[test]
    fn test_sources_sha256_errors() {
        for (input, message) in [
            (quote!(42), "expected a string literal or `include_str!(\"path\")`"),
            (quote!(include_bytes!("a.rs")), "expected a string literal or `include_str!(\"path\")`"),
            (quote!(include_str!(name)), "expected string literal"),
        ] {
            assert_eq!(sources_sha256(input, None).unwrap_err().to_string(), message);
        }

        let error = sources_sha256(quote!(include_str!("missing.rs")), Some(Path::new("src/lib.rs")));
        let cause = fs::read_to_string("src/missing.rs").unwrap_err();
        assert_eq!(error.unwrap_err().to_string(), format!("cannot read source `missing.rs`: {cause}"));
    }

    #[test]
    fn test_production_tokens() {
        let source = indoc! {"
            #[cfg(test)] fn helper() {}
            mod nested { #[cfg(test)] mod checks {} }
            fn run() {}
        "};
        let tests = "#[cfg(all(test, unix))] #[allow(dead_code)] pub(super) mod checks;";
        let tokens = production_tokens(source);
        assert!(tokens.ends_with(&["fn", "run", "(", ")", "{", "}"]));
        assert_eq!(production_tokens(&format!("{source}{tests}")), tokens);
    }

    #[test]
    fn test_production_prefix() {
        let source = indoc! {"
            fn alpha() {}
            #[cfg(test)]
            #[allow(dead_code)]
            #[example([a, b])]
            // Module comment.

            pub(crate) mod tests {}
        "};
        assert_eq!(production_prefix(source), "fn alpha() {}\n");
        assert_eq!(production_prefix("#[cfg(test)]\nmod tests {}\n"), "");
        assert_eq!(production_prefix("#[cfg(all(test, unix))]\npub mod tests {}\n"), "");
        assert_eq!(production_prefix("#[cfg(test)]\npub(super) mod tests;\n"), "");
    }

    #[test]
    fn test_production_prefix_attribute_brackets() {
        // Brackets inside literals and comments do not close the attribute. A multibyte character before the attribute
        // makes the byte offset differ from the character count.
        let source = indoc! {r#"
            const PI: char = 'π';
            #[cfg(test)]
            #[example([']', '['], "]", /* ] */ 1)]
            mod checks {}
        "#};
        assert_eq!(production_prefix(source), "const PI: char = 'π';\n");

        // A multi-line attribute breaks the sequence even if a module follows its closing bracket.
        assert_production_prefix("#[cfg(test)]\n#[allow(\n    dead_code\n)]\nmod adapter {}\n");
    }

    #[test]
    fn test_production_prefix_indentation() {
        assert_production_prefix("    #[cfg(test)]\nmod adapter {}\n");
        assert_production_prefix("#[cfg(test)]\n\n    mod adapter {}\n");
    }

    #[test]
    fn test_production_prefix_test_attribute_on_other_items() {
        let source = indoc! {"
            #[cfg(test)]
            fn helper() {}
            mod adapter {
                #[cfg(test)]
                mod tests {}
            }
        "};
        assert_production_prefix(source);

        let inline = indoc! {"
            #[cfg(test)]
            #[allow(dead_code)] fn helper() {}
            mod adapter {}
        "};
        assert_production_prefix(inline);
        assert_production_prefix("#[cfg(test)]\rfn helper() {}\nmod adapter {}\n");
    }

    #[test]
    fn test_production_prefix_module_marker_in_attribute() {
        let source = indoc! {r##"
            #[cfg(test)]
            #[doc = r#"An example [link]
            mod tests {}
            "#]
            fn helper() {}
        "##};
        assert_production_prefix(source);
    }

    #[test]
    fn test_production_prefix_module_markers_in_literals() {
        let source = indoc! {r##"
            const QUOTE: char = '"';
            const BYTE: u8 = b'\"';
            const TEMPLATE: &str = r#"
            "quoted"
            #[cfg(test)]
            mod tests {}
            "#;
            const EXAMPLE: &str = "\"quoted\"
            #[cfg(all(test, unix))]
            mod tests {}
            ";
        "##};
        assert_production_prefix(source);
    }

    #[test]
    fn test_production_prefix_module_markers_in_comments() {
        let source = indoc! {r#"
            // A quote " or /* in a line comment has no effect.
            /* Example with a nested /* comment */
            #[cfg(test)]
            mod tests {}
            */
        "#};
        assert_production_prefix(source);
    }
}
