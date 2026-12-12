use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::TokenStream;
use quote::quote;
use sha2::{Digest, Sha256};
use syn::parse::Parser;
use syn::punctuated::Punctuated;

/// Expands an ordered sequence of sources into a digest and the file dependencies that produced it.
pub(super) fn sources_sha256(input: TokenStream, call_site: Option<&Path>) -> syn::Result<TokenStream> {
    let sources = Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated.parse2(input)?;
    let mut paths = Vec::new();
    let mut hasher = Sha256::new();
    for source in sources {
        // Nested macros reach us before expansion. Resolve each file relative to the invocation just as `include_str!`
        // does, and keep its original path for the compiler to track.
        let source = match source {
            syn::Expr::Lit(syn::ExprLit { attrs, lit: syn::Lit::Str(literal) }) if attrs.is_empty() => literal.value(),
            syn::Expr::Macro(syn::ExprMacro { attrs, mac }) if attrs.is_empty() && mac.path.is_ident("include_str") => {
                let path = mac.parse_body::<syn::LitStr>()?;
                let name = path.value();
                let mut file = PathBuf::from(&name);
                if file.is_relative() {
                    let directory = call_site.and_then(Path::parent).ok_or_else(|| {
                        syn::Error::new(path.span(), "cannot resolve a relative path without a source file")
                    })?;
                    file = directory.join(file);
                }
                let source = fs::read_to_string(file)
                    .map_err(|error| syn::Error::new(path.span(), format!("cannot read source `{name}`: {error}")))?;
                paths.push(path);
                source
            }
            _ => return Err(syn::Error::new_spanned(source, "expected a string literal or `include_str!(\"path\")`")),
        };

        let normalized = source.replace("\r\n", "\n");
        let prefix = production_prefix(&normalized);
        hasher.update((prefix.len() as u64).to_le_bytes());
        hasher.update(prefix.as_bytes());
    }

    // Reading a file in a procedural macro does not register it with rustc. Anonymous constants keep the dependency
    // even for files that are not Rust modules, without including their contents in the binary.
    let digest = hex::encode(hasher.finalize());
    Ok(quote!({
        #(const _: &str = ::core::include_str!(#paths);)*
        #digest
    }))
}

/// Returns the normalized source up to the first test module, retaining the original whitespace and comments.
fn production_prefix(source: &str) -> &str {
    /// Lexical context carried between lines so examples in comments and literals cannot truncate the digest.
    #[derive(Copy, Clone)]
    enum Context {
        /// Rust source outside comments and literals.
        Code,

        /// A block comment and its nesting depth.
        BlockComment(usize),

        /// A quoted string with backslash escapes.
        String,

        /// A raw string and the number of hashes in its closing delimiter.
        RawString(usize),
    }

    let mut context = Context::Code;
    let mut before_test = None;
    let mut offset = 0;
    for line in source.split_inclusive('\n') {
        let text = line.strip_suffix('\n').unwrap_or(line);

        // Remember the attribute's position because a test helper can precede production code.
        if !matches!(context, Context::Code) {
            before_test = None;
        } else if text.starts_with("#[") {
            if text == "#[cfg(test)]" || (text.starts_with("#[cfg(all(test,") && text.ends_with("))]")) {
                before_test.get_or_insert(offset);
            }
        } else if let Some(start) = before_test {
            // Match the supported visibility prefixes for both inline and external modules of any name.
            // Stop at the saved attribute so the digest excludes the entire test module declaration.
            if ["mod ", "pub mod ", "pub(crate) mod ", "pub(super) mod "]
                .iter()
                .any(|prefix| text.starts_with(prefix))
            {
                return &source[..start];
            }

            if !text.is_empty() && !text.starts_with("//") {
                before_test = None;
            }
        }

        let bytes = text.as_bytes();
        let mut index = 0;
        let mut attribute_depth = 0;
        while index < bytes.len() {
            let remaining = &bytes[index..];
            match (context, remaining) {
                (Context::Code, [b'/', b'/', ..]) => break,
                (Context::Code, [b'/', b'*', ..]) => {
                    context = Context::BlockComment(1);
                    index += 1;
                }
                (Context::BlockComment(depth), [b'/', b'*', ..]) => {
                    context = Context::BlockComment(depth + 1);
                    index += 1;
                }
                (Context::BlockComment(depth), [b'*', b'/', ..]) => {
                    context = if depth == 1 { Context::Code } else { Context::BlockComment(depth - 1) };
                    index += 1;
                }
                // A character or byte literal can contain a double quote.
                (Context::Code, [b'\'', b'"', b'\'', ..]) => index += 2,
                (Context::Code, [b'\'', b'\\', b'"', b'\'', ..]) => index += 3,
                (Context::Code, [b'"', ..]) => {
                    let hashes = bytes[..index].iter().rev().take_while(|&&byte| byte == b'#').count();
                    context = if bytes[..index - hashes].ends_with(b"r") {
                        Context::RawString(hashes)
                    } else {
                        Context::String
                    };
                }
                (Context::String, [b'\\', ..]) => index += 1,
                (Context::String, [b'"', ..]) => context = Context::Code,
                (Context::RawString(hashes), [b'"', rest @ ..]) => {
                    if rest.len() >= hashes && rest[..hashes].iter().all(|&byte| byte == b'#') {
                        context = Context::Code;
                        index += hashes;
                    }
                }
                (Context::Code, [b'[', ..]) if before_test.is_some() => {
                    // A single-line attribute can contain nested brackets. Code after its outer bracket belongs
                    // to the annotated item and prevents a later module from being mistaken for that item.
                    attribute_depth += 1
                }
                (Context::Code, [b']', ..]) if attribute_depth > 0 => {
                    attribute_depth -= 1;
                    if attribute_depth == 0 && remaining.len() > 1 {
                        before_test = None;
                    }
                }
                _ => {}
            }

            index += 1;
        }

        if attribute_depth > 0 {
            before_test = None;
        }

        offset += line.len();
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
    fn test_sources_sha256_errors() {
        for (input, message) in [
            (quote!(42), "expected a string literal or `include_str!(\"path\")`"),
            (quote!(include_bytes!("a.rs")), "expected a string literal or `include_str!(\"path\")`"),
            (quote!(include_str!(name)), "expected string literal"),
            (quote!(include_str!("a.rs")), "cannot resolve a relative path without a source file"),
        ] {
            assert_eq!(sources_sha256(input, None).unwrap_err().to_string(), message);
        }

        let error = sources_sha256(quote!(include_str!("missing.rs")), Some(Path::new("src/lib.rs")));
        let cause = fs::read_to_string("src/missing.rs").unwrap_err();
        assert_eq!(error.unwrap_err().to_string(), format!("cannot read source `missing.rs`: {cause}"));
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
