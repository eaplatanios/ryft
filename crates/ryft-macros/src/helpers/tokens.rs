use proc_macro2::{Ident, TokenStream, TokenTree};
use quote::ToTokens;

use crate::helpers::idents::same_name;

/// Helper private module making sure that [`TokensHelpers`] is a sealed trait. Refer to
/// [this page](https://predr.ag/blog/definitive-guide-to-sealed-traits-in-rust/) for more information
/// on private traits in Rust.
mod private {
    pub trait Sealed {}
    impl<T: quote::ToTokens + ?Sized> Sealed for T {}
}

/// Defines helper functions for working with values that can be converted to tokens (i.e., values that implement
/// [`ToTokens`], like [`syn::Type`]s and [`syn::Path`]s).
pub trait TokensHelpers: private::Sealed {
    /// Returns the string representation of the tokens of this value without any whitespace (e.g., `Box<Operation<V>>`
    /// rather than `Box < Operation < V > >`). This is meant for rendering code fragments in diagnostics and for
    /// comparing tokens. Note that removing whitespace also joins adjacent identifiers and keywords (e.g., `dyn Trait`
    /// is rendered as `dynTrait`), and so the result is not always valid Rust code.
    fn to_compact_string(&self) -> String;

    /// Returns `true` if this value and `other` consist of the same tokens, ignoring whitespace and the spacing of
    /// punctuation (e.g., `Vec<Vec<u8>>` and `Vec<Vec<u8> >` are equal). Given that procedural macros are executed
    /// before type checking and inference is performed by the Rust compiler, token equality is the strongest type
    /// equality that macros can check for (e.g., type aliases cannot be resolved, and so `Vec<u8>` and
    /// `std::vec::Vec<u8>` are not equal).
    fn tokens_eq<T: ToTokens + ?Sized>(&self, other: &T) -> bool;
}

impl<V: ToTokens + ?Sized> TokensHelpers for V {
    fn to_compact_string(&self) -> String {
        self.to_token_stream().to_string().replace(' ', "")
    }

    fn tokens_eq<T: ToTokens + ?Sized>(&self, other: &T) -> bool {
        self.to_compact_string() == other.to_compact_string()
    }
}

/// Returns whether any leaf token in `tokens` satisfies `predicate`. Descends into delimited groups and passes only
/// their contents to the predicate.
pub(crate) fn any_leaf_token(tokens: TokenStream, predicate: &impl Fn(&TokenTree) -> bool) -> bool {
    tokens.into_iter().any(|token| match token {
        TokenTree::Group(group) => any_leaf_token(group.stream(), predicate),
        token => predicate(&token),
    })
}

/// Returns whether `tokens` contain any of the given `identifiers`, in their raw or ordinary spelling, or any lifetime,
/// recognized by its leading `'`.
pub(crate) fn contains_identifier_or_lifetime(tokens: TokenStream, identifiers: &[&Ident]) -> bool {
    any_leaf_token(tokens, &|token| match token {
        TokenTree::Ident(ident) => identifiers.iter().any(|identifier| same_name(identifier, ident)),
        TokenTree::Punct(punct) => punct.as_char() == '\'',
        _ => false,
    })
}

/// Returns whether `tokens`, including tokens nested inside delimited groups, contain `ident`, in its raw or ordinary
/// spelling, without a preceding `::`. For example, `Family<P>` matches `Family`, while `other::Family<P>` does not.
pub(crate) fn contains_unqualified_identifier(tokens: TokenStream, ident: &Ident) -> bool {
    let mut colons = 0;
    tokens.into_iter().any(|token| {
        let is_qualified = colons == 2;
        colons = match &token {
            TokenTree::Punct(punct) if punct.as_char() == ':' => colons + 1,
            _ => 0,
        };
        match token {
            TokenTree::Group(group) => contains_unqualified_identifier(group.stream(), ident),
            TokenTree::Ident(candidate) => !is_qualified && same_name(&candidate, ident),
            _ => false,
        }
    })
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use proc_macro2::{TokenStream, TokenTree};
    use quote::quote;

    use super::{TokensHelpers, any_leaf_token, contains_identifier_or_lifetime, contains_unqualified_identifier};

    #[test]
    fn test_to_compact_string() {
        assert_eq!(quote!(Box<ArrayOperation<V>>).to_compact_string(), "Box<ArrayOperation<V>>");
        assert_eq!(quote!(ryft::Value<Type = T>).to_compact_string(), "ryft::Value<Type=T>");
        let path: syn::Path = syn::parse_quote!(::ryft::core);
        assert_eq!(path.to_compact_string(), "::ryft::core");
    }

    #[test]
    fn test_tokens_eq() {
        let r#type: syn::Type = syn::parse_quote!(Vec<Vec<u8>>);
        assert!(r#type.tokens_eq(&quote!(Vec<Vec<u8>>)));
        assert!(!r#type.tokens_eq(&quote!(std::vec::Vec<Vec<u8>>)));
    }

    #[test]
    fn test_any_leaf_token() {
        let is_macro = |token: &TokenTree| match token {
            TokenTree::Punct(punct) => punct.as_char() == '!',
            _ => false,
        };
        assert!(any_leaf_token(quote!(transform!()), &is_macro));
        assert!(any_leaf_token(quote!(Box<[(u8, transform!(V))]>), &is_macro));
        assert!(!any_leaf_token(quote!(Box<[(u8, fn(V))]>), &is_macro));
        assert!(!any_leaf_token(TokenStream::new(), &is_macro));
    }

    #[test]
    fn test_contains_identifier_or_lifetime() {
        let n: syn::Ident = syn::parse_quote!(N);
        let v: syn::Ident = syn::parse_quote!(V);
        assert!(contains_identifier_or_lifetime(quote!(LayoutOperation<N>), &[&n]));
        assert!(contains_identifier_or_lifetime(quote!(Box<[(u8, fn(V))]>), &[&n, &v]));
        assert!(contains_identifier_or_lifetime(quote!(&'static str), &[]));
        assert!(contains_identifier_or_lifetime(quote!(LayoutOperation<r#N>), &[&n]));
        assert!(contains_identifier_or_lifetime(quote!(LayoutOperation<N>), &[&syn::parse_quote!(r#N)]));
        assert!(!contains_identifier_or_lifetime(quote!(LayoutOperation<1>), &[&n]));
        assert!(!contains_identifier_or_lifetime(quote!(ScanOperation<V>), &[&n]));
        assert!(!contains_identifier_or_lifetime(quote!(Nested<Name>), &[&n, &v]));
    }

    #[test]
    fn test_contains_unqualified_identifier() {
        let family: syn::Ident = syn::parse_quote!(Family);
        assert!(contains_unqualified_identifier(quote!(Family<P>), &family));
        assert!(contains_unqualified_identifier(quote!(Box<Node<Family<P>>>), &family));
        assert!(contains_unqualified_identifier(quote!(fn(node: Family<P>) -> [(u8, Family<P>); 2]), &family));
        assert!(contains_unqualified_identifier(quote!(<Family<P> as Policy>::Payload), &family));
        assert!(contains_unqualified_identifier(quote!(Box<Node<r#Family<P>>>), &family));
        assert!(contains_unqualified_identifier(quote!(Family<P>), &syn::parse_quote!(r#Family)));
        assert!(!contains_unqualified_identifier(quote!(other::Family<P>), &family));
        assert!(!contains_unqualified_identifier(quote!(other::r#Family<P>), &family));
        assert!(!contains_unqualified_identifier(quote!(Box<Node<crate::other::Family<P>>>), &family));
        assert!(!contains_unqualified_identifier(quote!(Box<Node<P>>), &family));
        assert!(!contains_unqualified_identifier(TokenStream::new(), &family));
    }
}
