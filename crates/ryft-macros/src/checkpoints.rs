use std::collections::HashSet;

use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::ext::IdentExt;

use crate::helpers::attributes::Attribute;
use crate::helpers::hygiene::const_block;
use crate::helpers::idents::IdentHelpers;
use crate::helpers::symbols::Symbol;

/// How a field of a [`Checkpointable`](derive@crate::Checkpointable) struct is stored.
enum Handler {
    /// Clone the default handler from the context.
    Default,

    /// Serialize and deserialize the field as JSON.
    Json,

    /// Save a cursor and restore it into a caller-supplied object.
    Stateful { per_process: bool },
}

/// Parses field attributes together so their order does not affect the choice of handler.
fn entry(field: &syn::Field) -> syn::Result<(syn::LitStr, Handler)> {
    let mut name = Attribute::<syn::LitStr>::new(Symbol::new("name"));
    let mut json = Attribute::<bool>::new(Symbol::new("json"));
    let mut stateful = Attribute::<bool>::new(Symbol::new("stateful"));
    let mut per_process = Attribute::<bool>::new(Symbol::new("per_process"));
    for attribute in &field.attrs {
        if attribute.path().is_ident("ryft") {
            return Err(syn::Error::new_spanned(attribute, "use `#[checkpoint(...)]` on checkpoint fields"));
        }
        if attribute.path().is_ident("checkpoint") {
            attribute.parse_nested_meta(|meta| match &meta.path {
                path if path == &name.name() => name.set(&meta),
                path if path == &json.name() => json.set(&meta),
                path if path == &stateful.name() => stateful.set(&meta),
                path if path == &per_process.name() => per_process.set(&meta),
                _ => Err(meta.error("expected `name`, `json`, `stateful` or `per_process`")),
            })?;
        }
    }

    let handler = match (json.is_set(), stateful.is_set(), per_process.is_set()) {
        (true, true, _) => return Err(syn::Error::new_spanned(field, "choose either `json` or `stateful`")),
        (_, false, true) => return Err(syn::Error::new_spanned(field, "`per_process` requires `stateful`")),
        (false, false, false) => Handler::Default,
        (true, false, false) => Handler::Json,
        (false, true, per_process) => Handler::Stateful { per_process },
    };
    let ident = field.ident.as_ref().unwrap();
    let name = name.get().unwrap_or_else(|| syn::LitStr::new(&ident.unraw().to_string(), ident.span()));
    let value = name.value();
    if matches!(value.as_str(), "" | "." | "..") || value.contains(['/', '\\', '\0']) {
        return Err(syn::Error::new_spanned(name, "checkpoint names must be single path components"));
    }

    // Match the names reserved by `validate_checkpointable_name` in `ryft-checkpoints` for all storage backends.
    let normalized = value.to_ascii_lowercase();
    if matches!(normalized.as_str(), "_checkpoint_metadata" | "commit_success.txt" | "_ryft_generations")
        || normalized.ends_with(".ryft-lock")
        || normalized.ends_with(".ryft-pending")
    {
        return Err(syn::Error::new_spanned(name, format!("checkpoint name `{value}` is reserved")));
    }

    Ok((name, handler))
}

/// Resolves the checkpoint API through the Ryft facade or a direct dependency.
fn checkpoint_path(attributes: &[syn::Attribute]) -> syn::Result<syn::Path> {
    let mut path = Attribute::<syn::Path>::new(Symbol::new("crate"));
    let mut facade = true;
    for attribute in attributes {
        if attribute.path().is_ident("ryft") || attribute.path().is_ident("checkpoint") {
            facade = attribute.path().is_ident("ryft");
            attribute.parse_nested_meta(|meta| {
                if meta.path.is_ident("crate") {
                    path.set(&meta)
                } else {
                    Err(meta.error("expected `crate` on the checkpoint struct"))
                }
            })?;
        }
    }

    let mut path = path.get().unwrap_or_else(|| syn::parse_quote!(::ryft));
    if facade {
        path.segments.push(syn::parse_quote!(checkpoints));
    }
    Ok(path)
}

/// Generates ordinary group builders. Only the typed request needs a closure to rebuild the struct on the reader.
pub(super) fn expand(input: syn::DeriveInput) -> syn::Result<TokenStream> {
    let path = checkpoint_path(&input.attrs)?;
    let syn::Data::Struct(syn::DataStruct { fields: syn::Fields::Named(fields), .. }) = &input.data else {
        return Err(syn::Error::new_spanned(&input.ident, "`Checkpointable` requires a struct with named fields"));
    };
    if fields.named.is_empty() {
        return Err(syn::Error::new_spanned(&input.ident, "a checkpoint must have at least one field"));
    }

    // The request owns the handlers. Capture the struct and input types without borrowing the context.
    let generics = &input.generics;
    let captures = generics.params.iter().map(|param| match param {
        syn::GenericParam::Lifetime(param) => param.lifetime.to_token_stream(),
        syn::GenericParam::Type(param) => param.ident.to_token_stream(),
        syn::GenericParam::Const(param) => param.ident.to_token_stream(),
    });

    // Avoid shadowing the enclosing struct's lifetimes, types and constants.
    let mut prefix = "__Ryft".to_string();
    for ident in generics.params.iter().filter_map(IdentHelpers::ident) {
        let name = ident.unraw().to_string().to_lowercase();
        while name.starts_with(&prefix.to_lowercase()) {
            prefix.push('_');
        }
    }
    let handler = format_ident!("{prefix}Handler");
    let borrow = syn::Lifetime::new(&format!("'{}", prefix.to_lowercase()), input.ident.span());

    let mut names = Vec::new();
    let mut seen = HashSet::new();
    let mut entries = Vec::new();
    let mut save_bounds = Vec::new();
    let mut load_bounds = Vec::new();
    let mut inputs = Vec::new();
    let mut arguments = Vec::new();
    let mut loads = Vec::new();
    let mut cursors = Vec::new();
    let mut restored = Vec::new();
    let mut uses_default = false;
    let mut per_process = false;
    for (index, field) in fields.named.iter().enumerate() {
        let (name, kind) = entry(field)?;
        if !seen.insert(name.value().to_lowercase()) {
            return Err(syn::Error::new_spanned(name, "duplicate checkpoint name ignoring case"));
        }

        let ident = field.ident.as_ref().unwrap();
        let ty = &field.ty;
        let value = format_ident!("__value_{index}");
        let argument = format_ident!("{}_input", ident.unraw());
        let saver = match kind {
            Handler::Default => {
                uses_default = true;
                let input = format_ident!("{prefix}Input{index}");
                arguments.push(quote!(#argument: #input));
                save_bounds.push(quote!(#handler: #path::CheckpointableSaver<#ty>));
                load_bounds.push(quote!(#handler: #path::CheckpointableLoader<#input, Output = #ty>));
                loads.push(quote! {
                    let #value = #path::CheckpointableLoader::<#input>::load(
                        &__handler, &__directory.join(#name), #argument,
                    )?;
                });
                inputs.push(input);
                quote!(::core::clone::Clone::clone(__context.handler()))
            }
            Handler::Json => {
                let json = quote!(#path::JsonHandler);
                let input = quote!(::core::marker::PhantomData<#ty>);
                save_bounds.push(quote!(#json: #path::CheckpointableSaver<#ty>));
                load_bounds.push(quote!(#json: #path::CheckpointableLoader<#input, Output = #ty>));
                loads.push(quote! {
                    let #value = #path::CheckpointableLoader::load(
                        &#json::default(), &__directory.join(#name), ::core::marker::PhantomData::<#ty>,
                    )?;
                });
                quote!(#json::default())
            }
            Handler::Stateful { per_process: local } => {
                arguments.push(quote!(#argument: #ty));
                save_bounds.push(quote!(#ty: #path::StatefulCheckpointable));
                load_bounds.push(quote!(#ty: #path::StatefulCheckpointable));
                let (save, load) = if local {
                    per_process = true;
                    (quote!(#path::StatefulHandler::per_process(__context.multiprocessing_options())), quote!(__local))
                } else {
                    (quote!(#path::StatefulHandler::Replicated), quote!(#path::StatefulHandler::Replicated))
                };

                // The request owns the initialized object, so a worker can return it with the other restored fields.
                cursors.push(quote! {
                    let mut #value = #argument;
                    #path::CheckpointableLoader::load(&#load, &__directory.join(#name), &mut #value)?;
                });
                save
            }
        };
        names.push(name.clone());
        entries.push(quote!(.with_handler(#name, #saver, &self.#ident)));
        restored.push(quote!(#ident: #value));
    }

    let clone = uses_default.then(|| quote!(#handler: ::core::clone::Clone,));
    let default = uses_default.then(|| quote!(let __handler = ::core::clone::Clone::clone(__context.handler());));
    let local = per_process.then(|| {
        quote! {
            let __local = #path::StatefulHandler::per_process(__context.multiprocessing_options());
        }
    });
    let mut save_generics = generics.clone();
    save_generics.params.push(syn::parse_quote!(#handler));
    let (save_implementation, _, _) = save_generics.split_for_impl();
    let predicates = generics.where_clause.as_ref().map(|clause| &clause.predicates);
    let ident = &input.ident;
    let visibility = &input.vis;
    let (implementation, types, constraints) = generics.split_for_impl();
    Ok(const_block(quote! {
        impl #save_implementation #path::Checkpointable<#handler> for #ident #types
        where
            #clone
            #(#save_bounds,)*
            #predicates
        {
            fn checkpointables<#borrow>(
                &#borrow self, __context: &#path::Context<#handler>,
            ) -> #path::Checkpointables<#borrow>
            where
                #handler: #borrow,
            {
                #path::Checkpointables::new() #(#entries)*
            }
        }

        impl #implementation #ident #types #constraints {
            /// Requests this struct from a single checkpoint generation. Pass the non-JSON inputs in field order.
            #visibility fn checkpoint_loads<#handler, #(#inputs,)*>(
                __context: &#path::Context<#handler>, #(#arguments,)*
            ) -> impl #path::CheckpointableLoads<Output = Self> + use<#(#captures,)* #handler, #(#inputs,)*>
            where
                #clone
                #(#load_bounds,)*
            {
                #default
                #local
                #path::loading::derived_loads(&[#(#names,)*], move |__directory| {
                    #(#loads __directory.context().validate_not_canceled()?;)*
                    #(#cursors __directory.context().validate_not_canceled()?;)*
                    ::core::result::Result::Ok(Self { #(#restored,)* })
                })
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use syn::parse_quote;

    use super::*;

    #[test]
    fn test_entry() {
        let field = parse_quote!(r#type: String);
        let (name, handler) = entry(&field).unwrap();
        assert_eq!(name.value(), "type");
        assert!(matches!(handler, Handler::Default));

        let field = parse_quote!(#[checkpoint(name = "config", json)] settings: Config);
        let (name, handler) = entry(&field).unwrap();
        assert_eq!(name.value(), "config");
        assert!(matches!(handler, Handler::Json));

        let field = parse_quote!(#[checkpoint(per_process)] #[checkpoint(stateful)] loader: Loader);
        let (_, handler) = entry(&field).unwrap();
        assert!(matches!(handler, Handler::Stateful { per_process: true }));
    }

    #[test]
    fn test_entry_errors() {
        for field in [
            parse_quote!(#[checkpoint(name = "")] value: u64),
            parse_quote!(#[checkpoint(name = "..")] value: u64),
            parse_quote!(#[checkpoint(name = "a\\b")] value: u64),
            parse_quote!(#[checkpoint(name = "a\0b")] value: u64),
            parse_quote!(#[checkpoint(name = 3)] value: u64),
            parse_quote!(#[checkpoint(name = "a", name = "b")] value: u64),
            parse_quote!(#[checkpoint(json)] #[checkpoint(json)] value: u64),
            parse_quote!(#[checkpoint(stateful, stateful)] value: u64),
            parse_quote!(#[checkpoint(json, per_process)] value: u64),
            parse_quote!(#[ryft(json)] value: u64),
        ] {
            assert!(entry(&field).is_err(), "accepted {field:?}");
        }
    }

    #[test]
    fn test_entry_reserved_names() {
        let reserved =
            ["_CHECKPOINT_METADATA", "Commit_Success.txt", "_ryft_generations", "a.RYFT-LOCK", "b.ryft-pending"];
        for name in reserved {
            let field = parse_quote!(#[checkpoint(name = #name)] value: u64);
            let expected = format!("checkpoint name `{name}` is reserved");
            assert!(matches!(entry(&field), Err(error) if error.to_string() == expected));
        }

        // Only multi-tier saves reserve `_SNAPSHOT`.
        for name in ["_SNAPSHOT", "a.ryft-lock.json", "weights.pending"] {
            let field = parse_quote!(#[checkpoint(name = #name)] value: u64);
            assert_eq!(entry(&field).unwrap().0.value(), name);
        }
    }

    #[test]
    fn test_checkpoint_path() {
        let expected: syn::Path = parse_quote!(::ryft::checkpoints);
        assert_eq!(checkpoint_path(&[]).unwrap(), expected);
        let facade: syn::Attribute = parse_quote!(#[ryft(crate = "library::ryft")]);
        let direct: syn::Attribute = parse_quote!(#[checkpoint(crate = "crate")]);
        let expected: syn::Path = parse_quote!(library::ryft::checkpoints);
        assert_eq!(checkpoint_path(std::slice::from_ref(&facade)).unwrap(), expected);
        let expected: syn::Path = parse_quote!(crate);
        assert_eq!(checkpoint_path(std::slice::from_ref(&direct)).unwrap(), expected);
        assert!(checkpoint_path(&[facade, direct]).is_err());
        assert!(checkpoint_path(&[parse_quote!(#[checkpoint(crate = "bad path")])]).is_err());
    }

    #[test]
    fn test_expand() {
        let generated = expand(parse_quote! {
            pub struct TrainingState<'o, P: Parameter, L, const N: usize> where L: 'o {
                models: [Model<P>; N],
                #[checkpoint(stateful)]
                loader: Cursor<'o, L>,
                #[checkpoint(json)]
                step: u64,
            }
        })
        .unwrap();
        syn::parse2::<syn::ItemConst>(generated).unwrap();
        assert!(expand(parse_quote!(union Invalid { field: u32 })).is_err());
        assert!(
            expand(parse_quote!(
                struct Unit;
            ))
            .is_err()
        );
    }
}
