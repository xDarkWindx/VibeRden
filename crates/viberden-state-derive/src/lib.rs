//! `#[derive(SaveState)]`: a type goes into a save state field by field.
//!
//! Every field is part of it unless it says why not, so a field that somebody adds later is saved
//! too, or its type has to learn how:
//!
//! - `#[state(skip, reason = "...")]`: not in the file. A new value gets the default, and one that
//!   is there already keeps what it has.
//! - `#[state(host, reason = "...")]`: belongs to the running program (a sink, a backend). A new
//!   value takes what the reader was given for that type.
//! - `#[state(shared)]` on a struct: it changes behind `&self` and sits in an `Arc`.
//! - `#[state(in_place)]` on a struct: only one that is there already can be filled, because a part
//!   of it that is not in the file has no default.

#![forbid(unsafe_code)]

use proc_macro::TokenStream;
use proc_macro2::TokenStream as Tokens;
use quote::{ToTokens, format_ident, quote};
use syn::spanned::Spanned;
use syn::{Attribute, Data, DeriveInput, Error, Fields, LitStr, Result, parse_macro_input};

/// Where a field comes from when a state is loaded.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    File,
    Default,
    Host,
}

struct Field {
    /// Its name, or its position in a tuple.
    member: Tokens,
    /// A name to bind it to.
    bind: proc_macro2::Ident,
    ty: syn::Type,
    source: Source,
}

fn field_source(attrs: &[Attribute]) -> Result<Source> {
    let mut source = Source::File;
    for attr in attrs.iter().filter(|a| a.path().is_ident("state")) {
        let mut reason = None;
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                source = Source::Default;
            } else if meta.path.is_ident("host") {
                source = Source::Host;
            } else if meta.path.is_ident("reason") {
                reason = Some(meta.value()?.parse::<LitStr>()?);
            } else {
                return Err(meta.error("expected `skip`, `host` or `reason`"));
            }
            Ok(())
        })?;
        if reason.is_none_or(|text| text.value().trim().is_empty()) {
            return Err(Error::new(
                attr.span(),
                "a field that is left out needs `reason = \"...\"`",
            ));
        }
    }
    Ok(source)
}

/// How the values of a struct come back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Manner {
    Plain,
    Shared,
    InPlace,
}

fn manner_of(attrs: &[Attribute]) -> Result<Manner> {
    let mut manner = Manner::Plain;
    for attr in attrs.iter().filter(|a| a.path().is_ident("state")) {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("shared") {
                manner = Manner::Shared;
            } else if meta.path.is_ident("in_place") {
                manner = Manner::InPlace;
            } else {
                return Err(meta.error("expected `shared` or `in_place`"));
            }
            Ok(())
        })?;
    }
    Ok(manner)
}

fn fields_of(fields: &Fields) -> Result<Vec<Field>> {
    fields
        .iter()
        .enumerate()
        .map(|(at, field)| {
            let member = match &field.ident {
                Some(name) => name.to_token_stream(),
                None => syn::Index::from(at).to_token_stream(),
            };
            Ok(Field {
                member,
                bind: format_ident!("field_{at}"),
                ty: field.ty.clone(),
                source: field_source(&field.attrs)?,
            })
        })
        .collect()
}

/// What stands for the layout of the type in the file: other text means another layout.
fn layout_text(input: &DeriveInput) -> String {
    let mut text = String::new();
    let mut add = |fields: &Fields| {
        for field in fields {
            if !matches!(field_source(&field.attrs), Ok(Source::File)) {
                continue;
            }
            if let Some(name) = &field.ident {
                text.push_str(&name.to_string());
            }
            text.push(':');
            text.push_str(&field.ty.to_token_stream().to_string());
            text.push(';');
        }
    };
    match &input.data {
        Data::Struct(data) => add(&data.fields),
        Data::Enum(data) => {
            let mut whole = String::new();
            for variant in &data.variants {
                whole.push_str(&variant.ident.to_string());
                whole.push('{');
                for field in &variant.fields {
                    if let Some(name) = &field.ident {
                        whole.push_str(&name.to_string());
                    }
                    whole.push(':');
                    whole.push_str(&field.ty.to_token_stream().to_string());
                    whole.push(';');
                }
                whole.push('}');
            }
            return whole;
        }
        Data::Union(_) => {}
    }
    text
}

fn load_expr(field: &Field) -> Tokens {
    let ty = &field.ty;
    match field.source {
        Source::File => quote!(<#ty as ::viberden_state::SaveState>::load(r)?),
        Source::Default => quote!(<#ty as ::core::default::Default>::default()),
        Source::Host => quote!(r.host::<#ty>()?),
    }
}

/// Derives `viberden_state::SaveState`, see the crate.
#[proc_macro_derive(SaveState, attributes(state))]
pub fn derive_save_state(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(&input)
        .unwrap_or_else(|err| err.to_compile_error())
        .into()
}

fn expand(input: &DeriveInput) -> Result<Tokens> {
    if !input.generics.params.is_empty() {
        return Err(Error::new(
            input.generics.span(),
            "a type with parameters implements SaveState by hand",
        ));
    }
    let name = &input.ident;
    let label = name.to_string();
    let layout = layout_text(input);
    let mark = quote! {
        const LAYOUT: u64 = ::viberden_state::layout_hash(#layout);
    };
    match &input.data {
        Data::Struct(data) => {
            let fields = fields_of(&data.fields)?;
            let manner = manner_of(&input.attrs)?;
            if manner == Manner::Shared {
                return Ok(expand_shared(name, &label, &mark, &fields));
            }
            let saves = fields.iter().filter(|f| f.source == Source::File).map(|f| {
                let (member, ty) = (&f.member, &f.ty);
                let place = format!("{label}.{member}");
                quote! {
                    w.at_field(#place);
                    <#ty as ::viberden_state::SaveState>::save(&self.#member, w)?;
                }
            });
            let restores = fields.iter().filter(|f| f.source == Source::File).map(|f| {
                let (member, ty) = (&f.member, &f.ty);
                quote!(<#ty as ::viberden_state::SaveState>::restore(&mut self.#member, r)?;)
            });
            let loads = fields.iter().map(|f| {
                let (member, value) = (&f.member, load_expr(f));
                quote!(#member: #value,)
            });
            let load = if manner == Manner::InPlace {
                quote! {
                    let _ = r;
                    ::core::result::Result::Err(::viberden_state::StateError::MissingHost(#label))
                }
            } else {
                quote! {
                    #mark
                    r.check_type(#label, LAYOUT)?;
                    ::core::result::Result::Ok(Self { #(#loads)* })
                }
            };
            Ok(quote! {
                #[automatically_derived]
                impl ::viberden_state::SaveState for #name {
                    fn save(
                        &self,
                        w: &mut ::viberden_state::StateWriter,
                    ) -> ::core::result::Result<(), ::viberden_state::StateError> {
                        #mark
                        w.note_type(#label, LAYOUT)?;
                        #(#saves)*
                        ::core::result::Result::Ok(())
                    }
                    fn load(
                        r: &mut ::viberden_state::StateReader<'_>,
                    ) -> ::core::result::Result<Self, ::viberden_state::StateError> {
                        #load
                    }
                    fn restore(
                        &mut self,
                        r: &mut ::viberden_state::StateReader<'_>,
                    ) -> ::core::result::Result<(), ::viberden_state::StateError> {
                        #mark
                        r.check_type(#label, LAYOUT)?;
                        #(#restores)*
                        ::core::result::Result::Ok(())
                    }
                }
            })
        }
        Data::Enum(data) => {
            let mut saves = Vec::new();
            let mut loads = Vec::new();
            for (at, variant) in data.variants.iter().enumerate() {
                let index = u32::try_from(at)
                    .map_err(|_| Error::new(variant.span(), "too many variants"))?;
                let ident = &variant.ident;
                let fields = fields_of(&variant.fields)?;
                if let Some(field) = fields.iter().find(|f| f.source != Source::File) {
                    return Err(Error::new(
                        field.ty.span(),
                        "a field of an enum cannot be left out",
                    ));
                }
                let binds = fields.iter().map(|f| {
                    let (member, bind) = (&f.member, &f.bind);
                    quote!(#member: #bind,)
                });
                let writes = fields.iter().map(|f| {
                    let (bind, ty) = (&f.bind, &f.ty);
                    quote!(<#ty as ::viberden_state::SaveState>::save(#bind, w)?;)
                });
                saves.push(quote! {
                    Self::#ident { #(#binds)* } => { w.put_u32(#index); #(#writes)* }
                });
                let reads = fields.iter().map(|f| {
                    let (member, value) = (&f.member, load_expr(f));
                    quote!(#member: #value,)
                });
                loads.push(quote!(#index => Self::#ident { #(#reads)* },));
            }
            Ok(quote! {
                #[automatically_derived]
                impl ::viberden_state::SaveState for #name {
                    fn save(
                        &self,
                        w: &mut ::viberden_state::StateWriter,
                    ) -> ::core::result::Result<(), ::viberden_state::StateError> {
                        #mark
                        w.note_type(#label, LAYOUT)?;
                        match self { #(#saves)* }
                        ::core::result::Result::Ok(())
                    }
                    fn load(
                        r: &mut ::viberden_state::StateReader<'_>,
                    ) -> ::core::result::Result<Self, ::viberden_state::StateError> {
                        #mark
                        r.check_type(#label, LAYOUT)?;
                        let variant = r.get_u32()?;
                        ::core::result::Result::Ok(match variant {
                            #(#loads)*
                            _ => return ::core::result::Result::Err(
                                ::viberden_state::StateError::Variant { of: #label, variant },
                            ),
                        })
                    }
                }
            })
        }
        Data::Union(data) => Err(Error::new(
            data.union_token.span(),
            "a union has no safe way into a file",
        )),
    }
}

fn expand_shared(name: &syn::Ident, label: &str, mark: &Tokens, fields: &[Field]) -> Tokens {
    let in_file = || fields.iter().filter(|f| f.source == Source::File);
    let saves = in_file().map(|f| {
        let (member, ty) = (&f.member, &f.ty);
        let place = format!("{label}.{member}");
        quote! {
            w.at_field(#place);
            <#ty as ::viberden_state::SaveShared>::save_shared(&self.#member, w)?;
        }
    });
    let restores = in_file().map(|f| {
        let (member, ty) = (&f.member, &f.ty);
        quote!(<#ty as ::viberden_state::SaveShared>::restore_shared(&self.#member, r)?;)
    });
    let loads = fields.iter().map(|f| {
        let (member, ty) = (&f.member, &f.ty);
        let value = match f.source {
            Source::File => quote!(<#ty as ::viberden_state::SaveShared>::load_shared(r)?),
            Source::Default | Source::Host => load_expr(f),
        };
        quote!(#member: #value,)
    });
    quote! {
        #[automatically_derived]
        impl ::viberden_state::SaveShared for #name {
            fn save_shared(
                &self,
                w: &mut ::viberden_state::StateWriter,
            ) -> ::core::result::Result<(), ::viberden_state::StateError> {
                #mark
                w.note_type(#label, LAYOUT)?;
                #(#saves)*
                ::core::result::Result::Ok(())
            }
            fn restore_shared(
                &self,
                r: &mut ::viberden_state::StateReader<'_>,
            ) -> ::core::result::Result<(), ::viberden_state::StateError> {
                #mark
                r.check_type(#label, LAYOUT)?;
                #(#restores)*
                ::core::result::Result::Ok(())
            }
            fn load_shared(
                r: &mut ::viberden_state::StateReader<'_>,
            ) -> ::core::result::Result<Self, ::viberden_state::StateError> {
                #mark
                r.check_type(#label, LAYOUT)?;
                ::core::result::Result::Ok(Self { #(#loads)* })
            }
        }
    }
}
