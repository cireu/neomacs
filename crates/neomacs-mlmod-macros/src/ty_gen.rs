//! `sig!(...)` 与 `mdl!(...)` 类型位置宏展开器。

use std::collections::HashMap;

use proc_macro2::TokenStream;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::{Ident, Path, Token, braced};

use crate::ast::{ExtraSigBound, MdlExpr, SharingClause, SigTypeExpr};
use crate::meta::{FamilyArity, SigMeta, family_assoc_ident, resolve_slice_path};
use crate::mod_gen::suffix_path;
use crate::sig_gen::{build_grouped_sig_bound, find_origin_slice_path, rewrite_sharing_family_rhs};

/// 展开 `sig!(...)`（当带 `with` 子句时通过目标签名同名回调宏精确区分 Family 与普通关联类型）。
pub fn expand_sig_type(expr: SigTypeExpr) -> syn::Result<TokenStream> {
    let mlmod: Path = syn::parse_quote!(::neomacs_mlmod);
    match expr {
        SigTypeExpr::Trait {
            is_dyn,
            sig_path,
            sharing,
            extra_bounds,
        } => {
            if sharing.is_empty() {
                Ok(emit_sig_type_raw(is_dyn, &sig_path, &[], &extra_bounds))
            } else {
                let kind = if is_dyn {
                    quote! { dyn }
                } else {
                    quote! { impl }
                };
                let sharing_ts = sharing.iter().map(|c| match c {
                    SharingClause::TypeEq { name, rhs } => quote! { type #name = #rhs },
                    SharingClause::InheritAll { source } => quote! { ..#source },
                });
                let extras_ts = extra_bounds_to_tokens(&extra_bounds);
                Ok(quote! {
                    #sig_path!(
                        #mlmod::__private::__mlmod_expand_sig;
                        @sig_ty {
                            #kind #sig_path with #(#sharing_ts),* #extras_ts
                        }
                    )
                })
            }
        }
        SigTypeExpr::Functor {
            param_ident: _,
            dom,
            cod,
            sharing,
            extra_bounds,
        } => {
            if quote!(#dom).to_string() != quote!(#cod).to_string() {
                return Err(syn::Error::new_spanned(
                    cod,
                    "跨签名高阶 Functor 请先通过 `signature! { pub sig F = functor (S: Dom) -> Cod ...; }` 具名声明，再在 `sig!(F)` 中引用",
                ));
            }
            let target_trait = if sharing.is_empty() {
                suffix_path(&dom, "Functor")
            } else {
                suffix_path(&dom, "EndoFunctor")
            };
            Ok(emit_sig_type_raw(false, &target_trait, &[], &extra_bounds))
        }
    }
}

fn emit_sig_type_raw(
    is_dyn: bool,
    sig_path: &Path,
    eqs: &[TokenStream],
    extra_bounds: &[ExtraSigBound],
) -> TokenStream {
    let prefix = if is_dyn {
        quote! { dyn }
    } else {
        quote! { impl }
    };
    let head = if eqs.is_empty() {
        quote! { #sig_path }
    } else {
        quote! { #sig_path<#(#eqs),*> }
    };
    let extras = extra_bounds_to_tokens(extra_bounds);
    quote! { #prefix #head #extras }
}

fn extra_bounds_to_tokens(extra_bounds: &[ExtraSigBound]) -> TokenStream {
    let parts = extra_bounds.iter().map(|eb| match eb {
        ExtraSigBound::UseCapture(args) => quote! { + use<#args> },
        ExtraSigBound::Bound(b) => quote! { + #b },
    });
    quote! { #(#parts)* }
}

/// 回调入口 `__mlmod_expand_sig!` 的输入。
pub struct ExpandSigInput {
    pub is_dyn: bool,
    pub sig_path: Path,
    pub sharing: Vec<SharingClause>,
    pub extra_bounds: Vec<ExtraSigBound>,
    pub meta: SigMeta,
}

impl Parse for ExpandSigInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        input.parse::<Token![@]>()?;
        let tag: Ident = input.parse()?;
        if tag != "sig_ty" {
            return Err(syn::Error::new(tag.span(), "期望 `@sig_ty`"));
        }
        let body;
        braced!(body in input);
        let is_dyn = if body.peek(Token![dyn]) {
            body.parse::<Token![dyn]>()?;
            true
        } else {
            body.parse::<Token![impl]>()?;
            false
        };
        let sig_path: Path = body.parse()?;
        let sharing = crate::ast::parse_optional_sharing(&body)?;
        let mut extra_bounds = Vec::new();
        while body.peek(Token![+]) {
            body.parse::<Token![+]>()?;
            if body.peek(Token![use]) {
                body.parse::<Token![use]>()?;
                body.parse::<Token![<]>()?;
                let mut args = syn::punctuated::Punctuated::new();
                while !body.peek(Token![>]) {
                    args.push_value(body.parse()?);
                    if body.peek(Token![,]) {
                        args.push_punct(body.parse()?);
                    } else {
                        break;
                    }
                }
                body.parse::<Token![>]>()?;
                extra_bounds.push(ExtraSigBound::UseCapture(args));
            } else {
                extra_bounds.push(ExtraSigBound::Bound(body.parse()?));
            }
        }
        let meta: SigMeta = input.parse()?;
        Ok(Self {
            is_dyn,
            sig_path,
            sharing,
            extra_bounds,
            meta,
        })
    }
}

pub fn expand_sig_with_meta(inp: ExpandSigInput) -> syn::Result<TokenStream> {
    let mut eq_map: HashMap<String, TokenStream> = HashMap::new();
    for clause in &inp.sharing {
        match clause {
            SharingClause::TypeEq { name, rhs } => {
                if let Some(fe) = inp.meta.find_family(name) {
                    let assoc = &fe.assoc_name;
                    let origin = find_origin_slice_path(&inp.meta, assoc, &inp.sig_path);
                    let rhs_ts = rewrite_sharing_family_rhs(rhs, assoc, &origin);
                    eq_map.insert(assoc.to_string(), rhs_ts);
                } else if let Some(ae) = inp.meta.find_assoc_type(name) {
                    let an = &ae.name;
                    eq_map.insert(an.to_string(), quote! { #rhs });
                } else {
                    return Err(syn::Error::new_spanned(
                        name,
                        format!("签名 `{}` 中不存在关联类型 `{name}`", inp.meta.sig_name),
                    ));
                }
            }
            SharingClause::InheritAll { source } => {
                let sp = &inp.sig_path;
                for sl in &inp.meta.slices {
                    let origin = resolve_slice_path(sl, sp);
                    for f in &sl.families {
                        let assoc = &f.assoc_name;
                        eq_map.insert(assoc.to_string(), quote! { <#source as #origin>::#assoc });
                    }
                    for a in &sl.assoc_types {
                        let an = &a.name;
                        eq_map.insert(an.to_string(), quote! { <#source as #origin>::#an });
                    }
                }
            }
        }
    }
    let prefix = if inp.is_dyn {
        quote! { dyn }
    } else {
        quote! { impl }
    };
    let head = build_grouped_sig_bound(&inp.sig_path, Some(&inp.meta), &eq_map);
    let extras = extra_bounds_to_tokens(&inp.extra_bounds);
    Ok(quote! { #prefix #head #extras })
}

/// 展开 `mdl!(...)` 模块类型与 `Family`/关联类型投影表达式。
pub fn expand_mdl_expr(expr: &MdlExpr) -> syn::Result<TokenStream> {
    let mlmod: Path = syn::parse_quote!(::neomacs_mlmod);
    match expr {
        MdlExpr::App { path, args } => {
            if args.is_empty() {
                Ok(quote! { #path })
            } else {
                let resolved_args: Vec<TokenStream> = args
                    .iter()
                    .map(expand_mdl_expr)
                    .collect::<syn::Result<_>>()?;
                if path.is_ident("Compose") {
                    Ok(quote! { #mlmod::Compose<#(#resolved_args),*> })
                } else {
                    Ok(quote! { #path<#(#resolved_args),*> })
                }
            }
        }
        MdlExpr::HigherApp {
            functor,
            sig_path,
            is_endo,
            arg,
        } => {
            let f_ts = expand_mdl_expr(functor)?;
            let a_ts = expand_mdl_expr(arg)?;
            if *is_endo {
                let tr = suffix_path(sig_path, "EndoFunctor");
                Ok(quote! { <#f_ts as #tr>::EndoApply<#a_ts> })
            } else {
                let tr = suffix_path(sig_path, "Functor");
                Ok(quote! { <#f_ts as #tr>::Apply<#a_ts> })
            }
        }
        MdlExpr::Project {
            base,
            as_trait,
            item,
            generic_args,
        } => {
            let base_ts = expand_mdl_expr(base)?;
            if let Some(args) = generic_args {
                let arity = FamilyArity::from_args(args).ok_or_else(|| {
                    syn::Error::new_spanned(
                        args,
                        "mdl! Family 投影仅支持 1~2 个类型参数（可选 1 个生命周期）",
                    )
                })?;
                let fam_trait = arity.trait_ident();
                let assoc = family_assoc_ident(item);
                let proj = if let Some(tr) = as_trait {
                    quote! { <#base_ts as #tr>::#assoc }
                } else {
                    quote! { <#base_ts>::#assoc }
                };
                Ok(quote! { <#proj as #mlmod::#fam_trait>::Apply<#args> })
            } else if let Some(tr) = as_trait {
                Ok(quote! { <#base_ts as #tr>::#item })
            } else {
                Ok(quote! { <#base_ts>::#item })
            }
        }
    }
}
