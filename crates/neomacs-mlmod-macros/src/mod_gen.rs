//! `module! { ... }` 代码生成器（严格 ZST Structure / Functor、三档 Ascription、跨 crate 差集 `include`）。

use std::collections::{HashMap, HashSet};

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{
    GenericParam, Ident, Path, ReturnType, Token, Type, WhereClause, WherePredicate, braced,
};

use crate::ast::{
    Ascription, ModuleBlock, ModuleDef, ModuleMember, SharingClause,
};
use crate::meta::{
    FamilyArity, FamilyEntry, RecvKind, SigMeta, desugar_family_in_type, resolve_slice_path,
};
use crate::sig_gen::{
    FamilyPosKind, WrapStyle, build_grouped_sig_bound, detect_family_pos_ret,
    ensure_lt_bounds_in_where, find_origin_slice_path, rewrite_sharing_family_rhs, to_snake_case,
    unwrap_arg_for_branded,
};

/// 展开 `module! { ... }`（每个模块项均经目标签名同名回调宏拿到完整元数据后再展开）。
pub fn expand_module_block(block: ModuleBlock) -> syn::Result<TokenStream> {
    let mut out = TokenStream::new();
    for def in block.items {
        let mlmod = &def.mlmod_path;
        let target_sig = &def.target_sig;
        let def_ts = module_def_to_tokens(&def);
        out.extend(quote! {
            #target_sig!(
                #mlmod::__private::__mlmod_expand_module;
                @module { #def_ts }
            );
        });
    }
    Ok(out)
}

fn module_def_to_tokens(def: &ModuleDef) -> TokenStream {
    let attrs = &def.attrs;
    let mlmod = &def.mlmod_path;
    let vis = &def.vis;
    let name = &def.name;
    let gens = &def.generics;
    let params = if def.params.is_empty() {
        quote! {}
    } else {
        let ps = def.params.iter().map(|p| {
            let f = &p.field;
            let tp = &p.ty_param;
            let sp = &p.sig_path;
            quote! { #f: #tp: #sp }
        });
        quote! { (#(#ps),*) }
    };
    let witness = def
        .witness_name
        .as_ref()
        .map(|w| quote! { as #w })
        .unwrap_or_default();
    let fn_spec = if def.no_fn {
        quote! { no_fn }
    } else if let Some(fn_id) = &def.fn_name {
        quote! { fn = #fn_id }
    } else {
        quote! {}
    };
    let asc = match def.ascription {
        Ascription::Transparent => quote! { : },
        Ascription::Opaque => quote! { :> },
    };
    let target = &def.target_sig;
    let sharing = if def.sharing.is_empty() {
        quote! {}
    } else {
        let cs = def.sharing.iter().map(|c| match c {
            SharingClause::TypeEq { name, rhs } => quote! { type #name = #rhs },
            SharingClause::InheritAll { source } => quote! { ..#source },
        });
        quote! { with #(#cs),* }
    };
    let wh = &def.where_clause;
    let members = def.members.iter().map(|m| match m {
        ModuleMember::Include(inc) => {
            let f = &inc.field;
            if inc.with_defaults {
                quote! { include #f (with defaults); }
            } else {
                quote! { include #f; }
            }
        }
        ModuleMember::TypeDef {
            attrs,
            name,
            generics,
            ty,
        } => {
            quote! { #(#attrs)* type #name #generics = #ty; }
        }
        ModuleMember::ConstDef {
            attrs,
            name,
            ty,
            value,
        } => {
            quote! { #(#attrs)* const #name: #ty = #value; }
        }
        ModuleMember::MethodDef {
            attrs,
            name,
            generics,
            recv,
            self_token,
            args,
            ret,
            where_clause,
            body,
        } => {
            let r = match recv {
                RecvKind::ByVal => quote! { #self_token },
                RecvKind::ByRef => quote! { &#self_token },
            };
            let a = args.iter().map(|(an, at)| quote! { #an: #at });
            quote! { #(#attrs)* fn #name #generics (#r #(, #a)*) #ret #where_clause #body }
        }
    });
    quote! {
        #(#attrs)*
        #[mlmod(crate = #mlmod)]
        #vis module #name #gens #params #witness #fn_spec #asc #target #sharing #wh {
            #(#members)*
        }
    }
}

/// 回调入口 `__mlmod_expand_module!` 的输入。
pub struct ExpandModuleInput {
    pub def: ModuleDef,
    pub sig_meta: SigMeta,
}

impl Parse for ExpandModuleInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        input.parse::<Token![@]>()?;
        let tag: Ident = input.parse()?;
        if tag != "module" {
            return Err(syn::Error::new(tag.span(), "期望 `@module`"));
        }
        let body;
        braced!(body in input);
        let def: ModuleDef = body.parse()?;
        let sig_meta: SigMeta = input.parse()?;
        Ok(Self { def, sig_meta })
    }
}

/// 结合签名完整元数据展开一个 ZST Structure 或 Functor。
pub fn expand_module_with_meta(inp: ExpandModuleInput) -> syn::Result<TokenStream> {
    let def = &inp.def;
    let meta = &inp.sig_meta;
    let mlmod = &def.mlmod_path;
    let vis = &def.vis;
    let name = &def.name;
    let attrs = &def.attrs;
    let target_sig = &def.target_sig;

    let all_fams: Vec<FamilyEntry> = meta.all_families().into_iter().cloned().collect();

    // 1. 解析用户显式给出的 include、type、const、fn
    let mut include_spec: Option<(&Ident, bool)> = None;
    let mut user_types: HashMap<String, (&Ident, &syn::Generics, &Type, &[syn::Attribute])> =
        HashMap::new();
    let mut user_consts: HashMap<String, (&Ident, &Type, &syn::Expr, &[syn::Attribute])> =
        HashMap::new();
    let mut user_methods: HashMap<String, &ModuleMember> = HashMap::new();

    for m in &def.members {
        match m {
            ModuleMember::Include(inc) => {
                if include_spec.is_some() {
                    return Err(syn::Error::new_spanned(
                        &inc.field,
                        "同一模块内暂不支持多个 `include`",
                    ));
                }
                include_spec = Some((&inc.field, inc.with_defaults));
            }
            ModuleMember::TypeDef {
                attrs,
                name,
                generics,
                ty,
            } => {
                user_types.insert(name.to_string(), (name, generics, ty, attrs));
            }
            ModuleMember::ConstDef {
                attrs,
                name,
                ty,
                value,
            } => {
                user_consts.insert(name.to_string(), (name, ty, value, attrs));
            }
            ModuleMember::MethodDef { name, .. } => {
                user_methods.insert(name.to_string(), m);
            }
        }
    }

    // 解析 `include <field>;` 对应的 Functor 参数类型名（如 `inner` -> `S`）
    let include_param: Option<(&Ident, &Ident, &Path)> = if let Some((field, _)) = include_spec {
        let fp = def
            .params
            .iter()
            .find(|p| p.field == *field)
            .ok_or_else(|| {
                syn::Error::new_spanned(
                    field,
                    format!("`include {field}` 未在 Functor 参数列表中找到对应字段"),
                )
            })?;
        Some((&fp.field, &fp.ty_param, &fp.sig_path))
    } else {
        None
    };

    // 2. 展开 sharing clauses 到精确映射：
    //    shared_fams: fam_assoc_name -> TokenStream (e.g. `S::ReprF`)
    //    shared_assoc: assoc_name -> TokenStream (e.g. `S::Error`)
    let mut shared_fams: HashMap<String, TokenStream> = HashMap::new();
    let mut shared_assoc: HashMap<String, TokenStream> = HashMap::new();
    for clause in &def.sharing {
        match clause {
            SharingClause::TypeEq { name: tname, rhs } => {
                if let Some(fe) = meta.find_family(tname) {
                    let src_sig = find_param_sig(def, rhs).unwrap_or(target_sig);
                    let origin = find_origin_slice_path(meta, &fe.assoc_name, src_sig);
                    let rhs_ts = rewrite_sharing_family_rhs(rhs, &fe.assoc_name, &origin);
                    shared_fams.insert(fe.assoc_name.to_string(), rhs_ts);
                } else if let Some(ae) = meta.find_assoc_type(tname) {
                    let origin = find_origin_slice_path(meta, &ae.name, target_sig);
                    let rhs_ts = rewrite_sharing_assoc_rhs(rhs, &ae.name, def, &origin);
                    shared_assoc.insert(ae.name.to_string(), rhs_ts);
                } else {
                    return Err(syn::Error::new_spanned(
                        tname,
                        format!("签名 `{}` 中不存在关联类型 `{tname}`", meta.sig_name),
                    ));
                }
            }
            SharingClause::InheritAll { source } => {
                let src_sig = def
                    .params
                    .iter()
                    .find(|p| p.ty_param == *source)
                    .map(|p| &p.sig_path)
                    .unwrap_or(target_sig);
                for f in &all_fams {
                    let assoc = &f.assoc_name;
                    let origin = find_origin_slice_path(meta, assoc, src_sig);
                    shared_fams.insert(
                        assoc.to_string(),
                        quote! { <#source as #origin>::#assoc },
                    );
                }
                for a in meta.all_assoc_types() {
                    let an = &a.name;
                    let origin = find_origin_slice_path(meta, an, src_sig);
                    shared_assoc.insert(an.to_string(), quote! { <#source as #origin>::#an });
                }
            }
        }
    }

    // 若透明 `:` 且有 `include inner`，默认把未手写的关联类型/Family 也从 `include` 参数继承
    if def.ascription == Ascription::Transparent
        && let Some((_, src_tp, src_sig)) = include_param
    {
        for f in &all_fams {
            let assoc = &f.assoc_name;
            let k = assoc.to_string();
            let user_defined = user_types.contains_key(&f.name.to_string())
                || user_types.contains_key(&k);
            if !user_defined && !shared_fams.contains_key(&k) {
                let origin = find_origin_slice_path(meta, assoc, src_sig);
                shared_fams.insert(k, quote! { <#src_tp as #origin>::#assoc });
            }
        }
        for a in meta.all_assoc_types() {
            let an = &a.name;
            let k = an.to_string();
            if !user_types.contains_key(&k) && !shared_assoc.contains_key(&k) {
                let origin = find_origin_slice_path(meta, an, src_sig);
                shared_assoc.insert(k, quote! { <#src_tp as #origin>::#an });
            }
        }
    }

    // 判断哪些 Family 在全密封 `:>` 模式下需要私有 `#[repr(transparent)]` newtype 包装
    let mut sealed_newtype_fams: HashSet<String> = HashSet::new();
    if def.ascription == Ascription::Opaque && include_param.is_some() {
        for f in &all_fams {
            let assoc_k = f.assoc_name.to_string();
            let explicitly_shared = shared_fams.contains_key(&assoc_k);
            let explicitly_defined = user_types.contains_key(&f.name.to_string())
                || user_types.contains_key(&assoc_k);
            if !explicitly_shared && !explicitly_defined {
                sealed_newtype_fams.insert(assoc_k);
            }
        }
    }

    // 3. 拼装结构体泛型参数：extra generics + Functor params
    let mut struct_gen_params: Vec<TokenStream> = Vec::new();
    let mut struct_gen_args: Vec<TokenStream> = Vec::new();
    let mut impl_gen_params: Vec<TokenStream> = Vec::new();
    let mut lt_args: Vec<syn::Lifetime> = Vec::new();
    let mut ty_args: Vec<Ident> = Vec::new();

    for gp in &def.generics.params {
        match gp {
            GenericParam::Lifetime(lt) => {
                let l = &lt.lifetime;
                struct_gen_params.push(quote! { #l });
                struct_gen_args.push(quote! { #l });
                impl_gen_params.push(quote! { #lt });
                lt_args.push(l.clone());
            }
            GenericParam::Type(tp) => {
                let id = &tp.ident;
                struct_gen_params.push(quote! { #id });
                struct_gen_args.push(quote! { #id });
                impl_gen_params.push(quote! { #tp });
                ty_args.push(id.clone());
            }
            GenericParam::Const(cp) => {
                let id = &cp.ident;
                struct_gen_params.push(quote! { #cp });
                struct_gen_args.push(quote! { #id });
                impl_gen_params.push(quote! { #cp });
            }
        }
    }

    for fp in &def.params {
        let tp = &fp.ty_param;
        let sp = &fp.sig_path;
        struct_gen_params.push(quote! { #tp });
        struct_gen_args.push(quote! { #tp });
        impl_gen_params.push(quote! { #tp: #sp });
    }

    let struct_gen_decl = if struct_gen_params.is_empty() {
        quote! {}
    } else {
        quote! { <#(#struct_gen_params),*> }
    };
    let struct_gen_use = if struct_gen_args.is_empty() {
        quote! {}
    } else {
        quote! { <#(#struct_gen_args),*> }
    };
    let impl_gen_decl = if impl_gen_params.is_empty() {
        quote! {}
    } else {
        quote! { <#(#impl_gen_params),*> }
    };
    let impl_where = &def.where_clause;

    // 4. 构建结构体定义（透明 vs 私有密封模块）
    let is_opaque = def.ascription == Ascription::Opaque;
    let struct_vis = if is_opaque { quote! { pub } } else { quote! { #vis } };
    let field_vis = if is_opaque { quote! {} } else { quote! { pub } };

    let (struct_def, phantom_init) = if def.params.is_empty() {
        if struct_gen_params.is_empty() {
            (
                quote! {
                    #(#attrs)*
                    #[derive(Clone, Copy, Debug, Default)]
                    #struct_vis struct #name;

                    impl #name {
                        pub const NEW: Self = Self;
                    }
                },
                quote! {},
            )
        } else {
            // 带泛型参数的 0 字节 ZST（无条件 Copy + Clone + Default，不要求类型参数实现 Copy/Default）
            let phantom_ty = build_phantom_tuple(&lt_args, &ty_args, mlmod);
            (
                quote! {
                    #(#attrs)*
                    #struct_vis struct #name #struct_gen_decl(#phantom_ty);

                    impl #struct_gen_decl ::core::marker::Copy for #name #struct_gen_use {}
                    impl #struct_gen_decl ::core::clone::Clone for #name #struct_gen_use {
                        #[inline]
                        fn clone(&self) -> Self { *self }
                    }
                    impl #struct_gen_decl ::core::default::Default for #name #struct_gen_use {
                        #[inline]
                        fn default() -> Self { Self::NEW }
                    }
                    impl #struct_gen_decl #name #struct_gen_use {
                        pub const NEW: Self = Self(#mlmod::__private::PhantomData);
                    }
                },
                quote! {},
            )
        }
    } else {
        let fields_decl: Vec<TokenStream> = def
            .params
            .iter()
            .map(|p| {
                let f = &p.field;
                let tp = &p.ty_param;
                quote! { #field_vis #f: #tp }
            })
            .collect();
        let has_extra_phantom = !lt_args.is_empty() || !ty_args.is_empty();
        let phantom_field = if has_extra_phantom {
            let pty = build_phantom_tuple(&lt_args, &ty_args, mlmod);
            quote! { _mlmod_marker: #pty, }
        } else {
            quote! {}
        };
        let phantom_val = if has_extra_phantom {
            quote! { _mlmod_marker: #mlmod::__private::PhantomData, }
        } else {
            quote! {}
        };

        let copy_bounds: Vec<TokenStream> = def
            .params
            .iter()
            .map(|p| {
                let tp = &p.ty_param;
                quote! { #tp: ::core::marker::Copy }
            })
            .collect();
        let clone_bounds: Vec<TokenStream> = def
            .params
            .iter()
            .map(|p| {
                let tp = &p.ty_param;
                quote! { #tp: ::core::clone::Clone }
            })
            .collect();
        let default_bounds: Vec<TokenStream> = def
            .params
            .iter()
            .map(|p| {
                let tp = &p.ty_param;
                quote! { #tp: ::core::default::Default }
            })
            .collect();
        let clone_inits: Vec<TokenStream> = def
            .params
            .iter()
            .map(|p| {
                let f = &p.field;
                quote! { #f: self.#f.clone() }
            })
            .collect();
        let default_inits: Vec<TokenStream> = def
            .params
            .iter()
            .map(|p| {
                let f = &p.field;
                quote! { #f: ::core::default::Default::default() }
            })
            .collect();
        let ctor_params: Vec<TokenStream> = def
            .params
            .iter()
            .map(|p| {
                let f = &p.field;
                let tp = &p.ty_param;
                quote! { #f: #tp }
            })
            .collect();
        let ctor_inits: Vec<TokenStream> = def
            .params
            .iter()
            .map(|p| {
                let f = &p.field;
                quote! { #f }
            })
            .collect();
        let ctor_vis = if is_opaque {
            quote! { pub(super) }
        } else {
            quote! { pub }
        };
        let ctor_name = if is_opaque {
            format_ident!("__mlmod_new")
        } else {
            format_ident!("new")
        };

        (
            quote! {
                #(#attrs)*
                #struct_vis struct #name #struct_gen_decl {
                    #(#fields_decl,)*
                    #phantom_field
                }

                impl #struct_gen_decl ::core::marker::Copy for #name #struct_gen_use
                where #(#copy_bounds),*
                {}

                impl #struct_gen_decl ::core::clone::Clone for #name #struct_gen_use
                where #(#clone_bounds),*
                {
                    #[inline]
                    fn clone(&self) -> Self {
                        Self {
                            #(#clone_inits,)*
                            #phantom_val
                        }
                    }
                }

                impl #struct_gen_decl ::core::default::Default for #name #struct_gen_use
                where #(#default_bounds),*
                {
                    #[inline]
                    fn default() -> Self {
                        Self {
                            #(#default_inits,)*
                            #phantom_val
                        }
                    }
                }

                impl #struct_gen_decl #name #struct_gen_use {
                    #[doc(hidden)]
                    #[inline]
                    #ctor_vis const fn #ctor_name(#(#ctor_params),*) -> Self {
                        Self {
                            #(#ctor_inits,)*
                            #phantom_val
                        }
                    }
                }
            },
            phantom_val,
        )
    };
    let _ = phantom_init;

    // 5. 为用户手写的 `type Repr<'a, T: 'a> = ...;` 与全密封 `SealedRepr` 生成 Family 辅助类型
    let mut aux_family_defs = Vec::<TokenStream>::new();
    let mut fam_bindings: HashMap<String, TokenStream> = HashMap::new();
    let mut sealed_wrapper_idents: HashMap<String, Ident> = HashMap::new();

    for f in &all_fams {
        let fam_key = f.name.to_string();
        let assoc_key = f.assoc_name.to_string();

        if let Some((_, _, rhs_ty, _)) = user_types.get(&assoc_key) {
            // 用户直接写了 `type ReprF = ExistingFamily;`
            fam_bindings.insert(assoc_key, quote! { #rhs_ty });
        } else if let Some((_, ugens, rhs_ty, uattrs)) = user_types.get(&fam_key) {
            // 用户写了 `type Repr<'a, T: 'a> = ConcreteType;` → 生成 0 字节 ZST Family 结构体
            let gen_fam_ident = format_ident!("{}{}Family", name, f.name);
            let fam_vis = if is_opaque { quote! { pub } } else { quote! { #vis } };
            let fam_trait = f.arity.trait_ident();
            let fam_def = emit_user_family_struct(
                &gen_fam_ident,
                &fam_vis,
                uattrs,
                &struct_gen_decl,
                &struct_gen_use,
                &impl_gen_decl,
                impl_where,
                &lt_args,
                &ty_args,
                &def.params,
                mlmod,
                &fam_trait,
                f.arity,
                ugens,
                rhs_ty,
            )?;
            aux_family_defs.push(fam_def);
            fam_bindings.insert(assoc_key, quote! { #gen_fam_ident #struct_gen_use });
        } else if let Some(shared_ts) = shared_fams.get(&assoc_key) {
            fam_bindings.insert(assoc_key, shared_ts.clone());
        } else if sealed_newtype_fams.contains(&assoc_key) {
            // 全密封 `:>`：生成私有 `#[repr(transparent)]` newtype 包装，编译期彻底隔离
            let (_, src_tp, src_sig) = include_param.unwrap();
            let wrap_ty_ident = format_ident!("__Sealed{}", f.name);
            let wrap_fam_ident = format_ident!("__Sealed{}Family", f.name);
            let fam_trait = f.arity.trait_ident();
            let apply_impl = match f.arity {
                FamilyArity::F1 => quote! {
                    type Apply<__T> = #wrap_ty_ident<__F::Apply<__T>>;
                },
                FamilyArity::FLt1 => quote! {
                    type Apply<'__a, __T: '__a> = #wrap_ty_ident<__F::Apply<'__a, __T>> where Self: '__a;
                },
                FamilyArity::F2 => quote! {
                    type Apply<__A, __B> = #wrap_ty_ident<__F::Apply<__A, __B>>;
                },
                FamilyArity::FLt2 => quote! {
                    type Apply<'__a, __A: '__a, __B: '__a> = #wrap_ty_ident<__F::Apply<'__a, __A, __B>> where Self: '__a;
                },
            };
            aux_family_defs.push(quote! {
                #[repr(transparent)]
                pub struct #wrap_ty_ident<__Inner>(__Inner);

                pub struct #wrap_fam_ident<__F>(#mlmod::__private::PhantomData<fn() -> __F>);
                impl<__F> ::core::marker::Copy for #wrap_fam_ident<__F> {}
                impl<__F> ::core::clone::Clone for #wrap_fam_ident<__F> {
                    #[inline]
                    fn clone(&self) -> Self { *self }
                }
                impl<__F: #mlmod::#fam_trait> #mlmod::#fam_trait for #wrap_fam_ident<__F> {
                    #apply_impl
                }
            });
            let assoc_id = &f.assoc_name;
            let origin = find_origin_slice_path(meta, assoc_id, src_sig);
            fam_bindings.insert(
                assoc_key.clone(),
                quote! { #wrap_fam_ident<<#src_tp as #origin>::#assoc_id> },
            );
            sealed_wrapper_idents.insert(assoc_key, wrap_ty_ident);
        }
    }

    // 6. 按起源 trait 切片逐个生成 `impl` 块（自动拆分继承链 + 差集转发 `include`）
    let mut impl_blocks = Vec::<TokenStream>::new();

    for slice in &meta.slices {
        let mut slice_path = resolve_slice_path(slice, target_sig);
        if is_opaque {
            // 在私有子模块内，`use super::*;` 已导入外层项，但如果原路径是 `super::...` 需要多补一层 `super::`
            slice_path = adjust_path_for_child_mod(&slice_path);
        }
        let mut slice_items = Vec::<TokenStream>::new();

        // 6a. Family 关联类型
        for f in &slice.families {
            let assoc = &f.assoc_name;
            let rhs = fam_bindings.get(&assoc.to_string()).ok_or_else(|| {
                syn::Error::new_spanned(
                    &def.name,
                    format!(
                        "模块 `{}` 缺少 Family `{}` 的定义（请提供 `type {}<...> = ...;` 或 `with type {} = ...`）",
                        def.name, f.name, f.name, f.name
                    ),
                )
            })?;
            slice_items.push(quote! {
                type #assoc = #rhs;
            });
        }

        // 6b. 普通关联类型
        for a in &slice.assoc_types {
            let an = &a.name;
            let k = an.to_string();
            if let Some((_, _, rhs_ty, uattrs)) = user_types.get(&k) {
                slice_items.push(quote! {
                    #(#uattrs)*
                    type #an = #rhs_ty;
                });
            } else if let Some(shared_ts) = shared_assoc.get(&k) {
                slice_items.push(quote! {
                    type #an = #shared_ts;
                });
            } else if let Some((_, src_tp, src_sig)) = include_param {
                // `include inner;` 且全密封下非 Family 关联类型默认转发 inner
                slice_items.push(quote! {
                    type #an = <#src_tp as #src_sig>::#an;
                });
            } else {
                return Err(syn::Error::new_spanned(
                    &def.name,
                    format!("模块 `{}` 缺少关联类型 `{an}` 的定义", def.name),
                ));
            }
        }

        // 6c. 关联常量
        for c in &slice.consts {
            let cn = &c.name;
            let cty = &c.ty;
            let k = cn.to_string();
            if let Some((_, uty, uval, uattrs)) = user_consts.get(&k) {
                slice_items.push(quote! {
                    #(#uattrs)*
                    const #cn: #uty = #uval;
                });
            } else if let Some((_, src_tp, src_sig)) = include_param {
                if !c.has_default || include_spec.is_some_and(|(_, wd)| wd) {
                    slice_items.push(quote! {
                        const #cn: #cty = <#src_tp as #src_sig>::#cn;
                    });
                }
            } else if !c.has_default {
                return Err(syn::Error::new_spanned(
                    &def.name,
                    format!("模块 `{}` 缺少关联常量 `{cn}` 的定义", def.name),
                ));
            }
        }

        // 6d. 方法：用户手写覆写 vs `include` 差集自动转发
        for m in &slice.methods {
            let mname = &m.name;
            let mk = mname.to_string();
            if let Some(ModuleMember::MethodDef {
                attrs: mattrs,
                generics: mgens,
                recv,
                self_token,
                args,
                ret,
                where_clause: mwhere,
                body,
                ..
            }) = user_methods.get(&mk)
            {
                // 用户手写了该方法：降糖 Self::Fam / S::Fam，并同步签名上的早绑 `where`（防 E0195！）
                let mut used_lts = Vec::new();
                let mut rw_args = Vec::with_capacity(args.len());
                for (an, at) in args {
                    let mut ty_rw = at.clone();
                    desugar_family_in_type(&mut ty_rw, mlmod, "Self", &all_fams, &mut used_lts);
                    for fp in &def.params {
                        let mut dummy = Vec::new();
                        desugar_family_in_type(
                            &mut ty_rw,
                            mlmod,
                            &fp.ty_param.to_string(),
                            &all_fams,
                            &mut dummy,
                        );
                    }
                    rw_args.push((an.clone(), ty_rw));
                }
                let mut rw_ret = ret.clone();
                if let ReturnType::Type(_, ref mut rty) = rw_ret {
                    desugar_family_in_type(rty, mlmod, "Self", &all_fams, &mut used_lts);
                    for fp in &def.params {
                        let mut dummy = Vec::new();
                        desugar_family_in_type(
                            rty,
                            mlmod,
                            &fp.ty_param.to_string(),
                            &all_fams,
                            &mut dummy,
                        );
                    }
                }
                let mut rw_where = mwhere.clone();
                // 从签名方法元数据合并所有早绑 where 约束（例如 Self: 'a, Self::ReprF: 'a）
                if let Some(sig_wc) = &m.where_clause {
                    let wc = rw_where.get_or_insert_with(|| WhereClause {
                        where_token: Default::default(),
                        predicates: syn::punctuated::Punctuated::new(),
                    });
                    for sp in &sig_wc.predicates {
                        let sp_s = quote!(#sp).to_string();
                        if !wc
                            .predicates
                            .iter()
                            .any(|ep| quote!(#ep).to_string() == sp_s)
                        {
                            wc.predicates.push(sp.clone());
                        }
                    }
                }
                ensure_lt_bounds_in_where(&mut rw_where, mgens, &used_lts);

                let recv_ts = match recv {
                    RecvKind::ByVal => quote! { #self_token },
                    RecvKind::ByRef => quote! { &#self_token },
                };
                let args_ts = rw_args.iter().map(|(an, at)| quote! { #an: #at });
                slice_items.push(quote! {
                    #(#mattrs)*
                    fn #mname #mgens (#recv_ts #(, #args_ts)*) #rw_ret #rw_where #body
                });
            } else if let Some((inc_field, with_defaults)) = include_spec {
                // 默认仅转发必需原语，保留默认方法走 open recursion（除非显式 `include inner (with defaults);`）
                if m.has_default && !with_defaults {
                    continue;
                }
                let mgens = &m.generics;
                let recv_ts = match m.recv {
                    RecvKind::ByVal => quote! { self },
                    RecvKind::ByRef => quote! { &self },
                };
                let args_sig = m.args.iter().map(|a| {
                    let an = &a.name;
                    let at = &a.ty;
                    quote! { #an: #at }
                });
                let ret = &m.ret;
                let wh = &m.where_clause;

                let sealed_fams_vec: Vec<FamilyEntry> = all_fams
                    .iter()
                    .filter(|f| sealed_newtype_fams.contains(&f.assoc_name.to_string()))
                    .cloned()
                    .collect();

                let call_args: Vec<TokenStream> = if sealed_fams_vec.is_empty() {
                    m.args
                        .iter()
                        .map(|a| {
                            let an = &a.name;
                            quote! { #an }
                        })
                        .collect()
                } else {
                    m.args
                        .iter()
                        .map(|a| {
                            unwrap_arg_for_branded(
                                &a.name,
                                &a.ty,
                                &sealed_fams_vec,
                                quote! {},
                                WrapStyle::SealedTuple,
                            )
                        })
                        .collect()
                };

                let raw_call = quote! { self.#inc_field.#mname(#(#call_args),*) };
                let body = if !sealed_fams_vec.is_empty() {
                    match detect_family_pos_ret(&m.ret, &sealed_fams_vec) {
                        Some(FamilyPosKind::Direct(assoc)) => {
                            let wrap_ident = sealed_wrapper_idents
                                .get(&assoc.to_string())
                                .expect("sealed wrapper must exist");
                            quote! { #wrap_ident(#raw_call) }
                        }
                        Some(FamilyPosKind::ExprWrapped {
                            expr_path,
                            assoc_name,
                        }) => {
                            let wrap_ident = sealed_wrapper_idents
                                .get(&assoc_name.to_string())
                                .expect("sealed wrapper must exist");
                            quote! { #expr_path::from_repr(#wrap_ident((#raw_call).into_repr())) }
                        }
                        None => raw_call,
                    }
                } else {
                    raw_call
                };

                slice_items.push(quote! {
                    #[inline]
                    fn #mname #mgens (#recv_ts #(, #args_sig)*) #ret #wh {
                        #body
                    }
                });
            } else if !m.has_default {
                return Err(syn::Error::new_spanned(
                    &def.name,
                    format!(
                        "模块 `{}` 缺少签名 `{}` 的必需方法 `{mname}`（或请使用 `include <param>;` 自动转发）",
                        def.name, meta.sig_name
                    ),
                ));
            }
        }

        impl_blocks.push(quote! {
            impl #impl_gen_decl #slice_path for #name #struct_gen_use #impl_where {
                #(#slice_items)*
            }
        });
    }

    // 7. 组装一阶构造函数与高阶 Witness（仅限带 Functor 参数的模块）
    let mut extras = TokenStream::new();
    if !def.params.is_empty() {
        let ctor_call = if is_opaque {
            let args = def.params.iter().map(|p| &p.field);
            quote! { #name::__mlmod_new(#(#args),*) }
        } else {
            let args = def.params.iter().map(|p| &p.field);
            quote! { #name::new(#(#args),*) }
        };

        // 7a. 一阶构造函数
        if !def.no_fn {
            let fn_id = def
                .fn_name
                .clone()
                .unwrap_or_else(|| format_ident!("{}", to_snake_case(&name.to_string())));
            let fn_params = def.params.iter().map(|p| {
                let f = &p.field;
                let tp = &p.ty_param;
                quote! { #f: #tp }
            });
            let ret_ty = if is_opaque {
                let mut eq_map: HashMap<String, TokenStream> = HashMap::new();
                for f in &all_fams {
                    let ak = f.assoc_name.to_string();
                    if let Some(rhs) = shared_fams.get(&ak) {
                        eq_map.insert(ak, rhs.clone());
                    }
                }
                for a in meta.all_assoc_types() {
                    let ak = a.name.to_string();
                    if let Some(rhs) = shared_assoc.get(&ak) {
                        eq_map.insert(ak, rhs.clone());
                    }
                }
                let grouped = build_grouped_sig_bound(target_sig, Some(meta), &eq_map);
                let use_caps = &struct_gen_args;
                let use_clause = if use_caps.is_empty() {
                    quote! {}
                } else {
                    quote! { + use<#(#use_caps),*> }
                };
                quote! { impl #grouped #use_clause }
            } else {
                quote! { #name #struct_gen_use }
            };
            extras.extend(quote! {
                #[inline]
                #vis fn #fn_id #impl_gen_decl (#(#fn_params),*) -> #ret_ty #impl_where {
                    #ctor_call
                }
            });
        }

        // 7b. 高阶 Functor Witness（严格 0 字节 Copy + Default ZST）
        let witness_id = def
            .witness_name
            .clone()
            .unwrap_or_else(|| format_ident!("{}Functor", name));
        let single_param_eligible = def.params.len() == 1
            && def.generics.params.is_empty()
            && def.where_clause.is_none()
            && quote!(#target_sig).to_string()
                == {
                    let sp = &def.params[0].sig_path;
                    quote!(#sp).to_string()
                };

        if single_param_eligible {
            let p_field = &def.params[0].field;
            let p_tp = &def.params[0].ty_param;
            let functor_trait = suffix_path(target_sig, "Functor");
            let endo_trait = suffix_path(target_sig, "EndoFunctor");

            // 检查是否满足全部 Family + 关联类型与输入参数 S 相等（满足即自动实现 EndoFunctor！）
            let is_endo = all_fams.iter().all(|f| {
                let ak = f.assoc_name.to_string();
                let assoc = &f.assoc_name;
                let origin = find_origin_slice_path(meta, assoc, target_sig);
                fam_bindings.get(&ak).is_some_and(|rhs| {
                    let s = rhs.to_string();
                    s == quote!(<#p_tp as #origin>::#assoc).to_string()
                        || s == quote!(<#p_tp as #target_sig>::#assoc).to_string()
                        || s == quote!(#p_tp::#assoc).to_string()
                })
            }) && meta.all_assoc_types().iter().all(|a| {
                let ak = a.name.to_string();
                let an = &a.name;
                let origin = find_origin_slice_path(meta, an, target_sig);
                shared_assoc.get(&ak).is_some_and(|rhs| {
                    let s = rhs.to_string();
                    s == quote!(<#p_tp as #origin>::#an).to_string()
                        || s == quote!(<#p_tp as #target_sig>::#an).to_string()
                        || s == quote!(#p_tp::#an).to_string()
                })
            });

            let endo_impl = if is_endo {
                quote! {
                    impl #endo_trait for #witness_id {
                        type EndoApply<__S: #target_sig> = #name<__S>;

                        #[inline]
                        fn apply_endo<__S: #target_sig>(&self, #p_field: __S) -> #name<__S> {
                            #ctor_call
                        }
                    }
                }
            } else {
                quote! {}
            };

            extras.extend(quote! {
                /// [`#name`] 的高阶一等函子 ZST witness（0 字节 `Copy + Default`）。
                #[derive(Clone, Copy, Debug, Default)]
                #vis struct #witness_id;

                impl #witness_id {
                    pub const NEW: Self = Self;
                }

                impl #functor_trait for #witness_id {
                    type Apply<__S: #target_sig> = #name<__S>;

                    #[inline]
                    fn apply<__S: #target_sig>(&self, #p_field: __S) -> #name<__S> {
                        #ctor_call
                    }
                }

                #endo_impl
            });
        } else {
            // 多参或带额外泛型/where 的 Functor：仍提供 ZST witness 与固有 apply 方法
            let fn_params = def.params.iter().map(|p| {
                let f = &p.field;
                let tp = &p.ty_param;
                quote! { #f: #tp }
            });
            extras.extend(quote! {
                #[derive(Clone, Copy, Debug, Default)]
                #vis struct #witness_id;

                impl #witness_id {
                    pub const NEW: Self = Self;

                    #[inline]
                    pub fn apply #impl_gen_decl (&self, #(#fn_params),*) -> #name #struct_gen_use #impl_where {
                        #ctor_call
                    }
                }
            });
        }
    }

    // 8. 最终封装：透明直接平铺，密封放入私有子模块并重导出
    let zst_assert = if struct_gen_params.is_empty() {
        quote! {
            const _: () = #mlmod::__private::assert_zst::<#name>();
        }
    } else {
        quote! {}
    };

    if is_opaque {
        let mod_ident = format_ident!("__mlmod_sealed_{}", to_snake_case(&name.to_string()));
        Ok(quote! {
            #[doc(hidden)]
            mod #mod_ident {
                #[allow(unused_imports)]
                use super::*;

                #struct_def
                #(#aux_family_defs)*
                #(#impl_blocks)*
            }

            #vis use #mod_ident::#name;
            #extras
            #zst_assert
        })
    } else {
        Ok(quote! {
            #struct_def
            #(#aux_family_defs)*
            #(#impl_blocks)*
            #extras
            #zst_assert
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_user_family_struct(
    fam_ident: &Ident,
    fam_vis: &TokenStream,
    attrs: &[syn::Attribute],
    struct_gen_decl: &TokenStream,
    struct_gen_use: &TokenStream,
    impl_gen_decl: &TokenStream,
    impl_where: &Option<WhereClause>,
    lt_args: &[syn::Lifetime],
    ty_args: &[Ident],
    functor_params: &[crate::ast::FunctorParam],
    mlmod: &Path,
    fam_trait: &Ident,
    arity: FamilyArity,
    ugens: &syn::Generics,
    rhs_ty: &Type,
) -> syn::Result<TokenStream> {
    let mut all_ty_args: Vec<Ident> = ty_args.to_vec();
    for fp in functor_params {
        all_ty_args.push(fp.ty_param.clone());
    }

    let struct_decl = if lt_args.is_empty() && all_ty_args.is_empty() {
        quote! {
            #(#attrs)*
            #[derive(Clone, Copy, Debug, Default)]
            #fam_vis struct #fam_ident;
        }
    } else {
        let pty = build_phantom_tuple(lt_args, &all_ty_args, mlmod);
        quote! {
            #(#attrs)*
            #fam_vis struct #fam_ident #struct_gen_decl(#pty);

            impl #struct_gen_decl ::core::marker::Copy for #fam_ident #struct_gen_use {}
            impl #struct_gen_decl ::core::clone::Clone for #fam_ident #struct_gen_use {
                #[inline]
                fn clone(&self) -> Self { *self }
            }
            impl #struct_gen_decl ::core::default::Default for #fam_ident #struct_gen_use {
                #[inline]
                fn default() -> Self { Self(#mlmod::__private::PhantomData) }
            }
        }
    };

    // 将用户在 `type Repr<'a, T: 'a> = Rhs;` 中写的泛型参数名与标准 Apply 参数对齐
    let mut u_lts = Vec::new();
    let mut u_tys = Vec::new();
    for gp in &ugens.params {
        match gp {
            GenericParam::Lifetime(l) => u_lts.push(l.lifetime.clone()),
            GenericParam::Type(t) => u_tys.push(t.ident.clone()),
            GenericParam::Const(_) => {}
        }
    }

    let apply_item = match arity {
        FamilyArity::F1 => {
            let t0 = u_tys
                .first()
                .cloned()
                .unwrap_or_else(|| format_ident!("__T"));
            quote! {
                type Apply<#t0> = #rhs_ty;
            }
        }
        FamilyArity::FLt1 => {
            let l0 = u_lts
                .first()
                .cloned()
                .unwrap_or_else(|| syn::Lifetime::new("'__a", proc_macro2::Span::call_site()));
            let t0 = u_tys
                .first()
                .cloned()
                .unwrap_or_else(|| format_ident!("__T"));
            quote! {
                type Apply<#l0, #t0: #l0> = #rhs_ty where Self: #l0;
            }
        }
        FamilyArity::F2 => {
            let t0 = u_tys
                .first()
                .cloned()
                .unwrap_or_else(|| format_ident!("__A"));
            let t1 = u_tys
                .get(1)
                .cloned()
                .unwrap_or_else(|| format_ident!("__B"));
            quote! {
                type Apply<#t0, #t1> = #rhs_ty;
            }
        }
        FamilyArity::FLt2 => {
            let l0 = u_lts
                .first()
                .cloned()
                .unwrap_or_else(|| syn::Lifetime::new("'__a", proc_macro2::Span::call_site()));
            let t0 = u_tys
                .first()
                .cloned()
                .unwrap_or_else(|| format_ident!("__A"));
            let t1 = u_tys
                .get(1)
                .cloned()
                .unwrap_or_else(|| format_ident!("__B"));
            quote! {
                type Apply<#l0, #t0: #l0, #t1: #l0> = #rhs_ty where Self: #l0;
            }
        }
    };

    Ok(quote! {
        #struct_decl
        impl #impl_gen_decl #mlmod::#fam_trait for #fam_ident #struct_gen_use #impl_where {
            #apply_item
        }
    })
}

fn build_phantom_tuple(lts: &[syn::Lifetime], tys: &[Ident], mlmod: &Path) -> TokenStream {
    let lt_parts = lts.iter().map(|l| quote! { &#l () });
    let ty_part = if tys.is_empty() {
        quote! {}
    } else {
        quote! { fn() -> (#(#tys,)*) }
    };
    if lts.is_empty() {
        quote! { #mlmod::__private::PhantomData<#ty_part> }
    } else if tys.is_empty() {
        quote! { #mlmod::__private::PhantomData<(#(#lt_parts,)*)> }
    } else {
        quote! { #mlmod::__private::PhantomData<(#(#lt_parts,)* #ty_part)> }
    }
}

fn find_param_sig<'a>(def: &'a ModuleDef, rhs: &Type) -> Option<&'a Path> {
    if let Type::Path(tp) = rhs
        && tp.qself.is_none()
        && tp.path.segments.len() == 2
    {
        let mod_ident = &tp.path.segments[0].ident;
        return def
            .params
            .iter()
            .find(|p| p.ty_param == *mod_ident)
            .map(|p| &p.sig_path);
    }
    None
}

fn rewrite_sharing_assoc_rhs(
    rhs: &Type,
    assoc_name: &Ident,
    def: &ModuleDef,
    fallback_sig: &Path,
) -> TokenStream {
    if let Type::Path(tp) = rhs
        && tp.qself.is_none()
        && tp.path.segments.len() == 2
    {
        let mod_ident = &tp.path.segments[0].ident;
        let mem_ident = &tp.path.segments[1].ident;
        if mem_ident == assoc_name
            && def.params.iter().any(|p| p.ty_param == *mod_ident)
        {
            return quote! { <#mod_ident as #fallback_sig>::#assoc_name };
        }
    }
    let _ = fallback_sig;
    quote! { #rhs }
}

fn adjust_path_for_child_mod(p: &Path) -> Path {
    let mut out = p.clone();
    if out.leading_colon.is_none()
        && let Some(first) = out.segments.first()
        && first.ident == "super"
    {
        let mut segs = syn::punctuated::Punctuated::new();
        segs.push(syn::PathSegment::from(format_ident!("super")));
        for s in out.segments {
            segs.push(s);
        }
        out.segments = segs;
    }
    out
}

pub fn suffix_path(path: &Path, suffix: &str) -> Path {
    let mut out = path.clone();
    if let Some(last) = out.segments.last_mut() {
        last.ident = format_ident!("{}{}", last.ident, suffix);
    }
    out
}

/// 若 where 约束里没有目标谓词则插入（辅助给后续扩展）。
#[allow(dead_code)]
fn _unused_where_pred(_: &WherePredicate) {}
