//! `signature! { ... }` 代码生成器（含同块祖先合并、跨块链式合并、Functor/EndoFunctor 与 `#[generative]`）。

use std::collections::HashMap;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    GenericArgument, GenericParam, Ident, Path, PathArguments, ReturnType, Token, Type,
    TypeImplTrait, TypeParamBound, Visibility, WhereClause, WherePredicate, braced,
};

use crate::ast::{
    AliasSig, FunctorSig, PrimarySig, SharingClause, SigItem, SigMember, SignatureBlock,
};
use crate::meta::{
    AssocTypeEntry, ConstEntry, FamilyArity, FamilyEntry, MethodArgMeta, MethodMeta, RecvKind,
    SigMeta, TraitSliceMeta, desugar_family_in_type, family_assoc_ident, resolve_slice_path,
};

/// 展开整个 `signature! { ... }` 块（支持单块连续定义多个签名）。
pub fn expand_signature_block(block: SignatureBlock) -> syn::Result<TokenStream> {
    let mut local_metas: HashMap<String, SigMeta> = HashMap::new();
    let mut out = TokenStream::new();

    for item in block.items {
        match item {
            SigItem::Primary(ps) => {
                // 检查超签名是否全在同块 local_metas 中
                let mut missing_external: Vec<Path> = Vec::new();
                for sup in &ps.supers {
                    let key = sup
                        .segments
                        .last()
                        .map(|s| s.ident.to_string())
                        .unwrap_or_default();
                    if !(sup.segments.len() == 1 && local_metas.contains_key(&key)) {
                        missing_external.push(sup.clone());
                    }
                }
                if missing_external.is_empty() {
                    let mut inherited_slices: Vec<TraitSliceMeta> = Vec::new();
                    for sup in &ps.supers {
                        let key = sup.segments.last().unwrap().ident.to_string();
                        if let Some(m) = local_metas.get(&key) {
                            merge_slices_dedup(&mut inherited_slices, &m.slices);
                        }
                    }
                    let (ts, meta) = emit_primary_sig(&ps, inherited_slices)?;
                    local_metas.insert(ps.name.to_string(), meta);
                    out.extend(ts);
                } else {
                    // 跨块/跨 crate 继承：收集已知同块祖先，再逐个通过外部父签名同名回调宏合并
                    let mut known_slices: Vec<TraitSliceMeta> = Vec::new();
                    for sup in &ps.supers {
                        let key = sup.segments.last().unwrap().ident.to_string();
                        if sup.segments.len() == 1
                            && let Some(m) = local_metas.get(&key)
                        {
                            merge_slices_dedup(&mut known_slices, &m.slices);
                        }
                    }
                    let ts = emit_deferred_primary_merge(&ps, known_slices, missing_external);
                    out.extend(ts);
                }
            }
            SigItem::Alias(alias) => {
                let ts = expand_alias_sig(&alias, &local_metas)?;
                out.extend(ts);
            }
            SigItem::Functor(fs) => {
                let ts = expand_functor_sig(&fs, &local_metas)?;
                out.extend(ts);
            }
        }
    }

    Ok(out)
}

/// 合并 trait 切片并按末段 trait 名去重（保持从祖先到子类的拓扑序）。
pub fn merge_slices_dedup(dst: &mut Vec<TraitSliceMeta>, src: &[TraitSliceMeta]) {
    for slice in src {
        let name = slice
            .trait_path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_default();
        if !dst.iter().any(|existing| {
            existing
                .trait_path
                .segments
                .last()
                .is_some_and(|s| s.ident == name)
        }) {
            dst.push(slice.clone());
        }
    }
}

/// 构造单个主签名的完整展开与元数据。
pub fn emit_primary_sig(
    ps: &PrimarySig,
    mut inherited_slices: Vec<TraitSliceMeta>,
) -> syn::Result<(TokenStream, SigMeta)> {
    let mlmod = &ps.mlmod_path;
    let vis = &ps.vis;
    let name = &ps.name;
    let attrs = &ps.attrs;

    // 1. 先收集本签名自身声明的 Family / AssocType / Const
    let mut own_families: Vec<FamilyEntry> = Vec::new();
    let mut own_assoc_types: Vec<AssocTypeEntry> = Vec::new();
    let mut own_consts: Vec<ConstEntry> = Vec::new();

    for member in &ps.members {
        match member {
            SigMember::AssocType {
                name: tname,
                generics,
                bounds,
                ..
            } => {
                if let Some(arity) = FamilyArity::from_generics(generics)? {
                    own_families.push(FamilyEntry {
                        name: tname.clone(),
                        assoc_name: family_assoc_ident(tname),
                        arity,
                    });
                } else {
                    own_assoc_types.push(AssocTypeEntry {
                        name: tname.clone(),
                        bounds: bounds.clone(),
                    });
                }
            }
            SigMember::Const {
                name: cname,
                ty,
                default,
                ..
            } => {
                own_consts.push(ConstEntry {
                    name: cname.clone(),
                    ty: ty.clone(),
                    has_default: default.is_some(),
                });
            }
            SigMember::Method { .. } => {}
        }
    }

    // 2. 合并祖先 + 本签名的全部 Family 表，用于方法签名与默认体的降糖
    let mut all_families: Vec<FamilyEntry> = inherited_slices
        .iter()
        .flat_map(|s| s.families.iter().cloned())
        .collect();
    all_families.extend(own_families.iter().cloned());

    // 3. 生成 trait 内部项并记录方法元数据
    let mut trait_items = Vec::<TokenStream>::new();
    let mut own_methods = Vec::<MethodMeta>::new();

    for member in &ps.members {
        match member {
            SigMember::AssocType {
                attrs: mattrs,
                name: tname,
                generics,
                bounds,
                where_clause,
            } => {
                if let Some(arity) = FamilyArity::from_generics(generics)? {
                    let assoc_id = family_assoc_ident(tname);
                    let fam_trait = arity.trait_ident();
                    let extra_bounds = if bounds.is_empty() {
                        quote! {}
                    } else {
                        quote! { + #bounds }
                    };
                    trait_items.push(quote! {
                        #(#mattrs)*
                        type #assoc_id: #mlmod::#fam_trait #extra_bounds #where_clause;
                    });
                } else {
                    let b = if bounds.is_empty() {
                        quote! {}
                    } else {
                        quote! { : #bounds }
                    };
                    trait_items.push(quote! {
                        #(#mattrs)*
                        type #tname #b #where_clause;
                    });
                }
            }
            SigMember::Const {
                attrs: mattrs,
                name: cname,
                ty,
                default,
            } => {
                let mut ty_rw = ty.clone();
                let mut dummy = Vec::new();
                desugar_family_in_type(&mut ty_rw, mlmod, "Self", &all_families, &mut dummy);
                if let Some(def) = default {
                    trait_items.push(quote! {
                        #(#mattrs)*
                        const #cname: #ty_rw = #def;
                    });
                } else {
                    trait_items.push(quote! {
                        #(#mattrs)*
                        const #cname: #ty_rw;
                    });
                }
            }
            SigMember::Method {
                attrs: mattrs,
                name: mname,
                generics,
                recv,
                self_token,
                args,
                ret,
                where_clause,
                default_body,
            } => {
                let mut used_lt_fams = Vec::new();
                let mut rw_args = Vec::with_capacity(args.len());
                for (an, at) in args {
                    let mut ty_rw = at.clone();
                    desugar_family_in_type(
                        &mut ty_rw,
                        mlmod,
                        "Self",
                        &all_families,
                        &mut used_lt_fams,
                    );
                    rw_args.push(MethodArgMeta {
                        name: an.clone(),
                        ty: ty_rw,
                    });
                }
                let mut rw_ret = ret.clone();
                if let ReturnType::Type(_, ref mut rty) = rw_ret {
                    desugar_family_in_type(
                        rty,
                        mlmod,
                        "Self",
                        &all_families,
                        &mut used_lt_fams,
                    );
                }
                let mut rw_where = where_clause.clone();
                if let Some(ref mut wc) = rw_where {
                    for pred in &mut wc.predicates {
                        if let WherePredicate::Type(pt) = pred {
                            desugar_family_in_type(
                                &mut pt.bounded_ty,
                                mlmod,
                                "Self",
                                &all_families,
                                &mut used_lt_fams,
                            );
                            for b in &mut pt.bounds {
                                if let TypeParamBound::Trait(tb) = b {
                                    for seg in &mut tb.path.segments {
                                        if let PathArguments::AngleBracketed(ab) = &mut seg.arguments
                                        {
                                            for ga in &mut ab.args {
                                                if let GenericArgument::Type(t) = ga {
                                                    desugar_family_in_type(
                                                        t,
                                                        mlmod,
                                                        "Self",
                                                        &all_families,
                                                        &mut used_lt_fams,
                                                    );
                                                } else if let GenericArgument::AssocType(at) = ga {
                                                    desugar_family_in_type(
                                                        &mut at.ty,
                                                        mlmod,
                                                        "Self",
                                                        &all_families,
                                                        &mut used_lt_fams,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 自动补齐 `Self: 'a` 与 `Self::ReprF: 'a`（防 E0195 与保障 Fresh<'id, S> implied bounds）
                ensure_lt_bounds_in_where(&mut rw_where, generics, &used_lt_fams);

                let recv_ts = match recv {
                    RecvKind::ByVal => quote! { #self_token },
                    RecvKind::ByRef => quote! { &#self_token },
                };
                let args_ts = rw_args.iter().map(|a| {
                    let an = &a.name;
                    let at = &a.ty;
                    quote! { #an: #at }
                });
                let body_ts = if let Some(b) = default_body {
                    quote! { #b }
                } else {
                    quote! { ; }
                };
                trait_items.push(quote! {
                    #(#mattrs)*
                    fn #mname #generics (#recv_ts #(, #args_ts)*) #rw_ret #rw_where #body_ts
                });
                own_methods.push(MethodMeta {
                    name: mname.clone(),
                    generics: generics.clone(),
                    recv: *recv,
                    args: rw_args,
                    ret: rw_ret,
                    where_clause: rw_where,
                    has_default: default_body.is_some(),
                });
            }
        }
    }

    // 4. 组装主 trait 声明
    let mut super_bounds: Vec<TokenStream> = Vec::new();
    if ps.is_copy && ps.supers.is_empty() {
        super_bounds.push(quote! { ::core::marker::Copy });
    }
    for sup in &ps.supers {
        super_bounds.push(quote! { #sup });
    }
    let super_ts = if super_bounds.is_empty() {
        quote! {}
    } else {
        quote! { : #(#super_bounds)+* }
    };

    let main_trait = quote! {
        #(#attrs)*
        #vis trait #name #super_ts {
            #(#trait_items)*
        }
    };

    // 5. 构建完整 SigMeta
    let own_slice = TraitSliceMeta {
        trait_path: Path::from(name.clone()),
        same_mod_as_leaf: true,
        families: own_families,
        assoc_types: own_assoc_types,
        consts: own_consts,
        methods: own_methods,
    };
    inherited_slices.push(own_slice);
    let meta = SigMeta {
        sig_name: name.clone(),
        mlmod_path: mlmod.clone(),
        is_copy: ps.is_copy,
        slices: inherited_slices,
    };

    // 6. 生成配套 Functor / EndoFunctor / Compose 组合封闭实现
    let functor_ts = if ps.no_functor {
        quote! {}
    } else {
        emit_sig_functors(vis, &meta)
    };

    // 7. 生成同名隐藏元数据回调宏（Type + Macro 独立双命名空间）
    let relay_ts = emit_sig_relay_macro(vis, &meta, ps.sig_id.as_deref());

    // 8. 若标注 `#[generative]` 或 `#[generative(Repr)]`，自动生成 Fresh<'id, S> / Freshen<'id>
    let gen_ts = if let Some(ref only_fams) = ps.generative {
        emit_generative_wrapper(vis, &meta, only_fams)?
    } else {
        quote! {}
    };

    let combined = quote! {
        #main_trait
        #functor_ts
        #relay_ts
        #gen_ts
    };

    Ok((combined, meta))
}

/// 在 `where` 子句中去重补齐 `Self: 'a` 与 `Self::<FamF>: 'a`。
pub fn ensure_lt_bounds_in_where(
    where_clause: &mut Option<WhereClause>,
    generics: &syn::Generics,
    used_lt_fams: &[(syn::Lifetime, Ident)],
) {
    if used_lt_fams.is_empty() {
        return;
    }
    // 仅针对该方法自身声明的生命周期参数补齐（避免误对 `'static` 加 `Self: 'static`）
    let method_lts: Vec<String> = generics
        .params
        .iter()
        .filter_map(|p| match p {
            GenericParam::Lifetime(lt) => Some(lt.lifetime.ident.to_string()),
            _ => None,
        })
        .collect();

    let wc = where_clause.get_or_insert_with(|| WhereClause {
        where_token: Default::default(),
        predicates: Punctuated::new(),
    });

    let mut seen_self_lts = Vec::<String>::new();
    for (lt, fam_assoc) in used_lt_fams {
        let lt_str = lt.ident.to_string();
        if !method_lts.contains(&lt_str) {
            continue;
        }
        if !seen_self_lts.contains(&lt_str) {
            seen_self_lts.push(lt_str.clone());
            let pred: WherePredicate = syn::parse_quote! { Self: #lt };
            if !where_has_predicate(wc, &pred) {
                wc.predicates.push(pred);
            }
        }
        let pred_fam: WherePredicate = syn::parse_quote! { Self::#fam_assoc: #lt };
        if !where_has_predicate(wc, &pred_fam) {
            wc.predicates.push(pred_fam);
        }
    }
}

fn where_has_predicate(wc: &WhereClause, target: &WherePredicate) -> bool {
    let target_s = quote!(#target).to_string();
    wc.predicates
        .iter()
        .any(|p| quote!(#p).to_string() == target_s)
}

/// 生成 `<Sig>Functor`、`<Sig>EndoFunctor` 与 `Compose<F, G>` 组合封闭实现。
fn emit_sig_functors(vis: &Visibility, meta: &SigMeta) -> TokenStream {
    let mlmod = &meta.mlmod_path;
    let name = &meta.sig_name;
    let functor_trait = format_ident!("{}Functor", name);
    let endo_trait = format_ident!("{}EndoFunctor", name);
    let copy_bound = if meta.is_copy {
        quote! { : ::core::marker::Copy }
    } else {
        quote! {}
    };

    // 按起源 trait 分组生成关联类型等式，避免在子 trait 上写超 trait 关联类型触发 E0576
    let mut bound_parts: Vec<TokenStream> = Vec::new();
    let leaf_path = Path::from(name.clone());
    for slice in &meta.slices {
        let slice_path = resolve_slice_path(slice, &leaf_path);
        let mut eqs: Vec<TokenStream> = Vec::new();
        for f in &slice.families {
            let assoc = &f.assoc_name;
            eqs.push(quote! { #assoc = <__S as #slice_path>::#assoc });
        }
        for a in &slice.assoc_types {
            let an = &a.name;
            eqs.push(quote! { #an = <__S as #slice_path>::#an });
        }
        let is_leaf = slice
            .trait_path
            .segments
            .last()
            .is_some_and(|s| s.ident == *name);
        if !eqs.is_empty() {
            bound_parts.push(quote! { #slice_path<#(#eqs),*> });
        } else if is_leaf {
            bound_parts.push(quote! { #slice_path });
        }
    }
    if bound_parts.is_empty() {
        bound_parts.push(quote! { #name });
    }
    let endo_bound = quote! { #(#bound_parts)+* };

    quote! {
        /// 面向 [`#name`] 的高阶一等模块函子契约（类型级 `Apply` × 值级 `apply`）。
        #vis trait #functor_trait #copy_bound {
            type Apply<__S: #name>: #name;
            fn apply<__S: #name>(&self, s: __S) -> Self::Apply<__S>;
        }

        /// 面向 [`#name`] 的保持共享约束自函子契约（所有 `Family` 与关联类型全称保持不变）。
        #vis trait #endo_trait: #functor_trait {
            type EndoApply<__S: #name>: #endo_bound;
            fn apply_endo<__S: #name>(&self, s: __S) -> Self::EndoApply<__S>;
        }

        impl<__F: #functor_trait, __G: #functor_trait> #functor_trait
            for #mlmod::Compose<__F, __G>
        {
            type Apply<__S: #name> = __F::Apply<__G::Apply<__S>>;

            #[inline]
            fn apply<__S: #name>(&self, s: __S) -> Self::Apply<__S> {
                self.0.apply(self.1.apply(s))
            }
        }

        impl<__F: #endo_trait, __G: #endo_trait> #endo_trait
            for #mlmod::Compose<__F, __G>
        {
            type EndoApply<__S: #name> = __F::EndoApply<__G::EndoApply<__S>>;

            #[inline]
            fn apply_endo<__S: #name>(&self, s: __S) -> Self::EndoApply<__S> {
                self.0.apply_endo(self.1.apply_endo(s))
            }
        }
    }
}

/// 生成同名隐藏元数据回调宏（利用 Type 与 Macro 独立双命名空间）。
fn emit_sig_relay_macro(
    vis: &Visibility,
    meta: &SigMeta,
    sig_id: Option<&str>,
) -> TokenStream {
    let name = &meta.sig_name;
    let meta_ts = meta.to_meta_tokens();

    match vis {
        Visibility::Public(_) => {
            let export_ident = match sig_id {
                Some(custom) => format_ident!("__mlmod_sig_{}", custom),
                None => format_ident!("__mlmod_sig_{}", name),
            };
            quote! {
                #[doc(hidden)]
                #[macro_export]
                macro_rules! #export_ident {
                    ($cb:path; $($ctx:tt)*) => {
                        $cb! {
                            $($ctx)*
                            #meta_ts
                        }
                    };
                }
                #[doc(hidden)]
                #[allow(unused_imports)]
                pub use #export_ident as #name;
            }
        }
        Visibility::Inherited => {
            quote! {
                #[doc(hidden)]
                #[allow(unused_macros)]
                macro_rules! #name {
                    ($cb:path; $($ctx:tt)*) => {
                        $cb! {
                            $($ctx)*
                            #meta_ts
                        }
                    };
                }
            }
        }
        _ => {
            // pub(crate) / pub(super) 等受限可见签名不污染 crate root
            quote! {
                #[doc(hidden)]
                #[allow(unused_macros)]
                macro_rules! #name {
                    ($cb:path; $($ctx:tt)*) => {
                        $cb! {
                            $($ctx)*
                            #meta_ts
                        }
                    };
                }
                #[doc(hidden)]
                #[allow(unused_imports)]
                #vis use #name;
            }
        }
    }
}

/// 为 `#[generative]` / `#[generative(Repr)]` 签名自动生成 0 字节不可伪造 `Fresh<'id, S>` 与 `Freshen<'id>`。
fn emit_generative_wrapper(
    vis: &Visibility,
    meta: &SigMeta,
    only_fams: &[Ident],
) -> syn::Result<TokenStream> {
    let mlmod = &meta.mlmod_path;
    let name = &meta.sig_name;
    let fresh_name = format_ident!("{}Fresh", name);
    let freshen_name = format_ident!("{}Freshen", name);
    let functor_trait = format_ident!("{}Functor", name);
    let fn_name = format_ident!("freshen_{}", to_snake_case(&name.to_string()));

    let branded_fams: Vec<FamilyEntry> = meta
        .all_families()
        .into_iter()
        .filter(|f| {
            only_fams.is_empty()
                || only_fams
                    .iter()
                    .any(|id| *id == f.name || *id == f.assoc_name)
        })
        .cloned()
        .collect();
    let mut impl_blocks = Vec::new();

    for slice in &meta.slices {
        let slice_path = resolve_slice_path(slice, &Path::from(name.clone()));
        let mut items = Vec::new();

        for f in &slice.families {
            let assoc = &f.assoc_name;
            let is_branded = branded_fams.iter().any(|bf| bf.assoc_name == *assoc);
            if is_branded {
                let ff = f.arity.fresh_family_ident();
                items.push(quote! {
                    type #assoc = #mlmod::#ff<'__id, <__S as #slice_path>::#assoc>;
                });
            } else {
                items.push(quote! {
                    type #assoc = <__S as #slice_path>::#assoc;
                });
            }
        }
        for a in &slice.assoc_types {
            let an = &a.name;
            items.push(quote! {
                type #an = <__S as #slice_path>::#an;
            });
        }
        for c in &slice.consts {
            let cn = &c.name;
            let ct = &c.ty;
            items.push(quote! {
                const #cn: #ct = <__S as #slice_path>::#cn;
            });
        }
        for m in &slice.methods {
            if m.has_default {
                continue;
            }
            let mname = &m.name;
            let mgens = &m.generics;
            let recv = match m.recv {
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

            let call_args: Vec<TokenStream> = m
                .args
                .iter()
                .map(|a| {
                    unwrap_arg_for_branded(
                        &a.name,
                        &a.ty,
                        &branded_fams,
                        quote! { __brand },
                        WrapStyle::Branded,
                    )
                })
                .collect();

            let raw_call = quote! { self.inner.#mname(#(#call_args),*) };
            let body = match detect_family_pos_ret(&m.ret, &branded_fams) {
                Some(FamilyPosKind::Direct(_)) => quote! {
                    let __brand = self.brand;
                    #mlmod::Branded::new(__brand, #raw_call)
                },
                Some(FamilyPosKind::ExprWrapped { expr_path, .. }) => quote! {
                    let __brand = self.brand;
                    #expr_path::from_repr(#mlmod::Branded::new(__brand, (#raw_call).into_repr()))
                },
                None => quote! {
                    let __brand = self.brand;
                    let _ = __brand;
                    #raw_call
                },
            };

            items.push(quote! {
                #[inline]
                fn #mname #mgens (#recv #(, #args_sig)*) #ret #wh {
                    #body
                }
            });
        }

        impl_blocks.push(quote! {
            impl<'__id, __S: #name> #slice_path for #fresh_name<'__id, __S> {
                #(#items)*
            }
        });
    }

    Ok(quote! {
        /// 为 [`#name`] 铸造独立名义品牌的 0 字节不可伪造生成性模块包装（`Copy`、严禁 `Default`）。
        pub struct #fresh_name<'__id, __S> {
            brand: #mlmod::InvariantBrand<'__id>,
            inner: __S,
        }

        impl<'__id, __S: ::core::marker::Copy> ::core::marker::Copy for #fresh_name<'__id, __S> {}
        impl<'__id, __S: ::core::clone::Clone> ::core::clone::Clone for #fresh_name<'__id, __S> {
            #[inline]
            fn clone(&self) -> Self {
                Self {
                    brand: self.brand,
                    inner: self.inner.clone(),
                }
            }
        }

        impl<'__id, __S> #fresh_name<'__id, __S> {
            #[inline]
            pub const fn brand(&self) -> #mlmod::InvariantBrand<'__id> {
                self.brand
            }
        }

        #(#impl_blocks)*

        /// [`#name`] 的高阶生成性函子 witness（0 字节 `Copy`、严禁 `Default`）。
        #[derive(Clone, Copy, Debug)]
        #vis struct #freshen_name<'__id>(#mlmod::InvariantBrand<'__id>);

        impl<'__id> #freshen_name<'__id> {
            #[inline]
            pub const fn new(brand: #mlmod::InvariantBrand<'__id>) -> Self {
                Self(brand)
            }

            #[inline]
            pub fn from_guard(guard: &#mlmod::Guard<'__id>) -> Self {
                Self(guard.brand())
            }
        }

        impl<'__id> #functor_trait for #freshen_name<'__id> {
            type Apply<__S: #name> = #fresh_name<'__id, __S>;

            #[inline]
            fn apply<__S: #name>(&self, s: __S) -> #fresh_name<'__id, __S> {
                #fresh_name {
                    brand: self.0,
                    inner: s,
                }
            }
        }

        /// 一阶生成性密封函数：将模块 `s` 绑定到不可伪造作用域 [`Guard<'__id>`]。
        #[inline]
        #vis fn #fn_name<'__id, __S: #name>(
            guard: &#mlmod::Guard<'__id>,
            s: __S,
        ) -> #fresh_name<'__id, __S> {
            #fresh_name {
                brand: guard.brand(),
                inner: s,
            }
        }
    })
}

/// 包装样式（`Branded<'id, T>` 与全密封 `SealedRepr<T>` 共享同一套解包逻辑）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapStyle {
    Branded,
    SealedTuple,
}

/// 识别类型是否承载了目标 `Family`：直接投影 `<Self::ReprF as ...>::Apply<...>` 或 `Expr<'a, Self::ReprF, T>` 包装。
#[derive(Clone)]
pub enum FamilyPosKind {
    Direct(Ident),
    ExprWrapped { expr_path: Path, assoc_name: Ident },
}

pub fn detect_family_pos(ty: &Type, families: &[FamilyEntry]) -> Option<FamilyPosKind> {
    if let Type::Path(tp) = ty {
        // 1. `<Self::FamF as ...>::Apply<...>`
        if let Some(qself) = &tp.qself
            && let Type::Path(inner) = &*qself.ty
            && inner.qself.is_none()
            && inner.path.segments.len() == 2
            && inner.path.segments[0].ident == "Self"
        {
            let assoc = &inner.path.segments[1].ident;
            if families.iter().any(|f| f.assoc_name == *assoc) {
                return Some(FamilyPosKind::Direct(assoc.clone()));
            }
        }
        // 2. `Expr<'a, Self::FamF, T>`
        if tp.qself.is_none()
            && let Some(last) = tp.path.segments.last()
            && last.ident == "Expr"
            && let PathArguments::AngleBracketed(ab) = &last.arguments
        {
            for arg in &ab.args {
                if let GenericArgument::Type(Type::Path(inner)) = arg
                    && inner.qself.is_none()
                    && inner.path.segments.len() == 2
                    && inner.path.segments[0].ident == "Self"
                {
                    let assoc = &inner.path.segments[1].ident;
                    if families.iter().any(|f| f.assoc_name == *assoc) {
                        let mut expr_path = tp.path.clone();
                        if let Some(seg) = expr_path.segments.last_mut() {
                            seg.arguments = PathArguments::None;
                        }
                        return Some(FamilyPosKind::ExprWrapped {
                            expr_path,
                            assoc_name: assoc.clone(),
                        });
                    }
                }
            }
        }
    }
    None
}

pub fn detect_family_pos_ret(ret: &ReturnType, families: &[FamilyEntry]) -> Option<FamilyPosKind> {
    match ret {
        ReturnType::Type(_, ty) => detect_family_pos(ty, families),
        ReturnType::Default => None,
    }
}

/// 为 `Branded` / `SealedRepr` 生成委派实参表达式（支持裸 Family、`Expr` 包装与续延闭包）。
pub fn unwrap_arg_for_branded(
    arg_name: &Ident,
    ty: &Type,
    families: &[FamilyEntry],
    brand_expr: TokenStream,
    style: WrapStyle,
) -> TokenStream {
    if let Some(kind) = detect_family_pos(ty, families) {
        return unwrap_expr_by_kind(quote! { #arg_name }, &kind, &brand_expr, style);
    }

    // 检查 `impl FnOnce(A, ...) -> Family / Expr + ...`
    if let Type::ImplTrait(TypeImplTrait { bounds, .. }) = ty {
        for b in bounds {
            if let TypeParamBound::Trait(tb) = b
                && let Some(last) = tb.path.segments.last()
                && matches!(last.ident.to_string().as_str(), "FnOnce" | "FnMut" | "Fn")
                && let PathArguments::Parenthesized(p) = &last.arguments
                && let Some(kind) = detect_family_pos_ret(&p.output, families)
            {
                let p_names: Vec<Ident> = (0..p.inputs.len())
                    .map(|i| format_ident!("__ml_p{}", i))
                    .collect();
                let inner_call = quote! { #arg_name(#(#p_names),*) };
                let unwrapped = unwrap_expr_by_kind(inner_call, &kind, &brand_expr, style);
                return quote! { move |#(#p_names),*| #unwrapped };
            }
        }
    }

    quote! { #arg_name }
}

fn unwrap_expr_by_kind(
    val: TokenStream,
    kind: &FamilyPosKind,
    brand_expr: &TokenStream,
    style: WrapStyle,
) -> TokenStream {
    match (kind, style) {
        (FamilyPosKind::Direct(_), WrapStyle::Branded) => {
            quote! { (#val).into_inner(#brand_expr) }
        }
        (FamilyPosKind::Direct(_), WrapStyle::SealedTuple) => {
            quote! { (#val).0 }
        }
        (FamilyPosKind::ExprWrapped { expr_path, .. }, WrapStyle::Branded) => {
            quote! { #expr_path::from_repr((#val).into_repr().into_inner(#brand_expr)) }
        }
        (FamilyPosKind::ExprWrapped { expr_path, .. }, WrapStyle::SealedTuple) => {
            quote! { #expr_path::from_repr((#val).into_repr().0) }
        }
    }
}

/// 将 `CamelCase` 转为 `snake_case`。
pub fn to_snake_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for (i, ch) in s.chars().enumerate() {
        if ch.is_uppercase() {
            if i > 0 {
                out.push('_');
            }
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// 展开别名/受限域签名：`pub sig Alias = Base with ... where ...;`
fn expand_alias_sig(
    alias: &AliasSig,
    local_metas: &HashMap<String, SigMeta>,
) -> syn::Result<TokenStream> {
    let base_key = alias
        .base
        .segments
        .last()
        .map(|s| s.ident.to_string())
        .unwrap_or_default();
    if alias.sharing.is_empty() {
        return emit_alias_with_meta(alias, None);
    }
    if alias.base.segments.len() == 1
        && let Some(meta) = local_metas.get(&base_key)
    {
        return emit_alias_with_meta(alias, Some(meta));
    }
    // 跨块/跨 crate 别名带 `with`：通过 Base! 回调精确解析 Family
    let mlmod = &alias.mlmod_path;
    let base = &alias.base;
    let attrs = &alias.attrs;
    let vis = &alias.vis;
    let name = &alias.name;
    let sharing_ts = sharing_to_tokens(&alias.sharing);
    let wh = &alias.where_clause;
    let non_copy_attr = if alias.is_copy {
        quote! {}
    } else {
        quote! { #[non_copy] }
    };
    Ok(quote! {
        #base!(
            #mlmod::__private::__mlmod_merge_sig;
            @alias {
                #(#attrs)*
                #non_copy_attr
                #[mlmod(crate = #mlmod)]
                #vis sig #name = #base #sharing_ts #wh ;
            }
        );
    })
}

pub fn emit_alias_with_meta(
    alias: &AliasSig,
    meta: Option<&SigMeta>,
) -> syn::Result<TokenStream> {
    let attrs = &alias.attrs;
    let vis = &alias.vis;
    let name = &alias.name;
    let base = &alias.base;
    let mut eq_map: HashMap<String, TokenStream> = HashMap::new();
    for clause in &alias.sharing {
        match clause {
            SharingClause::TypeEq { name: tname, rhs } => {
                if let Some(m) = meta
                    && let Some(fe) = m.find_family(tname)
                {
                    let assoc = &fe.assoc_name;
                    let origin = find_origin_slice_path(m, assoc, base);
                    let rhs_ts = rewrite_sharing_family_rhs(rhs, assoc, &origin);
                    eq_map.insert(assoc.to_string(), rhs_ts);
                } else {
                    eq_map.insert(tname.to_string(), quote! { #rhs });
                }
            }
            SharingClause::InheritAll { source } => {
                if let Some(m) = meta {
                    for sl in &m.slices {
                        let origin = resolve_slice_path(sl, base);
                        for f in &sl.families {
                            let assoc = &f.assoc_name;
                            eq_map.insert(
                                assoc.to_string(),
                                quote! { <#source as #origin>::#assoc },
                            );
                        }
                        for a in &sl.assoc_types {
                            let an = &a.name;
                            eq_map.insert(an.to_string(), quote! { <#source as #origin>::#an });
                        }
                    }
                } else {
                    return Err(syn::Error::new_spanned(
                        source,
                        "别名签名使用 `with ..S` 需要目标签名的元数据",
                    ));
                }
            }
        }
    }
    let base_bound = build_grouped_sig_bound(base, meta, &eq_map);
    let wh = &alias.where_clause;
    let extra_bounds = if let Some(wc) = wh {
        let preds = &wc.predicates;
        quote! { where #preds }
    } else {
        quote! {}
    };
    let impl_where = if let Some(wc) = wh {
        let mut wc_cloned = wc.clone();
        replace_self_in_where(&mut wc_cloned, format_ident!("__T"));
        let preds = &wc_cloned.predicates;
        quote! { where #preds }
    } else {
        quote! {}
    };

    Ok(quote! {
        #(#attrs)*
        #vis trait #name: #base_bound #extra_bounds {}
        impl<__T: #base_bound> #name for __T #impl_where {}
    })
}

/// 展开跨签名/定制共享高阶 Functor 签名：`pub sig F = functor (S: Dom) -> Cod with ...;`
fn expand_functor_sig(
    fs: &FunctorSig,
    local_metas: &HashMap<String, SigMeta>,
) -> syn::Result<TokenStream> {
    let cod_key = fs
        .cod
        .segments
        .last()
        .map(|s| s.ident.to_string())
        .unwrap_or_default();
    if fs.sharing.is_empty() {
        return emit_functor_sig_with_meta(fs, None);
    }
    if fs.cod.segments.len() == 1
        && let Some(meta) = local_metas.get(&cod_key)
    {
        return emit_functor_sig_with_meta(fs, Some(meta));
    }
    let mlmod = &fs.mlmod_path;
    let cod = &fs.cod;
    let attrs = &fs.attrs;
    let vis = &fs.vis;
    let name = &fs.name;
    let param = &fs.param_ident;
    let dom = &fs.dom;
    let sharing_ts = sharing_to_tokens(&fs.sharing);
    let wh = &fs.where_clause;
    Ok(quote! {
        #cod!(
            #mlmod::__private::__mlmod_merge_sig;
            @functor_sig {
                #(#attrs)*
                #[mlmod(crate = #mlmod)]
                #vis sig #name = functor (#param: #dom) -> #cod #sharing_ts #wh ;
            }
        );
    })
}

pub fn emit_functor_sig_with_meta(
    fs: &FunctorSig,
    meta: Option<&SigMeta>,
) -> syn::Result<TokenStream> {
    let mlmod = &fs.mlmod_path;
    let attrs = &fs.attrs;
    let vis = &fs.vis;
    let name = &fs.name;
    let param = &fs.param_ident;
    let dom = &fs.dom;
    let cod = &fs.cod;
    let wh = &fs.where_clause;

    let mut eq_map: HashMap<String, TokenStream> = HashMap::new();
    for clause in &fs.sharing {
        match clause {
            SharingClause::TypeEq { name: tname, rhs } => {
                if let Some(m) = meta
                    && let Some(fe) = m.find_family(tname)
                {
                    let assoc = &fe.assoc_name;
                    let origin = find_origin_slice_path(m, assoc, dom);
                    let rhs_ts = rewrite_sharing_family_rhs(rhs, assoc, &origin);
                    eq_map.insert(assoc.to_string(), rhs_ts);
                } else {
                    eq_map.insert(tname.to_string(), quote! { #rhs });
                }
            }
            SharingClause::InheritAll { source } => {
                if let Some(m) = meta {
                    for sl in &m.slices {
                        let origin = resolve_slice_path(sl, dom);
                        for f in &sl.families {
                            let assoc = &f.assoc_name;
                            eq_map.insert(
                                assoc.to_string(),
                                quote! { <#source as #origin>::#assoc },
                            );
                        }
                        for a in &sl.assoc_types {
                            let an = &a.name;
                            eq_map.insert(an.to_string(), quote! { <#source as #origin>::#an });
                        }
                    }
                } else {
                    return Err(syn::Error::new_spanned(
                        source,
                        "Functor 签名使用 `with ..S` 需要目标签名的元数据",
                    ));
                }
            }
        }
    }

    let cod_bound = build_grouped_sig_bound(cod, meta, &eq_map);

    let compose_impl = if quote!(#dom).to_string() == quote!(#cod).to_string() && wh.is_none() {
        quote! {
            impl<__F: #name, __G: #name> #name for #mlmod::Compose<__F, __G> {
                type Apply<#param: #dom> = __F::Apply<__G::Apply<#param>>;

                #[inline]
                fn apply<#param: #dom>(&self, s: #param) -> Self::Apply<#param> {
                    self.0.apply(self.1.apply(s))
                }
            }
        }
    } else {
        quote! {}
    };

    Ok(quote! {
        #(#attrs)*
        #vis trait #name: ::core::marker::Copy {
            type Apply<#param: #dom>: #cod_bound #wh;
            fn apply<#param: #dom>(&self, s: #param) -> Self::Apply<#param> #wh;
        }
        #compose_impl
    })
}

/// 将 `with type Repr = S::Repr` 中的右端 `S::Repr` 自动改写为 `<S as OriginSig>::ReprF`；
/// 若右端直接写了已有 Family 类型（如 `IdFamily` / `NeverFamily`），则原样保留。
pub fn rewrite_sharing_family_rhs(rhs: &Type, fam_assoc: &Ident, source_sig: &Path) -> TokenStream {
    if let Type::Path(tp) = rhs
        && tp.qself.is_none()
        && tp.path.segments.len() == 2
    {
        let mod_ident = &tp.path.segments[0].ident;
        let mem_ident = &tp.path.segments[1].ident;
        let fam_base = fam_assoc.to_string();
        let fam_base = fam_base.strip_suffix('F').unwrap_or(&fam_base);
        if mem_ident == fam_base || mem_ident == fam_assoc {
            return quote! { <#mod_ident as #source_sig>::#fam_assoc };
        }
    }
    quote! { #rhs }
}

/// 查找某关联类型（含 Family 的 `*F`）所属的起源 trait 路径。
pub fn find_origin_slice_path(meta: &SigMeta, assoc_ident: &Ident, target_path: &Path) -> Path {
    for slice in &meta.slices {
        if slice.families.iter().any(|f| f.assoc_name == *assoc_ident)
            || slice.assoc_types.iter().any(|a| a.name == *assoc_ident)
        {
            return resolve_slice_path(slice, target_path);
        }
    }
    target_path.clone()
}

/// 按起源 trait 分组生成带关联类型等式的合法 Rust trait bound（彻底规避 E0576）。
pub fn build_grouped_sig_bound(
    target_path: &Path,
    meta: Option<&SigMeta>,
    eq_map: &HashMap<String, TokenStream>,
) -> TokenStream {
    let Some(m) = meta else {
        if eq_map.is_empty() {
            return quote! { #target_path };
        }
        let eqs: Vec<TokenStream> = eq_map
            .iter()
            .map(|(k, v)| {
                let id = format_ident!("{}", k);
                quote! { #id = #v }
            })
            .collect();
        return quote! { #target_path<#(#eqs),*> };
    };

    if eq_map.is_empty() {
        return quote! { #target_path };
    }

    let mut parts: Vec<TokenStream> = Vec::new();
    let leaf_ident = target_path
        .segments
        .last()
        .map(|s| s.ident.to_string())
        .unwrap_or_default();
    let mut covered_leaf = false;

    for slice in &m.slices {
        let sp = resolve_slice_path(slice, target_path);
        let mut eqs = Vec::new();
        for f in &slice.families {
            let k = f.assoc_name.to_string();
            if let Some(v) = eq_map.get(&k) {
                let assoc = &f.assoc_name;
                eqs.push(quote! { #assoc = #v });
            }
        }
        for a in &slice.assoc_types {
            let k = a.name.to_string();
            if let Some(v) = eq_map.get(&k) {
                let an = &a.name;
                eqs.push(quote! { #an = #v });
            }
        }
        let is_leaf = slice
            .trait_path
            .segments
            .last()
            .is_some_and(|s| s.ident == leaf_ident);
        if !eqs.is_empty() {
            if is_leaf {
                covered_leaf = true;
            }
            parts.push(quote! { #sp<#(#eqs),*> });
        } else if is_leaf {
            covered_leaf = true;
            parts.push(quote! { #sp });
        }
    }
    if !covered_leaf {
        parts.push(quote! { #target_path });
    }
    quote! { #(#parts)+* }
}

fn sharing_to_tokens(sharing: &[SharingClause]) -> TokenStream {
    if sharing.is_empty() {
        return quote! {};
    }
    let items = sharing.iter().map(|c| match c {
        SharingClause::TypeEq { name, rhs } => quote! { type #name = #rhs },
        SharingClause::InheritAll { source } => quote! { ..#source },
    });
    quote! { with #(#items),* }
}

fn replace_self_in_where(wc: &mut WhereClause, to: Ident) {
    use syn::visit_mut::VisitMut;
    struct SelfReplacer(Ident);
    impl VisitMut for SelfReplacer {
        fn visit_ident_mut(&mut self, i: &mut Ident) {
            if i == "Self" {
                *i = self.0.clone();
            }
        }
    }
    SelfReplacer(to).visit_where_clause_mut(wc);
}

/// 跨块/跨 crate 继承主签名延迟合并：通过外部父签名回调逐个拉取 `@sig_meta`。
fn emit_deferred_primary_merge(
    ps: &PrimarySig,
    known_slices: Vec<TraitSliceMeta>,
    mut pending_supers: Vec<Path>,
) -> TokenStream {
    let mlmod = &ps.mlmod_path;
    let first = pending_supers.remove(0);
    let known_meta = SigMeta {
        sig_name: ps.name.clone(),
        mlmod_path: mlmod.clone(),
        is_copy: ps.is_copy,
        slices: known_slices,
    };
    let known_ts = known_meta.to_meta_tokens();
    let ps_ts = primary_sig_to_tokens(ps);
    quote! {
        #first!(
            #mlmod::__private::__mlmod_merge_sig;
            @primary {
                known: { #known_ts },
                pending: [ #(#pending_supers),* ],
                sig: { #ps_ts },
            }
        );
    }
}

fn primary_sig_to_tokens(ps: &PrimarySig) -> TokenStream {
    let attrs = &ps.attrs;
    let vis = &ps.vis;
    let name = &ps.name;
    let mlmod = &ps.mlmod_path;
    let non_copy = if ps.is_copy {
        quote! {}
    } else {
        quote! { #[non_copy] }
    };
    let no_functor = if ps.no_functor {
        quote! { #[no_functor] }
    } else {
        quote! {}
    };
    let generative = match &ps.generative {
        Some(list) if list.is_empty() => quote! { #[generative] },
        Some(list) => quote! { #[generative(#(#list),*)] },
        None => quote! {},
    };
    let sig_id = ps
        .sig_id
        .as_ref()
        .map(|s| quote! { #[sig_id = #s] })
        .unwrap_or_default();
    let supers = if ps.supers.is_empty() {
        quote! {}
    } else {
        let sups = &ps.supers;
        quote! { : #(#sups)+* }
    };
    let members = ps.members.iter().map(|m| match m {
        SigMember::AssocType {
            attrs,
            name,
            generics,
            bounds,
            where_clause,
        } => {
            let b = if bounds.is_empty() {
                quote! {}
            } else {
                quote! { : #bounds }
            };
            quote! { #(#attrs)* type #name #generics #b #where_clause; }
        }
        SigMember::Const {
            attrs,
            name,
            ty,
            default,
        } => {
            let d = default.as_ref().map(|e| quote! { = #e }).unwrap_or_default();
            quote! { #(#attrs)* const #name: #ty #d; }
        }
        SigMember::Method {
            attrs,
            name,
            generics,
            recv,
            self_token,
            args,
            ret,
            where_clause,
            default_body,
        } => {
            let r = match recv {
                RecvKind::ByVal => quote! { #self_token },
                RecvKind::ByRef => quote! { &#self_token },
            };
            let a = args.iter().map(|(an, at)| quote! { #an: #at });
            let b = match default_body {
                Some(blk) => quote! { #blk },
                None => quote! { ; },
            };
            quote! { #(#attrs)* fn #name #generics (#r #(, #a)*) #ret #where_clause #b }
        }
    });
    quote! {
        #(#attrs)*
        #non_copy
        #no_functor
        #generative
        #sig_id
        #[mlmod(crate = #mlmod)]
        #vis sig #name #supers {
            #(#members)*
        }
    }
}

/// 内部回调展开入口 `__mlmod_merge_sig!` 的解析与分发。
pub enum MergeSigInput {
    Primary {
        known: SigMeta,
        pending: Vec<Path>,
        ps: PrimarySig,
        parent_meta: SigMeta,
    },
    Alias {
        alias: AliasSig,
        parent_meta: SigMeta,
    },
    FunctorSig {
        fs: FunctorSig,
        parent_meta: SigMeta,
    },
}

impl Parse for MergeSigInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        input.parse::<Token![@]>()?;
        let tag: Ident = input.parse()?;
        let body;
        braced!(body in input);
        match tag.to_string().as_str() {
            "primary" => {
                let k: Ident = body.parse()?;
                if k != "known" {
                    return Err(syn::Error::new(k.span(), "期望 `known`"));
                }
                body.parse::<Token![:]>()?;
                let kb;
                braced!(kb in body);
                let known: SigMeta = kb.parse()?;
                body.parse::<Token![,]>()?;

                let p: Ident = body.parse()?;
                if p != "pending" {
                    return Err(syn::Error::new(p.span(), "期望 `pending`"));
                }
                body.parse::<Token![:]>()?;
                let pb;
                syn::bracketed!(pb in body);
                let mut pending = Vec::new();
                while !pb.is_empty() {
                    pending.push(pb.parse()?);
                    let _ = pb.parse::<Token![,]>();
                }
                body.parse::<Token![,]>()?;

                let s: Ident = body.parse()?;
                if s != "sig" {
                    return Err(syn::Error::new(s.span(), "期望 `sig`"));
                }
                body.parse::<Token![:]>()?;
                let sb;
                braced!(sb in body);
                let item: SigItem = sb.parse()?;
                let SigItem::Primary(ps) = item else {
                    return Err(syn::Error::new(s.span(), "期望主签名"));
                };
                let _ = body.parse::<Token![,]>();
                let parent_meta: SigMeta = input.parse()?;
                Ok(Self::Primary {
                    known,
                    pending,
                    ps,
                    parent_meta,
                })
            }
            "alias" => {
                let item: SigItem = body.parse()?;
                let SigItem::Alias(alias) = item else {
                    return Err(syn::Error::new(tag.span(), "期望别名签名"));
                };
                let parent_meta: SigMeta = input.parse()?;
                Ok(Self::Alias { alias, parent_meta })
            }
            "functor_sig" => {
                let item: SigItem = body.parse()?;
                let SigItem::Functor(fs) = item else {
                    return Err(syn::Error::new(tag.span(), "期望函子签名"));
                };
                let parent_meta: SigMeta = input.parse()?;
                Ok(Self::FunctorSig { fs, parent_meta })
            }
            other => Err(syn::Error::new(
                tag.span(),
                format!("未知的 __mlmod_merge_sig 标记: {other}"),
            )),
        }
    }
}

pub fn expand_merge_sig(inp: MergeSigInput) -> syn::Result<TokenStream> {
    match inp {
        MergeSigInput::Primary {
            mut known,
            pending,
            ps,
            mut parent_meta,
        } => {
            // 来自跨块回调的父切片一律标记为 external（避免用子签名路径误改写）
            for sl in &mut parent_meta.slices {
                sl.same_mod_as_leaf = false;
            }
            merge_slices_dedup(&mut known.slices, &parent_meta.slices);
            if pending.is_empty() {
                let (ts, _) = emit_primary_sig(&ps, known.slices)?;
                Ok(ts)
            } else {
                Ok(emit_deferred_primary_merge(&ps, known.slices, pending))
            }
        }
        MergeSigInput::Alias { alias, parent_meta } => emit_alias_with_meta(&alias, Some(&parent_meta)),
        MergeSigInput::FunctorSig { fs, parent_meta } => {
            emit_functor_sig_with_meta(&fs, Some(&parent_meta))
        }
    }
}
