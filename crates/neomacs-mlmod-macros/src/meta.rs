//! 签名元数据（跨模块/跨 crate 经同名隐藏回调宏透传的结构化描述）。
//!
//! 每个 `signature!` 为主签名生成同名隐藏宏，只将 [`SigMeta`] 以紧凑的
//! `@sig_meta { ... }` 语法原样转交给下游 proc-macro（`module!`、`sig!` 或跨块子签名），
//! 避免任何 `macro_rules!` TT muncher 逻辑。

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    Expr, GenericArgument, GenericParam, Generics, Ident, Path, PathArguments, ReturnType, Token,
    TraitBound, Type, TypeParamBound, WhereClause, braced, bracketed, parenthesized,
};

/// 标准 `Family` 协议的 arity 分类。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FamilyArity {
    /// `type F<T>;` -> `Family1`
    F1,
    /// `type F<'a, T: 'a>;` -> `FamilyLt1`
    FLt1,
    /// `type F<A, B>;` -> `Family2`
    F2,
    /// `type F<'a, A: 'a, B: 'a>;` -> `FamilyLt2`
    FLt2,
}

impl FamilyArity {
    /// 根据关联类型泛型参数自动判定标准 `Family` arity（无泛型参数返回 `None`）。
    pub fn from_generics(generics: &Generics) -> syn::Result<Option<Self>> {
        if generics.params.is_empty() {
            return Ok(None);
        }
        let mut lts = 0usize;
        let mut tys = 0usize;
        for param in &generics.params {
            match param {
                GenericParam::Lifetime(_) => lts += 1,
                GenericParam::Type(_) => tys += 1,
                GenericParam::Const(c) => {
                    return Err(syn::Error::new_spanned(
                        c,
                        "neomacs-mlmod Family 暂不支持 const 泛型参数",
                    ));
                }
            }
        }
        match (lts, tys) {
            (0, 1) => Ok(Some(Self::F1)),
            (1, 1) => Ok(Some(Self::FLt1)),
            (0, 2) => Ok(Some(Self::F2)),
            (1, 2) => Ok(Some(Self::FLt2)),
            _ => Err(syn::Error::new_spanned(
                generics,
                "neomacs-mlmod 仅支持 1~2 个类型参数（可选 1 个生命周期）的 Family 关联类型",
            )),
        }
    }

    /// 根据类型参数调用列表 `<...>` 判定 arity。
    pub fn from_args(args: &Punctuated<GenericArgument, Token![,]>) -> Option<Self> {
        let mut lts = 0usize;
        let mut tys = 0usize;
        for arg in args {
            match arg {
                GenericArgument::Lifetime(_) => lts += 1,
                GenericArgument::Type(_) => tys += 1,
                _ => return None,
            }
        }
        match (lts, tys) {
            (0, 1) => Some(Self::F1),
            (1, 1) => Some(Self::FLt1),
            (0, 2) => Some(Self::F2),
            (1, 2) => Some(Self::FLt2),
            _ => None,
        }
    }

    pub fn has_lifetime(self) -> bool {
        matches!(self, Self::FLt1 | Self::FLt2)
    }

    pub fn trait_ident(self) -> Ident {
        match self {
            Self::F1 => format_ident!("Family1"),
            Self::FLt1 => format_ident!("FamilyLt1"),
            Self::F2 => format_ident!("Family2"),
            Self::FLt2 => format_ident!("FamilyLt2"),
        }
    }

    pub fn fresh_family_ident(self) -> Ident {
        match self {
            Self::F1 => format_ident!("FreshFamily1"),
            Self::FLt1 => format_ident!("FreshFamily"),
            Self::F2 => format_ident!("FreshFamily2"),
            Self::FLt2 => format_ident!("FreshFamilyLt2"),
        }
    }

    pub fn tag_ident(self) -> Ident {
        match self {
            Self::F1 => format_ident!("F1"),
            Self::FLt1 => format_ident!("FLt1"),
            Self::F2 => format_ident!("F2"),
            Self::FLt2 => format_ident!("FLt2"),
        }
    }

    pub fn from_tag(ident: &Ident) -> syn::Result<Self> {
        match ident.to_string().as_str() {
            "F1" => Ok(Self::F1),
            "FLt1" => Ok(Self::FLt1),
            "F2" => Ok(Self::F2),
            "FLt2" => Ok(Self::FLt2),
            other => Err(syn::Error::new(
                ident.span(),
                format!("未知的 FamilyArity 标记: {other}"),
            )),
        }
    }
}

/// 关联类型名自动派生 Family 关联类型名：`Repr` -> `ReprF`。
pub fn family_assoc_ident(name: &Ident) -> Ident {
    format_ident!("{}F", name)
}

/// 签名中的一个 `Family` 条目。
#[derive(Clone)]
pub struct FamilyEntry {
    /// 表面名称（如 `Repr` / `Pending`）。
    pub name: Ident,
    /// 底层 trait 上的关联类型名（如 `ReprF` / `PendingF`）。
    pub assoc_name: Ident,
    /// 参数形态。
    pub arity: FamilyArity,
}

/// 签名中的一个普通关联类型条目。
#[derive(Clone)]
pub struct AssocTypeEntry {
    pub name: Ident,
    pub bounds: Punctuated<TypeParamBound, Token![+]>,
}

/// 签名中的一个关联常量条目。
#[derive(Clone)]
pub struct ConstEntry {
    pub name: Ident,
    pub ty: Type,
    pub has_default: bool,
}

/// 方法接收者形态。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecvKind {
    /// `self`
    ByVal,
    /// `&self`
    ByRef,
}

/// 方法参数（去掉接收者后的具名参数）。
#[derive(Clone)]
pub struct MethodArgMeta {
    pub name: Ident,
    pub ty: Type,
}

/// 签名中的一个方法元数据。
#[derive(Clone)]
pub struct MethodMeta {
    pub name: Ident,
    pub generics: Generics,
    pub recv: RecvKind,
    pub args: Vec<MethodArgMeta>,
    pub ret: ReturnType,
    pub where_clause: Option<WhereClause>,
    pub has_default: bool,
}

/// 按起源 trait 分组的一个 trait 切片（便于 `module!` 自动拆分生成多个 `impl` 块）。
#[derive(Clone)]
pub struct TraitSliceMeta {
    /// 起源 trait 路径（同块祖先用相对名；跨块继承用原路径）。
    pub trait_path: Path,
    /// 是否与最末级签名同模块定义（允许沿用调用方的前缀路径）。
    pub same_mod_as_leaf: bool,
    pub families: Vec<FamilyEntry>,
    pub assoc_types: Vec<AssocTypeEntry>,
    pub consts: Vec<ConstEntry>,
    pub methods: Vec<MethodMeta>,
}

/// 合并完所有超签名后的完整签名元数据。
#[derive(Clone)]
pub struct SigMeta {
    pub sig_name: Ident,
    pub mlmod_path: Path,
    pub is_copy: bool,
    /// 从最顶层祖先到当前签名的有序切片列表（保证不重复）。
    pub slices: Vec<TraitSliceMeta>,
}

impl SigMeta {
    /// 扁平遍历所有 Family。
    pub fn all_families(&self) -> Vec<&FamilyEntry> {
        self.slices.iter().flat_map(|s| s.families.iter()).collect()
    }

    /// 扁平遍历所有普通关联类型。
    pub fn all_assoc_types(&self) -> Vec<&AssocTypeEntry> {
        self.slices
            .iter()
            .flat_map(|s| s.assoc_types.iter())
            .collect()
    }

    /// 按表面名或 `assoc_name` 查找 Family。
    pub fn find_family(&self, ident: &Ident) -> Option<&FamilyEntry> {
        self.slices
            .iter()
            .flat_map(|s| s.families.iter())
            .find(|f| f.name == *ident || f.assoc_name == *ident)
    }

    /// 按表面名查找普通关联类型。
    pub fn find_assoc_type(&self, ident: &Ident) -> Option<&AssocTypeEntry> {
        self.slices
            .iter()
            .flat_map(|s| s.assoc_types.iter())
            .find(|a| a.name == *ident)
    }

    /// 序列化为 `@sig_meta { ... }` TokenStream。
    pub fn to_meta_tokens(&self) -> TokenStream {
        let sig_name = &self.sig_name;
        let mlmod_path = &self.mlmod_path;
        let copy_flag = if self.is_copy {
            format_ident!("copy")
        } else {
            format_ident!("non_copy")
        };
        let slices_ts = self.slices.iter().map(|slice| {
            let trait_path = &slice.trait_path;
            let scope_flag = if slice.same_mod_as_leaf {
                format_ident!("same_mod")
            } else {
                format_ident!("external")
            };
            let fams = slice.families.iter().map(|f| {
                let name = &f.name;
                let assoc = &f.assoc_name;
                let tag = f.arity.tag_ident();
                quote! { #name => #assoc : #tag }
            });
            let assoc_tys = slice.assoc_types.iter().map(|a| {
                let name = &a.name;
                let bounds = &a.bounds;
                quote! { #name : [ #bounds ] }
            });
            let consts = slice.consts.iter().map(|c| {
                let name = &c.name;
                let ty = &c.ty;
                let def_flag = if c.has_default {
                    format_ident!("default")
                } else {
                    format_ident!("required")
                };
                quote! { #def_flag #name : #ty }
            });
            let methods = slice.methods.iter().map(|m| {
                let name = &m.name;
                let generics = &m.generics;
                let recv = match m.recv {
                    RecvKind::ByVal => quote! { self },
                    RecvKind::ByRef => quote! { &self },
                };
                let args = m.args.iter().map(|a| {
                    let an = &a.name;
                    let at = &a.ty;
                    quote! { #an : #at }
                });
                let ret = &m.ret;
                let wh = &m.where_clause;
                let def_flag = if m.has_default {
                    format_ident!("default")
                } else {
                    format_ident!("required")
                };
                quote! {
                    #def_flag fn #name #generics ( #recv #(, #args)* ) #ret #wh ;
                }
            });
            quote! {
                {
                    path: #trait_path,
                    scope: #scope_flag,
                    families: [ #(#fams),* ],
                    assoc_types: [ #(#assoc_tys),* ],
                    consts: [ #(#consts),* ],
                    methods: [ #(#methods)* ],
                }
            }
        });
        quote! {
            @sig_meta {
                sig_name: #sig_name,
                mlmod_path: #mlmod_path,
                copy: #copy_flag,
                slices: [ #(#slices_ts),* ],
            }
        }
    }
}

/// 解析 `@sig_meta { ... }` 块。
impl Parse for SigMeta {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        input.parse::<Token![@]>()?;
        let tag: Ident = input.parse()?;
        if tag != "sig_meta" {
            return Err(syn::Error::new(tag.span(), "期望 `@sig_meta`"));
        }
        let content;
        braced!(content in input);

        // sig_name: Ident,
        expect_kw(&content, "sig_name")?;
        content.parse::<Token![:]>()?;
        let sig_name: Ident = content.parse()?;
        content.parse::<Token![,]>()?;

        // mlmod_path: Path,
        expect_kw(&content, "mlmod_path")?;
        content.parse::<Token![:]>()?;
        let mlmod_path: Path = content.parse()?;
        content.parse::<Token![,]>()?;

        // copy: copy | non_copy,
        expect_kw(&content, "copy")?;
        content.parse::<Token![:]>()?;
        let copy_ident: Ident = content.parse()?;
        let is_copy = copy_ident == "copy";
        content.parse::<Token![,]>()?;

        // slices: [ ... ],
        expect_kw(&content, "slices")?;
        content.parse::<Token![:]>()?;
        let slices_buf;
        bracketed!(slices_buf in content);
        let mut slices = Vec::new();
        while !slices_buf.is_empty() {
            slices.push(parse_trait_slice(&slices_buf)?);
            let _ = slices_buf.parse::<Token![,]>();
        }
        let _ = content.parse::<Token![,]>();

        Ok(Self {
            sig_name,
            mlmod_path,
            is_copy,
            slices,
        })
    }
}

fn expect_kw(input: ParseStream, kw: &str) -> syn::Result<()> {
    let ident: Ident = input.parse()?;
    if ident != kw {
        return Err(syn::Error::new(ident.span(), format!("期望关键字 `{kw}`")));
    }
    Ok(())
}

fn parse_trait_slice(input: ParseStream) -> syn::Result<TraitSliceMeta> {
    let body;
    braced!(body in input);

    expect_kw(&body, "path")?;
    body.parse::<Token![:]>()?;
    let trait_path: Path = body.parse()?;
    body.parse::<Token![,]>()?;

    expect_kw(&body, "scope")?;
    body.parse::<Token![:]>()?;
    let scope_ident: Ident = body.parse()?;
    let same_mod_as_leaf = scope_ident == "same_mod";
    body.parse::<Token![,]>()?;

    // families: [ name => assoc : tag, ... ],
    expect_kw(&body, "families")?;
    body.parse::<Token![:]>()?;
    let fam_buf;
    bracketed!(fam_buf in body);
    let mut families = Vec::new();
    while !fam_buf.is_empty() {
        let name: Ident = fam_buf.parse()?;
        fam_buf.parse::<Token![=>]>()?;
        let assoc_name: Ident = fam_buf.parse()?;
        fam_buf.parse::<Token![:]>()?;
        let tag: Ident = fam_buf.parse()?;
        let arity = FamilyArity::from_tag(&tag)?;
        families.push(FamilyEntry {
            name,
            assoc_name,
            arity,
        });
        let _ = fam_buf.parse::<Token![,]>();
    }
    body.parse::<Token![,]>()?;

    // assoc_types: [ name : [ bounds ], ... ],
    expect_kw(&body, "assoc_types")?;
    body.parse::<Token![:]>()?;
    let at_buf;
    bracketed!(at_buf in body);
    let mut assoc_types = Vec::new();
    while !at_buf.is_empty() {
        let name: Ident = at_buf.parse()?;
        at_buf.parse::<Token![:]>()?;
        let b_buf;
        bracketed!(b_buf in at_buf);
        let bounds = Punctuated::<TypeParamBound, Token![+]>::parse_terminated(&b_buf)?;
        assoc_types.push(AssocTypeEntry { name, bounds });
        let _ = at_buf.parse::<Token![,]>();
    }
    body.parse::<Token![,]>()?;

    // consts: [ required/default name : ty, ... ],
    expect_kw(&body, "consts")?;
    body.parse::<Token![:]>()?;
    let c_buf;
    bracketed!(c_buf in body);
    let mut consts = Vec::new();
    while !c_buf.is_empty() {
        let flag: Ident = c_buf.parse()?;
        let has_default = flag == "default";
        let name: Ident = c_buf.parse()?;
        c_buf.parse::<Token![:]>()?;
        let ty: Type = c_buf.parse()?;
        consts.push(ConstEntry {
            name,
            ty,
            has_default,
        });
        let _ = c_buf.parse::<Token![,]>();
    }
    body.parse::<Token![,]>()?;

    // methods: [ required/default fn name<...>(recv, args...) -> ret where ...; ... ],
    expect_kw(&body, "methods")?;
    body.parse::<Token![:]>()?;
    let m_buf;
    bracketed!(m_buf in body);
    let mut methods = Vec::new();
    while !m_buf.is_empty() {
        let flag: Ident = m_buf.parse()?;
        let has_default = flag == "default";
        m_buf.parse::<Token![fn]>()?;
        let name: Ident = m_buf.parse()?;
        let generics: Generics = m_buf.parse()?;
        let args_buf;
        parenthesized!(args_buf in m_buf);
        let recv = if args_buf.peek(Token![&]) {
            args_buf.parse::<Token![&]>()?;
            args_buf.parse::<Token![self]>()?;
            RecvKind::ByRef
        } else {
            args_buf.parse::<Token![self]>()?;
            RecvKind::ByVal
        };
        let mut args = Vec::new();
        while !args_buf.is_empty() {
            args_buf.parse::<Token![,]>()?;
            if args_buf.is_empty() {
                break;
            }
            let an: Ident = args_buf.parse()?;
            args_buf.parse::<Token![:]>()?;
            let at: Type = args_buf.parse()?;
            args.push(MethodArgMeta { name: an, ty: at });
        }
        let ret: ReturnType = m_buf.parse()?;
        let where_clause: Option<WhereClause> = if m_buf.peek(Token![where]) {
            Some(m_buf.parse()?)
        } else {
            None
        };
        m_buf.parse::<Token![;]>()?;
        methods.push(MethodMeta {
            name,
            generics,
            recv,
            args,
            ret,
            where_clause,
            has_default,
        });
    }
    let _ = body.parse::<Token![,]>();

    Ok(TraitSliceMeta {
        trait_path,
        same_mod_as_leaf,
        families,
        assoc_types,
        consts,
        methods,
    })
}

/// 根据消费者调用的目标路径 `target_path`（如 `foo::bar::ReflectAlgebra`），
/// 解析同一模块下祖先切片的实际路径（如 `foo::bar::CoreAlgebra`）。
pub fn resolve_slice_path(slice: &TraitSliceMeta, target_path: &Path) -> Path {
    if !slice.same_mod_as_leaf {
        return slice.trait_path.clone();
    }
    if target_path.segments.len() <= 1 {
        return slice.trait_path.clone();
    }
    let mut resolved = target_path.clone();
    if let (Some(last_dst), Some(last_src)) = (
        resolved.segments.last_mut(),
        slice.trait_path.segments.last(),
    ) {
        last_dst.ident = last_src.ident.clone();
        last_dst.arguments = PathArguments::None;
    }
    resolved
}

/// 辅助：将类型路径中的 `Self::Fam<args>` 或 `Param::Fam<args>` 降糖为 `<Target::FamF as Family*>::Apply<args>`，
/// 同时记录用到的带生命周期 Family（供自动补齐 `where Self: 'a, Self::ReprF: 'a`）。
pub fn desugar_family_in_type(
    ty: &mut Type,
    mlmod_path: &Path,
    target_ident: &str,
    families: &[FamilyEntry],
    used_lt_fams: &mut Vec<(syn::Lifetime, Ident)>,
) {
    use syn::visit_mut::VisitMut;

    struct Rewriter<'a> {
        mlmod_path: &'a Path,
        target_ident: &'a str,
        families: &'a [FamilyEntry],
        used_lt_fams: &'a mut Vec<(syn::Lifetime, Ident)>,
    }

    impl<'a> Rewriter<'a> {
        fn find_family(&self, ident: &Ident) -> Option<&FamilyEntry> {
            self.families.iter().find(|f| f.name == *ident)
        }

        fn find_family_by_assoc(&self, ident: &Ident) -> Option<&FamilyEntry> {
            self.families.iter().find(|f| f.assoc_name == *ident)
        }

        fn record_lt(&mut self, lt: syn::Lifetime, assoc: Ident) {
            if !self
                .used_lt_fams
                .iter()
                .any(|(l, a)| l.ident == lt.ident && *a == assoc)
            {
                self.used_lt_fams.push((lt, assoc));
            }
        }
    }

    impl<'a> VisitMut for Rewriter<'a> {
        fn visit_type_mut(&mut self, ty: &mut Type) {
            // 先递归内部子类型
            syn::visit_mut::visit_type_mut(self, ty);

            // 检查是否形如 `Expr<'a, Self::ReprF, T>`（显式使用 ReprF + 生命周期）
            if let Type::Path(tp) = ty
                && tp.qself.is_none()
                && let Some(last) = tp.path.segments.last()
                && let PathArguments::AngleBracketed(ab) = &last.arguments
            {
                let mut first_lt: Option<syn::Lifetime> = None;
                let mut fams_in_args: Vec<Ident> = Vec::new();
                for arg in &ab.args {
                    match arg {
                        GenericArgument::Lifetime(lt) if first_lt.is_none() => {
                            first_lt = Some(lt.clone());
                        }
                        GenericArgument::Type(Type::Path(inner_tp))
                            if inner_tp.qself.is_none()
                                && inner_tp.path.segments.len() == 2
                                && inner_tp.path.segments[0].ident == self.target_ident =>
                        {
                            let assoc = &inner_tp.path.segments[1].ident;
                            if let Some(fe) = self.find_family_by_assoc(assoc)
                                && fe.arity.has_lifetime()
                            {
                                fams_in_args.push(fe.assoc_name.clone());
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(lt) = first_lt {
                    for assoc in fams_in_args {
                        self.record_lt(lt.clone(), assoc);
                    }
                }
            }

            // 检查是否形如 `Self::Repr<'a, T>` / `S::Pending<T>`
            if let Type::Path(tp) = ty
                && tp.qself.is_none()
                && tp.path.segments.len() == 2
                && tp.path.segments[0].ident == self.target_ident
            {
                let seg1 = &tp.path.segments[1];
                if let Some((assoc_id, arity)) = self
                    .find_family(&seg1.ident)
                    .map(|fe| (fe.assoc_name.clone(), fe.arity))
                    && let PathArguments::AngleBracketed(ab) = &seg1.arguments
                {
                    if arity.has_lifetime()
                        && let Some(GenericArgument::Lifetime(lt)) = ab.args.first()
                    {
                        self.record_lt(lt.clone(), assoc_id.clone());
                    }
                    let target_id = format_ident!("{}", self.target_ident);
                    let fam_trait = arity.trait_ident();
                    let mlmod = self.mlmod_path;
                    let args = &ab.args;
                    let new_ty: Type = syn::parse_quote! {
                        <#target_id::#assoc_id as #mlmod::#fam_trait>::Apply<#args>
                    };
                    *ty = new_ty;
                }
            }
        }

        fn visit_trait_bound_mut(&mut self, bound: &mut TraitBound) {
            syn::visit_mut::visit_trait_bound_mut(self, bound);
        }

        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            syn::visit_mut::visit_expr_mut(self, expr);
        }
    }

    let mut rewriter = Rewriter {
        mlmod_path,
        target_ident,
        families,
        used_lt_fams,
    };
    rewriter.visit_type_mut(ty);
}
