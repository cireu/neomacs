//! `signature!`、`module!`、`sig!`、`mdl!` 四个宏的表面语法 AST 与解析器。

use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    Attribute, Block, Expr, GenericArgument, Generics, Ident, Path, ReturnType, Token, Type,
    TypeParamBound, Visibility, WhereClause, braced, parenthesized,
};

use crate::meta::RecvKind;

pub mod kw {
    syn::custom_keyword!(sig);
    syn::custom_keyword!(module);
    syn::custom_keyword!(functor);
    syn::custom_keyword!(with);
    syn::custom_keyword!(include);
    syn::custom_keyword!(defaults);
    syn::custom_keyword!(endo);
    syn::custom_keyword!(no_fn);
}

/// 公共解析：`#[mlmod(crate = path)]` 属性提取，未指定时默认 `::neomacs_mlmod`。
pub fn extract_mlmod_path(attrs: &mut Vec<Attribute>) -> syn::Result<Path> {
    let mut found: Option<Path> = None;
    let mut keep = Vec::with_capacity(attrs.len());
    for attr in attrs.drain(..) {
        if attr.path().is_ident("mlmod") {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("crate") {
                    meta.input.parse::<Token![=]>()?;
                    found = Some(meta.input.parse()?);
                    Ok(())
                } else {
                    Err(meta.error("未知的 #[mlmod(...)] 参数，仅支持 `crate = <path>`"))
                }
            })?;
        } else {
            keep.push(attr);
        }
    }
    *attrs = keep;
    Ok(found.unwrap_or_else(|| syn::parse_quote!(::neomacs_mlmod)))
}

/// 从属性中提取 `#[generative]`（返回 `Some(vec![])` 表示全部 Family）或 `#[generative(Repr, ...)]`。
pub fn take_generative_attr(attrs: &mut Vec<Attribute>) -> syn::Result<Option<Vec<Ident>>> {
    let mut found: Option<Vec<Ident>> = None;
    let mut keep = Vec::with_capacity(attrs.len());
    for attr in attrs.drain(..) {
        if attr.path().is_ident("generative") {
            match &attr.meta {
                syn::Meta::Path(_) => {
                    found = Some(Vec::new());
                }
                syn::Meta::List(list) => {
                    let idents = list.parse_args_with(
                        Punctuated::<Ident, Token![,]>::parse_terminated,
                    )?;
                    found = Some(idents.into_iter().collect());
                }
                _ => {
                    return Err(syn::Error::new_spanned(
                        attr,
                        "期望 `#[generative]` 或 `#[generative(Repr, ...)]`",
                    ));
                }
            }
        } else {
            keep.push(attr);
        }
    }
    *attrs = keep;
    Ok(found)
}

/// 从属性中提取布尔标志属性（如 `#[non_copy]` / `#[no_functor]`）。
pub fn take_flag_attr(attrs: &mut Vec<Attribute>, name: &str) -> bool {
    let mut found = false;
    attrs.retain(|a| {
        if a.path().is_ident(name) {
            found = true;
            false
        } else {
            true
        }
    });
    found
}

/// 从属性中提取 `#[sig_id = "..."]`。
pub fn take_str_attr(attrs: &mut Vec<Attribute>, name: &str) -> syn::Result<Option<String>> {
    let mut found = None;
    let mut keep = Vec::with_capacity(attrs.len());
    for attr in attrs.drain(..) {
        if attr.path().is_ident(name) {
            let nv = attr.meta.require_name_value()?;
            if let Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(s),
                ..
            }) = &nv.value
            {
                found = Some(s.value());
            } else {
                return Err(syn::Error::new_spanned(&nv.value, "期望字符串字面量"));
            }
        } else {
            keep.push(attr);
        }
    }
    *attrs = keep;
    Ok(found)
}

// ============================================================================
// 1. `signature! { ... }` AST
// ============================================================================

/// 顶层 `signature! { ... }` 支持一次定义多个签名。
pub struct SignatureBlock {
    pub items: Vec<SigItem>,
}

impl Parse for SignatureBlock {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut items = Vec::new();
        while !input.is_empty() {
            items.push(input.parse()?);
        }
        Ok(Self { items })
    }
}

pub enum SigItem {
    /// 主签名：`pub sig Sym : Super1 + Super2 { ... }`
    Primary(PrimarySig),
    /// 别名/受限域签名：`pub sig Alias = Base with ... where ...;`
    Alias(AliasSig),
    /// 跨签名/定制共享高阶函子签名：`pub sig F = functor (S: Dom) -> Cod with ... where ...;`
    Functor(FunctorSig),
}

impl Parse for SigItem {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut attrs = input.call(Attribute::parse_outer)?;
        let vis: Visibility = input.parse()?;
        input.parse::<kw::sig>()?;
        let name: Ident = input.parse()?;

        if input.peek(Token![=]) {
            input.parse::<Token![=]>()?;
            if input.peek(kw::functor) {
                input.parse::<kw::functor>()?;
                let param_buf;
                parenthesized!(param_buf in input);
                let param_ident: Ident = param_buf.parse()?;
                param_buf.parse::<Token![:]>()?;
                let dom: Path = param_buf.parse()?;
                input.parse::<Token![->]>()?;
                let cod: Path = input.parse()?;
                let sharing = parse_optional_sharing(input)?;
                let where_clause = if input.peek(Token![where]) {
                    Some(input.parse()?)
                } else {
                    None
                };
                input.parse::<Token![;]>()?;
                let mlmod_path = extract_mlmod_path(&mut attrs)?;
                Ok(Self::Functor(FunctorSig {
                    attrs,
                    vis,
                    name,
                    mlmod_path,
                    param_ident,
                    dom,
                    cod,
                    sharing,
                    where_clause,
                }))
            } else {
                let base: Path = input.parse()?;
                let sharing = parse_optional_sharing(input)?;
                let where_clause = if input.peek(Token![where]) {
                    Some(input.parse()?)
                } else {
                    None
                };
                input.parse::<Token![;]>()?;
                let mlmod_path = extract_mlmod_path(&mut attrs)?;
                let is_copy = !take_flag_attr(&mut attrs, "non_copy");
                Ok(Self::Alias(AliasSig {
                    attrs,
                    vis,
                    name,
                    mlmod_path,
                    is_copy,
                    base,
                    sharing,
                    where_clause,
                }))
            }
        } else {
            let mut supers = Vec::new();
            if input.peek(Token![:]) {
                input.parse::<Token![:]>()?;
                loop {
                    supers.push(input.parse::<Path>()?);
                    if input.peek(Token![+]) {
                        input.parse::<Token![+]>()?;
                    } else {
                        break;
                    }
                }
            }
            let body_buf;
            braced!(body_buf in input);
            let mut members = Vec::new();
            while !body_buf.is_empty() {
                members.push(body_buf.parse()?);
            }
            let mlmod_path = extract_mlmod_path(&mut attrs)?;
            let is_copy = !take_flag_attr(&mut attrs, "non_copy");
            let no_functor = take_flag_attr(&mut attrs, "no_functor");
            let generative = take_generative_attr(&mut attrs)?;
            let sig_id = take_str_attr(&mut attrs, "sig_id")?;
            Ok(Self::Primary(PrimarySig {
                attrs,
                vis,
                name,
                mlmod_path,
                is_copy,
                no_functor,
                generative,
                sig_id,
                supers,
                members,
            }))
        }
    }
}

pub struct PrimarySig {
    pub attrs: Vec<Attribute>,
    pub vis: Visibility,
    pub name: Ident,
    pub mlmod_path: Path,
    pub is_copy: bool,
    pub no_functor: bool,
    pub generative: Option<Vec<Ident>>,
    pub sig_id: Option<String>,
    pub supers: Vec<Path>,
    pub members: Vec<SigMember>,
}

pub struct AliasSig {
    pub attrs: Vec<Attribute>,
    pub vis: Visibility,
    pub name: Ident,
    pub mlmod_path: Path,
    pub is_copy: bool,
    pub base: Path,
    pub sharing: Vec<SharingClause>,
    pub where_clause: Option<WhereClause>,
}

pub struct FunctorSig {
    pub attrs: Vec<Attribute>,
    pub vis: Visibility,
    pub name: Ident,
    pub mlmod_path: Path,
    pub param_ident: Ident,
    pub dom: Path,
    pub cod: Path,
    pub sharing: Vec<SharingClause>,
    pub where_clause: Option<WhereClause>,
}

pub enum SigMember {
    AssocType {
        attrs: Vec<Attribute>,
        name: Ident,
        generics: Generics,
        bounds: Punctuated<TypeParamBound, Token![+]>,
        where_clause: Option<WhereClause>,
    },
    Const {
        attrs: Vec<Attribute>,
        name: Ident,
        ty: Type,
        default: Option<Expr>,
    },
    Method {
        attrs: Vec<Attribute>,
        name: Ident,
        generics: Generics,
        recv: RecvKind,
        self_token: Token![self],
        args: Vec<(Ident, Type)>,
        ret: ReturnType,
        where_clause: Option<WhereClause>,
        default_body: Option<Block>,
    },
}

impl Parse for SigMember {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let attrs = input.call(Attribute::parse_outer)?;
        if input.peek(Token![type]) {
            input.parse::<Token![type]>()?;
            let name: Ident = input.parse()?;
            let generics: Generics = input.parse()?;
            let mut bounds = Punctuated::new();
            if input.peek(Token![:]) {
                input.parse::<Token![:]>()?;
                loop {
                    if input.peek(Token![;]) || input.peek(Token![where]) {
                        break;
                    }
                    bounds.push_value(input.parse()?);
                    if input.peek(Token![+]) {
                        bounds.push_punct(input.parse()?);
                    } else {
                        break;
                    }
                }
            }
            let where_clause = if input.peek(Token![where]) {
                Some(input.parse()?)
            } else {
                None
            };
            input.parse::<Token![;]>()?;
            Ok(Self::AssocType {
                attrs,
                name,
                generics,
                bounds,
                where_clause,
            })
        } else if input.peek(Token![const]) {
            input.parse::<Token![const]>()?;
            let name: Ident = input.parse()?;
            input.parse::<Token![:]>()?;
            let ty: Type = input.parse()?;
            let default = if input.peek(Token![=]) {
                input.parse::<Token![=]>()?;
                Some(input.parse()?)
            } else {
                None
            };
            input.parse::<Token![;]>()?;
            Ok(Self::Const {
                attrs,
                name,
                ty,
                default,
            })
        } else if input.peek(Token![fn]) {
            input.parse::<Token![fn]>()?;
            let name: Ident = input.parse()?;
            let generics: Generics = input.parse()?;
            let args_buf;
            parenthesized!(args_buf in input);
            let (recv, self_token) = if args_buf.peek(Token![&]) {
                args_buf.parse::<Token![&]>()?;
                let st = args_buf.parse::<Token![self]>()?;
                (RecvKind::ByRef, st)
            } else if args_buf.peek(Token![self]) {
                let st = args_buf.parse::<Token![self]>()?;
                (RecvKind::ByVal, st)
            } else {
                return Err(args_buf.error("签名方法必须以 `self` 或 `&self` 作为接收者"));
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
                args.push((an, at));
            }
            let ret: ReturnType = input.parse()?;
            let where_clause = if input.peek(Token![where]) {
                Some(input.parse()?)
            } else {
                None
            };
            let default_body = if input.peek(Token![;]) {
                input.parse::<Token![;]>()?;
                None
            } else {
                Some(input.parse()?)
            };
            Ok(Self::Method {
                attrs,
                name,
                generics,
                recv,
                self_token,
                args,
                ret,
                where_clause,
                default_body,
            })
        } else {
            Err(input.error("签名内仅支持 `type`、`const` 或 `fn` 声明"))
        }
    }
}

/// Sharing constraint 子句：`type Repr = S::Repr` / `type Error = MyErr` / `..S`。
#[derive(Clone)]
pub enum SharingClause {
    /// `type Name = Rhs`
    TypeEq { name: Ident, rhs: Type },
    /// `..SourceMod`（保留目标模块的全部 Family 与关联类型）
    InheritAll { source: Ident },
}

pub fn parse_optional_sharing(input: ParseStream) -> syn::Result<Vec<SharingClause>> {
    let mut out = Vec::new();
    if !input.peek(kw::with) {
        return Ok(out);
    }
    input.parse::<kw::with>()?;
    loop {
        if input.peek(Token![..]) {
            input.parse::<Token![..]>()?;
            let source: Ident = input.parse()?;
            out.push(SharingClause::InheritAll { source });
        } else if input.peek(Token![type]) {
            input.parse::<Token![type]>()?;
            let name: Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            let rhs: Type = parse_sharing_rhs_type(input)?;
            out.push(SharingClause::TypeEq { name, rhs });
        } else {
            return Err(input.error("`with` 后期望 `type <Name> = <Type>` 或 `..<ModParam>`"));
        }
        if input.peek(Token![,]) {
            input.parse::<Token![,]>()?;
        } else {
            break;
        }
    }
    Ok(out)
}

/// 解析 `with type Name = <Type>` 右端类型，避免 `syn::Type::parse` 贪婪吞掉尾随的 `+ use<...>` / `+ 'a`。
fn parse_sharing_rhs_type(input: ParseStream) -> syn::Result<Type> {
    if input.peek(Token![&]) {
        Ok(Type::Reference(input.parse()?))
    } else if input.peek(syn::token::Paren) {
        Ok(Type::Tuple(input.parse()?))
    } else if input.peek(syn::token::Bracket) {
        let content;
        syn::bracketed!(content in input);
        let elem: Type = content.parse()?;
        if content.peek(Token![;]) {
            let semi_token = content.parse()?;
            let len = content.parse()?;
            Ok(Type::Array(syn::TypeArray {
                bracket_token: Default::default(),
                elem: Box::new(elem),
                semi_token,
                len,
            }))
        } else {
            Ok(Type::Slice(syn::TypeSlice {
                bracket_token: Default::default(),
                elem: Box::new(elem),
            }))
        }
    } else if input.peek(Token![!]) {
        Ok(Type::Never(input.parse()?))
    } else if input.peek(Token![*]) {
        Ok(Type::Ptr(input.parse()?))
    } else {
        Ok(Type::Path(input.parse()?))
    }
}

// ============================================================================
// 2. `module! { ... }` AST
// ============================================================================

/// 顶层 `module! { ... }` 支持一次定义多个 ZST 模块或函子。
pub struct ModuleBlock {
    pub items: Vec<ModuleDef>,
}

impl Parse for ModuleBlock {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut items = Vec::new();
        while !input.is_empty() {
            items.push(input.parse()?);
        }
        Ok(Self { items })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ascription {
    /// `:` 透明暴露
    Transparent,
    /// `:>` 密封（结合 `with` 为部分密封，无 `with` 为全密封）
    Opaque,
}

pub struct FunctorParam {
    pub field: Ident,
    pub ty_param: Ident,
    pub sig_path: Path,
}

pub struct IncludeSpec {
    pub field: Ident,
    pub with_defaults: bool,
}

pub enum ModuleMember {
    Include(IncludeSpec),
    TypeDef {
        attrs: Vec<Attribute>,
        name: Ident,
        generics: Generics,
        ty: Type,
    },
    ConstDef {
        attrs: Vec<Attribute>,
        name: Ident,
        ty: Type,
        value: Expr,
    },
    MethodDef {
        attrs: Vec<Attribute>,
        name: Ident,
        generics: Generics,
        recv: RecvKind,
        self_token: Token![self],
        args: Vec<(Ident, Type)>,
        ret: ReturnType,
        where_clause: Option<WhereClause>,
        body: Block,
    },
}

pub struct ModuleDef {
    pub attrs: Vec<Attribute>,
    pub vis: Visibility,
    pub name: Ident,
    pub mlmod_path: Path,
    pub generics: Generics,
    pub params: Vec<FunctorParam>,
    pub witness_name: Option<Ident>,
    pub fn_name: Option<Ident>,
    pub no_fn: bool,
    pub ascription: Ascription,
    pub target_sig: Path,
    pub sharing: Vec<SharingClause>,
    pub where_clause: Option<WhereClause>,
    pub members: Vec<ModuleMember>,
}

impl Parse for ModuleDef {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut attrs = input.call(Attribute::parse_outer)?;
        let vis: Visibility = input.parse()?;
        input.parse::<kw::module>()?;
        let name: Ident = input.parse()?;
        let generics: Generics = input.parse()?;

        let mut params = Vec::new();
        if input.peek(syn::token::Paren) {
            let p_buf;
            parenthesized!(p_buf in input);
            while !p_buf.is_empty() {
                let field: Ident = p_buf.parse()?;
                p_buf.parse::<Token![:]>()?;
                let ty_param: Ident = p_buf.parse()?;
                p_buf.parse::<Token![:]>()?;
                let sig_path: Path = p_buf.parse()?;
                params.push(FunctorParam {
                    field,
                    ty_param,
                    sig_path,
                });
                if p_buf.peek(Token![,]) {
                    p_buf.parse::<Token![,]>()?;
                } else {
                    break;
                }
            }
        }

        let mut witness_name = None;
        if input.peek(Token![as]) {
            input.parse::<Token![as]>()?;
            witness_name = Some(input.parse()?);
        }

        let mut fn_name = None;
        let mut no_fn = false;
        if input.peek(Token![fn]) {
            input.parse::<Token![fn]>()?;
            input.parse::<Token![=]>()?;
            fn_name = Some(input.parse()?);
        } else if input.peek(kw::no_fn) {
            input.parse::<kw::no_fn>()?;
            no_fn = true;
        }

        input.parse::<Token![:]>()?;
        let ascription = if input.peek(Token![>]) {
            input.parse::<Token![>]>()?;
            Ascription::Opaque
        } else {
            Ascription::Transparent
        };

        let target_sig: Path = input.parse()?;
        let sharing = parse_optional_sharing(input)?;
        let where_clause = if input.peek(Token![where]) {
            Some(input.parse()?)
        } else {
            None
        };

        let body_buf;
        braced!(body_buf in input);
        let mut members = Vec::new();
        while !body_buf.is_empty() {
            let m_attrs = body_buf.call(Attribute::parse_outer)?;
            if body_buf.peek(kw::include) {
                body_buf.parse::<kw::include>()?;
                let field: Ident = body_buf.parse()?;
                let mut with_defaults = false;
                if body_buf.peek(syn::token::Paren) {
                    let opt;
                    parenthesized!(opt in body_buf);
                    opt.parse::<kw::with>()?;
                    opt.parse::<kw::defaults>()?;
                    with_defaults = true;
                }
                body_buf.parse::<Token![;]>()?;
                members.push(ModuleMember::Include(IncludeSpec {
                    field,
                    with_defaults,
                }));
            } else if body_buf.peek(Token![type]) {
                body_buf.parse::<Token![type]>()?;
                let tname: Ident = body_buf.parse()?;
                let tgens: Generics = body_buf.parse()?;
                body_buf.parse::<Token![=]>()?;
                let ty: Type = body_buf.parse()?;
                body_buf.parse::<Token![;]>()?;
                members.push(ModuleMember::TypeDef {
                    attrs: m_attrs,
                    name: tname,
                    generics: tgens,
                    ty,
                });
            } else if body_buf.peek(Token![const]) {
                body_buf.parse::<Token![const]>()?;
                let cname: Ident = body_buf.parse()?;
                body_buf.parse::<Token![:]>()?;
                let cty: Type = body_buf.parse()?;
                body_buf.parse::<Token![=]>()?;
                let value: Expr = body_buf.parse()?;
                body_buf.parse::<Token![;]>()?;
                members.push(ModuleMember::ConstDef {
                    attrs: m_attrs,
                    name: cname,
                    ty: cty,
                    value,
                });
            } else if body_buf.peek(Token![fn]) {
                body_buf.parse::<Token![fn]>()?;
                let mname: Ident = body_buf.parse()?;
                let mgens: Generics = body_buf.parse()?;
                let a_buf;
                parenthesized!(a_buf in body_buf);
                let (recv, self_token) = if a_buf.peek(Token![&]) {
                    a_buf.parse::<Token![&]>()?;
                    let st = a_buf.parse::<Token![self]>()?;
                    (RecvKind::ByRef, st)
                } else {
                    let st = a_buf.parse::<Token![self]>()?;
                    (RecvKind::ByVal, st)
                };
                let mut args = Vec::new();
                while !a_buf.is_empty() {
                    a_buf.parse::<Token![,]>()?;
                    if a_buf.is_empty() {
                        break;
                    }
                    let an: Ident = a_buf.parse()?;
                    a_buf.parse::<Token![:]>()?;
                    let at: Type = a_buf.parse()?;
                    args.push((an, at));
                }
                let ret: ReturnType = body_buf.parse()?;
                let mwhere = if body_buf.peek(Token![where]) {
                    Some(body_buf.parse()?)
                } else {
                    None
                };
                let body: Block = body_buf.parse()?;
                members.push(ModuleMember::MethodDef {
                    attrs: m_attrs,
                    name: mname,
                    generics: mgens,
                    recv,
                    self_token,
                    args,
                    ret,
                    where_clause: mwhere,
                    body,
                });
            } else {
                return Err(body_buf.error("模块内仅支持 `include`、`type`、`const` 或 `fn`"));
            }
        }

        let mlmod_path = extract_mlmod_path(&mut attrs)?;
        Ok(Self {
            attrs,
            vis,
            name,
            mlmod_path,
            generics,
            params,
            witness_name,
            fn_name,
            no_fn,
            ascription,
            target_sig,
            sharing,
            where_clause,
            members,
        })
    }
}

// ============================================================================
// 3. `sig!(...)` AST
// ============================================================================

pub enum SigTypeExpr {
    /// `sig!(Sym [with ...] [+ extra_bounds / + use<...>])` 或 `sig!(dyn Sym [with ...] [+ ...])`
    Trait {
        is_dyn: bool,
        sig_path: Path,
        sharing: Vec<SharingClause>,
        extra_bounds: Vec<ExtraSigBound>,
    },
    /// `sig!(functor (S: Sym) -> Sym [with ...])`
    Functor {
        #[allow(dead_code)]
        param_ident: Ident,
        dom: Path,
        cod: Path,
        sharing: Vec<SharingClause>,
        extra_bounds: Vec<ExtraSigBound>,
    },
}

pub enum ExtraSigBound {
    UseCapture(Punctuated<GenericArgument, Token![,]>),
    Bound(TypeParamBound),
}

impl Parse for SigTypeExpr {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        if input.peek(kw::functor) {
            input.parse::<kw::functor>()?;
            let p_buf;
            parenthesized!(p_buf in input);
            let param_ident: Ident = p_buf.parse()?;
            p_buf.parse::<Token![:]>()?;
            let dom: Path = p_buf.parse()?;
            input.parse::<Token![->]>()?;
            let cod: Path = input.parse()?;
            let sharing = parse_optional_sharing(input)?;
            let extra_bounds = parse_extra_sig_bounds(input)?;
            Ok(Self::Functor {
                param_ident,
                dom,
                cod,
                sharing,
                extra_bounds,
            })
        } else {
            let is_dyn = if input.peek(Token![dyn]) {
                input.parse::<Token![dyn]>()?;
                true
            } else {
                false
            };
            let sig_path: Path = input.parse()?;
            let sharing = parse_optional_sharing(input)?;
            let extra_bounds = parse_extra_sig_bounds(input)?;
            Ok(Self::Trait {
                is_dyn,
                sig_path,
                sharing,
                extra_bounds,
            })
        }
    }
}

fn parse_extra_sig_bounds(input: ParseStream) -> syn::Result<Vec<ExtraSigBound>> {
    let mut out = Vec::new();
    while input.peek(Token![+]) {
        input.parse::<Token![+]>()?;
        if input.peek(Token![use]) {
            input.parse::<Token![use]>()?;
            input.parse::<Token![<]>()?;
            let mut args = Punctuated::new();
            while !input.peek(Token![>]) {
                args.push_value(input.parse()?);
                if input.peek(Token![,]) {
                    args.push_punct(input.parse()?);
                } else {
                    break;
                }
            }
            input.parse::<Token![>]>()?;
            out.push(ExtraSigBound::UseCapture(args));
        } else {
            out.push(ExtraSigBound::Bound(input.parse()?));
        }
    }
    Ok(out)
}

// ============================================================================
// 4. `mdl!(...)` AST
// ============================================================================

/// 模块类型表达式：
/// - `Eval` / `Optimize(Debug(Eval))` / `Compose(F, G)`
/// - `F[Sym](S)` / `F[Sym endo](S)`
/// - `<M>::Repr<'a, i64>` / `M::Repr<'a, i64>` / `<M as Sym>::Repr<'a, i64>` / `M::Assoc`
pub enum MdlExpr {
    /// 具名模块或一阶函子应用：`Path` 或 `Path(Arg1, Arg2, ...)`
    App { path: Path, args: Vec<MdlExpr> },
    /// 高阶函子应用：`F[Sym](S)` 或 `F[Sym endo](S)`
    HigherApp {
        functor: Box<MdlExpr>,
        sig_path: Path,
        is_endo: bool,
        arg: Box<MdlExpr>,
    },
    /// 模块内部类型或 Family 投影：`Base::Item[<args>]` 或 `<Base as Trait>::Item[<args>]`
    Project {
        base: Box<MdlExpr>,
        as_trait: Option<Path>,
        item: Ident,
        generic_args: Option<Punctuated<GenericArgument, Token![,]>>,
    },
}

impl Parse for MdlExpr {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut expr = if input.peek(Token![<]) {
            // `<Base as Trait>::Item[<...>]` 或 `<Base>::Item[<...>]`
            input.parse::<Token![<]>()?;
            let base: MdlExpr = input.parse()?;
            let as_trait = if input.peek(Token![as]) {
                input.parse::<Token![as]>()?;
                Some(input.parse()?)
            } else {
                None
            };
            input.parse::<Token![>]>()?;
            input.parse::<Token![::]>()?;
            let item: Ident = input.parse()?;
            let generic_args = parse_optional_angle_args(input)?;
            MdlExpr::Project {
                base: Box::new(base),
                as_trait,
                item,
                generic_args,
            }
        } else {
            let mut path: Path = input.parse()?;
            // 若路径至少 2 段且末段带泛型参数（如 `S::Repr<'a, i64>`）或末段无括号且非普通路径：
            // 检查是否后面紧跟 `(...)` 或 `[...]`；如果无括号/方括号且 path.len() >= 2 并且末段有 `<...>`，
            // 把前 n-1 段作为 base、末段作为 Family 投影！
            let last_has_angles = path
                .segments
                .last()
                .is_some_and(|s| matches!(s.arguments, syn::PathArguments::AngleBracketed(_)));
            if path.segments.len() >= 2
                && last_has_angles
                && !input.peek(syn::token::Paren)
                && !input.peek(syn::token::Bracket)
            {
                let last = path.segments.pop().unwrap().into_value();
                // 去掉尾部分隔符 `::`
                let mut base_path = Path {
                    leading_colon: path.leading_colon,
                    segments: Punctuated::new(),
                };
                for seg in path.segments {
                    base_path.segments.push(seg);
                }
                let generic_args = match last.arguments {
                    syn::PathArguments::AngleBracketed(ab) => Some(ab.args),
                    _ => None,
                };
                MdlExpr::Project {
                    base: Box::new(MdlExpr::App {
                        path: base_path,
                        args: Vec::new(),
                    }),
                    as_trait: None,
                    item: last.ident,
                    generic_args,
                }
            } else if input.peek(syn::token::Paren) {
                let a_buf;
                parenthesized!(a_buf in input);
                let mut args = Vec::new();
                while !a_buf.is_empty() {
                    args.push(a_buf.parse()?);
                    if a_buf.peek(Token![,]) {
                        a_buf.parse::<Token![,]>()?;
                    } else {
                        break;
                    }
                }
                MdlExpr::App { path, args }
            } else {
                MdlExpr::App {
                    path,
                    args: Vec::new(),
                }
            }
        };

        // 处理后缀：`[Sym (endo)?](Arg)` 与 `::Item[<...>]`
        loop {
            if input.peek(syn::token::Bracket) {
                let b_buf;
                syn::bracketed!(b_buf in input);
                let sig_path: Path = b_buf.parse()?;
                let is_endo = if b_buf.peek(kw::endo) {
                    b_buf.parse::<kw::endo>()?;
                    true
                } else {
                    false
                };
                let p_buf;
                parenthesized!(p_buf in input);
                let arg: MdlExpr = p_buf.parse()?;
                expr = MdlExpr::HigherApp {
                    functor: Box::new(expr),
                    sig_path,
                    is_endo,
                    arg: Box::new(arg),
                };
            } else if input.peek(Token![::]) {
                input.parse::<Token![::]>()?;
                let item: Ident = input.parse()?;
                let generic_args = parse_optional_angle_args(input)?;
                expr = MdlExpr::Project {
                    base: Box::new(expr),
                    as_trait: None,
                    item,
                    generic_args,
                };
            } else {
                break;
            }
        }

        Ok(expr)
    }
}

fn parse_optional_angle_args(
    input: ParseStream,
) -> syn::Result<Option<Punctuated<GenericArgument, Token![,]>>> {
    if !input.peek(Token![<]) {
        return Ok(None);
    }
    input.parse::<Token![<]>()?;
    let mut args = Punctuated::new();
    while !input.peek(Token![>]) {
        args.push_value(input.parse()?);
        if input.peek(Token![,]) {
            args.push_punct(input.parse()?);
        } else {
            break;
        }
    }
    input.parse::<Token![>]>()?;
    Ok(Some(args))
}
