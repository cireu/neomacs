//! `neomacs-mlmod` 的过程宏入口：`signature!`、`module!`、`sig!`、`mdl!`。

use proc_macro::TokenStream;
use syn::parse_macro_input;

mod ast;
mod meta;
mod mod_gen;
mod sig_gen;
mod ty_gen;

/// 定义一个或多个 ML 风格签名（自动抽取标准 `Family*`、生成 `Functor`/`EndoFunctor`/`Compose` 及隐藏回调宏）。
#[proc_macro]
pub fn signature(input: TokenStream) -> TokenStream {
    let block = parse_macro_input!(input as ast::SignatureBlock);
    match sig_gen::expand_signature_block(block) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// 定义一个或多个严格 ZST 零开销 ML 风格模块或函子（支持 `:` / `:> ... with ...` / `:>` 与 `include` 差集自动转发）。
#[proc_macro]
pub fn module(input: TokenStream) -> TokenStream {
    let block = parse_macro_input!(input as ast::ModuleBlock);
    match mod_gen::expand_module_block(block) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Type 位置签名类型表达式：展开为完整的 `impl ...` / `dyn ...`（跨 crate 精确分辨 `Family` 与普通关联类型）。
#[proc_macro]
pub fn sig(input: TokenStream) -> TokenStream {
    let expr = parse_macro_input!(input as ast::SigTypeExpr);
    match ty_gen::expand_sig_type(expr) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Type 位置模块应用与类型/Family 零脚手架投影表达式。
#[proc_macro]
pub fn mdl(input: TokenStream) -> TokenStream {
    let expr = parse_macro_input!(input as ast::MdlExpr);
    match ty_gen::expand_mdl_expr(&expr) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// 内部回调展开入口：跨块/跨 crate 合并父签名元数据。
#[doc(hidden)]
#[proc_macro]
pub fn __mlmod_merge_sig(input: TokenStream) -> TokenStream {
    let inp = parse_macro_input!(input as sig_gen::MergeSigInput);
    match sig_gen::expand_merge_sig(inp) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// 内部回调展开入口：结合签名元数据展开 `module!`。
#[doc(hidden)]
#[proc_macro]
pub fn __mlmod_expand_module(input: TokenStream) -> TokenStream {
    let inp = parse_macro_input!(input as mod_gen::ExpandModuleInput);
    match mod_gen::expand_module_with_meta(inp) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// 内部回调展开入口：结合签名元数据展开 `sig!(... with ...)`。
#[doc(hidden)]
#[proc_macro]
pub fn __mlmod_expand_sig(input: TokenStream) -> TokenStream {
    let inp = parse_macro_input!(input as ty_gen::ExpandSigInput);
    match ty_gen::expand_sig_with_meta(inp) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}
