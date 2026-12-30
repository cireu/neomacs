//! 面向 ZST ML 模块 witness 的轻量 `tagless_do!` 语法糖。

/// 面向具备 `s.bind(expr, move |pat| ...)` 原语的 Tagless Final 表达式的 `do`-notation 语法糖。
///
/// 支持两种形态：
/// 1. 显式 witness 形态（推荐，零 `Expr` 耦合）：
///    ```ignore
///    tagless_do!(s;
///        let k = 10;
///        x <- s.pure(k);
///        do s.depend(dep);
///        s.pure(x + 1)
///    )
///    ```
/// 2. 链式 `.bind` 形态（适用于 `Bound` 视图或自定义后缀 `.bind`）：
///    ```ignore
///    tagless_do! {
///        x <- expr1;
///        expr2(x)
///    }
///    ```
#[macro_export]
macro_rules! tagless_do {
    // ---- 形态 1：显式 witness `tagless_do!(s; ...)` ----
    (@with $s:expr; @maybe_bind [$($pat:tt)+] [<- $eff:expr; $($rest:tt)+]) => {
        ($s).bind($eff, move |$($pat)+| $crate::tagless_do!(@with $s; $($rest)+))
    };
    (@with $s:expr; @maybe_bind [$($expr_toks:tt)+] []) => {
        $($expr_toks)+
    };
    (@with $s:expr; @maybe_bind [$($acc:tt)*] [$tok:tt $($rest:tt)*]) => {
        $crate::tagless_do!(@with $s; @maybe_bind [$($acc)* $tok] [$($rest)*])
    };
    (@with $s:expr; let $pat:ident : $ty:ty = $val:expr; $($rest:tt)+) => {{
        let $pat: $ty = $val;
        $crate::tagless_do!(@with $s; $($rest)+)
    }};
    (@with $s:expr; let $pat:pat = $val:expr; $($rest:tt)+) => {{
        let $pat = $val;
        $crate::tagless_do!(@with $s; $($rest)+)
    }};
    (@with $s:expr; do $eff:expr; $($rest:tt)+) => {
        ($s).bind($eff, move |_| $crate::tagless_do!(@with $s; $($rest)+))
    };
    (@with $s:expr; $($tokens:tt)+) => {
        $crate::tagless_do!(@with $s; @maybe_bind [] [$($tokens)+])
    };

    // ---- 形态 2：链式 `.bind` 回退 ----
    (@maybe_bind [$($pat:tt)+] [<- $eff:expr; $($rest:tt)+]) => {
        ($eff).bind(move |$($pat)+| $crate::tagless_do!($($rest)+))
    };
    (@maybe_bind [$($expr_toks:tt)+] []) => {
        $($expr_toks)+
    };
    (@maybe_bind [$($acc:tt)*] [$tok:tt $($rest:tt)*]) => {
        $crate::tagless_do!(@maybe_bind [$($acc)* $tok] [$($rest)*])
    };
    (let $pat:ident : $ty:ty = $val:expr; $($rest:tt)+) => {{
        let $pat: $ty = $val;
        $crate::tagless_do!($($rest)+)
    }};
    (let $pat:pat = $val:expr; $($rest:tt)+) => {{
        let $pat = $val;
        $crate::tagless_do!($($rest)+)
    }};
    (do $eff:expr; $($rest:tt)+) => {
        ($eff).bind(move |_| $crate::tagless_do!($($rest)+))
    };

    // 入口：检测是否以 `$witness:ident ;` 开头
    ($s:ident ; $($rest:tt)+) => {
        $crate::tagless_do!(@with $s; $($rest)+)
    };
    ($($tokens:tt)+) => {
        $crate::tagless_do!(@maybe_bind [] [$($tokens)+])
    };
}
