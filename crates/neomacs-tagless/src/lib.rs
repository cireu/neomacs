//! 构建于 [`neomacs_mlmod`] ZST ML 模块系统之上的极薄 Tagless Final DSL 层。
//!
//! 旧版 1451 行 `define_algebra!` 纯 `macro_rules!` TT muncher 已被 `neomacs_mlmod`
//! 过程宏（`signature!` / `module!` / `sig!` / `mdl!`）彻底替代：
//! - 代数契约直接用 `signature!` 声明为单一带 `self` / `&self` 的 ML Signature；
//! - 解释器构造句柄直接是 0 字节 `Copy` ZST 模块 witness（不再需要 `Dsl<I>` 与三套镜像 trait）；
//! - [`Expr<'a, F, T>`] 仅绑定表示家族 `F: FamilyLt1` 而非具体模块 `S`，
//!   因此任意 `EndoFunctor`（如 `Optimize<S>`）与原模块 `S` 零转换共享同一表达式类型；
//! - [`Bound<'a, S, F, T>`] 提供 0 开销局部链式视图（`expr.on(s)` / `.done()`）；
//! - [`tagless_do!`] 提供面向 ZST witness 的零缩进 `do`-notation 语法糖。

#![no_std]

pub use neomacs_mlmod::{
    AsBrand, Branded, Compose, ConstFamily, Family1, Family2, FamilyLt1, FamilyLt2, FreshFamily,
    FreshFamily1, FreshFamily2, FreshFamilyLt2, Guard, IdFamily, InvariantBrand, NeverFamily,
    UnitFamily, mdl, module, sig, signature, with_fresh, with_fresh_state,
};

/// 面向 [`FamilyLt1`] 的零开销表达式包装（`#[repr(transparent)]`）。
///
/// 刻意仅绑定表示家族 `F` 而不绑定具体模块 `S`，使得所有保持 `ReprF = S::ReprF` 的
/// `EndoFunctor`（以及 `Compose` 管道）都能与原模块零转换自由混拼表达式；
/// 而生成性 `FreshFamily<'id, F>` 则在编译期严格隔离不同作用域的表达式。
#[repr(transparent)]
pub struct Expr<'a, F: FamilyLt1 + 'a, T: 'a>(pub F::Apply<'a, T>);

impl<'a, F: FamilyLt1 + 'a, T: 'a> Expr<'a, F, T> {
    /// 从底层语义域表示零开销构造表达式。
    #[inline]
    pub fn from_repr(repr: F::Apply<'a, T>) -> Self {
        Self(repr)
    }

    /// 零开销拆包取出底层语义域表示。
    #[inline]
    pub fn into_repr(self) -> F::Apply<'a, T> {
        self.0
    }

    /// 临时绑定 0 字节 `Copy` 模块 witness `s` 以启用流畅的点号链式糖（收尾 `.done()` 还原为裸 `Expr`）。
    #[inline]
    pub fn on<S: Copy>(self, witness: S) -> Bound<'a, S, F, T> {
        Bound {
            expr: self,
            witness,
        }
    }
}

/// 零开销局部链式绑定视图（`S` 为 0 字节 `Copy` ZST 时与 [`Expr<'a, F, T>`] 完全同尺寸）。
pub struct Bound<'a, S: Copy, F: FamilyLt1 + 'a, T: 'a> {
    expr: Expr<'a, F, T>,
    witness: S,
}

impl<'a, S: Copy, F: FamilyLt1 + 'a, T: 'a> Bound<'a, S, F, T> {
    /// 取出绑定的 0 字节模块 witness。
    #[inline]
    pub const fn witness(&self) -> S {
        self.witness
    }

    /// 脱壳还原为裸 [`Expr<'a, F, T>`]，供跨 `EndoFunctor` 混拼或交付外部 `Runner` 执行。
    #[inline]
    pub fn done(self) -> Expr<'a, F, T> {
        self.expr
    }
}

mod macros;
