//! 通用高阶函子组合子（`F ∘ G`）。
//!
//! 当 `F` 与 `G` 均为 0 字节 ZST 时，`Compose<F, G>` 同样严格为 0 字节 ZST，
//! 且由各个 `signature!` 生成的 `Functor` / `EndoFunctor` trait 为其自动实现组合封闭性。

/// 函子组合子：`Compose(f, g).apply(s) == f.apply(g.apply(s))`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Compose<F, G>(pub F, pub G);

impl<F, G> Compose<F, G> {
    /// 构造函子组合子。
    #[inline]
    pub const fn new(outer: F, inner: G) -> Self {
        Self(outer, inner)
    }
}
