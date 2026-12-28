//! 零依赖 GAT Tagless Final DSL 底座与纯 `macro_rules!` 代数批量生成宏。
//!
//! 为 Neomacs 各类声明式嵌入式 DSL（如事件调度、增量计算、布局与诊断分析）提供统一、
//! 零运行时开销、零外部依赖的基础设施：
//! - [`TaglessBase`]：所有 GAT Tagless Final 解释器的最小根契约（仅含 `type Repr<'a, T: 'a>`）；
//! - [`TaglessInterpreter`]：可选的通用解释执行契约；
//! - [`Expr`]：`#[repr(transparent)]` 零开销表达式包装，承载 `.map` / `.bind` / `.ifte` 等链式方法；
//! - [`Dsl`]：0 字节 `Copy` 通用见证句柄（`let d = Dsl::<Interp>::NEW;`），消除 `&mut self` 嵌套借用冲突；
//! - [`define_algebra!`]：一份代数定义一键生成 GAT Trait、句柄扩展 `Ops` Trait、转发 `impl` 及 `postfix` 后缀链扩展；
//! - [`tagless_do!`]：消除多层 `.bind(move |x| ...)` 缩进的 `do`-notation 声明宏；
//! - [`delegate_tagless_base!`]：为装饰器/包装解释器一行透传 [`TaglessBase`]。

use core::marker::PhantomData;

/// 所有 GAT Tagless Final 解释器的最小根契约。
///
/// 刻意不耦合 `Time` / `Error` / `Dep` 等领域概念，使不同子系统的独立代数能共享同一套
/// [`Dsl`] 见证句柄与 [`Expr`] 链式基础设施，并支持多解释器自由切换（栈上直求值、
/// 编译至 `neomacs-cml`、静态/追踪诊断等）。
pub trait TaglessBase: Sized {
    /// 解释器的语义域表示（如直接栈值、状态机枚举、闭包或静态计划节点）。
    type Repr<'a, T: 'a>
    where
        Self: 'a;
}

/// 可选的通用 Tagless Final 解释执行契约：将 [`Expr`] 结算为结果值。
pub trait TaglessInterpreter: TaglessBase {
    type EvalError;

    fn eval<'a, T: 'a>(&mut self, expr: Expr<'a, Self, T>) -> Result<T, Self::EvalError>
    where
        Self: 'a;
}

/// 面向 [`TaglessBase`] 的零开销表达式包装（`#[repr(transparent)]`）。
///
/// 职责专一：将解释器 `Interp` 与逻辑产出类型 `T` 绑定在一起，承载由 [`define_algebra!`]
/// 生成的后缀链式扩展方法；所有无接收者构造原语统一由 [`Dsl<Interp>`] 提供。
#[repr(transparent)]
pub struct Expr<'a, Interp: TaglessBase + 'a, T: 'a>(pub Interp::Repr<'a, T>);

impl<'a, Interp: TaglessBase + 'a, T: 'a> Expr<'a, Interp, T> {
    #[inline]
    pub fn from_repr(repr: Interp::Repr<'a, T>) -> Self {
        Self(repr)
    }

    #[inline]
    pub fn into_repr(self) -> Interp::Repr<'a, T> {
        self.0
    }
}

/// 0 字节 `Copy` 的通用 Tagless Final 代数见证句柄（`let d = Dsl::<Interp>::NEW;`）。
///
/// 按值 `Copy` 传参，既避免嵌套组合（`d.join(d.memo(...), d.memo(...))`）触发 `&mut self`
/// 双重借用冲突，又把解释器类型 `Interp` 一次性钉死在 `d` 上，使子树内所有闭包参数自动推导。
/// 下游领域可直接定义类型别名（例如 `pub type Inc<I> = neomacs_tagless::Dsl<I>;`）。
pub struct Dsl<Interp>(PhantomData<fn() -> Interp>);

impl<Interp> Copy for Dsl<Interp> {}

impl<Interp> Clone for Dsl<Interp> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Interp> Default for Dsl<Interp> {
    #[inline]
    fn default() -> Self {
        Self::NEW
    }
}

impl<Interp> Dsl<Interp> {
    pub const NEW: Self = Self(PhantomData);
}

mod macros;
