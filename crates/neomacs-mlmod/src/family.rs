//! 按参数形态（arity）标准化的零开销类型构造子家族协议。
//!
//! 将高阶 GAT 相等约束（如 `Sym<Repr = S::Repr>`）一阶化为普通关联类型等式
//! （`Sym<ReprF = S::ReprF>`），使 `EndoFunctor` 与 `Compose` 组合封闭性由 `rustc`
//! 自动归一化验证，同时允许跨签名共享同一表示家族。

use core::convert::Infallible;
use core::marker::PhantomData;

/// 一元类型家族（`* -> *`，如 `type Pending<T>`）。
pub trait Family1 {
    type Apply<T>;
}

/// 带单一生命周期的一元类型家族（`('a, *) -> *`，如 `type Repr<'a, T: 'a>`）。
pub trait FamilyLt1 {
    type Apply<'a, T: 'a>
    where
        Self: 'a;
}

/// 二元类型家族（`(*, *) -> *`）。
pub trait Family2 {
    type Apply<A, B>;
}

/// 带单一生命周期的二元类型家族（`('a, *, *) -> *`）。
pub trait FamilyLt2 {
    type Apply<'a, A: 'a, B: 'a>
    where
        Self: 'a;
}

/// 恒等家族：`Apply<T> = T` / `Apply<'a, T> = T`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdFamily;

impl Family1 for IdFamily {
    type Apply<T> = T;
}

impl FamilyLt1 for IdFamily {
    type Apply<'a, T: 'a> = T
    where
        Self: 'a;
}

/// 永不可达常家族：`Apply<T> = Infallible`（用于编译期证伪分支不可达，如 `ImmediatePolicy`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NeverFamily;

impl Family1 for NeverFamily {
    type Apply<T> = Infallible;
}

impl FamilyLt1 for NeverFamily {
    type Apply<'a, T: 'a> = Infallible
    where
        Self: 'a;
}

/// 常数单元家族：`Apply<T> = ()`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnitFamily;

impl Family1 for UnitFamily {
    type Apply<T> = ();
}

impl FamilyLt1 for UnitFamily {
    type Apply<'a, T: 'a> = ()
    where
        Self: 'a;
}

/// 通用常类型家族：`Apply<T> = C`（0 字节，不要求 `C: Copy/Default`）。
pub struct ConstFamily<C>(PhantomData<fn() -> C>);

impl<C> Copy for ConstFamily<C> {}
impl<C> Clone for ConstFamily<C> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<C> Default for ConstFamily<C> {
    #[inline]
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<C> Family1 for ConstFamily<C> {
    type Apply<T> = C;
}

impl<C: 'static> FamilyLt1 for ConstFamily<C> {
    type Apply<'a, T: 'a> = C
    where
        Self: 'a;
}
