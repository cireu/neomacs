//! 零 `unsafe`、零字节名义生成性（Generativity）原语。
//!
//! 通过 Rank-2 `for<'id>` 作用域签发严格不变的名义品牌 [`InvariantBrand<'id>`]，
//! 将生成动作与 Functor 应用彻底解耦：
//! - 品牌与受品牌保护的模块/家族均为 0 字节且 `Copy`，但**刻意不实现 `Default`**，
//!   防止绕过 [`Guard<'id>`] 伪造品牌；
//! - 不同 [`with_fresh`] 作用域产出的 [`Branded<'id, T>`] 与 [`FreshFamily<'id, F>`]
//!   在编译期严格隔离，绝不可混用或逃逸出作用域。

use core::marker::PhantomData;

use crate::family::{Family1, Family2, FamilyLt1, FamilyLt2};

/// 零大小严格不变的名义品牌（0 字节、0 `unsafe`、`Copy` 但不可 `Default`）。
///
/// 内部使用 `fn(&'id ()) -> &'id ()` 使 `'id` 严格不变（invariant），
/// 编译器绝不允许缩短、延长或合并两个不同生成作用域的品牌。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InvariantBrand<'id>(PhantomData<fn(&'id ()) -> &'id ()>);

impl<'id> InvariantBrand<'id> {
    /// 仅限 crate 内部由不可伪造的 Rank-2 入口铸造。
    #[inline]
    const fn mint() -> Self {
        Self(PhantomData)
    }
}

/// 不可伪造、不可复制的生成性作用域守卫（Affine Generativity Guard）。
#[derive(Debug)]
pub struct Guard<'id>(InvariantBrand<'id>);

impl<'id> Guard<'id> {
    /// 取出当前作用域的零大小不变品牌见证。
    #[inline]
    pub const fn brand(&self) -> InvariantBrand<'id> {
        self.0
    }
}

/// 统一从任意外部名义能力（如 `RevCap<'id>`）提取 [`InvariantBrand<'id>`] 的契约。
pub trait AsBrand<'id> {
    fn as_brand(&self) -> InvariantBrand<'id>;
}

impl<'id> AsBrand<'id> for Guard<'id> {
    #[inline]
    fn as_brand(&self) -> InvariantBrand<'id> {
        self.0
    }
}

impl<'id> AsBrand<'id> for InvariantBrand<'id> {
    #[inline]
    fn as_brand(&self) -> InvariantBrand<'id> {
        *self
    }
}

/// 0 `unsafe` Rank-2 生成性作用域入口：在 `for<'id>` 内签发全新不可逃逸的 [`Guard<'id>`]。
#[inline]
pub fn with_fresh<R>(f: impl for<'id> FnOnce(Guard<'id>) -> R) -> R {
    f(Guard(InvariantBrand::mint()))
}

/// 带状态透传的 0 `unsafe` Rank-2 生成性入口（消除借用冲突）。
#[inline]
pub fn with_fresh_state<S, R>(state: S, f: impl for<'id> FnOnce(S, Guard<'id>) -> R) -> R {
    f(state, Guard(InvariantBrand::mint()))
}

/// 零开销名义品牌数据包装（`#[repr(transparent)]`）：
/// 只能凭相同 `'id` 的 [`InvariantBrand<'id>`] 铸造与拆包，跨作用域绝不串台。
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Branded<'id, T> {
    inner: T,
    _brand: InvariantBrand<'id>,
}

impl<'id, T> Branded<'id, T> {
    /// 凭同作用域品牌铸造受保护值。
    #[inline]
    pub const fn new(brand: InvariantBrand<'id>, inner: T) -> Self {
        Self {
            inner,
            _brand: brand,
        }
    }

    /// 凭同作用域品牌拆包取出底层值（零运行时开销）。
    #[inline]
    pub fn into_inner(self, _brand: InvariantBrand<'id>) -> T {
        self.inner
    }

    /// 凭同作用域品牌只读借用底层值。
    #[inline]
    pub const fn as_inner(&self, _brand: InvariantBrand<'id>) -> &T {
        &self.inner
    }

    /// 凭同作用域品牌对内部值做纯映射并保持同品牌保护。
    #[inline]
    pub fn map<U>(self, brand: InvariantBrand<'id>, f: impl FnOnce(T) -> U) -> Branded<'id, U> {
        Branded::new(brand, f(self.inner))
    }
}

/// 为任意 [`FamilyLt1`] 铸造独立名义品牌的家族包装（0 字节、`Copy`、不可 `Default`）。
pub struct FreshFamily<'id, F>(PhantomData<(InvariantBrand<'id>, fn() -> F)>);

impl<'id, F> Copy for FreshFamily<'id, F> {}
impl<'id, F> Clone for FreshFamily<'id, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'id, F: FamilyLt1> FamilyLt1 for FreshFamily<'id, F> {
    type Apply<'a, T: 'a> = Branded<'id, F::Apply<'a, T>>
    where
        Self: 'a;
}

/// 为任意 [`Family1`] 铸造独立名义品牌的家族包装（0 字节、`Copy`、不可 `Default`）。
pub struct FreshFamily1<'id, F>(PhantomData<(InvariantBrand<'id>, fn() -> F)>);

impl<'id, F> Copy for FreshFamily1<'id, F> {}
impl<'id, F> Clone for FreshFamily1<'id, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'id, F: Family1> Family1 for FreshFamily1<'id, F> {
    type Apply<T> = Branded<'id, F::Apply<T>>;
}

/// 为任意 [`Family2`] 铸造独立名义品牌的家族包装（0 字节、`Copy`、不可 `Default`）。
pub struct FreshFamily2<'id, F>(PhantomData<(InvariantBrand<'id>, fn() -> F)>);

impl<'id, F> Copy for FreshFamily2<'id, F> {}
impl<'id, F> Clone for FreshFamily2<'id, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'id, F: Family2> Family2 for FreshFamily2<'id, F> {
    type Apply<A, B> = Branded<'id, F::Apply<A, B>>;
}

/// 为任意 [`FamilyLt2`] 铸造独立名义品牌的家族包装（0 字节、`Copy`、不可 `Default`）。
pub struct FreshFamilyLt2<'id, F>(PhantomData<(InvariantBrand<'id>, fn() -> F)>);

impl<'id, F> Copy for FreshFamilyLt2<'id, F> {}
impl<'id, F> Clone for FreshFamilyLt2<'id, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'id, F: FamilyLt2> FamilyLt2 for FreshFamilyLt2<'id, F> {
    type Apply<'a, A: 'a, B: 'a> = Branded<'id, F::Apply<'a, A, B>>
    where
        Self: 'a;
}
