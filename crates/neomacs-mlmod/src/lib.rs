//! 零运行时开销的 ZST ML 风格静态模块系统底座（`no_std` 兼容）。
//!
//! 提供四个专用函数式 proc-macro 与极简零开销运行期协议：
//! - [`signature!`]：定义签名（自动将带参数关联类型抽取为标准 [`Family1`]/[`FamilyLt1`]、
//!   生成配套 `Functor`/`EndoFunctor`/`Compose` 及隐藏元数据回调宏，支持单块定义多个签名、
//!   继承、别名、受限域与跨签名函子签名）；
//! - [`module!`]：定义严格 0 字节 ZST Structure 与 Functor（支持单块定义多个模块、
//!   `:` / `:> ... with ...` / `:>` 三档 Ascription、`include` 跨 crate 差集自动转发与
//!   open recursion 默认方法、自动同步早绑 `where` 约束）；
//! - [`sig!`]：Type 位置完整签名类型表达式（`impl ...` / `dyn ...`，跨 crate 精确分辨 `Family`）；
//! - [`mdl!`]：Type 位置模块应用类型与 `Family`/关联类型零脚手架投影。

#![no_std]

pub mod compose;
pub mod family;
pub mod generativity;

pub use compose::Compose;
pub use family::{ConstFamily, Family1, Family2, FamilyLt1, FamilyLt2, IdFamily, NeverFamily, UnitFamily};
pub use generativity::{
    AsBrand, Branded, FreshFamily, FreshFamily1, FreshFamily2, FreshFamilyLt2, Guard,
    InvariantBrand, with_fresh, with_fresh_state,
};
pub use neomacs_mlmod_macros::{mdl, module, sig, signature};

/// 内部宏展开专用桥接符号（用户代码请勿直接依赖）。
#[doc(hidden)]
pub mod __private {
    pub use core::marker::PhantomData;
    pub use core::mem::size_of;
    pub use neomacs_mlmod_macros::{
        __mlmod_expand_module, __mlmod_expand_sig, __mlmod_merge_sig,
    };

    /// 编译期断言类型严格为 0 字节 ZST。
    #[inline]
    pub const fn assert_zst<T>() {
        assert!(size_of::<T>() == 0, "neomacs-mlmod module must be a zero-sized type (ZST)");
    }
}
