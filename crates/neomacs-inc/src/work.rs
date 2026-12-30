//! 极简具象化纯作业契约（`WorkUnit` 与 `FnWork`）：唯一 `'a -> Send + 'static` 物理边界。
//!
//! 并发扇出由上层 [`crate::CoreAlgebra::join`] 统一承担，预算超时降级由
//! [`crate::ReflectAlgebra::reflect`] 统一承担，本模块保持领域无关、零调度词。

use crate::contracts::{CancelCheck, IncAbort, WorkKey};
use core::marker::PhantomData;

/// 脱离主线程借用的极简具象化纯作业契约（唯一 `'a -> Send + 'static` 物理边界）：
/// - 必选方法仅 1 个 [`Self::run`]；
/// - 可选方法 [`Self::work_key`] 提供 24 字节无碰撞身份键，供并发解释器私有 `FlightScope`
///   跨帧去重、同 `rev` 完成缓存复用与跨解释器接管；串行解释器直接忽略。
pub trait WorkUnit: Send + 'static {
    type Output: Clone + Send + 'static;
    type Effect: Clone + Send + Sync + 'static;
    type Error: Send + 'static;

    /// 可选：精确语义身份键（`None` 表示匿名一次性作业）。
    #[inline]
    fn work_key(&self) -> Option<WorkKey> {
        None
    }

    /// 唯一必选：无 TLS 协作可取消纯计算入口。
    fn run(
        self,
        cancel: &dyn CancelCheck,
    ) -> Result<Self::Output, IncAbort<Self::Effect, Self::Error>>;
}

/// 极薄闭包包装器，供 `reify_fn` / `reify_keyed` 一行把一次性纯计算接入 `ReflectAlgebra::reify`。
pub struct FnWork<F, O, H, E> {
    key: Option<WorkKey>,
    f: F,
    _marker: PhantomData<fn() -> (O, H, E)>,
}

impl<F, O, H, E> FnWork<F, O, H, E> {
    #[inline]
    pub fn new(key: Option<WorkKey>, f: F) -> Self {
        Self {
            key,
            f,
            _marker: PhantomData,
        }
    }
}

impl<F, O, H, E> WorkUnit for FnWork<F, O, H, E>
where
    F: FnOnce(&dyn CancelCheck) -> Result<O, IncAbort<H, E>> + Send + 'static,
    O: Clone + Send + 'static,
    H: Clone + Send + Sync + 'static,
    E: Send + 'static,
{
    type Output = O;
    type Effect = H;
    type Error = E;

    #[inline]
    fn work_key(&self) -> Option<WorkKey> {
        self.key
    }

    #[inline]
    fn run(self, cancel: &dyn CancelCheck) -> Result<O, IncAbort<H, E>> {
        (self.f)(cancel)
    }
}
