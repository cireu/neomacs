//! 旧 Cranelift JIT 已退役：保留零成本类型收据以维持并行准入协议类型不变式。

use super::source_jit_cache::SourceJitCache;

#[derive(Debug)]
pub(crate) struct SourceJitBackend(std::marker::PhantomData<std::rc::Rc<()>>);
pub(crate) type SourceJitBackendError = std::convert::Infallible;

#[cold]
pub(crate) unsafe fn withdraw(
    cache: &SourceJitCache,
) -> Result<SourceJitBackend, SourceJitBackendError> {
    let _ = cache;
    Ok(SourceJitBackend(std::marker::PhantomData))
}

static_assertions::assert_not_impl_any!(SourceJitBackend: Send, Sync, Clone, Copy);
