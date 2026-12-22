//! 旧 Cranelift JIT 已退役：保留零成本类型收据以维持并行准入协议类型不变式。

use super::super::Context;

#[derive(Debug)]
pub(crate) struct SourceJitCache(std::marker::PhantomData<std::rc::Rc<()>>);
pub(crate) type SourceJitCacheError = std::convert::Infallible;

#[cold]
pub(crate) unsafe fn withdraw(source: &mut Context) -> Result<SourceJitCache, SourceJitCacheError> {
    let _ = source;
    Ok(SourceJitCache(std::marker::PhantomData))
}

static_assertions::assert_not_impl_any!(SourceJitCache: Send, Sync, Clone, Copy);
