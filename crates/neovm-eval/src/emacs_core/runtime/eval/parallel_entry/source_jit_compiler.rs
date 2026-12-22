//! 旧 Cranelift JIT 已退役：保留零成本类型收据以维持并行准入协议类型不变式。

use super::source_jit_backend::SourceJitBackend;

#[derive(Debug)]
pub(crate) struct SourceJitCompiler(std::marker::PhantomData<std::rc::Rc<()>>);
pub(crate) type SourceJitCompilerError = std::convert::Infallible;

#[cold]
pub(crate) unsafe fn close(
    backend: &SourceJitBackend,
) -> Result<SourceJitCompiler, SourceJitCompilerError> {
    let _ = backend;
    Ok(SourceJitCompiler(std::marker::PhantomData))
}

static_assertions::assert_not_impl_any!(SourceJitCompiler: Send, Sync, Clone, Copy);
