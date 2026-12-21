//! 轻量级无锁日志限流宏（防止热路径或逐帧异常刷爆磁盘与缓冲区）。
//!
//! 每个调用点独立持有局部 `static` 原子状态，关闭或被抑制时仅一次 `Relaxed` 原子操作，零堆分配。

/// 仅在当前进程生命周期内于该调用点输出一次 `WARN` 日志。
///
/// # 示例
/// ```ignore
/// neomacs_logging::warn_once!(target: neomacs_logging::targets::RENDER_ATLAS, "glyph atlas full");
/// ```
#[macro_export]
macro_rules! warn_once {
    (target: $target:expr, $($arg:tt)+) => {{
        static EMITTED: ::std::sync::atomic::AtomicBool =
            ::std::sync::atomic::AtomicBool::new(false);
        if !EMITTED.swap(true, ::std::sync::atomic::Ordering::Relaxed) {
            ::tracing::warn!(target: $target, $($arg)+);
        }
    }};
    ($($arg:tt)+) => {{
        static EMITTED: ::std::sync::atomic::AtomicBool =
            ::std::sync::atomic::AtomicBool::new(false);
        if !EMITTED.swap(true, ::std::sync::atomic::Ordering::Relaxed) {
            ::tracing::warn!($($arg)+);
        }
    }};
}

/// 仅在当前进程生命周期内于该调用点输出一次 `ERROR` 日志。
#[macro_export]
macro_rules! error_once {
    (target: $target:expr, $($arg:tt)+) => {{
        static EMITTED: ::std::sync::atomic::AtomicBool =
            ::std::sync::atomic::AtomicBool::new(false);
        if !EMITTED.swap(true, ::std::sync::atomic::Ordering::Relaxed) {
            ::tracing::error!(target: $target, $($arg)+);
        }
    }};
    ($($arg:tt)+) => {{
        static EMITTED: ::std::sync::atomic::AtomicBool =
            ::std::sync::atomic::AtomicBool::new(false);
        if !EMITTED.swap(true, ::std::sync::atomic::Ordering::Relaxed) {
            ::tracing::error!($($arg)+);
        }
    }};
}

/// 每触发 `N` 次仅发射一条 `WARN` 日志（第 1 次总是立即发射，之后每满 `N` 次发射一次）。
#[macro_export]
macro_rules! warn_every_n {
    ($every:expr, target: $target:expr, $($arg:tt)+) => {{
        static COUNTER: ::std::sync::atomic::AtomicU64 =
            ::std::sync::atomic::AtomicU64::new(0);
        let step: u64 = ($every as u64).max(1);
        let seq = COUNTER.fetch_add(1, ::std::sync::atomic::Ordering::Relaxed);
        if seq % step == 0 {
            ::tracing::warn!(target: $target, occurrence = seq + 1, $($arg)+);
        }
    }};
    ($every:expr, $($arg:tt)+) => {{
        static COUNTER: ::std::sync::atomic::AtomicU64 =
            ::std::sync::atomic::AtomicU64::new(0);
        let step: u64 = ($every as u64).max(1);
        let seq = COUNTER.fetch_add(1, ::std::sync::atomic::Ordering::Relaxed);
        if seq % step == 0 {
            ::tracing::warn!(occurrence = seq + 1, $($arg)+);
        }
    }};
}
