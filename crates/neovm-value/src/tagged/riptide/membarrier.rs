//! 跨平台无锁 Store-Load 内存屏障握手（Riptide Fencing 协议）。
//!
//! Riptide 软件写屏障在热路径不做硬件 `mfence`/`dmb ish`，而是由 GC 线程在进入
//! Fixpoint / Rescan 前调用 OS 级进程内写缓冲冲刷（Linux `SYS_membarrier` /
//! Windows `FlushProcessWriteBuffers`），一次性保证 Mutator 的 Store-Load 可见性。

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static MEMBARRIER_REGISTERED: AtomicBool = AtomicBool::new(false);
static MEMBARRIER_EXPEDITED_AVAILABLE: AtomicBool = AtomicBool::new(false);
static MEMBARRIER_HANDSHAKE_COUNT: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "linux")]
const MEMBARRIER_CMD_PRIVATE_EXPEDITED: libc::c_int = 1 << 3;
#[cfg(target_os = "linux")]
const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED: libc::c_int = 1 << 4;

/// 进程级幂等注册 `MEMBARRIER_CMD_PRIVATE_EXPEDITED`。
pub fn register_membarrier_once() {
    if MEMBARRIER_REGISTERED.swap(true, Ordering::AcqRel) {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: Linux 4.14+ 标准系统调用，不涉及指针解引用。
        let rc = unsafe {
            libc::syscall(
                libc::SYS_membarrier,
                MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED,
                0 as libc::c_uint,
            )
        };
        if rc == 0 {
            MEMBARRIER_EXPEDITED_AVAILABLE.store(true, Ordering::Release);
        }
    }
    #[cfg(target_os = "windows")]
    {
        MEMBARRIER_EXPEDITED_AVAILABLE.store(true, Ordering::Release);
    }
}

/// 执行一次全局 Store-Load 冲刷握手。
///
/// 返回 `true` 表示使用了 OS 级硬冲刷（`sys_membarrier` / `FlushProcessWriteBuffers`），
/// 返回 `false` 表示退化为本地 `SeqCst` 屏障（仍由 Final Mark STW 兜底保正确性）。
pub fn membarrier_expedited() -> bool {
    if !MEMBARRIER_REGISTERED.load(Ordering::Acquire) {
        register_membarrier_once();
    }
    MEMBARRIER_HANDSHAKE_COUNT.fetch_add(1, Ordering::Relaxed);

    #[cfg(target_os = "linux")]
    {
        if MEMBARRIER_EXPEDITED_AVAILABLE.load(Ordering::Acquire) {
            // SAFETY: 已完成 REGISTER，内核向同进程所有运行核广播 IPI 冲刷 store buffer。
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_membarrier,
                    MEMBARRIER_CMD_PRIVATE_EXPEDITED,
                    0 as libc::c_uint,
                )
            };
            if rc == 0 {
                return true;
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        // SAFETY: Win32 标准 API，向本进程所有运行核广播处理器写缓冲冲刷。
        unsafe {
            windows_sys::Win32::System::Threading::FlushProcessWriteBuffers();
        }
        return true;
    }

    #[cfg(not(target_os = "windows"))]
    {
        std::sync::atomic::fence(Ordering::SeqCst);
        false
    }
}

/// 查询累计执行的 membarrier 握手次数（用于可观测性与回归测试）。
#[inline]
pub fn handshake_count() -> u64 {
    MEMBARRIER_HANDSHAKE_COUNT.load(Ordering::Relaxed)
}
