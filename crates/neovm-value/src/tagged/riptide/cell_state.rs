//! Riptide 三态机与对象头/Cons 侧表状态读写原语。
//!
//! 设计遵循 WebKit JSC Riptide：
//! - `DEFINITELY_WHITE (0)`：新分配对象，或 Full GC 重置后的未访问对象；
//! - `POSSIBLY_GREY (1)`：被写屏障标脏或待并发 Marker 扫描子字段的对象；
//! - `POSSIBLY_BLACK (2)`：已被扫描完成的对象（Eden GC 期间保持此态，无需清零）；
//! - `PERMANENT_BLACK (3)`：pdump 镜像或常驻对象（不降态，但写入仍进入 Remembered Set）。
//!
//! 明确区分「空闲/STW 单线程态」与「并发标记态」：
//! - 空闲态降灰用普通 `store(Relaxed)`，零总线锁；
//! - 仅并发标记态降灰用 `compare_exchange(Release)` 防与后台 Marker 竞态。

use std::sync::atomic::{AtomicU8, Ordering};

use crate::tagged::header::GcHeader;

/// 确定白色：新对象或 Full GC 刚开始时的未标记对象。
pub const DEFINITELY_WHITE: u8 = 0;

/// 可能灰色：已入队等待 Marker 扫描，或刚被写屏障从黑色降灰。
pub const POSSIBLY_GREY: u8 = 1;

/// 可能黑色：已完成子字段扫描；在 Sticky-Mark-Bit Eden GC 下视作老年代黑对象。
pub const POSSIBLY_BLACK: u8 = 2;

/// 永久黑色：pdump 镜像或常驻对象，永不回收，但写入其可变槽位仍需通知 Remembered Set。
pub const PERMANENT_BLACK: u8 = 3;

/// 默认写屏障阈值：只有写入 `POSSIBLY_BLACK` 或 `PERMANENT_BLACK` 时触发慢路径。
pub const DEFAULT_BLACK_THRESHOLD: u8 = POSSIBLY_BLACK;

/// `GcHeader` 中 Riptide 状态字节的固定偏移（复用第 4 字节空闲位，不破坏 16B 头布局）。
pub const GC_HEADER_RIPTIDE_STATE_OFFSET: usize = std::mem::offset_of!(GcHeader, riptide_state);

const _: () = assert!(GC_HEADER_RIPTIDE_STATE_OFFSET == 4);

/// 热路径：读取非 Cons 对象的 Riptide 状态字节（Relaxed 即可，并发期依赖握手 membarrier 保序）。
#[inline(always)]
pub unsafe fn load_noncons_state(header: *const GcHeader) -> u8 {
    // SAFETY: 调用方保证 `header` 指向存活的非 Cons 堆对象。
    unsafe { (*header).riptide_state.load(Ordering::Relaxed) }
}

/// 更新非 Cons 对象的 Riptide 状态字节（Release，配合 Steele 先标黑再扫字段协议）。
#[inline(always)]
pub unsafe fn store_noncons_state(header: *const GcHeader, state: u8) {
    // SAFETY: 调用方保证 `header` 指向存活的非 Cons 堆对象。
    unsafe { (*header).riptide_state.store(state, Ordering::Release) };
}

/// 写屏障慢路径降灰（区分单线程空闲态与并发标记态）：
/// - 空闲期无后台 Marker 竞争：直接 `store(POSSIBLY_GREY, Relaxed)`，免去 `lock cmpxchg`；
/// - 并发标记期：用 `compare_exchange(Release)` 防止与后台 Marker 刚置黑产生竞争丢失；
/// - `PERMANENT_BLACK` 保持常驻态不变但返回 `true`（进入 Remembered Set）。
#[inline(always)]
pub fn try_re_grey_in_mode(slot: &AtomicU8, threshold: u8, concurrent: bool) -> bool {
    let cur = slot.load(Ordering::Relaxed);
    if cur < threshold {
        return false;
    }
    if cur == PERMANENT_BLACK {
        return true;
    }
    if !concurrent {
        slot.store(POSSIBLY_GREY, Ordering::Relaxed);
        return true;
    }
    slot.compare_exchange(
        POSSIBLY_BLACK,
        POSSIBLY_GREY,
        Ordering::Release,
        Ordering::Relaxed,
    )
    .is_ok()
}

/// 兼容默认并发模式降灰接口（供单元测试直接调用）。
#[inline(always)]
pub fn try_re_grey_atomic(slot: &AtomicU8, threshold: u8) -> bool {
    try_re_grey_in_mode(slot, threshold, true)
}

/// Marker 扫描前：遵循 Steele/Riptide 顺序，先将对象标黑（Release），再扫描其子字段。
#[inline(always)]
pub fn marker_blacken_before_scan(slot: &AtomicU8) {
    let cur = slot.load(Ordering::Relaxed);
    if cur != PERMANENT_BLACK {
        slot.store(POSSIBLY_BLACK, Ordering::Release);
    }
}

/// Full GC 重置单个对象状态：常驻对象保持 `PERMANENT_BLACK`，普通对象归零为 `DEFINITELY_WHITE`。
#[inline(always)]
pub fn reset_for_full_gc(slot: &AtomicU8) {
    if slot.load(Ordering::Relaxed) != PERMANENT_BLACK {
        slot.store(DEFINITELY_WHITE, Ordering::Relaxed);
    }
}
