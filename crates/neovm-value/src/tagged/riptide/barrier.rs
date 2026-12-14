//! Riptide 统一软件写屏障与脏对象缓冲（MarkBuffer / MarkInbox）。
//!
//! 明确收口「空闲/STW 单线程期」与「并发标记期」差异：
//! - **空闲期**：无后台 Marker 线程，写屏障慢路径零 CAS、零 Mutex、零新 Vec 分配，
//!   仅把脏父对象 `owner` 推入本地可复用 `local_buffer`；
//! - **并发标记期**：启用 `compare_exchange(Release)` 降灰，满 256 项时才批量冲刷进
//!   共享 `RiptideMarkInbox`，并接受根槽位新值写入与新生对象入队。

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

use crate::tagged::header::GcHeader;
use crate::tagged::value::TaggedValue;

use super::cell_state::{
    DEFAULT_BLACK_THRESHOLD, DEFINITELY_WHITE, PERMANENT_BLACK, POSSIBLY_BLACK, POSSIBLY_GREY,
    load_noncons_state, try_re_grey_in_mode,
};

/// 并发标记期 Mutator 本地脏对象缓冲批量冲刷阈值。
pub const MARK_BUFFER_BATCH_CAP: usize = 256;

/// 跨线程共享的脏对象收件箱（**仅并发标记期使用**）。
#[derive(Debug, Default)]
pub struct RiptideMarkInbox {
    batches: Mutex<Vec<Vec<usize>>>,
    pending_items: AtomicUsize,
    total_flushes: AtomicU64,
    total_items: AtomicU64,
}

impl RiptideMarkInbox {
    pub fn new() -> Self {
        Self::default()
    }

    /// 推入一整批脏对象（仅并发标记期满批冲刷或 Handshake 时调用）。
    pub fn push_batch(&self, batch: Vec<usize>) {
        if batch.is_empty() {
            return;
        }
        let n = batch.len();
        let mut guard = self
            .batches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(batch);
        self.pending_items.fetch_add(n, Ordering::Release);
        self.total_flushes.fetch_add(1, Ordering::Relaxed);
        self.total_items.fetch_add(n as u64, Ordering::Relaxed);
    }

    /// 取出当前所有已投递的脏对象批次并清空待处理计数。
    pub fn drain_all(&self) -> Vec<Vec<usize>> {
        if self.pending_items.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut guard = self
            .batches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let taken = std::mem::take(&mut *guard);
        let drained: usize = taken.iter().map(Vec::len).sum();
        if drained > 0 {
            self.pending_items.fetch_sub(drained, Ordering::AcqRel);
        }
        taken
    }

    #[inline]
    pub fn pending_count(&self) -> usize {
        self.pending_items.load(Ordering::Acquire)
    }

    #[inline]
    pub fn total_items(&self) -> u64 {
        self.total_items.load(Ordering::Relaxed)
    }
}

/// 判断被写入的子值是否需要走写屏障：
/// 跳过立即数（fixnum/char）以及常驻规范符号 `nil` / `t`；
/// 保留所有堆对象和普通符号（含 `make-symbol`/`gensym` 未驻留符号，它们由 GC 侧表回收）。
#[inline(always)]
pub fn needs_barrier_child(v: TaggedValue) -> bool {
    !v.is_fixnum() && !v.is_nil() && v != TaggedValue::T
}

/// 单主线程 Mutator 私有脏对象缓冲与屏障状态。
pub struct RiptideBarrierState {
    /// 写屏障阈值：热路径仅判断 `cell_state >= black_threshold`。
    pub black_threshold: AtomicU8,
    /// Mutator 私有无锁可复用缓冲区，存放已被降灰的父对象 `TaggedValue::bits()`。
    local_buffer: Vec<usize>,
    /// 共享收件箱（仅并发标记期激活，空闲期零触碰）。
    inbox: std::sync::Arc<RiptideMarkInbox>,
    /// 并发批量写最近一次已入队对象缓存（对同一 HashTable 连续 puthash 做 O(1) 去重）。
    last_bulk_bits: usize,
    /// 慢路径命中总次数。
    slow_hits: AtomicU64,
    /// 并发标记期根槽位新值写入日志总次数。
    root_write_hits: AtomicU64,
    /// 并发标记期新生对象带子引用入队次数。
    newborn_grey_hits: AtomicU64,
}

impl RiptideBarrierState {
    pub fn new() -> Self {
        Self {
            black_threshold: AtomicU8::new(DEFAULT_BLACK_THRESHOLD),
            local_buffer: Vec::with_capacity(MARK_BUFFER_BATCH_CAP),
            inbox: std::sync::Arc::new(RiptideMarkInbox::new()),
            last_bulk_bits: 0,
            slow_hits: AtomicU64::new(0),
            root_write_hits: AtomicU64::new(0),
            newborn_grey_hits: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn threshold(&self) -> u8 {
        self.black_threshold.load(Ordering::Relaxed)
    }

    pub fn inbox(&self) -> std::sync::Arc<RiptideMarkInbox> {
        std::sync::Arc::clone(&self.inbox)
    }

    /// 记录一个需要重新扫描的对象（按模式决定是否满批冲刷到共享 `inbox`）：
    /// - 空闲期：纯本地 `Vec::push`，零 Mutex、零新 Vec 分配；
    /// - 并发期：满 256 项批量交接给 `inbox`。
    #[inline]
    pub fn record_dirty_bits_in_mode(&mut self, bits: usize, concurrent: bool) {
        if concurrent && self.local_buffer.len() >= MARK_BUFFER_BATCH_CAP {
            self.flush_local_to_inbox();
        }
        self.local_buffer.push(bits);
    }

    /// 兼容旧调用点（按并发安全模式记录）。
    #[inline]
    pub fn record_dirty_bits(&mut self, bits: usize) {
        self.record_dirty_bits_in_mode(bits, true);
    }

    /// 将 Mutator 私有缓冲批量移交至共享 Inbox（仅并发标记期调用）。
    #[cold]
    #[inline(never)]
    pub fn flush_local_to_inbox(&mut self) {
        if self.local_buffer.is_empty() {
            return;
        }
        let batch = std::mem::replace(
            &mut self.local_buffer,
            Vec::with_capacity(MARK_BUFFER_BATCH_CAP),
        );
        self.inbox.push_batch(batch);
    }

    /// 并发批量写去重入队：连续对同一个 HashTable / CharTable 做批量写时，只入队一次。
    #[inline(always)]
    pub fn record_bulk_dirty_dedup(&mut self, bits: usize, concurrent: bool) {
        if self.last_bulk_bits == bits {
            return;
        }
        self.last_bulk_bits = bits;
        self.record_dirty_bits_in_mode(bits, concurrent);
    }

    /// 清空本地缓冲与共享 Inbox 中的历史脏对象（用于 Full GC 启动时丢弃空闲期老年代 Remembered Set，
    /// 避免全堆重扫误把已丢弃的历史脏老年代对象当作根保活；永久/pdump 映射对象另由 `mapped_remembered` 持久维护）。
    pub fn clear_dirty_buffers(&mut self) {
        self.last_bulk_bits = 0;
        self.local_buffer.clear();
        let _ = self.inbox.drain_all();
    }

    /// 排空本地缓冲与共享 Inbox 中的所有脏对象并送入回调 `visit`。
    pub fn drain_all_into(&mut self, mut visit: impl FnMut(TaggedValue)) -> usize {
        self.last_bulk_bits = 0;
        let mut count = 0usize;
        for bits in self.local_buffer.drain(..) {
            // SAFETY: 写入 `local_buffer` 前均源自合法 `TaggedValue::bits()`。
            visit(unsafe { TaggedValue::from_bits(bits) });
            count += 1;
        }
        // 空闲期 inbox.pending_items 恒为 0，快速返回零锁开销。
        for batch in self.inbox.drain_all() {
            for bits in batch {
                // SAFETY: 同上。
                visit(unsafe { TaggedValue::from_bits(bits) });
                count += 1;
            }
        }
        count
    }

    #[inline]
    pub fn pending_dirty_count(&self) -> usize {
        self.local_buffer.len() + self.inbox.pending_count()
    }

    /// 非 Cons 对象单槽写后屏障（写入 `owner.slot = child` 之后调用）。
    #[inline(always)]
    pub unsafe fn barrier_noncons_slot_in_mode(
        &mut self,
        owner: TaggedValue,
        header: *const GcHeader,
        child: TaggedValue,
        concurrent: bool,
    ) -> bool {
        if !needs_barrier_child(child) {
            return false;
        }
        if concurrent {
            // 仅并发标记期禁止编译器把 state load 重排到 store 之前
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
        }
        let threshold = DEFAULT_BLACK_THRESHOLD;
        // SAFETY: 调用方保证 `header` 指向存活的非 Cons 堆对象。
        let state = unsafe { load_noncons_state(header) };
        if state >= threshold {
            // SAFETY: 同上。
            return unsafe { self.barrier_noncons_slow(owner, header, threshold, concurrent) };
        }
        false
    }

    /// 兼容单元测试的默认签名。
    #[inline(always)]
    pub unsafe fn barrier_noncons_slot(
        &mut self,
        owner: TaggedValue,
        header: *const GcHeader,
        child: TaggedValue,
    ) -> bool {
        unsafe { self.barrier_noncons_slot_in_mode(owner, header, child, true) }
    }

    /// 非 Cons 对象批量写入屏障。
    #[inline(always)]
    pub unsafe fn barrier_noncons_bulk_in_mode(
        &mut self,
        owner: TaggedValue,
        header: *const GcHeader,
        concurrent: bool,
    ) -> bool {
        if concurrent {
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
        }
        let threshold = DEFAULT_BLACK_THRESHOLD;
        // SAFETY: 调用方保证 `header` 指向存活的非 Cons 堆对象。
        let state = unsafe { load_noncons_state(header) };
        if state >= threshold {
            // SAFETY: 同上。
            return unsafe { self.barrier_noncons_slow(owner, header, threshold, concurrent) };
        }
        false
    }

    #[cold]
    #[inline(never)]
    unsafe fn barrier_noncons_slow(
        &mut self,
        owner: TaggedValue,
        header: *const GcHeader,
        threshold: u8,
        concurrent: bool,
    ) -> bool {
        // SAFETY: 调用方保证 `header` 有效。
        let slot = unsafe { &(*header).riptide_state };
        if try_re_grey_in_mode(slot, threshold, concurrent) {
            self.slow_hits.fetch_add(1, Ordering::Relaxed);
            self.record_dirty_bits_in_mode(owner.bits(), concurrent);
            return true;
        }
        false
    }

    /// Cons 对象单槽写后屏障（写入 `car`/`cdr` 之后调用）。
    #[inline(always)]
    pub fn barrier_cons_slot_in_mode(
        &mut self,
        owner: TaggedValue,
        state_slot: &AtomicU8,
        child: TaggedValue,
        concurrent: bool,
    ) -> bool {
        if !needs_barrier_child(child) {
            return false;
        }
        if concurrent {
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
        }
        let threshold = DEFAULT_BLACK_THRESHOLD;
        if state_slot.load(Ordering::Relaxed) >= threshold {
            return self.barrier_cons_slow(owner, state_slot, threshold, concurrent);
        }
        false
    }

    /// Cons 对象批量写入屏障。
    #[inline(always)]
    pub fn barrier_cons_bulk_in_mode(
        &mut self,
        owner: TaggedValue,
        state_slot: &AtomicU8,
        concurrent: bool,
    ) -> bool {
        if concurrent {
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
        }
        let threshold = DEFAULT_BLACK_THRESHOLD;
        if state_slot.load(Ordering::Relaxed) >= threshold {
            return self.barrier_cons_slow(owner, state_slot, threshold, concurrent);
        }
        false
    }

    #[cold]
    #[inline(never)]
    fn barrier_cons_slow(
        &mut self,
        owner: TaggedValue,
        state_slot: &AtomicU8,
        threshold: u8,
        concurrent: bool,
    ) -> bool {
        if try_re_grey_in_mode(state_slot, threshold, concurrent) {
            self.slow_hits.fetch_add(1, Ordering::Relaxed);
            self.record_dirty_bits_in_mode(owner.bits(), concurrent);
            return true;
        }
        false
    }

    /// **仅并发标记期**：根槽位（symbol value/function/plist）写入新值时的 Dijkstra 根屏障。
    #[inline]
    pub fn record_root_new_value(&mut self, new_value: TaggedValue) {
        if !needs_barrier_child(new_value) {
            return;
        }
        self.root_write_hits.fetch_add(1, Ordering::Relaxed);
        self.record_dirty_bits_in_mode(new_value.bits(), true);
    }

    /// **仅并发标记期**：新生对象着色与入队辅助（单测与非 Cons 路径使用）。
    #[inline]
    pub fn stamp_newborn(
        &mut self,
        owner: TaggedValue,
        state_slot: &AtomicU8,
        concurrent_marking: bool,
        has_heap_children: bool,
    ) {
        if !concurrent_marking {
            state_slot.store(DEFINITELY_WHITE, Ordering::Relaxed);
            return;
        }
        if has_heap_children {
            state_slot.store(POSSIBLY_GREY, Ordering::Release);
            self.newborn_grey_hits.fetch_add(1, Ordering::Relaxed);
            self.record_dirty_bits_in_mode(owner.bits(), true);
        } else {
            state_slot.store(POSSIBLY_BLACK, Ordering::Release);
        }
    }

    #[inline]
    pub fn stamp_permanent(state_slot: &AtomicU8) {
        state_slot.store(PERMANENT_BLACK, Ordering::Release);
    }

    #[inline]
    pub fn slow_hits(&self) -> u64 {
        self.slow_hits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn root_write_hits(&self) -> u64 {
        self.root_write_hits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn newborn_grey_hits(&self) -> u64 {
        self.newborn_grey_hits.load(Ordering::Relaxed)
    }
}

impl Default for RiptideBarrierState {
    fn default() -> Self {
        Self::new()
    }
}
