//! 顶层长生命周期增量状态宿主（`WindowManager` 三桶状态托管与全生命周期收口）。
//!
//! 贯彻三元正交分层：`WindowManager [状态宿主/路由] × IncDSL [纯无状态逻辑] × Interpreter [按次策略]`：
//! - 宿主自身**不实现 `ReflectAlgebra`**，不在内部堆砌 `enum Mode` 分支；
//! - 将跨帧中间状态按 Emacs 真实归属域拆分为三桶（Frame / Buffer / Window），避免多分屏重复计算与
//!   Rust `&mut` 双借用冲突；
//! - 内嵌私有单调 [`RevClock`]，统一收口轮次推进、自动失效、GC 弃根保截断与关窗/杀 Buffer RAII 自动取消。

use crate::contracts::{RevClock, RevId, RevLease};
use std::collections::HashMap;
use std::hash::Hash;

/// 可响应 GC 前统一弃根的状态桶契约（释放过期值强引用，保留无 GC 根 `cutoff_key`）。
pub trait StaleRootDroppable {
    /// 清理所有过期槽位的值本体，返回本次实际弃根的槽位个数。
    fn drop_stale_gc_roots(&mut self) -> usize;
}

/// 泛型三桶增量运行时宿主（在编辑器主线中特化为 `WindowManager`）。
#[derive(Debug)]
pub struct IncrementalWindowManager<FId, BId, WId, FState, BState, WState> {
    clock: RevClock,
    frames: HashMap<FId, FState>,
    buffers: HashMap<BId, BState>,
    windows: HashMap<WId, WState>,
}

impl<FId, BId, WId, FState, BState, WState> Default
    for IncrementalWindowManager<FId, BId, WId, FState, BState, WState>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<FId, BId, WId, FState, BState, WState>
    IncrementalWindowManager<FId, BId, WId, FState, BState, WState>
{
    pub fn new() -> Self {
        Self {
            clock: RevClock::new(),
            frames: HashMap::new(),
            buffers: HashMap::new(),
            windows: HashMap::new(),
        }
    }

    /// 访问只读根单调时钟。
    #[inline]
    pub fn clock(&self) -> &RevClock {
        &self.clock
    }

    /// 访问可变根单调时钟（仅供宿主推进门禁调用）。
    #[inline]
    pub fn clock_mut(&mut self) -> &mut RevClock {
        &mut self.clock
    }

    /// 推进到下一有效轮次并自动令全部历史 [`RevLease`] 失效。
    #[inline]
    pub fn advance_rev(&mut self) -> RevLease {
        self.clock.advance()
    }

    /// 立即令全部旧 [`RevLease`] 失效（不返回新租约，用于进入写阶段）。
    #[inline]
    pub fn invalidate_rev(&mut self) {
        self.clock.invalidate();
    }

    /// 读取当前最新活跃轮次的租约。
    #[inline]
    pub fn current_rev_lease(&self) -> RevLease {
        self.clock.current_lease()
    }

    /// 只读查看当前最新轮次序号。
    #[inline]
    pub fn current_rev_id(&self) -> RevId {
        self.clock.current_rev_id()
    }

    #[inline]
    pub fn frames(&self) -> &HashMap<FId, FState> {
        &self.frames
    }

    #[inline]
    pub fn buffers(&self) -> &HashMap<BId, BState> {
        &self.buffers
    }

    #[inline]
    pub fn windows(&self) -> &HashMap<WId, WState> {
        &self.windows
    }
}

impl<FId, BId, WId, FState, BState, WState>
    IncrementalWindowManager<FId, BId, WId, FState, BState, WState>
where
    FId: Eq + Hash,
    BId: Eq + Hash,
    WId: Eq + Hash,
{
    pub fn insert_frame(&mut self, id: FId, state: FState) -> Option<FState> {
        self.frames.insert(id, state)
    }

    pub fn insert_buffer(&mut self, id: BId, state: BState) -> Option<BState> {
        self.buffers.insert(id, state)
    }

    pub fn insert_window(&mut self, id: WId, state: WState) -> Option<WState> {
        self.windows.insert(id, state)
    }

    #[inline]
    pub fn frame_mut(&mut self, id: &FId) -> Option<&mut FState> {
        self.frames.get_mut(id)
    }

    #[inline]
    pub fn buffer_mut(&mut self, id: &BId) -> Option<&mut BState> {
        self.buffers.get_mut(id)
    }

    #[inline]
    pub fn window_mut(&mut self, id: &WId) -> Option<&mut WState> {
        self.windows.get_mut(id)
    }

    /// 零 `RefCell` 同时借出互不相交的两个窗口状态（供多窗 `join` 使用）。
    #[inline]
    pub fn disjoint_windows_mut(&mut self, a: &WId, b: &WId) -> Option<(&mut WState, &mut WState)> {
        let [wa, wb] = self.windows.get_disjoint_mut([a, b]);
        Some((wa?, wb?))
    }

    /// 关窗销毁：直接 Drop 对应窗口状态，RAII 自动取消下属 `FlightScope` 全部在途作业。
    #[inline]
    pub fn remove_window(&mut self, id: &WId) -> Option<WState> {
        self.windows.remove(id)
    }

    /// 杀 Buffer 销毁：直接 Drop 对应 Buffer 状态，RAII 自动取消共享后台作业。
    #[inline]
    pub fn remove_buffer(&mut self, id: &BId) -> Option<BState> {
        self.buffers.remove(id)
    }

    /// 关 Frame 销毁。
    #[inline]
    pub fn remove_frame(&mut self, id: &FId) -> Option<FState> {
        self.frames.remove(id)
    }
}

impl<FId, BId, WId, FState, BState, WState>
    IncrementalWindowManager<FId, BId, WId, FState, BState, WState>
where
    FState: StaleRootDroppable,
    BState: StaleRootDroppable,
    WState: StaleRootDroppable,
{
    /// GC 标记前一键弃根：遍历三桶全部槽位释放过期强引用，完整保留无 GC 根 `cutoff_key`。
    pub fn drop_stale_gc_roots(&mut self) -> usize {
        let mut dropped = 0;
        for f in self.frames.values_mut() {
            dropped += f.drop_stale_gc_roots();
        }
        for b in self.buffers.values_mut() {
            dropped += b.drop_stale_gc_roots();
        }
        for w in self.windows.values_mut() {
            dropped += w.drop_stale_gc_roots();
        }
        dropped
    }
}
