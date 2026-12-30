//! 顶层长生命周期增量状态宿主（`WindowManager` 三桶状态托管与全生命周期收口）。
//!
//! 贯彻三元正交分层：`WindowManager [状态宿主/路由] × IncDSL [纯无状态逻辑] × Interpreter [按次策略]`：
//! - 宿主自身**不实现 `ReflectAlgebra`**，不在内部堆砌 `enum Mode` 分支；
//! - 将跨帧中间状态按 Emacs 真实归属域拆分为三桶（Frame / Buffer / Window），避免多分屏重复计算与
//!   Rust `&mut` 双借用冲突；
//! - 统一收口 `StabilizeRev` 递增、GC 弃根保截断与关窗/杀 Buffer RAII 自动取消。

use crate::contracts::StabilizeRev;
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
    rev: StabilizeRev,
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
            rev: StabilizeRev(0),
            frames: HashMap::new(),
            buffers: HashMap::new(),
            windows: HashMap::new(),
        }
    }

    /// 分配下一个单调递增稳定化轮次（保证非零）。
    #[inline]
    pub fn next_rev(&mut self) -> StabilizeRev {
        self.rev.bump()
    }

    /// 读取当前最新稳定化轮次。
    #[inline]
    pub fn current_rev(&self) -> StabilizeRev {
        self.rev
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
