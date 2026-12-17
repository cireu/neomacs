//! 新一代持久化增量块级排版视图 [`BodyView`]（`SumTreeView<BodyBlockModel>`）。
//!
//! 将 Buffer 排版建模为基于 [`BufferSnapshot`](neovm_core::buffer::BufferSnapshot) 的延迟增量物化视图：
//! 1. **50 万行大文件秒开虚拟化**：`LAZY_VIRTUALIZED = true`，冷建或全局上下文变更时 $O(1)$
//!    折叠为单个 [`BlockSlot::Unmeasured`] 占位叶，仅按视口 + DisplayPort 按需填实；
//! 2. **`ABCD -> AFBCDE` 子树零拷贝直通**：中段插入/删除仅标脏受影响逻辑块，前后未触碰块
//!    直接沿用原 `Arc<SceneBlock>`（`block_id` 不变，零重排）；
//! 3. **多核 Rayon 并行爆算**：视口内脏块数达到 `PAR_THRESHOLD_BLOCKS` 自动在专用
//!    [`MvComputePool`](neovm_core::mv_pool::MvComputePool) 上并行排版，每 worker 独占无锁
//!    [`LineLayoutCache`] + [`RunCache`]；
//! 4. **与 Elisp 无锁协同**：开启 `require_fontified` 时利用 `TextPropsSnapshot` 的 $O(\log N)$
//!    `all_fontified` 幺半群秒检未着色段，立即返回 `HostEffectReq::NeedFontify` 交由主线程着色；
//! 5. **$O(\log N)$ 像素/字节双维寻址**：`LayoutSummary` 采用整数毫像素（`height_milli_px: u64`）
//!    确保严格幺半群结合律，支持 `seek_y_px` 毫秒级滚动条跳转。

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use neovm_core::buffer::{
    BufferSnapshot, EmacsBytePos, EmacsByteRange, OvlDomainMask, PropDomainMask, WalInterest,
};
use neovm_core::define_soa_summary;
use neovm_core::mv::{
    ComputePriority, HostEffectReq, MvSlot, MvStep, SmallVec, SumTreeView, TreeBlockModel,
};
use neovm_core::sum_tree::{Bias, Dimension, TreeItem};

use super::iterator::LineWrapMode;
use super::line_cache::{
    CachedGlyphAdvance, CachedLineMetrics, GlyphWidthKind, LONG_LINE_SPLIT_THRESHOLD,
    LineCacheKey, LineLayoutCache, RunCache,
};

static NEXT_SCENE_BLOCK_ID: AtomicU64 = AtomicU64::new(1);

/// 单个已排版视觉行的轻量纯值布局结果（无 GC 句柄，可直接投影为 Scene IR）。
#[derive(Clone, Debug, PartialEq)]
pub struct BodyVisualLine {
    pub byte_start: usize,
    pub byte_end: usize,
    pub width_px: f32,
    pub height_px: f32,
    pub wrapped: bool,
    pub truncated: bool,
    pub style_fingerprint: u64,
}

/// 不可变已测量排版块（作为 `SumTree` 叶子，未脏子树直接零拷贝共享 `Arc<SceneBlock>`）。
#[derive(Clone, Debug)]
pub struct SceneBlock {
    /// 单调递增构建序号：未重算块的 `block_id` 跨编辑保持不变（可供测试断言零重排复用）。
    pub block_id: u64,
    pub buf_bytes: usize,
    pub buf_chars: usize,
    pub logical_lines: usize,
    pub visual_rows: usize,
    pub height_px: f32,
    pub max_width_px: f32,
    pub lines: Vec<BodyVisualLine>,
}

/// `BodyView` 持久化 `SumTree` 的叶子槽位：未测占位块 vs 已测不可变 Scene 块。
#[derive(Clone, Debug)]
pub enum BlockSlot {
    Unmeasured {
        buf_bytes: usize,
        estimated_height_milli_px: u64,
    },
    Measured(Arc<SceneBlock>),
}

impl BlockSlot {
    #[inline]
    pub fn buf_bytes(&self) -> usize {
        match self {
            Self::Unmeasured { buf_bytes, .. } => *buf_bytes,
            Self::Measured(b) => b.buf_bytes,
        }
    }

    #[inline]
    pub fn is_measured(&self) -> bool {
        matches!(self, Self::Measured(_))
    }

    #[inline]
    pub fn measured_block(&self) -> Option<&Arc<SceneBlock>> {
        match self {
            Self::Measured(b) => Some(b),
            Self::Unmeasured { .. } => None,
        }
    }
}

define_soa_summary! {
    /// `BodyView` 内联定长 SoA 幺半群摘要（高度/宽度使用整数毫像素，严守结合律无浮点漂移）。
    pub struct LayoutSummary / LayoutSummarySoa {
        pub buf_bytes: usize,
        pub visual_rows: usize,
        pub height_milli_px: u64,
        pub max_width_milli_px: u64,
        pub unmeasured_blocks: usize,
        pub measured_blocks: usize,
    }
    zero = Self {
        buf_bytes: 0,
        visual_rows: 0,
        height_milli_px: 0,
        max_width_milli_px: 0,
        unmeasured_blocks: 0,
        measured_blocks: 0,
    };
    add(a, b) = Self {
        buf_bytes: a.buf_bytes + b.buf_bytes,
        visual_rows: a.visual_rows + b.visual_rows,
        height_milli_px: a.height_milli_px + b.height_milli_px,
        max_width_milli_px: if a.max_width_milli_px >= b.max_width_milli_px {
            a.max_width_milli_px
        } else {
            b.max_width_milli_px
        },
        unmeasured_blocks: a.unmeasured_blocks + b.unmeasured_blocks,
        measured_blocks: a.measured_blocks + b.measured_blocks,
    };
}

#[inline]
fn px_to_milli(px: f32) -> u64 {
    (px.max(0.0) * 1000.0).round() as u64
}

impl TreeItem for BlockSlot {
    type Summary = LayoutSummary;

    #[inline]
    fn summary(&self) -> Self::Summary {
        match self {
            Self::Unmeasured {
                buf_bytes,
                estimated_height_milli_px,
            } => LayoutSummary {
                buf_bytes: *buf_bytes,
                visual_rows: 0,
                height_milli_px: *estimated_height_milli_px,
                max_width_milli_px: 0,
                unmeasured_blocks: 1,
                measured_blocks: 0,
            },
            Self::Measured(block) => LayoutSummary {
                buf_bytes: block.buf_bytes,
                visual_rows: block.visual_rows,
                height_milli_px: px_to_milli(block.height_px),
                max_width_milli_px: px_to_milli(block.max_width_px),
                unmeasured_blocks: 0,
                measured_blocks: 1,
            },
        }
    }
}

/// 字节寻址维度（供 `SumTreeView` 增量 WAL 标脏与按视口字节窗口物化）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct BodyByteDim(pub usize);

impl Dimension<LayoutSummary> for BodyByteDim {
    #[inline]
    fn from_summary(summary: &LayoutSummary) -> Self {
        Self(summary.buf_bytes)
    }

    #[inline]
    fn add_summary(self, summary: &LayoutSummary) -> Self {
        Self(self.0 + summary.buf_bytes)
    }
}

/// 纵向像素寻址维度（供滚动条 $O(\log N)$ 按 Y 像素坐标直接定位块）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct BodyHeightDim(pub u64);

impl Dimension<LayoutSummary> for BodyHeightDim {
    #[inline]
    fn from_summary(summary: &LayoutSummary) -> Self {
        Self(summary.height_milli_px)
    }

    #[inline]
    fn add_summary(self, summary: &LayoutSummary) -> Self {
        Self(self.0 + summary.height_milli_px)
    }
}

/// 决定 `BodyView` 语义有效性的窗口级排版上下文指纹。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BodyLayoutContext {
    pub window_id: u64,
    pub window_bits: Option<u64>,
    pub text_area_width_px_bits: u32,
    pub char_width_px_bits: u32,
    pub line_height_px_bits: u32,
    pub wrap_mode: LineWrapMode,
    pub tab_width: u16,
    pub font_epoch: u64,
    pub display_vars_hash: u64,
    /// 为 `true` 时，遇到未着色区间立即通过 `HostEffectReq::NeedFontify` 交还主线程着色。
    pub require_fontified: bool,
}

impl Default for BodyLayoutContext {
    fn default() -> Self {
        Self {
            window_id: 1,
            window_bits: None,
            text_area_width_px_bits: 640.0f32.to_bits(),
            char_width_px_bits: 8.0f32.to_bits(),
            line_height_px_bits: 16.0f32.to_bits(),
            wrap_mode: LineWrapMode::WindowWrap,
            tab_width: 8,
            font_epoch: 1,
            display_vars_hash: 0,
            require_fontified: false,
        }
    }
}

impl BodyLayoutContext {
    #[inline]
    pub fn text_area_width_px(&self) -> f32 {
        f32::from_bits(self.text_area_width_px_bits).max(16.0)
    }

    #[inline]
    pub fn char_width_px(&self) -> f32 {
        f32::from_bits(self.char_width_px_bits).max(1.0)
    }

    #[inline]
    pub fn line_height_px(&self) -> f32 {
        f32::from_bits(self.line_height_px_bits).max(1.0)
    }

    #[inline]
    fn wrap_mode_code(&self) -> u8 {
        match self.wrap_mode {
            LineWrapMode::WindowWrap => 0,
            LineWrapMode::WordWrap => 1,
            LineWrapMode::Truncate => 2,
        }
    }
}

/// Rayon worker 线程局部无锁暂存（每 worker 持有独立两级缓存与行组装缓冲，零锁争用）。
#[derive(Default)]
pub struct BodyWorkerScratch {
    pub line_cache: LineLayoutCache,
    pub run_cache: RunCache,
    line_buf: Vec<u8>,
}

/// `BodyView` 的声明式块模型（接入泛型 `SumTreeView<BodyBlockModel>` 自动获得多核并行与子树复用）。
#[derive(Clone, Debug, Default)]
pub struct BodyBlockModel;

impl TreeBlockModel for BodyBlockModel {
    type Snapshot = BufferSnapshot;
    type Context = BodyLayoutContext;
    type Leaf = BlockSlot;
    type ByteDim = BodyByteDim;
    type WorkerScratch = BodyWorkerScratch;

    const INTEREST: WalInterest = WalInterest::TEXT
        .union(WalInterest::PROP_DISPLAY)
        .union(WalInterest::PROP_OTHER)
        .union(WalInterest::OVERLAY)
        .union(WalInterest::DISPLAY_VARS);
    const PRIORITY: ComputePriority = ComputePriority::Urgent;
    /// 视口内脏块数 >= 4 自动交由专用 Rayon `MvComputePool` 多核并行排版。
    const PAR_THRESHOLD_BLOCKS: usize = 4;
    /// 虚拟化壳开关：推倒/全局变宽时 O(1) 折叠回单占位叶，50 万行大文件秒开。
    const LAZY_VIRTUALIZED: bool = true;
    const CHUNK_BYTES: usize = 2048;

    #[inline]
    fn snapshot_byte_len(snap: &Self::Snapshot) -> usize {
        snap.total_bytes()
    }

    #[inline]
    fn byte_dim(bytes: usize) -> Self::ByteDim {
        BodyByteDim(bytes)
    }

    #[inline]
    fn leaf_byte_len(leaf: &Self::Leaf) -> usize {
        leaf.buf_bytes()
    }

    #[inline]
    fn is_dirty_leaf(leaf: &Self::Leaf) -> bool {
        matches!(leaf, BlockSlot::Unmeasured { .. })
    }

    fn dirty_placeholder(
        buf_bytes: usize,
        _snap: &Self::Snapshot,
        ctx: &Self::Context,
    ) -> Self::Leaf {
        // 按每行约 48 字节粗估未测冷块高度（供滚动条比例估算，真正滚到视口即替换为精确值）。
        let est_lines = buf_bytes.div_ceil(48).max(1) as f32;
        let est_height = est_lines * ctx.line_height_px();
        BlockSlot::Unmeasured {
            buf_bytes,
            estimated_height_milli_px: px_to_milli(est_height),
        }
    }

    fn expand_dirty_range(
        range: EmacsByteRange,
        snap: &Self::Snapshot,
        _ctx: &Self::Context,
    ) -> EmacsByteRange {
        let total = snap.total_bytes();
        let lo = range.start().get().min(total);
        let hi = range.end().get().min(total).max(lo);
        let line_start = snap.text.prev_newline(lo, 0).map_or(0, |nl| nl + 1);
        let line_end = snap.text.next_newline(hi, total).map_or(total, |nl| nl + 1);
        EmacsByteRange::new(EmacsBytePos::new(line_start), EmacsBytePos::new(line_end))
    }

    fn compute_chunk(
        snap: &Self::Snapshot,
        ctx: &Self::Context,
        range: EmacsByteRange,
        scratch: &mut Self::WorkerScratch,
    ) -> MvStep<SmallVec<[Self::Leaf; 4]>> {
        let start_b = range.start().get();
        let end_b = range.end().get().min(snap.total_bytes());
        if start_b >= end_b {
            return MvStep::Ready(SmallVec::new());
        }

        // 1. 若启用着色前置检查，利用 O(log N) `all_fontified` 幺半群秒检未着色段
        if ctx.require_fontified {
            let start_c = if snap.is_all_ascii() || !snap.is_multibyte() {
                start_b
            } else {
                snap.text.byte_to_char(start_b)
            };
            let end_c = if snap.is_all_ascii() || !snap.is_multibyte() {
                end_b
            } else {
                snap.text.byte_to_char(end_b)
            };
            if snap.first_unfontified_char_pos(start_c, end_c).is_some() {
                return MvStep::NeedHostEffect(HostEffectReq::NeedFontify(range));
            }
        }

        // 2. 通过 3-Way Sort-Merge Join `SpanScan` 零拷贝流式消费文本 + 属性 + Overlay
        let mut lines: Vec<BodyVisualLine> = Vec::new();
        let mut buf_chars = 0usize;
        let mut logical_lines = 0usize;
        let mut total_visual_rows = 0usize;
        let mut total_height_px = 0.0f32;
        let mut max_width_px = 0.0f32;

        let mut cur_line_start = start_b;
        let mut cur_line_style_fp = 0u64;
        scratch.line_buf.clear();

        let flush_line = |line_bytes: &[u8],
                          line_start: usize,
                          line_end: usize,
                          style_fp: u64,
                          scratch_line: &mut LineLayoutCache,
                          scratch_run: &mut RunCache,
                          lines: &mut Vec<BodyVisualLine>,
                          total_visual_rows: &mut usize,
                          total_height_px: &mut f32,
                          max_width_px: &mut f32| {
            let wrap_w = ctx.text_area_width_px();
            let char_w = ctx.char_width_px();
            let line_h = ctx.line_height_px();
            let tab_w = ctx.tab_width.max(1) as f32 * char_w;

            let measure_slice = |seg: &[u8]| -> CachedLineMetrics {
                let mut w = 0.0f32;
                let mut advances = Vec::with_capacity(seg.len());
                for &b in seg {
                    let adv = if b == b'\t' {
                        let next_stop = ((w / tab_w).floor() + 1.0) * tab_w;
                        (next_stop - w).max(char_w)
                    } else if b < 0x80 {
                        char_w
                    } else {
                        char_w
                    };
                    w += adv;
                    advances.push(CachedGlyphAdvance {
                        ch: b as char,
                        byte_len: 1,
                        width_px: adv,
                        width_kind: GlyphWidthKind::OrdinaryChar,
                    });
                }
                let rows = match ctx.wrap_mode {
                    LineWrapMode::Truncate => 1u32,
                    LineWrapMode::WindowWrap | LineWrapMode::WordWrap => {
                        if w <= wrap_w {
                            1
                        } else {
                            (w / wrap_w).ceil().max(1.0) as u32
                        }
                    }
                };
                CachedLineMetrics {
                    total_width_px: w,
                    height_px: (rows as f32) * line_h,
                    ascent_px: line_h * 0.75,
                    descent_px: line_h * 0.25,
                    visual_row_count: rows,
                    advances,
                }
            };

            let (width_px, visual_rows, height_px) = if line_bytes.len() < LONG_LINE_SPLIT_THRESHOLD {
                let key = LineCacheKey::compute(
                    ctx.font_epoch,
                    wrap_w,
                    ctx.wrap_mode_code(),
                    ctx.tab_width,
                    style_fp,
                    line_bytes,
                );
                let m = scratch_line.get_or_insert_with(key, line_bytes, || measure_slice(line_bytes));
                (m.total_width_px, m.visual_row_count as usize, m.height_px)
            } else {
                // 超长行走 Safe-to-Break 分段 `RunCache`，单字符编辑仅重算 1 段
                let mut sum_w = 0.0f32;
                for seg in RunCache::split_safe_to_break(line_bytes) {
                    let m = scratch_run.get_or_insert_segment(
                        ctx.font_epoch,
                        style_fp,
                        seg,
                        || measure_slice(seg),
                    );
                    sum_w += m.total_width_px;
                }
                let rows = match ctx.wrap_mode {
                    LineWrapMode::Truncate => 1usize,
                    LineWrapMode::WindowWrap | LineWrapMode::WordWrap => {
                        (sum_w / wrap_w).ceil().max(1.0) as usize
                    }
                };
                (sum_w, rows, (rows as f32) * line_h)
            };

            let truncated = ctx.wrap_mode == LineWrapMode::Truncate && width_px > wrap_w;
            let wrapped = visual_rows > 1;
            *total_visual_rows += visual_rows;
            *total_height_px += height_px;
            if width_px > *max_width_px {
                *max_width_px = width_px;
            }
            lines.push(BodyVisualLine {
                byte_start: line_start,
                byte_end: line_end,
                width_px,
                height_px,
                wrapped,
                truncated,
                style_fingerprint: style_fp,
            });
        };

        for span in snap.span_scan(
            range,
            ctx.window_bits,
            PropDomainMask::DISPLAY_ALL.union(PropDomainMask::FONTIFIED),
            OvlDomainMask::RENDER_ALL,
        ) {
            buf_chars += span.char_end - span.char_start;
            // 不可见文本直接折叠（0 宽不产生字形）
            let invisible =
                span.prop_style.invisible || span.active_overlays.iter().any(|ov| ov.invisible);
            if invisible {
                continue;
            }
            let span_fp = span.prop_style.face_bits
                ^ span.prop_style.display_bits.rotate_left(13)
                ^ span
                    .active_overlays
                    .first()
                    .map_or(0, |ov| ov.face_bits.rotate_left(29));
            cur_line_style_fp ^= span_fp;

            let bytes = span.bytes;
            let mut local = 0usize;
            while local < bytes.len() {
                if let Some(nl) = memchr::memchr(b'\n', &bytes[local..]) {
                    scratch.line_buf.extend_from_slice(&bytes[local..local + nl]);
                    let line_end = span.byte_range.start().get() + local + nl + 1;
                    logical_lines += 1;
                    flush_line(
                        &scratch.line_buf,
                        cur_line_start,
                        line_end,
                        cur_line_style_fp,
                        &mut scratch.line_cache,
                        &mut scratch.run_cache,
                        &mut lines,
                        &mut total_visual_rows,
                        &mut total_height_px,
                        &mut max_width_px,
                    );
                    scratch.line_buf.clear();
                    cur_line_start = line_end;
                    cur_line_style_fp = 0;
                    local += nl + 1;
                } else {
                    scratch.line_buf.extend_from_slice(&bytes[local..]);
                    break;
                }
            }
        }

        if !scratch.line_buf.is_empty() || lines.is_empty() {
            logical_lines += 1;
            flush_line(
                &scratch.line_buf,
                cur_line_start,
                end_b,
                cur_line_style_fp,
                &mut scratch.line_cache,
                &mut scratch.run_cache,
                &mut lines,
                &mut total_visual_rows,
                &mut total_height_px,
                &mut max_width_px,
            );
            scratch.line_buf.clear();
        }

        let block = Arc::new(SceneBlock {
            block_id: NEXT_SCENE_BLOCK_ID.fetch_add(1, Ordering::Relaxed),
            buf_bytes: end_b - start_b,
            buf_chars,
            logical_lines,
            visual_rows: total_visual_rows,
            height_px: total_height_px,
            max_width_px,
            lines,
        });
        let mut out = SmallVec::new();
        out.push(BlockSlot::Measured(block));
        MvStep::Ready(out)
    }
}

/// 窗口主文本区持久化增量物化视图类型。
pub type BodyView = SumTreeView<BodyBlockModel>;
/// 托管 [`BodyView`] 的统一增量驱动槽。
pub type BodyViewSlot = MvSlot<BodyView>;

/// [`BodyView`] 专用几何查询扩展方法。
pub trait BodyViewExt {
    fn total_height_px(&self) -> f32;
    fn max_width_px(&self) -> f32;
    fn total_visual_rows(&self) -> usize;
    fn measured_block_count(&self) -> usize;
    fn unmeasured_block_count(&self) -> usize;
    /// $O(\log N)$ 按纵向像素偏移定位命中的叶子索引与前驱字节偏移（滚动条秒跳）。
    fn seek_y_px(&self, target_y_px: f32) -> Option<(usize, usize, f32)>;
}

impl BodyViewExt for BodyView {
    #[inline]
    fn total_height_px(&self) -> f32 {
        (self.tree.summary().height_milli_px as f32) / 1000.0
    }

    #[inline]
    fn max_width_px(&self) -> f32 {
        (self.tree.summary().max_width_milli_px as f32) / 1000.0
    }

    #[inline]
    fn total_visual_rows(&self) -> usize {
        self.tree.summary().visual_rows
    }

    #[inline]
    fn measured_block_count(&self) -> usize {
        self.tree.summary().measured_blocks
    }

    #[inline]
    fn unmeasured_block_count(&self) -> usize {
        self.tree.summary().unmeasured_blocks
    }

    fn seek_y_px(&self, target_y_px: f32) -> Option<(usize, usize, f32)> {
        let target = BodyHeightDim(px_to_milli(target_y_px));
        let (idx, prefix, _) = self.tree.seek(target, Bias::Right)?;
        Some((idx, prefix.buf_bytes, (prefix.height_milli_px as f32) / 1000.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neovm_core::Context;
    use neovm_core::buffer::{Buffer, BufferId};
    use neovm_core::mv::{MaterializedView, SyncStatus, TreeDemand};
    use neovm_core::mv_pool::{CancelToken, MvComputePool};
    use neovm_core::Value;
    use std::time::Duration;

    fn make_context_with_buffer(content: &str) -> (Context, BufferId) {
        let mut eval = Context::new(
            neovm_core::emacs_core::eval_hook_installers::install_eval_hooks(),
        );
        let id = eval.edit.buffers.create_buffer("*body-view-test*");
        let buf = eval.edit.buffers.get_mut(id).expect("buffer exists");
        buf.insert(content);
        (eval, id)
    }

    #[test]
    fn body_view_virtualizes_large_buffer_reuses_untouched_blocks_and_parallelizes_on_rayon() {
        // 1. 构造 64 KiB 多行文本（~32 个 2KiB 块），验证冷建 O(1) 懒虚拟化（仅 1 个 Unmeasured 占位叶）
        let line = "fn example_line(x: usize) -> usize { x + 1 }\n"; // 45 bytes
        let text = line.repeat(1500); // 67,500 bytes
        let (mut eval, buf_id) = make_context_with_buffer(&text);
        let snap1 = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();

        let pool = MvComputePool::with_threads(2);
        let ctx = BodyLayoutContext::default();
        let cancel = CancelToken::never();
        let mut view = BodyView::rebuild(&snap1, &ctx, &pool, &cancel).unwrap();
        assert_eq!(view.measured_block_count(), 0);
        assert_eq!(view.unmeasured_block_count(), 1);

        // 2. 仅填实前 16 KiB 视口（8 块 >= PAR_THRESHOLD_BLOCKS=4 走 Rayon 并行排版！）
        let vp = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(16 * 1024),
        ));
        assert_eq!(view.materialize(&snap1, &ctx, &vp, &pool, &cancel), MvStep::Ready(()));
        assert_eq!(view.measured_block_count(), 8);
        assert_eq!(view.unmeasured_block_count(), 1); // 后方 51 KiB 仍保持单个冷占位叶！
        assert!(view.total_visual_rows() > 300);

        // 记录第 2..8 块的不可变 block_id
        let ids_before: Vec<u64> = (2..8)
            .map(|i| view.tree.get(i).unwrap().measured_block().unwrap().block_id)
            .collect();

        // 3. 在第 0 块（字节 10）插入 12 字节（ABCD -> AFBCDE），通过 WAL 增量标脏并重新物化视口
        let (snap2, entries) = {
            let buf: &mut Buffer = eval.edit.buffers.get_mut(buf_id).unwrap();
            let l0 = buf.wal_lsn();
            buf.goto_emacs_byte_pos(EmacsBytePos::new(10));
            buf.insert("INSERTED_12!");
            let snap2 = buf.capture_snapshot();
            let entries = match buf.wal_slice_since(l0) {
                neovm_core::buffer::OwnedWalSlice::Incremental(v) => v,
                other => panic!("expected incremental WAL, got {other:?}"),
            };
            (snap2, entries)
        };
        assert_eq!(
            view.apply_wal(&snap2, &ctx, &entries),
            neovm_core::mv::WalApplyOutcome::Applied
        );
        assert_eq!(view.materialize(&snap2, &ctx, &vp, &pool, &cancel), MvStep::Ready(()));

        // 断言第 2..8 块 100% 沿用旧 Arc<SceneBlock>（block_id 零变化，未重排）！
        let ids_after: Vec<u64> = view
            .tree
            .iter()
            .filter_map(|slot| slot.measured_block().map(|b| b.block_id))
            .filter(|id| ids_before.contains(id))
            .collect();
        assert_eq!(ids_after, ids_before, "untouched blocks must reuse Arc<SceneBlock>");

        // 4. 验证 O(log N) seek_y_px 滚动条定位
        let mid_y = view.total_height_px() * 0.25;
        let (idx, byte_off, y_off) = view.seek_y_px(mid_y).expect("seek_y_px must hit");
        assert!(idx > 0 && byte_off > 0 && y_off <= mid_y);
    }

    #[test]
    fn body_view_emits_need_fontify_and_resumes_after_fontification() {
        let (mut eval, buf_id) = make_context_with_buffer(&"hello world line\n".repeat(40));
        let snap1 = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();
        let pool = MvComputePool::with_threads(2);
        let ctx = BodyLayoutContext {
            require_fontified: true,
            ..BodyLayoutContext::default()
        };
        let cancel = CancelToken::never();
        let mut view = BodyView::rebuild(&snap1, &ctx, &pool, &cancel).unwrap();
        let vp = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(snap1.total_bytes()),
        ));

        // 未着色时应立刻返回 NeedHostEffect(NeedFontify)
        let step = view.materialize(&snap1, &ctx, &vp, &pool, &cancel);
        assert!(matches!(step, MvStep::NeedHostEffect(HostEffectReq::NeedFontify(_))));

        // 主线程对整段着色后再同步，应一次性 Ready
        let fontified = Value::symbol("fontified");
        let snap2 = {
            let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
            buf.text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(snap1.total_bytes())),
                fontified,
                Value::T,
            );
            buf.capture_snapshot()
        };
        let mut slot = BodyViewSlot::new(snap2.lsn, ctx.clone(), view);
        let st = slot.sync(
            &snap2,
            snap2.lsn,
            &neovm_core::buffer::RingWal::new(),
            &ctx,
            &vp,
            &pool,
            Duration::ZERO,
        );
        assert_eq!(st, SyncStatus::UpToDate);
        assert_eq!(slot.committed().unmeasured_block_count(), 0);
        assert!(slot.committed().measured_block_count() >= 1);
    }
}
