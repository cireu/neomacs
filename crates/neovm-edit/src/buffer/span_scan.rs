//! 流式三路归并扫描器（3-Way Sort-Merge Join `SpanScan`）。
//!
//! 对同一份多表一致快照 [`BufferSnapshot`](super::snapshot::BufferSnapshot) 的三棵独立持久化树
//! （`SharedRopeSnapshot` + `TextPropsSnapshot` + `OverlayRenderSnapshot`）按单调递增边界做
//! 零拷贝同步归并，产出 [`AtomicRenderSpan`]：
//! - 每段内字节连续（直指 `RopeLeaf` 物理切片，零额外拷贝）；
//! - 每段内 `TextProps` 样式与有效 `Overlay` 集合均恒定不变；
//! - 全程无锁、无 GC 访问、零 `Stale`，可直接喂给后台 Rayon `BodyView` 与增量正则/语法视图。

use neovm_value::value::prop_dict::{PropDictId, ResolvedPropStyle};
use neovm_value::value::prop_tree::{PurePropRun, TextPropsSnapshot};
use smallvec::SmallVec;

use super::overlay_snapshot::{OverlayRenderEntry, OverlayRenderSnapshot};
use super::position::{EmacsBytePos, EmacsByteRange};
use super::text::{RopeCursor, SharedRopeSnapshot};
use super::wal::{OvlDomainMask, PropDomainMask};

/// 3-Way Sort-Merge Join 产出的原子渲染/扫描片段：字节连续、属性恒定、Overlay 恒定。
#[derive(Clone, Debug)]
pub struct AtomicRenderSpan<'a> {
    pub byte_range: EmacsByteRange,
    pub char_start: usize,
    pub char_end: usize,
    pub bytes: &'a [u8],
    pub prop_dict_id: PropDictId,
    pub prop_style: ResolvedPropStyle,
    /// 当前段生效的 Overlay 列表（已按窗口与域掩码过滤，并按 GNU 优先级从高到低排序）。
    pub active_overlays: SmallVec<[OverlayRenderEntry; 4]>,
}

/// 流式三路归并迭代器（零整段拷贝、均摊 $O(1)$ 跨段推进）。
pub struct SpanScan<'a> {
    cursor: RopeCursor<'a>,
    props: &'a TextPropsSnapshot,
    all_ascii_or_unibyte: bool,
    multibyte: bool,
    cur_byte: usize,
    cur_char: usize,
    end_byte: usize,
    prop_mask: PropDomainMask,
    /// 当前缓存的 `PurePropRun` 字符区间 `[prop_run_start_char, prop_run_end_char)`。
    cur_prop_start_char: usize,
    cur_prop_end_char: usize,
    cur_prop_run: PurePropRun,
    /// 预先过滤并按 `(start, end, serial)` 排好序的区间内候选 Overlay。
    ovl_candidates: Vec<OverlayRenderEntry>,
    ovl_next_idx: usize,
    /// 当前活跃的 Overlay 集合（按 GNU 优先级从高到低维护）。
    active_overlays: SmallVec<[OverlayRenderEntry; 4]>,
}

impl<'a> SpanScan<'a> {
    /// 构造覆盖 `range` 的三路归并扫描器。
    pub fn new(
        text: &'a SharedRopeSnapshot,
        props: &'a TextPropsSnapshot,
        overlays: &'a OverlayRenderSnapshot,
        range: EmacsByteRange,
        window_bits: Option<u64>,
        prop_mask: PropDomainMask,
        ovl_mask: OvlDomainMask,
    ) -> Self {
        let total_bytes = text.len_bytes();
        let start_byte = range.start().get().min(total_bytes);
        let end_byte = range.end().get().min(total_bytes).max(start_byte);

        let all_ascii_or_unibyte = !text.is_multibyte() || text.is_all_ascii();
        let start_char = if all_ascii_or_unibyte {
            start_byte
        } else {
            text.byte_to_char(start_byte)
        };

        let mut cursor = text.cursor();
        if start_byte < end_byte {
            cursor.seek_byte(start_byte);
        }

        // 仅收集与扫描区间相交且命中窗口+域掩码的候选 Overlay（已按 start 升序）。
        let scan_range = EmacsByteRange::new(EmacsBytePos::new(start_byte), EmacsBytePos::new(end_byte));
        let ovl_candidates = overlays.overlays_in_range(scan_range, window_bits, ovl_mask);

        // 预加载起点处已经进入的活跃 Overlay
        let mut ovl_next_idx = 0usize;
        let mut active_overlays: SmallVec<[OverlayRenderEntry; 4]> = SmallVec::new();
        while ovl_next_idx < ovl_candidates.len()
            && ovl_candidates[ovl_next_idx].start.get() <= start_byte
        {
            let entry = ovl_candidates[ovl_next_idx];
            ovl_next_idx += 1;
            if entry.end.get() > start_byte {
                active_overlays.push(entry);
            }
        }
        active_overlays.sort_by(|a, b| b.cmp_precedence(a));

        let mut scan = Self {
            cursor,
            props,
            all_ascii_or_unibyte,
            multibyte: text.is_multibyte(),
            cur_byte: start_byte,
            cur_char: start_char,
            end_byte,
            prop_mask,
            cur_prop_start_char: 0,
            cur_prop_end_char: 0,
            cur_prop_run: PurePropRun {
                char_len: 0,
                dict_id: PropDictId::EMPTY,
                style: ResolvedPropStyle::EMPTY,
            },
            ovl_candidates,
            ovl_next_idx,
            active_overlays,
        };
        if start_byte < end_byte {
            scan.refresh_prop_run(start_char);
        }
        scan
    }

    fn refresh_prop_run(&mut self, char_pos: usize) {
        if self.prop_mask.is_empty() || (self.props.domains() & self.prop_mask.bits()) == 0 {
            self.cur_prop_start_char = char_pos;
            self.cur_prop_end_char = usize::MAX;
            self.cur_prop_run = PurePropRun {
                char_len: 0,
                dict_id: PropDictId::EMPTY,
                style: ResolvedPropStyle::EMPTY,
            };
            return;
        }
        match self.props.run_at_char(char_pos) {
            Some((s, e, run)) => {
                self.cur_prop_start_char = s;
                self.cur_prop_end_char = e;
                self.cur_prop_run = run;
            }
            None => {
                self.cur_prop_start_char = char_pos;
                self.cur_prop_end_char = usize::MAX;
                self.cur_prop_run = PurePropRun {
                    char_len: 0,
                    dict_id: PropDictId::EMPTY,
                    style: ResolvedPropStyle::EMPTY,
                };
            }
        }
    }

    /// 推进扫描线到 `pos`：淘汰已结束的 Overlay 并吸纳所有在 `pos` 开启的 Overlay。
    fn advance_overlays_to(&mut self, pos: usize) {
        let mut changed = false;
        let old_len = self.active_overlays.len();
        self.active_overlays.retain(|e| e.end.get() > pos);
        if self.active_overlays.len() != old_len {
            changed = true;
        }
        while self.ovl_next_idx < self.ovl_candidates.len()
            && self.ovl_candidates[self.ovl_next_idx].start.get() <= pos
        {
            let entry = self.ovl_candidates[self.ovl_next_idx];
            self.ovl_next_idx += 1;
            if entry.end.get() > pos {
                self.active_overlays.push(entry);
                changed = true;
            }
        }
        if changed && self.active_overlays.len() > 1 {
            self.active_overlays.sort_by(|a, b| b.cmp_precedence(a));
        }
    }

    /// 计算大于 `cur_byte` 的下一个 Overlay 起点/终点变化边界（受 `limit` 封顶）。
    #[inline]
    fn next_overlay_boundary(&self, limit: usize) -> usize {
        let mut next = limit;
        if self.ovl_next_idx < self.ovl_candidates.len() {
            let s = self.ovl_candidates[self.ovl_next_idx].start.get();
            if s > self.cur_byte && s < next {
                next = s;
            }
        }
        for ov in &self.active_overlays {
            let e = ov.end.get();
            if e > self.cur_byte && e < next {
                next = e;
            }
        }
        next
    }
}

impl<'a> Iterator for SpanScan<'a> {
    type Item = AtomicRenderSpan<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cur_byte >= self.end_byte {
            return None;
        }

        // 1. 推进 Overlay 扫描线与 TextProps 当前段
        self.advance_overlays_to(self.cur_byte);
        if self.cur_char >= self.cur_prop_end_char {
            self.refresh_prop_run(self.cur_char);
        }

        // 2. 计算物理切片上限与 Overlay 边界上限
        let ovl_limit = self.next_overlay_boundary(self.end_byte);
        let raw_chunk = self.cursor.chunk_in_range(self.cur_byte, ovl_limit);
        if raw_chunk.is_empty() {
            self.cur_byte = self.end_byte;
            return None;
        }

        // 3. 结合 TextProps 字符边界截断（全 ASCII / unibyte 走 O(1) 减法；多字节按 Emacs 字符解码步进）
        let remaining_prop_chars = self.cur_prop_end_char.saturating_sub(self.cur_char);
        let (take_bytes, take_chars) = if self.all_ascii_or_unibyte {
            let n = raw_chunk.len().min(remaining_prop_chars);
            (n, n)
        } else {
            count_multibyte_prefix(raw_chunk, remaining_prop_chars, self.multibyte)
        };

        let span_start_byte = self.cur_byte;
        let span_end_byte = span_start_byte + take_bytes;
        let span_start_char = self.cur_char;
        let span_end_char = span_start_char + take_chars;

        self.cur_byte = span_end_byte;
        self.cur_char = span_end_char;

        Some(AtomicRenderSpan {
            byte_range: EmacsByteRange::new(
                EmacsBytePos::new(span_start_byte),
                EmacsBytePos::new(span_end_byte),
            ),
            char_start: span_start_char,
            char_end: span_end_char,
            bytes: &raw_chunk[..take_bytes],
            prop_dict_id: self.cur_prop_run.dict_id,
            prop_style: self.cur_prop_run.style,
            active_overlays: self.active_overlays.clone(),
        })
    }
}

/// 在多字节 Emacs 物理切片中前进至多 `max_chars` 个完整字符，返回 `(消耗字节数, 消耗字符数)`。
fn count_multibyte_prefix(chunk: &[u8], max_chars: usize, multibyte: bool) -> (usize, usize) {
    if !multibyte {
        let n = chunk.len().min(max_chars);
        return (n, n);
    }
    let mut bytes = 0usize;
    let mut chars = 0usize;
    while bytes < chunk.len() && chars < max_chars {
        let b0 = chunk[bytes];
        if b0 < 0x80 {
            bytes += 1;
            chars += 1;
        } else {
            let (_, clen) = neovm_value::emacs_char::string_char(&chunk[bytes..]);
            let step = clen.max(1).min(chunk.len() - bytes);
            bytes += step;
            chars += 1;
        }
    }
    (bytes, chars)
}
