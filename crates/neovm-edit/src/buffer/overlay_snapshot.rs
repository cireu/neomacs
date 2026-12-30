//! 无锁持久化 `OverlayRenderSnapshot`（纯值 `SumTree<OverlayRenderEntry>`）。
//!
//! 彻底消除后台 Layout 消费 Overlay 时对 `RwLock` 与 `LiveOverlayView::Stale` 重试的依赖：
//! 1. **100% `Send + Sync`、零裸 `Value`**：所有渲染相关元数据（`priority`、`window_bits`、
//!    `domains`、`face_bits`、`display_bits`、`invisible`、`before/after-string`）在主线程投影一次；
//! 2. **$O(1)$ 零拷贝切快照**：由 `OverlayList` 按 `index.generation()` 缓存，未改 Overlay 时
//!    每帧 `Arc::clone` 成本为单次原子加一；
//! 3. **持久化 `SumTree` + `max_end` / `domains` 幺半群**：可高效跳过不覆盖当前区段或不含
//!    订阅域的整棵子树，并直接驱动 3-Way Sort-Merge Join [`SpanScan`](super::span_scan::SpanScan)。

use std::cmp::Ordering;

use neovm_value::define_soa_summary;
use neovm_value::intern::{SymId, intern};
use neovm_value::sum_tree::{SumTree, TreeItem};
use neovm_value::value::Value;
use smallvec::SmallVec;

use super::position::{EmacsBytePos, EmacsByteRange};
use super::wal::OvlDomainMask;

/// GNU Emacs Overlay 优先级（对应 `priority` 属性：整数 `N` → `(N, 0)`，cons `(A . B)` → `(A, B)`，nil → `(0, 0)`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OverlayPriority {
    pub primary: i64,
    pub secondary: i64,
}

impl OverlayPriority {
    pub const ZERO: Self = Self {
        primary: 0,
        secondary: 0,
    };

    /// 按 GNU `overlay_priority` 语义解析 `priority` 属性值。
    pub fn from_value(v: Value) -> Self {
        if let Some(n) = v.as_fixnum() {
            return Self {
                primary: n,
                secondary: 0,
            };
        }
        if v.is_cons() {
            let p = v.cons_car().as_fixnum().unwrap_or(0);
            let s = v.cons_cdr().as_fixnum().unwrap_or(0);
            return Self {
                primary: p,
                secondary: s,
            };
        }
        Self::ZERO
    }
}

/// 单条 Overlay 的窗口无关纯值渲染投影（100% `Send + Sync`，零 GC 根）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OverlayRenderEntry {
    /// 创建序号（GNU 最终平手决胜键，越大越新）。
    pub serial: u64,
    pub start: EmacsBytePos,
    pub end: EmacsBytePos,
    pub priority: OverlayPriority,
    /// 若设置了 `window` 属性，记录其 `Value::bits() as u64`（用于按窗口精确过滤）。
    pub window_bits: Option<u64>,
    /// 该 Overlay 携带的渲染/语义域掩码。
    pub domains: OvlDomainMask,
    pub face_bits: u64,
    /// `font-lock-face` 属性值的 `eq` 身份指纹（Magit 等包在 Overlay 上广泛使用）。
    pub font_lock_face_bits: u64,
    pub display_bits: u64,
    pub category_bits: u64,
    pub invisible: bool,
    pub has_before_string: bool,
    pub has_after_string: bool,
    pub has_display: bool,
    pub evaporate: bool,
}

static_assertions::assert_impl_all!(OverlayRenderEntry: Send, Sync, Copy);

impl OverlayRenderEntry {
    /// 按 GNU 规则比较两个覆盖同一位置的 Overlay 优先级：返回值 `Greater` 表示 `self` 胜出（应排在前）。
    ///
    /// 规则对齐 GNU `compare_overlays` (`src/buffer.c`)：
    /// 1. `priority` 较高者胜出；
    /// 2. 起点更靠后者胜出；
    /// 3. 终点更靠前者胜出（嵌套更内层优先）；
    /// 4. 创建序号 `serial` 更大者胜出。
    #[inline]
    pub fn cmp_precedence(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| self.start.cmp(&other.start))
            .then_with(|| other.end.cmp(&self.end))
            .then_with(|| self.serial.cmp(&other.serial))
    }

    /// 返回该 Overlay 生效的 Face 指纹（显式 `face` 优先于 `font-lock-face`）。
    #[inline]
    pub const fn effective_face_bits(&self) -> u64 {
        if self.face_bits != 0 {
            self.face_bits
        } else {
            self.font_lock_face_bits
        }
    }

    /// 检查本 Overlay 是否对给定窗口（`window_bits`）可见。
    #[inline]
    pub const fn matches_window(&self, window_bits: Option<u64>) -> bool {
        match (self.window_bits, window_bits) {
            (None, _) => true,
            (Some(req), Some(cur)) => req == cur,
            (Some(_), None) => false,
        }
    }

    /// 检查本 Overlay 是否与 `[start, end)` 相交（含零宽 overlay 落在区间内且带 before/after-string）。
    #[inline]
    pub fn overlaps_byte_range(&self, range: EmacsByteRange) -> bool {
        if self.start == self.end {
            self.start >= range.start() && self.start <= range.end()
        } else {
            self.start < range.end() && self.end > range.start()
        }
    }

    /// 从主线程活体 `Value`（`OverlayObj`）提取纯值投影（一次遍历 plist，零堆分配）。
    pub fn from_live_overlay(overlay: Value, range: EmacsByteRange) -> Option<Self> {
        let data = overlay.as_overlay_data()?;
        let syms = cached_ovl_domain_syms();
        let mut entry = Self {
            serial: data.serial.get(),
            start: range.start(),
            end: range.end(),
            priority: OverlayPriority::ZERO,
            window_bits: None,
            domains: OvlDomainMask::EMPTY,
            face_bits: 0,
            font_lock_face_bits: 0,
            display_bits: 0,
            category_bits: 0,
            invisible: false,
            has_before_string: false,
            has_after_string: false,
            has_display: false,
            evaporate: false,
        };

        let mut tail = data.plist;
        while tail.is_cons() {
            let rest = tail.cons_cdr();
            if !rest.is_cons() {
                break;
            }
            let key = tail.cons_car();
            let val = rest.cons_car();
            if let Some(sym) = key.as_symbol_id(neovm_value::tagged::SymbolMode::Bare) {
                if sym == syms.face {
                    if !val.is_nil() {
                        entry.domains = entry.domains.union(OvlDomainMask::FACE);
                        entry.face_bits = val.bits() as u64;
                    }
                } else if sym == syms.font_lock_face {
                    if !val.is_nil() {
                        entry.domains = entry.domains.union(OvlDomainMask::FACE);
                        entry.font_lock_face_bits = val.bits() as u64;
                    }
                } else if sym == syms.display {
                    if !val.is_nil() {
                        entry.domains = entry.domains.union(OvlDomainMask::DISPLAY);
                        entry.display_bits = val.bits() as u64;
                        entry.has_display = true;
                    }
                } else if sym == syms.invisible {
                    if !val.is_nil() {
                        entry.domains = entry.domains.union(OvlDomainMask::INVISIBLE);
                        entry.invisible = true;
                    }
                } else if sym == syms.before_string {
                    if !val.is_nil() {
                        entry.domains = entry.domains.union(OvlDomainMask::BEFORE_AFTER_STR);
                        entry.has_before_string = true;
                    }
                } else if sym == syms.after_string {
                    if !val.is_nil() {
                        entry.domains = entry.domains.union(OvlDomainMask::BEFORE_AFTER_STR);
                        entry.has_after_string = true;
                    }
                } else if sym == syms.priority {
                    entry.priority = OverlayPriority::from_value(val);
                    entry.domains = entry.domains.union(OvlDomainMask::PRIORITY);
                } else if sym == syms.window {
                    if !val.is_nil() {
                        entry.window_bits = Some(val.bits() as u64);
                        entry.domains = entry.domains.union(OvlDomainMask::WINDOW);
                    }
                } else if sym == syms.evaporate {
                    if !val.is_nil() {
                        entry.evaporate = true;
                        entry.domains = entry.domains.union(OvlDomainMask::OTHER);
                    }
                } else if sym == syms.category {
                    if !val.is_nil() {
                        entry.category_bits = val.bits() as u64;
                        entry.domains = entry.domains.union(OvlDomainMask::ALL);
                    }
                } else {
                    entry.domains = entry.domains.union(OvlDomainMask::OTHER);
                }
            } else {
                entry.domains = entry.domains.union(OvlDomainMask::OTHER);
            }
            tail = rest.cons_cdr();
        }
        Some(entry)
    }
}

struct OvlDomainSyms {
    face: SymId,
    font_lock_face: SymId,
    display: SymId,
    invisible: SymId,
    before_string: SymId,
    after_string: SymId,
    priority: SymId,
    window: SymId,
    evaporate: SymId,
    category: SymId,
}

fn cached_ovl_domain_syms() -> &'static OvlDomainSyms {
    static SYMS: std::sync::OnceLock<OvlDomainSyms> = std::sync::OnceLock::new();
    SYMS.get_or_init(|| OvlDomainSyms {
        face: intern("face"),
        font_lock_face: intern("font-lock-face"),
        display: intern("display"),
        invisible: intern("invisible"),
        before_string: intern("before-string"),
        after_string: intern("after-string"),
        priority: intern("priority"),
        window: intern("window"),
        evaporate: intern("evaporate"),
        category: intern("category"),
    })
}

define_soa_summary! {
    /// 持久化 Overlay 渲染树的内联 SoA 幺半群摘要。
    pub struct OverlayTreeSummary / OverlayTreeSummarySoa {
        pub count: usize,
        pub max_end: usize,
        pub domains: u16,
        pub has_window_scoped: bool,
    }
    zero = Self {
        count: 0,
        max_end: 0,
        domains: 0,
        has_window_scoped: false,
    };
    add(a, b) = Self {
        count: a.count + b.count,
        max_end: if a.max_end > b.max_end { a.max_end } else { b.max_end },
        domains: a.domains | b.domains,
        has_window_scoped: a.has_window_scoped || b.has_window_scoped,
    };
}

impl TreeItem for OverlayRenderEntry {
    type Summary = OverlayTreeSummary;

    #[inline]
    fn summary(&self) -> Self::Summary {
        OverlayTreeSummary {
            count: 1,
            max_end: self.end.get(),
            domains: self.domains.bits(),
            has_window_scoped: self.window_bits.is_some(),
        }
    }
}

/// 无锁持久化 Overlay 跨线程只读快照（`Send + Sync`，`O(1)` `Arc` 克隆，零 `RwLock`、零 `Stale`）。
#[derive(Clone, Debug)]
pub struct OverlayRenderSnapshot {
    generation: u64,
    /// 按 `(start, end, serial)` 升序排列的持久化 `SumTree`。
    tree: SumTree<OverlayRenderEntry>,
}

static_assertions::assert_impl_all!(OverlayRenderSnapshot: Send, Sync, Clone);

impl Default for OverlayRenderSnapshot {
    fn default() -> Self {
        Self::empty()
    }
}

impl OverlayRenderSnapshot {
    pub fn empty() -> Self {
        Self {
            generation: 0,
            tree: SumTree::new(),
        }
    }

    /// 由已提取的纯值条目批量构建有序持久化渲染树。
    pub fn from_entries(generation: u64, mut entries: Vec<OverlayRenderEntry>) -> Self {
        entries.sort_unstable_by_key(|e| (e.start, e.end, e.serial));
        Self {
            generation,
            tree: SumTree::from_vec_bulk(entries),
        }
    }

    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    #[inline]
    pub fn domains(&self) -> OvlDomainMask {
        OvlDomainMask::from_bits(self.tree.summary().domains)
    }

    #[inline]
    pub fn max_end(&self) -> EmacsBytePos {
        EmacsBytePos::new(self.tree.summary().max_end)
    }

    /// 顺序遍历按 `(start, end, serial)` 排序的所有 Overlay 条目。
    pub fn iter(&self) -> impl Iterator<Item = &OverlayRenderEntry> {
        self.tree.iter()
    }

    /// 查询所有覆盖指定字节位置 `pos` 且通过 `window_bits` / `domain_mask` 过滤的 Overlay，
    /// 返回按 GNU 优先级从高到低排好序的集合。
    pub fn overlays_at(
        &self,
        pos: EmacsBytePos,
        window_bits: Option<u64>,
        domain_mask: OvlDomainMask,
    ) -> SmallVec<[OverlayRenderEntry; 4]> {
        let mut out = SmallVec::new();
        let summary = self.tree.summary();
        if summary.count == 0
            || pos.get() >= summary.max_end
            || (summary.domains & domain_mask.bits()) == 0
        {
            return out;
        }
        for &entry in self.tree.iter() {
            if entry.start > pos {
                break;
            }
            if entry.end > pos
                && entry.matches_window(window_bits)
                && entry.domains.intersects(domain_mask)
            {
                out.push(entry);
            }
        }
        out.sort_by(|a, b| b.cmp_precedence(a));
        out
    }

    /// 查询与 `range` 相交的所有有效 Overlay（支持 `SpanScan` 与窗口局部扫描）。
    pub fn overlays_in_range(
        &self,
        range: EmacsByteRange,
        window_bits: Option<u64>,
        domain_mask: OvlDomainMask,
    ) -> Vec<OverlayRenderEntry> {
        let summary = self.tree.summary();
        if summary.count == 0
            || range.start().get() > summary.max_end
            || (summary.domains & domain_mask.bits()) == 0
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &entry in self.tree.iter() {
            if entry.start > range.end() {
                break;
            }
            if entry.overlaps_byte_range(range)
                && entry.matches_window(window_bits)
                && entry.domains.intersects(domain_mask)
            {
                out.push(entry);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_render_snapshot_orders_precedence_and_filters_window_and_domain() {
        let mk = |serial: u64,
                  start: usize,
                  end: usize,
                  prio: i64,
                  win: Option<u64>,
                  domains: OvlDomainMask| OverlayRenderEntry {
            serial,
            start: EmacsBytePos::new(start),
            end: EmacsBytePos::new(end),
            priority: OverlayPriority {
                primary: prio,
                secondary: 0,
            },
            window_bits: win,
            domains,
            face_bits: serial,
            font_lock_face_bits: 0,
            display_bits: 0,
            category_bits: 0,
            invisible: false,
            has_before_string: false,
            has_after_string: false,
            has_display: false,
            evaporate: false,
        };

        let snap = OverlayRenderSnapshot::from_entries(
            7,
            vec![
                mk(1, 10, 50, 0, None, OvlDomainMask::FACE),
                mk(2, 20, 40, 10, None, OvlDomainMask::FACE),
                mk(3, 15, 35, 10, Some(0xBEEF), OvlDomainMask::FACE),
                mk(4, 15, 35, 99, None, OvlDomainMask::OTHER),
            ],
        );

        // 窗口 0xBEEF 在字节 25 处：4 号仅含 OTHER 被 FACE 掩码过滤；2 与 3 优先级同为 10，
        // 2 起点 20 > 3 起点 15，故按 GNU 规则 2 胜出，其次 3，最后 1。
        let at_25 = snap.overlays_at(EmacsBytePos::new(25), Some(0xBEEF), OvlDomainMask::FACE);
        let serials: Vec<u64> = at_25.iter().map(|e| e.serial).collect();
        assert_eq!(serials, vec![2, 3, 1]);

        // 其它窗口（0xCAFE）看不到 3 号窗口专属 overlay
        let other_win = snap.overlays_at(EmacsBytePos::new(25), Some(0xCAFE), OvlDomainMask::FACE);
        let serials2: Vec<u64> = other_win.iter().map(|e| e.serial).collect();
        assert_eq!(serials2, vec![2, 1]);

        // 零拷贝跨线程发送验证
        let snap_bg = snap.clone();
        let bg = std::thread::spawn(move || {
            assert_eq!(snap_bg.generation(), 7);
            assert_eq!(snap_bg.len(), 4);
            assert_eq!(snap_bg.max_end(), EmacsBytePos::new(50));
        });
        bg.join().unwrap();
    }
}
