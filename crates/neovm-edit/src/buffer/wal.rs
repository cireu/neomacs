//! 统一 Buffer CDC 变更日志（有界 64 槽环形 `RingWal`）。
//!
//! 取代分散在各处的 `beg_unchanged` / `end_unchanged` / `prop_beg_unchanged` 与多套
//! 手工脏区间，为 Layout `BodyView`、搜索 MV、语法 MV 等全部下游延迟物化视图
//! 提供统一的单调递增 [`Lsn`] 与按域可过滤的增量变更流。

use crate::buffer::position::EmacsByteRange;
use smallvec::SmallVec;

/// 环形 WAL 最大槽位容量（2 的幂；按需增长至 512 槽，避免 `diredfl` / `agent-shell` / `comint`
/// 单帧批量属性与 Overlay 写入溢出触发全量 `ResetRequired`，同时临时缓冲保持极低内存占用）。
pub const RING_WAL_CAPACITY: usize = 512;

/// 单调递增逻辑序列号（Log Sequence Number）。
///
/// 每次权威基表发生物理写事务时递增 1，用于快照版本对齐与下游 MV 增量续读。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lsn(pub u64);

impl Lsn {
    pub const INITIAL: Self = Self(1);

    #[inline]
    pub const fn get(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

/// Text Property 变更涉及的语义域掩码，供下游 MV 跳过无关属性抖动。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PropDomainMask(u16);

impl PropDomainMask {
    pub const EMPTY: Self = Self(0);
    pub const FACE: Self = Self(1 << 0);
    pub const DISPLAY: Self = Self(1 << 1);
    pub const INVISIBLE: Self = Self(1 << 2);
    pub const SYNTAX: Self = Self(1 << 3);
    pub const CATEGORY: Self = Self(1 << 4);
    pub const READ_ONLY: Self = Self(1 << 5);
    pub const STICKY: Self = Self(1 << 6);
    pub const FONTIFIED: Self = Self(1 << 7);
    pub const OTHER: Self = Self(1 << 8);
    pub const DISPLAY_ALL: Self = Self(Self::FACE.0 | Self::DISPLAY.0 | Self::INVISIBLE.0);
    pub const SYNTAX_ALL: Self = Self(Self::SYNTAX.0 | Self::CATEGORY.0);
    pub const ALL: Self = Self(0x01FF);

    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Overlay 变更涉及的语义域掩码。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OvlDomainMask(u16);

impl OvlDomainMask {
    pub const EMPTY: Self = Self(0);
    pub const FACE: Self = Self(1 << 0);
    pub const DISPLAY: Self = Self(1 << 1);
    pub const INVISIBLE: Self = Self(1 << 2);
    pub const BEFORE_AFTER_STR: Self = Self(1 << 3);
    pub const PRIORITY: Self = Self(1 << 4);
    pub const WINDOW: Self = Self(1 << 5);
    pub const OTHER: Self = Self(1 << 6);
    pub const RENDER_ALL: Self = Self(
        Self::FACE.0
            | Self::DISPLAY.0
            | Self::INVISIBLE.0
            | Self::BEFORE_AFTER_STR.0
            | Self::PRIORITY.0
            | Self::WINDOW.0,
    );
    pub const ALL: Self = Self(0x007F);

    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// 影响全局显示或排版的 Buffer 级变量变更掩码。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DisplayVarMask(u32);

impl DisplayVarMask {
    pub const EMPTY: Self = Self(0);
    pub const TAB_WIDTH: Self = Self(1 << 0);
    pub const TRUNCATE_LINES: Self = Self(1 << 1);
    pub const WORD_WRAP: Self = Self(1 << 2);
    pub const LINE_SPACING: Self = Self(1 << 3);
    pub const INVISIBILITY_SPEC: Self = Self(1 << 4);
    pub const FACE_REMAP: Self = Self(1 << 5);
    pub const BIDI: Self = Self(1 << 6);
    pub const DISPLAY_TABLE: Self = Self(1 << 7);
    pub const SELECTIVE_DISPLAY: Self = Self(1 << 8);
    pub const ALL: Self = Self(0x01FF);

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// 下游物化视图订阅的 WAL 域掩码。
///
/// 驱动器在把增量条目送入视图之前按此掩码过滤，未命中的变更 0 开销直接快进 LSN。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WalInterest(u16);

impl WalInterest {
    pub const EMPTY: Self = Self(0);
    pub const TEXT: Self = Self(1 << 0);
    pub const PROP_DISPLAY: Self = Self(1 << 1);
    pub const PROP_SYNTAX: Self = Self(1 << 2);
    pub const PROP_OTHER: Self = Self(1 << 3);
    pub const OVERLAY: Self = Self(1 << 4);
    pub const DISPLAY_VARS: Self = Self(1 << 5);
    pub const RESTRICTION: Self = Self(1 << 6);
    pub const ALL: Self = Self(0x007F);

    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// 单条 CDC 变更摘要（不含任何裸 Lisp `Value`，天然 `Send + Sync`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferChange {
    /// 文本主干增/删/替（坐标均在编辑发生前的字节坐标系下描述 `old_bytes`）。
    TextEdit {
        old_bytes: EmacsByteRange,
        new_byte_len: usize,
        old_chars: usize,
        new_chars: usize,
    },
    /// Text Property 变更（附带涉及的语义域掩码）。
    PropChange {
        range: EmacsByteRange,
        domains: PropDomainMask,
    },
    /// Overlay 几何或渲染属性变更（`window_only` 非空时仅影响该窗口）。
    OverlayChange {
        range: EmacsByteRange,
        domains: OvlDomainMask,
        window_only: Option<u64>,
    },
    /// 全局显示相关 Buffer 变量变化。
    VarsChanged { mask: DisplayVarMask },
    /// Narrowing 可见区间变更。
    RestrictionChanged { accessible: EmacsByteRange },
    /// 全局坐标系重置（`set-buffer-multibyte`、`buffer-swap-text` 等），强制所有下游 Reset。
    Reset,
}

impl BufferChange {
    /// 返回本变更触发的 [`WalInterest`] 掩码。
    #[inline]
    pub const fn interest(&self) -> WalInterest {
        match *self {
            Self::TextEdit { .. } => WalInterest::TEXT,
            Self::PropChange { domains, .. } => {
                if domains.is_empty() {
                    return WalInterest::EMPTY;
                }
                let mut bits = 0u16;
                if domains.intersects(PropDomainMask::DISPLAY_ALL)
                    || domains.intersects(PropDomainMask::CATEGORY)
                    || domains.intersects(PropDomainMask::FONTIFIED)
                {
                    bits |= WalInterest::PROP_DISPLAY.0;
                }
                if domains.intersects(PropDomainMask::SYNTAX_ALL) {
                    bits |= WalInterest::PROP_SYNTAX.0;
                }
                if domains.intersects(PropDomainMask::READ_ONLY)
                    || domains.intersects(PropDomainMask::STICKY)
                    || domains.intersects(PropDomainMask::OTHER)
                {
                    bits |= WalInterest::PROP_OTHER.0;
                }
                WalInterest(bits)
            }
            Self::OverlayChange { domains, .. } => {
                if domains.intersects(OvlDomainMask::RENDER_ALL) {
                    WalInterest::OVERLAY
                } else if !domains.is_empty() {
                    WalInterest::PROP_OTHER
                } else {
                    WalInterest::EMPTY
                }
            }
            Self::VarsChanged { .. } => WalInterest::DISPLAY_VARS,
            Self::RestrictionChanged { .. } => WalInterest::RESTRICTION,
            Self::Reset => WalInterest::ALL,
        }
    }

    #[inline]
    pub const fn is_reset(&self) -> bool {
        matches!(self, Self::Reset)
    }
}

/// 写入环形缓冲区的单条带 LSN 记录。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalEntry {
    pub lsn: Lsn,
    pub change: BufferChange,
}

/// 从 `applied_lsn` 起查询 WAL 的结果（借用视图，零堆分配）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalSlice<'a> {
    /// 视图已与最新 `LSN` 同步，无需处理。
    UpToDate,
    /// 按时间顺序排列的增量记录（跨越环形尾时拆为前/后两段连续切片）。
    Incremental(&'a [WalEntry], &'a [WalEntry]),
    /// 视图落后超过 64 槽窗口或跨过一次 `Reset` 事件，必须安全推倒重置。
    ResetRequired,
}

impl<'a> WalSlice<'a> {
    /// 按严格提交顺序迭代所有增量记录。
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &'a WalEntry> {
        let (a, b) = match *self {
            Self::Incremental(first, second) => (first, second),
            Self::UpToDate | Self::ResetRequired => (&[][..], &[][..]),
        };
        a.iter().chain(b.iter())
    }

    #[inline]
    pub fn len(&self) -> usize {
        match *self {
            Self::Incremental(a, b) => a.len() + b.len(),
            Self::UpToDate | Self::ResetRequired => 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 转为可脱离 `RefCell` 借用存活的紧凑所有权结果（常用 <= 8 条全在栈上）。
    pub fn into_owned(self) -> OwnedWalSlice {
        match self {
            Self::UpToDate => OwnedWalSlice::UpToDate,
            Self::ResetRequired => OwnedWalSlice::ResetRequired,
            Self::Incremental(a, b) => {
                let mut entries = SmallVec::with_capacity(a.len() + b.len());
                entries.extend_from_slice(a);
                entries.extend_from_slice(b);
                OwnedWalSlice::Incremental(entries)
            }
        }
    }
}

/// 脱离 `BufferText` 借用存活的 WAL 查询结果（小批量 <= 8 条零堆分配）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OwnedWalSlice {
    UpToDate,
    Incremental(SmallVec<[WalEntry; 8]>),
    ResetRequired,
}

/// 有界环形变更日志（按需增长至 `RING_WAL_CAPACITY` 槽，写满后 O(1) 原地覆写零分配）。
#[derive(Clone, Debug)]
pub struct RingWal {
    entries: Vec<WalEntry>,
    /// 下一个写入位置（`0..RING_WAL_CAPACITY`）。
    write_pos: usize,
    /// 当前有效条目数（上限 `RING_WAL_CAPACITY`）。
    len: usize,
    /// 当前最新 LSN（初始为 `Lsn::INITIAL`，每次 `append` 递增 1）。
    current_lsn: Lsn,
    /// 最近一次 `BufferChange::Reset` 对应的 LSN；任何旧于此 LSN 的读请求均返回 `ResetRequired`。
    reset_lsn: Lsn,
}

impl Default for RingWal {
    fn default() -> Self {
        Self::new()
    }
}

impl RingWal {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            write_pos: 0,
            len: 0,
            current_lsn: Lsn::INITIAL,
            reset_lsn: Lsn(0),
        }
    }

    #[inline]
    pub const fn current_lsn(&self) -> Lsn {
        self.current_lsn
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 原子追加一条变更记录并返回新分配的 `Lsn`。
    #[inline]
    pub fn append(&mut self, change: BufferChange) -> Lsn {
        let lsn = self.current_lsn.next();
        self.current_lsn = lsn;
        if change.is_reset() {
            self.reset_lsn = lsn;
            self.entries.clear();
            self.write_pos = 0;
            self.len = 0;
            return lsn;
        }
        let entry = WalEntry { lsn, change };
        if self.entries.len() < RING_WAL_CAPACITY {
            self.entries.push(entry);
            self.len = self.entries.len();
            self.write_pos = self.len & (RING_WAL_CAPACITY - 1);
        } else {
            self.entries[self.write_pos] = entry;
            self.write_pos = (self.write_pos + 1) & (RING_WAL_CAPACITY - 1);
            self.len = RING_WAL_CAPACITY;
        }
        lsn
    }

    /// 便捷记录全局重置事件（如 `set-buffer-multibyte`、`buffer-swap-text`）。
    #[inline]
    pub fn record_reset(&mut self) -> Lsn {
        self.append(BufferChange::Reset)
    }

    /// 查询严格大于 `applied_lsn` 的所有增量变更（零拷贝借用切片）。
    pub fn slice_since(&self, applied_lsn: Lsn) -> WalSlice<'_> {
        if applied_lsn == self.current_lsn {
            return WalSlice::UpToDate;
        }
        if applied_lsn > self.current_lsn || applied_lsn < self.reset_lsn {
            return WalSlice::ResetRequired;
        }
        let delta = self.current_lsn.0 - applied_lsn.0;
        if delta as usize > self.len {
            return WalSlice::ResetRequired;
        }
        let count = delta as usize;
        if self.entries.len() < RING_WAL_CAPACITY {
            let start = self.entries.len() - count;
            return WalSlice::Incremental(&self.entries[start..], &[]);
        }
        // 环内最新 `count` 条记录起点：`start = (write_pos + CAP - count) % CAP`。
        let start = (self.write_pos + RING_WAL_CAPACITY - count) & (RING_WAL_CAPACITY - 1);
        if start + count <= RING_WAL_CAPACITY {
            WalSlice::Incremental(&self.entries[start..start + count], &[])
        } else {
            WalSlice::Incremental(
                &self.entries[start..RING_WAL_CAPACITY],
                &self.entries[..self.write_pos],
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::position::EmacsBytePos;

    fn text_edit(start: usize, end: usize, new_len: usize) -> BufferChange {
        BufferChange::TextEdit {
            old_bytes: EmacsByteRange::new(EmacsBytePos::new(start), EmacsBytePos::new(end)),
            new_byte_len: new_len,
            old_chars: end - start,
            new_chars: new_len,
        }
    }

    #[test]
    fn wal_basic_append_and_incremental_slice() {
        let mut wal = RingWal::new();
        let l0 = wal.current_lsn();
        assert_eq!(wal.slice_since(l0), WalSlice::UpToDate);

        let l1 = wal.append(text_edit(0, 0, 5));
        let l2 = wal.append(BufferChange::PropChange {
            range: EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(5)),
            domains: PropDomainMask::FACE,
        });
        assert_eq!(l1.get(), l0.get() + 1);
        assert_eq!(l2.get(), l0.get() + 2);

        let slice = wal.slice_since(l0);
        let collected: Vec<Lsn> = slice.iter().map(|e| e.lsn).collect();
        assert_eq!(collected, vec![l1, l2]);
        assert_eq!(wal.slice_since(l2), WalSlice::UpToDate);
    }

    #[test]
    fn wal_wraparound_and_overflow_triggers_reset_required() {
        let mut wal = RingWal::new();
        let mut lsns = vec![wal.current_lsn()];
        let total = RING_WAL_CAPACITY + 16;
        // 连续写入超过环形容量并回绕
        for i in 0..total {
            lsns.push(wal.append(text_edit(i, i, 1)));
        }
        // 恰好落后 RING_WAL_CAPACITY 条仍可完整增量读取，且严格按 LSN 升序
        let boundary = lsns[total - RING_WAL_CAPACITY];
        let s = wal.slice_since(boundary);
        let got: Vec<u64> = s.iter().map(|e| e.lsn.get()).collect();
        let expected: Vec<u64> = (boundary.get() + 1..=wal.current_lsn().get()).collect();
        assert_eq!(got, expected);

        // 落后 RING_WAL_CAPACITY + 1 条必须熔断返回 ResetRequired
        let too_old = lsns[total - RING_WAL_CAPACITY - 1];
        assert_eq!(wal.slice_since(too_old), WalSlice::ResetRequired);
    }

    #[test]
    fn wal_reset_event_blocks_earlier_subscribers() {
        let mut wal = RingWal::new();
        let l0 = wal.current_lsn();
        let l1 = wal.append(text_edit(0, 0, 3));
        let l_reset = wal.record_reset();
        let l3 = wal.append(text_edit(0, 0, 1));

        assert_eq!(wal.slice_since(l0), WalSlice::ResetRequired);
        assert_eq!(wal.slice_since(l1), WalSlice::ResetRequired);
        let after_reset: Vec<Lsn> = wal.slice_since(l_reset).iter().map(|e| e.lsn).collect();
        assert_eq!(after_reset, vec![l3]);
    }

    #[test]
    fn wal_interest_filters_domains_precisely() {
        let prop_face = BufferChange::PropChange {
            range: EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(4)),
            domains: PropDomainMask::FACE,
        };
        assert!(prop_face.interest().intersects(WalInterest::PROP_DISPLAY));
        assert!(!prop_face.interest().intersects(WalInterest::PROP_SYNTAX));
        assert!(!prop_face.interest().intersects(WalInterest::TEXT));

        let prop_syntax = BufferChange::PropChange {
            range: EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(4)),
            domains: PropDomainMask::SYNTAX,
        };
        assert!(prop_syntax.interest().intersects(WalInterest::PROP_SYNTAX));
        assert!(!prop_syntax.interest().intersects(WalInterest::PROP_DISPLAY));
    }
}
