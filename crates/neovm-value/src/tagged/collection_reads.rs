//! Retired legacy collection-read observation shim & inline `StoreState` protocol.
//!
//! Phase 3–4 已将全部生产缓存（WordWrap / ITU / MiniJIT / Face / QueryCache /
//! ScrollCoverage / CursorSource / RowsLifetime）迁移至双层无锁 `WatchParkingLot`
//! 与 `DisplayWatchSnapshot`（零读取钩子、零写日志环、零 `CertificatePool`）。
//! 本模块仅保留 40B 内联 `StoreState`（GC 写屏障窗口镜像）、`parallel_entry` /
//! `facade_mark` 堆迁移交接回执与零开销兼容统计接口。

#[path = "collection_reads/store_state.rs"]
mod store_state;

pub(crate) use store_state::{
    ObservationWorld, SourceObservationRestoreFailure, clear_installed_store_heap, with_store,
};
#[doc(hidden)]
pub use store_state::{SourceObservationError, SourceObservationsDetached, StoreState};

/// Process-wide capture rejection counters (always zero after Phase 4 retirement).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CaptureOverflowStats {
    pub read_overflows: u64,
    pub depth_overflows: u64,
    pub journal_overflows: u64,
    pub foreign_rejections: u64,
    pub coherence_rejections: u64,
}

impl CaptureOverflowStats {
    #[inline]
    pub const fn total(self) -> u64 {
        self.read_overflows
            .saturating_add(self.depth_overflows)
            .saturating_add(self.journal_overflows)
            .saturating_add(self.foreign_rejections)
            .saturating_add(self.coherence_rejections)
    }
}

/// Snapshot process-wide capture rejection counters (zero after Phase 4 retirement).
#[inline]
pub const fn capture_overflow_stats() -> CaptureOverflowStats {
    CaptureOverflowStats {
        read_overflows: 0,
        depth_overflows: 0,
        journal_overflows: 0,
        foreign_rejections: 0,
        coherence_rejections: 0,
    }
}

/// Releasable memo classes for `DisplayAuthority` / era-transition diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleasableMemoKind {
    Layout,
    Query,
    WordWrap,
}

/// Ownership class of a leased [`CollectionReads`] handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CertificateHolder {
    ReleasableMemo(ReleasableMemoKind),
    Pinned,
}

/// Census of live [`CollectionReads`] handles on an [`ObservationWorld`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveCertificateHolders {
    pub pinned: usize,
    pub layout_memo: usize,
    pub query_memo: usize,
    pub word_wrap_memo: usize,
    pub active_capture: bool,
}

impl LiveCertificateHolders {
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.pinned == 0
            && self.layout_memo == 0
            && self.query_memo == 0
            && self.word_wrap_memo == 0
            && !self.active_capture
    }
}

impl std::fmt::Display for LiveCertificateHolders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut first = true;
        let mut sep = |f: &mut std::fmt::Formatter<'_>| -> std::fmt::Result {
            if first {
                first = false;
                Ok(())
            } else {
                f.write_str(", ")
            }
        };
        if self.pinned > 0 {
            sep(f)?;
            write!(f, "pinned={}", self.pinned)?;
        }
        if self.layout_memo > 0 {
            sep(f)?;
            write!(f, "releasable_memo(Layout)={}", self.layout_memo)?;
        }
        if self.query_memo > 0 {
            sep(f)?;
            write!(f, "releasable_memo(Query)={}", self.query_memo)?;
        }
        if self.word_wrap_memo > 0 {
            sep(f)?;
            write!(f, "releasable_memo(WordWrap)={}", self.word_wrap_memo)?;
        }
        if self.active_capture {
            sep(f)?;
            f.write_str("active_capture")?;
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// Lightweight handle kept only for `DisplayAuthority` / `heap_transfer` /
/// `parallel_entry` era-transition release protocol tests. Production caches
/// never construct `CollectionReads`.
#[derive(Debug)]
pub struct CollectionReads {
    owner: ObservationWorld,
    holder: CertificateHolder,
}

static_assertions::assert_not_impl_any!(CollectionReads: Send, Sync);

impl CollectionReads {
    fn new(owner: ObservationWorld, holder: CertificateHolder) -> Self {
        owner.lease_certificate(holder);
        Self { owner, holder }
    }

    #[inline]
    pub fn unchanged(&self) -> bool {
        true
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        true
    }

    #[inline]
    pub fn holder(&self) -> CertificateHolder {
        self.holder
    }
}

impl Drop for CollectionReads {
    fn drop(&mut self) {
        self.owner.release_certificate(self.holder);
    }
}

/// Execute `f` directly; legacy read observation is permanently retired.
#[inline(always)]
pub fn assert_no_observed_reads<R>(f: impl FnOnce() -> R) -> R {
    f()
}

/// Legacy read-observation selector (always `false` after Phase 4 retirement).
#[inline(always)]
#[doc(hidden)]
pub const fn reads_need_observation() -> bool {
    false
}

/// Legacy capture-scope check (always `false` after Phase 4 retirement).
#[inline(always)]
#[doc(hidden)]
pub const fn is_active() -> bool {
    false
}

/// Protocol-test helper: mints a `Pinned` `CollectionReads` lease on the
/// current World without recording any object reads.
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, Option<CollectionReads>) {
    capture_with_holder(CertificateHolder::Pinned, f)
}

/// Protocol-test helper: mints a `ReleasableMemo` `CollectionReads` lease on
/// the current World without recording any object reads.
pub fn capture_for_memo<R>(
    kind: ReleasableMemoKind,
    f: impl FnOnce() -> R,
) -> (R, Option<CollectionReads>) {
    capture_with_holder(CertificateHolder::ReleasableMemo(kind), f)
}

struct ActiveCaptureGuard {
    owner: ObservationWorld,
}

impl Drop for ActiveCaptureGuard {
    fn drop(&mut self) {
        self.owner.leave_capture();
    }
}

fn capture_with_holder<R>(
    holder: CertificateHolder,
    f: impl FnOnce() -> R,
) -> (R, Option<CollectionReads>) {
    let owner = ObservationWorld::current();
    owner.enter_capture();
    let guard = ActiveCaptureGuard {
        owner: owner.clone(),
    };
    let result = f();
    drop(guard);
    let cert = CollectionReads::new(owner, holder);
    (result, Some(cert))
}

#[doc(hidden)]
pub fn world_state_placeholder() -> Box<dyn std::any::Any> {
    store_state::carried_placeholder()
}

#[doc(hidden)]
pub fn swap_world_state(slot: &mut dyn std::any::Any) {
    store_state::swap_carried(slot);
}

#[doc(hidden)]
#[inline(always)]
pub fn reset_carrier_tls() {}

#[cfg(debug_assertions)]
#[doc(hidden)]
#[inline(always)]
pub fn carrier_tls_fingerprint(_h: &mut u64) {}

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn installed_store_address() -> *const StoreState {
    with_store(std::ptr::from_ref)
}

/// Detached observation owner installed as this thread's TLS sentinel for
/// `heap_transfer` displacement tests.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub struct ObservationPlaceholderGuard {
    _owner: ObservationWorld,
    root: *const StoreState,
}

#[cfg(any(test, feature = "test-support"))]
impl ObservationPlaceholderGuard {
    /// # Safety
    /// The caller owns this thread's observation TLS and drops the guard
    /// before a sole-owner census of a different owner must succeed.
    #[doc(hidden)]
    pub unsafe fn install() -> Self {
        let owner = ObservationWorld::default();
        owner.install();
        let root = owner.root().as_ptr().cast_const();
        Self {
            _owner: owner,
            root,
        }
    }

    #[doc(hidden)]
    pub fn root(&self) -> *const StoreState {
        self.root
    }
}

#[cfg(any(test, feature = "test-support"))]
static_assertions::assert_not_impl_any!(ObservationPlaceholderGuard: Send, Sync, Clone, Copy);
