//! World-owned inline store-window protocol. Only the Baton holder mutates these Cells.
//!
//! Phase 4C 精简：移除了 64 KiB `JOURNAL_SIZE` 写日志环、`MutatorStoreState`、`CertificatePool`、
//! `ObservedEnvelope` 与 `RECENT_READS`。`StoreState` 仅保留 GC 写屏障窗口镜像与堆根指针（40 字节）。

use super::{CertificateHolder, LiveCertificateHolders, ReleasableMemoKind};
use crate::tagged::gc::{BarrierWindow, TaggedHeap};
use std::cell::{Cell, RefCell};
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::rc::Rc;

/// Heap-owned publication of GC barrier windows.
#[repr(C)]
pub(crate) struct StoreWindows {
    pub(crate) cons_window: Cell<BarrierWindow>,
    pub(crate) window: Cell<BarrierWindow>,
}

/// The authoritative store protocol lives inline at the heap tail while
/// installed, and in detached storage before installation/after retirement.
#[repr(C)]
#[doc(hidden)]
pub struct StoreState {
    pub(crate) windows: StoreWindows,
    pub(crate) heap: Cell<*mut TaggedHeap>,
}

impl StoreState {
    fn new() -> Self {
        Self {
            windows: StoreWindows {
                cons_window: Cell::new(BarrierWindow::NONE),
                window: Cell::new(BarrierWindow::NONE),
            },
            heap: Cell::new(std::ptr::null_mut()),
        }
    }

    pub(crate) fn publish_windows(&self, cons: BarrierWindow, ordinary: BarrierWindow) {
        self.windows.cons_window.set(cons);
        self.windows.window.set(ordinary);
    }
}

pub(super) struct WorldObservations {
    detached: std::cell::UnsafeCell<MaybeUninit<StoreState>>,
    inline: Cell<Option<NonNull<StoreState>>>,
    bound: Cell<bool>,
    pub(super) active_captures: Cell<usize>,
    pub(super) live_pinned: Cell<usize>,
    pub(super) live_layout_memo: Cell<usize>,
    pub(super) live_query_memo: Cell<usize>,
    pub(super) live_word_wrap_memo: Cell<usize>,
}

/// Allocation lifetime only. Executing authority is the existing World Baton
/// or stopped-owner handshake; cloning this handle never grants execution.
#[derive(Clone)]
pub(crate) struct ObservationWorld(Rc<WorldObservations>);

static_assertions::assert_not_impl_any!(ObservationWorld: Send, Sync);

impl Default for ObservationWorld {
    fn default() -> Self {
        Self(Rc::new(WorldObservations {
            detached: std::cell::UnsafeCell::new(MaybeUninit::new(StoreState::new())),
            inline: Cell::new(None),
            bound: Cell::new(false),
            active_captures: Cell::new(0),
            live_pinned: Cell::new(0),
            live_layout_memo: Cell::new(0),
            live_query_memo: Cell::new(0),
            live_word_wrap_memo: Cell::new(0),
        }))
    }
}

impl std::fmt::Debug for ObservationWorld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ObservationWorld")
            .field(&self.root())
            .finish()
    }
}

impl ObservationWorld {
    pub(super) fn current() -> Self {
        STATE.with(|slot| slot.owner.borrow().clone())
    }

    pub(super) fn store(&self) -> &StoreState {
        // SAFETY: the location descriptor selects the only initialized scalar
        // home. Heap retirement detaches before its storage can disappear.
        unsafe { self.root().as_ref() }
    }

    pub(super) fn lease_certificate(&self, holder: CertificateHolder) {
        let cell = match holder {
            CertificateHolder::Pinned => &self.0.live_pinned,
            CertificateHolder::ReleasableMemo(ReleasableMemoKind::Layout) => {
                &self.0.live_layout_memo
            }
            CertificateHolder::ReleasableMemo(ReleasableMemoKind::Query) => &self.0.live_query_memo,
            CertificateHolder::ReleasableMemo(ReleasableMemoKind::WordWrap) => {
                &self.0.live_word_wrap_memo
            }
        };
        cell.set(cell.get().saturating_add(1));
    }

    pub(super) fn enter_capture(&self) {
        self.0
            .active_captures
            .set(self.0.active_captures.get().saturating_add(1));
    }

    pub(super) fn leave_capture(&self) {
        self.0
            .active_captures
            .set(self.0.active_captures.get().saturating_sub(1));
    }

    pub(super) fn release_certificate(&self, holder: CertificateHolder) {
        let cell = match holder {
            CertificateHolder::Pinned => &self.0.live_pinned,
            CertificateHolder::ReleasableMemo(ReleasableMemoKind::Layout) => {
                &self.0.live_layout_memo
            }
            CertificateHolder::ReleasableMemo(ReleasableMemoKind::Query) => &self.0.live_query_memo,
            CertificateHolder::ReleasableMemo(ReleasableMemoKind::WordWrap) => {
                &self.0.live_word_wrap_memo
            }
        };
        cell.set(cell.get().saturating_sub(1));
    }

    #[cold]
    pub(in crate::tagged) fn has_live_certificates(&self) -> bool {
        !self.live_certificate_holders().is_empty()
    }

    #[cold]
    pub(in crate::tagged) fn has_live_pinned_certificates(&self) -> bool {
        self.0.active_captures.get() > 0 || self.0.live_pinned.get() > 0
    }

    #[cold]
    pub(in crate::tagged) fn live_certificate_holders(&self) -> LiveCertificateHolders {
        LiveCertificateHolders {
            pinned: self.0.live_pinned.get(),
            layout_memo: self.0.live_layout_memo.get(),
            query_memo: self.0.live_query_memo.get(),
            word_wrap_memo: self.0.live_word_wrap_memo.get(),
            active_capture: self.0.active_captures.get() > 0,
        }
    }

    /// The first heap may adopt an unbound TLS owner; once bound, a state
    /// always belongs to that one World.
    pub(crate) fn for_heap() -> Self {
        STATE.with(|slot| {
            let current = slot.owner.borrow();
            if !current.0.bound.replace(true) {
                return current.clone();
            }
            let next = Self::default();
            next.0.bound.set(true);
            next
        })
    }

    pub(crate) fn root(&self) -> NonNull<StoreState> {
        self.0.inline.get().unwrap_or_else(|| {
            // SAFETY: Rc retains detached storage; initialized iff inline is None.
            unsafe { NonNull::new_unchecked(self.0.detached.get().cast::<StoreState>()) }
        })
    }

    fn refresh_location_tls(&self) {
        let _ = STATE.try_with(|slot| {
            if Rc::ptr_eq(&slot.owner.borrow().0, &self.0) {
                slot.store.set(self.root());
            }
        });
    }

    /// Install only from the heap allocation's provenance root, before any
    /// temporary heap loan.
    pub(crate) unsafe fn attach(
        &self,
        heap: NonNull<TaggedHeap>,
        destination: NonNull<StoreState>,
    ) {
        unsafe { self.attach_via(heap, destination.as_ptr(), destination) };
    }

    pub(crate) unsafe fn attach_via(
        &self,
        heap: NonNull<TaggedHeap>,
        write_pointer: *mut StoreState,
        destination: NonNull<StoreState>,
    ) {
        if self.0.inline.get() == Some(destination) {
            return;
        }
        if self.0.inline.get().is_none() {
            let moved = unsafe { self.root().as_ptr().read() };
            moved.heap.set(heap.as_ptr());
            unsafe { write_pointer.write(moved) };
        } else {
            unsafe { &*write_pointer }.heap.set(heap.as_ptr());
        }
        self.0.inline.set(Some(destination));
        self.refresh_location_tls();
    }

    pub(crate) unsafe fn detach(&self, source: *const StoreState) {
        if self.0.inline.get().is_none() {
            return;
        }
        unsafe {
            self.0
                .detached
                .get()
                .cast::<StoreState>()
                .write(source.read())
        };
        self.0.inline.set(None);
        self.store().heap.set(std::ptr::null_mut());
        self.store()
            .publish_windows(BarrierWindow::NONE, BarrierWindow::NONE);
        self.refresh_location_tls();
    }

    pub(crate) fn is_detached(&self) -> bool {
        self.0.inline.get().is_none()
    }

    pub(crate) fn install(&self) {
        STATE.with(|slot| {
            if !Rc::ptr_eq(&slot.owner.borrow().0, &self.0) {
                *slot.owner.borrow_mut() = self.clone();
                slot.store.set(self.root());
            }
        });
    }
}

pub(super) struct StateSlot {
    pub(super) owner: RefCell<ObservationWorld>,
    pub(super) store: Cell<NonNull<StoreState>>,
}

impl Default for StateSlot {
    fn default() -> Self {
        let owner = ObservationWorld::default();
        let store = Cell::new(owner.root());
        Self {
            owner: RefCell::new(owner),
            store,
        }
    }
}

thread_local! {
    pub(super) static STATE: StateSlot = StateSlot::default();
}

/// One TLS pointer load and no RefCell borrow.
#[inline(always)]
pub(crate) fn with_store<R>(f: impl FnOnce(&StoreState) -> R) -> R {
    STATE.with(|slot| {
        // SAFETY: `slot.owner` retains the store allocation for this synchronous call.
        f(unsafe { slot.store.get().as_ref() })
    })
}

pub(super) fn carried_placeholder() -> Box<dyn std::any::Any> {
    Box::new(ObservationWorld::default())
}

pub(super) fn swap_carried(slot_any: &mut dyn std::any::Any) {
    let arriving = slot_any
        .downcast_mut::<ObservationWorld>()
        .expect("carried World observation owner");
    STATE.with(|slot| {
        std::mem::swap(&mut *slot.owner.borrow_mut(), arriving);
        let owner = slot.owner.borrow();
        slot.store.set(owner.root());
    });
}

pub(crate) fn clear_installed_store_heap(_heap: *mut TaggedHeap) {
    let _ = STATE.try_with(|slot| {
        debug_assert!(
            slot.owner.borrow().is_detached(),
            "detach before an exclusive collector loan"
        );
    });
}

#[path = "store_state/detachment.rs"]
mod detachment;
pub(crate) use detachment::SourceObservationRestoreFailure;
#[doc(hidden)]
pub use detachment::{SourceObservationError, SourceObservationsDetached};
