//! Local effect on the World's store-state TLS owner, after collector drain.
//!
//! Preserves the `SourceObservationsDetached` / `SourceObservationError`
//! receipt contract used by `facade_mark` and `parallel_entry` heap transfers
//! without retaining any `CertificatePool` or capture journal storage.

use super::*;
use crate::tagged::gc::HeapIdentity;
use std::thread::ThreadId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum SourceObservationError {
    InstalledHeap,
    MissingOwner,
    AttachedStore,
    WrongHeap,
    WrongOwner,
    WrongThread,
    StoreDisplaced,
    OwnerBorrowed,
    SuspendedBorrowed,
    ColdBorrowed,
    SuspendedScopes,
    ActiveCaptures,
    LiveCertificates,
    EscapedOwner,
    PlaceholderDisplaced,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ObservationIdentity(NonNull<WorldObservations>);
impl ObservationIdentity {
    fn of(owner: &ObservationWorld) -> Self {
        Self(NonNull::from(owner.0.as_ref()))
    }
}

/// Confined placeholder receipt. No public constructor. Not `Send`, `Sync`,
/// `Clone`, or `Copy`. The original observation `Rc` does not survive in it.
#[must_use]
#[doc(hidden)]
pub struct SourceObservationsDetached {
    heap: HeapIdentity,
    original: ObservationIdentity,
    placeholder: ObservationWorld,
    thread: ThreadId,
}
static_assertions::assert_not_impl_any!(SourceObservationsDetached: Send, Sync, Clone, Copy);

#[must_use]
pub(crate) struct SourceObservationRestoreFailure {
    pub(crate) reason: SourceObservationError,
    pub(crate) receipt: SourceObservationsDetached,
}
impl std::fmt::Debug for SourceObservationRestoreFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SourceObservationRestoreFailure")
            .field(&self.reason)
            .finish()
    }
}

fn check_idle(owner: &ObservationWorld) -> Result<(), SourceObservationError> {
    if owner.0.active_captures.get() > 0 {
        return Err(SourceObservationError::ActiveCaptures);
    }
    if owner.has_live_certificates() {
        return Err(SourceObservationError::LiveCertificates);
    }
    Ok(())
}

enum RefOwners {
    HeapOnly,
    HeapAndTls,
    ReceiptAndTls,
}

fn exclusive_refs(
    owner: &ObservationWorld,
    expected: RefOwners,
) -> Result<(), SourceObservationError> {
    let count = match expected {
        RefOwners::HeapOnly => 1,
        RefOwners::HeapAndTls | RefOwners::ReceiptAndTls => 2,
    };
    if Rc::strong_count(&owner.0) != count || Rc::weak_count(&owner.0) != 0 {
        return Err(SourceObservationError::EscapedOwner);
    }
    Ok(())
}

impl ObservationWorld {
    #[cold]
    pub(in crate::tagged) fn detach_source(
        &self,
        heap: HeapIdentity,
    ) -> Result<SourceObservationsDetached, SourceObservationError> {
        if !self.is_detached() {
            return Err(SourceObservationError::AttachedStore);
        }
        let placeholder = Self::default();
        placeholder.0.bound.set(true);
        let arriving = placeholder.clone();
        let departing = STATE.with(|slot| {
            let mut owner = slot
                .owner
                .try_borrow_mut()
                .map_err(|_| SourceObservationError::OwnerBorrowed)?;
            if !Rc::ptr_eq(&owner.0, &self.0) {
                return Err(SourceObservationError::WrongOwner);
            }
            if slot.store.get() != self.root() {
                return Err(SourceObservationError::StoreDisplaced);
            }
            check_idle(self)?;
            exclusive_refs(self, RefOwners::HeapAndTls)?;
            let departing = std::mem::replace(&mut *owner, arriving);
            slot.store.set(placeholder.root());
            Ok(departing)
        })?;
        drop(departing);
        Ok(SourceObservationsDetached {
            heap,
            original: ObservationIdentity::of(self),
            placeholder,
            thread: std::thread::current().id(),
        })
    }

    #[cold]
    pub(in crate::tagged) fn preflight_source_store_retirement(
        &self,
    ) -> Result<(), SourceObservationError> {
        STATE.with(|slot| {
            let owner = slot
                .owner
                .try_borrow()
                .map_err(|_| SourceObservationError::OwnerBorrowed)?;
            if !Rc::ptr_eq(&owner.0, &self.0) && !owner.is_detached() {
                return Err(SourceObservationError::WrongOwner);
            }
            if slot.store.get() != owner.root() {
                return Err(SourceObservationError::StoreDisplaced);
            }
            Ok(())
        })
    }

    #[cold]
    pub(in crate::tagged) fn retire_source_membership(
        &self,
        heap: HeapIdentity,
    ) -> Result<(), SourceObservationError> {
        let current = STATE.with(|slot| {
            let owner = slot
                .owner
                .try_borrow()
                .map_err(|_| SourceObservationError::OwnerBorrowed)?;
            Ok(Rc::ptr_eq(&owner.0, &self.0))
        })?;
        if current {
            drop(self.detach_source(heap)?);
        }
        self.validate_source_export()
    }

    #[cold]
    pub(in crate::tagged) fn validate_source_export(&self) -> Result<(), SourceObservationError> {
        if !self.is_detached() {
            return Err(SourceObservationError::AttachedStore);
        }
        check_idle(self)?;
        exclusive_refs(self, RefOwners::HeapOnly)
    }
}

impl SourceObservationsDetached {
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[doc(hidden)]
    pub(crate) fn original_is_current_for_test(&self) -> bool {
        STATE.with(|slot| ObservationIdentity::of(&slot.owner.borrow()) == self.original)
    }

    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[doc(hidden)]
    pub(crate) fn placeholder_is_current_for_test(&self) -> bool {
        STATE.with(|slot| {
            ObservationIdentity::of(&slot.owner.borrow())
                == ObservationIdentity::of(&self.placeholder)
        })
    }

    #[cold]
    pub(in crate::tagged) fn restore(
        self,
        heap: HeapIdentity,
        canonical: &ObservationWorld,
    ) -> Result<(), SourceObservationRestoreFailure> {
        let result = self.try_restore(heap, canonical);
        result.map_err(|reason| SourceObservationRestoreFailure {
            reason,
            receipt: self,
        })
    }

    #[cold]
    pub(in crate::tagged) fn validate_interval(
        &self,
        heap: HeapIdentity,
        canonical: &ObservationWorld,
    ) -> Result<(), SourceObservationError> {
        self.with_interval(heap, canonical, |_, _| ())
    }

    fn try_restore(
        &self,
        heap: HeapIdentity,
        canonical: &ObservationWorld,
    ) -> Result<(), SourceObservationError> {
        let departing = self.with_interval(heap, canonical, |slot, owner| {
            let departing = std::mem::replace(owner, canonical.clone());
            slot.store.set(canonical.root());
            departing
        })?;
        drop(departing);
        Ok(())
    }

    fn with_interval<R>(
        &self,
        heap: HeapIdentity,
        canonical: &ObservationWorld,
        body: impl FnOnce(&StateSlot, &mut ObservationWorld) -> R,
    ) -> Result<R, SourceObservationError> {
        if self.thread != std::thread::current().id() {
            return Err(SourceObservationError::WrongThread);
        }
        if self.heap != heap {
            return Err(SourceObservationError::WrongHeap);
        }
        if self.original != ObservationIdentity::of(canonical) {
            return Err(SourceObservationError::WrongOwner);
        }
        if !canonical.is_detached() {
            return Err(SourceObservationError::AttachedStore);
        }
        STATE.with(|slot| {
            let mut owner = slot
                .owner
                .try_borrow_mut()
                .map_err(|_| SourceObservationError::OwnerBorrowed)?;
            if !Rc::ptr_eq(&owner.0, &self.placeholder.0) {
                return Err(SourceObservationError::PlaceholderDisplaced);
            }
            if slot.store.get() != self.placeholder.root() {
                return Err(SourceObservationError::StoreDisplaced);
            }
            if !self.placeholder.is_detached() {
                return Err(SourceObservationError::AttachedStore);
            }
            check_idle(canonical)?;
            check_idle(&self.placeholder)?;
            exclusive_refs(canonical, RefOwners::HeapOnly)?;
            exclusive_refs(&self.placeholder, RefOwners::ReceiptAndTls)?;
            Ok(body(slot, &mut owner))
        })
    }
}
