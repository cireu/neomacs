use neomacs_display_protocol::font::{FontMemoryAsset, ResolvedFontIdentity};
use quick_cache::unsync::{Cache as UnsyncCache, DefaultLifecycle};
use quick_cache::UnitWeighter;
use rustc_hash::FxBuildHasher;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct NativeAssetKey {
    stable_key: String,
    face_index: u32,
}

type NativeWeakCache = UnsyncCache<
    NativeAssetKey,
    Weak<Vec<u8>>,
    UnitWeighter,
    FxBuildHasher,
    DefaultLifecycle<NativeAssetKey, Weak<Vec<u8>>>,
>;

/// Bounded weak interner for immutable bytes copied from a native font API.
///
/// The backend owns one cache per font-catalog generation. Entries never keep
/// font bytes alive by themselves: layout, frame snapshots, and rendering own
/// the strong references. The bound limits stale key metadata even when many
/// process-local fonts appear and disappear.
pub(super) struct NativeFontAssetCache {
    entries: Mutex<NativeWeakCache>,
}

impl std::fmt::Debug for NativeFontAssetCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeFontAssetCache")
            .field("len", &self.lock_entries().len())
            .finish()
    }
}

impl Default for NativeFontAssetCache {
    fn default() -> Self {
        Self::new(NonZeroUsize::new(64).expect("native font cache capacity is non-zero"))
    }
}

impl NativeFontAssetCache {
    pub(super) fn new(capacity: NonZeroUsize) -> Self {
        Self {
            entries: Mutex::new(UnsyncCache::with(
                capacity.get() as u64,
                UnitWeighter,
                FxBuildHasher::default(),
                DefaultLifecycle::default(),
            )),
        }
    }

    pub(super) fn get_or_materialize(
        &self,
        identity: &ResolvedFontIdentity,
        materialize: impl FnOnce() -> Option<Vec<u8>>,
    ) -> Option<FontMemoryAsset> {
        let stable_key = identity.stable_key.as_str();
        let face_index = identity.file_face_index();
        if identity.file_path.is_some() {
            return None;
        }
        if stable_key.is_empty() {
            return None;
        }
        let key = NativeAssetKey {
            stable_key: stable_key.to_owned(),
            face_index,
        };
        if let Some(bytes) = self.cached_bytes(&key) {
            return FontMemoryAsset::new(stable_key, bytes, face_index);
        }

        let bytes = Arc::new(materialize()?);
        let asset = FontMemoryAsset::new(stable_key, Arc::clone(&bytes), face_index)?;
        let mut entries = self.lock_entries();

        // Another resolver call may have materialized this face while the
        // platform copy ran outside the mutex. Prefer that already-published
        // allocation so callers converge on one Arc without serializing slow
        // CoreText/DirectWrite calls behind the cache lock.
        if let Some(existing_bytes) = entries.get(&key).and_then(Weak::upgrade) {
            return FontMemoryAsset::new(stable_key, existing_bytes, face_index);
        }

        entries.insert(key, Arc::downgrade(&bytes));
        Some(asset)
    }

    pub(super) fn clear(&self) {
        self.lock_entries().clear();
    }

    fn cached_bytes(&self, key: &NativeAssetKey) -> Option<Arc<Vec<u8>>> {
        let mut entries = self.lock_entries();
        let weak = entries.get(key)?;
        if let Some(bytes) = weak.upgrade() {
            Some(bytes)
        } else {
            entries.remove(key);
            None
        }
    }

    fn lock_entries(&self) -> MutexGuard<'_, NativeWeakCache> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[cfg(test)]
#[path = "native_asset_cache/tests/native_asset_cache_test.rs"]
mod tests;
