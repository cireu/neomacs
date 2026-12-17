//! Shared heap payload types used by both the tagged runtime and pdump code.
//!
//! Keeping them behind a neutral module boundary lets the tagged runtime and
//! dump/load code share the same payload structs without reviving old heap
//! module boundaries.

#[doc(hidden)]
pub mod byte_positions;
#[doc(hidden)]
pub mod continuation;
#[doc(hidden)]
pub mod overlay_storage;
#[doc(hidden)]
pub mod threading;

use self::byte_positions::EmacsBytePos;
use crate::emacs_char;
use crate::value::buffer_vocab::BufferId;
use crate::value::positions::{CharLen, CharPos0, CharRange};
use crate::value::text_props::{EmptyTextProperties, TextPropertiesRef, TextPropertyTable};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, OnceLock};

/// The position cache's byte-mutation stamp, installed by the evaluator above
/// this layer. The cache owns the epoch cell and the conversions that fill it;
/// heap payload mutations only notify it. The upper cache's fill path refuses
/// to store while this table is empty, so a mutation that skipped notification
/// can never leave a stale entry behind. The hook reads the calling thread's
/// own TLS epoch, so it stays correct on every mutator and carrier thread.
static NOTE_STRING_BYTES_CHANGED: OnceLock<fn()> = OnceLock::new();
static NOTE_STRING_BYTES_CHANGED_IDENTITY: OnceLock<&'static fn()> = OnceLock::new();

/// Hand the upper position cache its byte-mutation stamp. One-time process
/// hook, installed next to the scratch-root hooks by evaluator construction
/// and by image restore; a later install is the same function pointer and is
/// accepted.
///
/// # Safety (peer seal N9)
///
/// The hook must invalidate every position-cache entry for the mutated
/// string before it returns, and it may be installed only at the two
/// evaluator seams: `Context` construction (`eval/construct.rs` `new_inner`)
/// and image restore (`eval/pdump_reconstruct.rs`). The exact call-site
/// guard in `emacs_core/tests/architecture/mint_seal_guard_test.rs` pins
/// the seams.
#[must_use = "handle a conflicting byte-stamp publication"]
#[cold]
#[inline(never)]
pub unsafe fn install_string_bytes_changed_hook(
    stamp: &'static fn(),
) -> Result<
    crate::value::hook_publication::HookInstallStatus,
    crate::value::hook_publication::HookInstallError,
> {
    crate::value::hook_publication::publish(
        &NOTE_STRING_BYTES_CHANGED,
        &NOTE_STRING_BYTES_CHANGED_IDENTITY,
        stamp,
    )
}

/// Whether an evaluator has published the byte-mutation stamp. The position
/// cache's fill path consults this (an acquire load) before storing: without
/// the hook a later mutation could not invalidate the entry. Once set, the
/// hook never goes away.
#[inline]
#[doc(hidden)]
pub fn string_bytes_changed_hook_installed() -> bool {
    NOTE_STRING_BYTES_CHANGED.get().is_some()
}

/// Some string's bytes changed: notify the upper position cache, if an
/// evaluator has installed it.
#[inline]
fn note_string_bytes_changed() {
    if let Some(hook) = NOTE_STRING_BYTES_CHANGED.get() {
        hook();
    }
}

/// A Lisp string.
///
/// Backing bytes use Emacs internal encoding (a UTF-8 superset). For standard
/// Unicode text the bytes are valid UTF-8; raw bytes 0x80-0xFF are encoded as
/// overlong two-byte sequences (C0/C1 lead byte) which makes `as_str()` return
/// `None` for those strings. Like GNU, `SDATA` has a trailing NUL byte after
/// `SBYTES`; that terminator is not part of the Lisp string contents.
///
/// - **Multibyte:** `size_byte >= 0`. Masked `size` is the char count.
/// - **Unibyte:**   `size_byte < 0`. `size` = byte count (each byte is one char).
///   GNU distinguishes `-1` normally allocated, `-2` rodata, and `-3`
///   immovable bytecode storage.
/// 40 字节 `LispString` 尾部 16 字节联合存储（偏移 24..40，8 字节对齐）。
///
/// 5 种互斥态仅凭末尾 tag 字节（偏移 39 = `inline[15]`）与 `storage_capacity` $O(1)$ 无歧义区分：
/// - Heap Owned：`cap > 0`（`tag <= 0x7F`）；
/// - Borrowed / Static / pdump：`cap == 0 && data != null`（`tag == 0x00`）；
/// - CoW `SharedByteSlab`：`cap = -(16 + slice_start) < 0`（`tag == 0xFF`）；
/// - Inline SSO（`<= 14B`）：`inline[0..len]` + `inline[len] = 0` + `inline[15] = 0x80 | len`（`tag ∈ 0x80..=0x8E`）；
/// - Swept / Reclaimed：16 字节全清零（`data == null && cap == 0`）。
#[repr(C)]
#[derive(Clone, Copy)]
struct LispStringPtrStorage {
    data: *const u8,
    storage_capacity: usize,
}

#[repr(C)]
union LispStringStorage {
    ptr: LispStringPtrStorage,
    inline: [u8; 16],
}

impl LispStringStorage {
    #[inline(always)]
    const fn zeroed() -> Self {
        Self { inline: [0u8; 16] }
    }

    #[inline(always)]
    const fn from_ptr(data: *const u8, storage_capacity: usize) -> Self {
        Self {
            ptr: LispStringPtrStorage {
                data,
                storage_capacity,
            },
        }
    }
}

const _: () = assert!(cfg!(target_endian = "little"));
const _: () = assert!(std::mem::size_of::<LispStringStorage>() == 16);
const _: () = assert!(std::mem::align_of::<LispStringStorage>() == 8);

/// `LispString.intervals` 低 2 位多态标签：
/// - `0b00`：null（无属性）或 `*mut TextPropertyTable`（多区间全功能表）；
/// - `0b01`：整串单属性字典索引 `PropDictId`（`(id << 2) | 0b01`，零 `Box` / 零 cons 分配）。
const STRING_INTERVAL_TAG_MASK: usize = 0b11;
const STRING_INTERVAL_TAG_PROP_DICT: usize = 0b01;

#[repr(C)]
pub struct LispString {
    /// Character count plus immutable count-proof metadata in the spare top bit.
    /// Counts fit isize::MAX; SCHARS and compiled consumers mask metadata.
    size: usize,
    /// Byte count for multibyte strings, or GNU's negative unibyte marker.
    ///
    /// The offset is public through [`LispString::JIT_SIZE_BYTE_OFFSET`]; the
    /// field itself stays private (rubric 7 re-point, LEAD 14:0xZ).
    size_byte: i64,
    /// GNU Lisp_String-compatible interval pointer (低 2 位支持 4 态无开销编码).
    intervals: AtomicPtr<TextPropertyTable>,
    /// 16 字节统一存储区（偏移 24..40）：支持 Heap / Borrowed / CoW Slab / 14B Inline SSO。
    storage: LispStringStorage,
}

const _: () = assert!(std::mem::size_of::<LispString>() == 40);

const SIZE_BYTE_UNIBYTE_NORMAL: i64 = -1;
const SIZE_BYTE_UNIBYTE_RODATA: i64 = -2;
/// GNU's `-3` unibyte immovable marker. VALUE-A3-COLLAPSE (peer 00:36:00Z
/// (iv)): the relocated clear-string test names it, so the const itself gains
/// the test-support A-prime widening (one home; production stays private).
#[cfg_attr(feature = "test-support", visibility::make(pub))]
const SIZE_BYTE_UNIBYTE_IMMOVABLE: i64 = -3;

// Retaining a small cleared payload avoids a second allocation and zero fill.
// Larger copied payloads are recycled so their materialized storage can be
// reused before the string object is swept. This is a storage policy only;
// both paths securely erase all initialized bytes and preserve Lisp identity.
const CLEAR_STRING_RETAIN_BYTES: usize = 4096;

/// The two GNU string storage representations.
///
/// Keep this distinction typed at allocation boundaries: an empty unibyte
/// string and an empty multibyte string are different Lisp objects even though
/// both have zero bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[doc(hidden)]
pub enum LispStringStorageKind {
    Unibyte,
    Multibyte,
}

// The byte pointer alone does not justify sharing this owner: its interval
// table can hold mutator-local Values. Collector access to the atomic interval
// pointer word is admitted separately; it never dereferences that table.
static_assertions::assert_not_impl_any!(LispString: Send, Sync);
// Plist `Value`s are thread-confined, so the table stays `!Send` and `!Sync`
// even though its journal mark is a plain enum rather than a `Cell`.
static_assertions::assert_not_impl_any!(TextPropertyTable: Send, Sync);

/// Whether the declared count has a decoded-payload proof.
///
/// Supplied counts are valid GNU metadata without requiring agreement with a
/// payload scan. Computed permits normal syntax-property fast paths. Immutable
/// numeric metadata has no Lisp state and may cross mutator threads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[doc(hidden)]
pub enum StringCharacterCountKind {
    Computed,
    Supplied,
}
static_assertions::assert_impl_all!(StringCharacterCountKind: Send, Sync);

bitflags::bitflags! {
    /// Private immutable metadata within the size word; no payload layout change.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct StringCharacterCountFlags: usize {
        const SUPPLIED = 1usize << (usize::BITS - 1);
    }
}
static_assertions::assert_impl_all!(StringCharacterCountFlags: Send, Sync);

// Compiled code reads the size word without masking (`LispString::
// JIT_SIZE_OFFSET`): the proof bit sits above every byte count, so `size ==
// size_byte` fails for a supplied count, and fixnum tagging shifts it out of
// a compiled `length`.
const _: () = assert!(StringCharacterCountFlags::SUPPLIED.bits() > isize::MAX as usize);
const _: () = assert!(
    StringCharacterCountFlags::all().bits().trailing_zeros()
        >= usize::BITS - crate::tagged::value::FIXNUM_SHIFT
);

#[derive(Clone, Copy)]
struct StaticRoDataEntry {
    ptr: usize,
    len: usize,
}

fn static_rodata_registry() -> &'static Mutex<HashMap<u64, StaticRoDataEntry>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u64, StaticRoDataEntry>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn static_rodata_key(bytes_with_nul: &[u8]) -> u64 {
    // Stable FNV-1a over the exact executable rodata bytes, including GNU's
    // trailing NUL.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes_with_nul {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn register_static_rodata(data_with_nul: &'static [u8]) -> u64 {
    let key = static_rodata_key(data_with_nul);
    let len = data_with_nul.len() - 1;
    let mut registry = static_rodata_registry()
        .lock()
        .expect("static rodata registry poisoned");
    if let Some(existing) = registry.get(&key) {
        let existing_bytes =
            unsafe { std::slice::from_raw_parts(existing.ptr as *const u8, existing.len + 1) };
        assert_eq!(
            existing_bytes, data_with_nul,
            "static rodata string key collision"
        );
    } else {
        registry.insert(
            key,
            StaticRoDataEntry {
                ptr: data_with_nul.as_ptr() as usize,
                len,
            },
        );
    }
    key
}

fn lookup_static_rodata(key: u64, len: usize) -> Option<*const u8> {
    let registry = static_rodata_registry()
        .lock()
        .expect("static rodata registry poisoned");
    let entry = registry.get(&key)?;
    if entry.len == len {
        Some(entry.ptr as *const u8)
    } else {
        None
    }
}

/// GNU's supplied string character count, independently of payload decoding.
///
/// Zero is valid even for nonempty bytes. Negative counts never reach an
/// allocated string. Threading: this is immutable numeric metadata with no
/// Lisp state, and may cross mutator threads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[doc(hidden)]
pub struct GnuDeclaredCharacterCount(usize);

/// A supplied GNU count that cannot be represented by an allocated string.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[doc(hidden)]
pub enum GnuDeclaredCharacterCountError {
    #[error("Negative symbol-name character count")]
    Negative,
    #[error("Symbol-name character count is too large")]
    TooLarge,
}

impl TryFrom<i128> for GnuDeclaredCharacterCount {
    type Error = GnuDeclaredCharacterCountError;

    fn try_from(value: i128) -> Result<Self, Self::Error> {
        if value < 0 {
            return Err(GnuDeclaredCharacterCountError::Negative);
        }
        let count = isize::try_from(value).map_err(|_| GnuDeclaredCharacterCountError::TooLarge)?;
        Ok(Self(count as usize))
    }
}

impl From<GnuDeclaredCharacterCount> for usize {
    fn from(value: GnuDeclaredCharacterCount) -> Self {
        value.0
    }
}

static_assertions::assert_impl_all!(GnuDeclaredCharacterCount: Send, Sync);
static_assertions::assert_impl_all!(GnuDeclaredCharacterCountError: Send, Sync);
const _: () =
    assert!(std::mem::size_of::<GnuDeclaredCharacterCount>() == std::mem::size_of::<usize>());

/// GNU's signed string character coordinate (`ptrdiff_t`), distinct from a
/// validated nonnegative buffer/string position. Supplied SCHARS can make a
/// backward byte conversion negative even while all payload bytes are ASCII.
/// Threading: immutable numeric metadata, safe to move between mutator threads.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[doc(hidden)]
pub struct GnuStringCharPos(i64);

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[doc(hidden)]
pub enum GnuStringCharPosError {
    #[error("Negative GNU string character coordinate")]
    Negative,
    #[error("String character coordinate is too large")]
    TooLarge,
}

impl GnuStringCharPos {
    #[doc(hidden)]
    pub const fn new(position: i64) -> Self {
        Self(position)
    }

    #[doc(hidden)]
    pub const fn get(self) -> i64 {
        self.0
    }
}

impl TryFrom<CharPos0> for GnuStringCharPos {
    type Error = GnuStringCharPosError;

    fn try_from(position: CharPos0) -> Result<Self, Self::Error> {
        i64::try_from(position.get())
            .map(Self)
            .map_err(|_| GnuStringCharPosError::TooLarge)
    }
}

impl TryFrom<GnuStringCharPos> for CharPos0 {
    type Error = GnuStringCharPosError;

    fn try_from(position: GnuStringCharPos) -> Result<Self, Self::Error> {
        if position.get() < 0 {
            return Err(GnuStringCharPosError::Negative);
        }
        usize::try_from(position.get())
            .map(Self::new)
            .map_err(|_| GnuStringCharPosError::TooLarge)
    }
}

static_assertions::assert_impl_all!(GnuStringCharPos: Send, Sync, Copy);
static_assertions::assert_impl_all!(GnuStringCharPosError: Send, Sync);
const _: () = assert!(std::mem::size_of::<GnuStringCharPos>() == std::mem::size_of::<i64>());

#[cfg_attr(feature = "test-support", visibility::make(pub))]
struct OwnedStringDataGuard<'a> {
    string: &'a mut LispString,
    data: Vec<u8>,
}

impl Deref for OwnedStringDataGuard<'_> {
    type Target = Vec<u8>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl DerefMut for OwnedStringDataGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl Drop for OwnedStringDataGuard<'_> {
    fn drop(&mut self) {
        debug_assert!(!self.data.is_empty());
        if self.string.is_heap_owned() && self.data.len() <= self.string.ptr_raw_cap() {
            // 容量足够时直接原地回写至 `AuxiliaryHeap` 缓冲，零二次分配。
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.data.as_ptr(),
                    self.string.ptr_data() as *mut u8,
                    self.data.len(),
                );
            }
        } else {
            self.string.replace_owned_bytes_with_nul(&self.data);
        }
    }
}

struct FixedStringBytesGuard<'a> {
    string: &'a mut LispString,
    byte_len: usize,
}

impl Drop for FixedStringBytesGuard<'_> {
    fn drop(&mut self) {
        self.string.recompute_size(self.byte_len);
    }
}

// Read only by the JIT's inline string paths.
#[cfg_attr(not(feature = "jit"), allow(dead_code))]
impl LispString {
    // -- Layout for compiled code -----------------------------------------
    //
    // `#[repr(C)]` pins these. The JIT's inline string `aref`/`aset`
    // (`lowering::emit_inline_string_aref`/`_aset`) read the fields through
    // them and must answer exactly as `aref_fast`/`aset_fast` do: a
    // character is one stored byte when the string is unibyte (`size_byte <
    // 0`) or multibyte with `size_byte == size` (all ASCII, see
    // [`LispString::has_one_byte_characters`]), and a byte may be stored in
    // place only into owned storage (`storage_capacity != 0`) of a normally
    // allocated unibyte string or an all-ASCII multibyte one.

    /// Offset of the encoded character count word: `schars` plus the count
    /// proof bit, which compiled code never has to mask. `length` tags the
    /// word as a fixnum, whose shift drops the bit (asserted below); inline
    /// `aref`/`aset` use the word only behind `size_byte < 0 || size ==
    /// size_byte`, which a supplied count never passes, and a unibyte string
    /// never carries the bit.
    #[doc(hidden)]
    pub const JIT_SIZE_OFFSET: usize = std::mem::offset_of!(LispString, size);
    /// Offset of `size_byte`: the byte count, or a negative unibyte marker.
    #[doc(hidden)]
    pub const JIT_SIZE_BYTE_OFFSET: usize = std::mem::offset_of!(LispString, size_byte);
    /// Offset of the byte pointer / inline SSO start (offset 24).
    #[doc(hidden)]
    pub const JIT_DATA_OFFSET: usize = std::mem::offset_of!(LispString, storage);
    /// Offset of the owned-storage capacity word (offset 32; `> 0` 仅代表堆独占可原地写).
    #[doc(hidden)]
    pub const JIT_STORAGE_CAPACITY_OFFSET: usize =
        std::mem::offset_of!(LispString, storage) + std::mem::size_of::<*const u8>();
    /// Offset of the 40B SSO/CoW discriminator byte (offset 39: `0x80..=0x8E` SSO, `0xFF` CoW, `0x00` Heap/Static).
    #[doc(hidden)]
    pub const JIT_SSO_TAG_OFFSET: usize = std::mem::offset_of!(LispString, storage) + 15;
    /// `size_byte` of a normally allocated unibyte string (GNU's `-1`).
    #[doc(hidden)]
    pub const JIT_SIZE_BYTE_UNIBYTE: i64 = SIZE_BYTE_UNIBYTE_NORMAL;
}

const _: () = assert!(LispString::JIT_DATA_OFFSET == 24);
const _: () = assert!(LispString::JIT_STORAGE_CAPACITY_OFFSET == 32);
const _: () = assert!(LispString::JIT_SSO_TAG_OFFSET == 39);

/// Mapped pdump bytes whose length is not the length named by the string header.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedStringLengthError {
    /// Bytes actually present in the mapping, excluding the trailing NUL.
    pub mapped_len: usize,
    /// Byte count `size` / `size_byte` name.
    pub header_len: usize,
}

impl std::fmt::Display for MappedStringLengthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "mapped dump string length {} does not match header length {}",
            self.mapped_len, self.header_len
        )
    }
}

impl LispString {
    /// 40B `LispString` 14 字节内联 SSO 最大逻辑字节数（第 15 字节为 `'\0'`，第 16 字节为 `0x80 | len`）。
    pub const SSO_MAX_BYTES: usize = 14;
    const SSO_TAG_BASE: u8 = 0x80;
    const COW_TAG_BYTE: u8 = 0xFF;

    /// The character count bits of the encoded size word.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) const CHARACTER_COUNT_MASK: usize = !StringCharacterCountFlags::all().bits();

    #[inline(always)]
    fn tag_byte(&self) -> u8 {
        unsafe { self.storage.inline[15] }
    }

    /// 是否为 14 字节内联 SSO 短串（零堆分配、零 GC 额外载荷）。
    #[inline(always)]
    pub fn is_sso(&self) -> bool {
        (self.tag_byte() ^ Self::SSO_TAG_BASE) < 0x7F
    }

    /// 是否为跨线程 CoW [`SharedByteSlab`](crate::shared_slab::SharedByteSlab) 零拷贝共享大串。
    #[inline(always)]
    pub fn is_cow_slab(&self) -> bool {
        self.tag_byte() == Self::COW_TAG_BYTE
    }

    #[inline(always)]
    fn ptr_data(&self) -> *const u8 {
        unsafe { self.storage.ptr.data }
    }

    #[inline(always)]
    fn ptr_raw_cap(&self) -> usize {
        unsafe { self.storage.ptr.storage_capacity }
    }

    /// 是否持有独立的堆分配 `Vec<u8>` 缓冲。
    #[inline(always)]
    fn is_heap_owned(&self) -> bool {
        !self.is_sso() && !self.is_cow_slab() && self.ptr_raw_cap() > 0
    }

    /// 是否为只读借用（pdump 映射或静态 rodata）存储。
    #[inline(always)]
    pub fn is_borrowed(&self) -> bool {
        !self.is_sso() && !self.is_cow_slab() && self.ptr_raw_cap() == 0 && !self.ptr_data().is_null()
    }

    /// 能否在不分配新堆缓冲的情况下原地覆写等长字节（Heap Owned 或 Inline SSO）。
    #[inline(always)]
    pub(crate) fn is_writable_in_place(&self) -> bool {
        self.is_heap_owned() || self.is_sso()
    }

    #[inline(always)]
    fn data_ptr_live(&self) -> *const u8 {
        if self.is_sso() {
            unsafe { self.storage.inline.as_ptr() }
        } else {
            self.ptr_data()
        }
    }

    /// 构造 14B 内联 SSO 短串（零堆分配、自动附带 GNU 末尾 `'\0'`）。
    fn from_inline_sso(bytes: &[u8], size: usize, size_byte: i64) -> Self {
        let size_byte = Self::normalize_size_byte(size_byte, false);
        Self::assert_valid_size_byte(size_byte);
        Self::assert_unibyte_count_has_no_proof(size, size_byte);
        let len = bytes.len();
        debug_assert!(len <= Self::SSO_MAX_BYTES);
        assert_eq!(
            len,
            Self::payload_len_for(size, size_byte),
            "LispString SSO length must match GNU size/size_byte fields"
        );
        let mut inline = [0u8; 16];
        inline[..len].copy_from_slice(bytes);
        inline[len] = 0;
        inline[15] = Self::SSO_TAG_BASE | (len as u8);
        Self {
            size,
            size_byte,
            intervals: AtomicPtr::new(std::ptr::null_mut()),
            storage: LispStringStorage { inline },
        }
    }

    /// 从跨线程 [`SharedSlabSlice`](crate::shared_slab::SharedSlabSlice) 零拷贝构造 CoW `LispString`
    /// （短于 14B 自动降为内联 SSO，非 NUL 结尾中间切片自动独立拷贝防钉死与保 `SDATA` 兼容）。
    pub fn from_cow_slab_slice(
        slice: crate::shared_slab::SharedSlabSlice,
        size: usize,
        size_byte: i64,
    ) -> Self {
        let size_byte = Self::normalize_size_byte(size_byte, false);
        Self::assert_valid_size_byte(size_byte);
        Self::assert_unibyte_count_has_no_proof(size, size_byte);
        let len = slice.len();
        assert_eq!(
            len,
            Self::payload_len_for(size, size_byte),
            "LispString CoW slab length must match GNU size/size_byte fields"
        );
        if len <= Self::SSO_MAX_BYTES {
            return Self::from_inline_sso(slice.as_bytes(), size, size_byte);
        }
        let owned_slice = if slice.has_trailing_nul() {
            slice
        } else {
            crate::shared_slab::SharedSlabSlice::from_bytes(slice.as_bytes())
        };
        let (data, neg_cap) = owned_slice.into_raw_cow_parts();
        debug_assert!(neg_cap < 0);
        let storage = LispStringStorage::from_ptr(data, neg_cap as usize);
        debug_assert_eq!(unsafe { storage.inline[15] }, Self::COW_TAG_BYTE);
        Self {
            size,
            size_byte,
            intervals: AtomicPtr::new(std::ptr::null_mut()),
            storage,
        }
    }

    /// 便捷入口：由 `SharedSlabSlice` 构造多字节 CoW `LispString`。
    pub fn from_shared_slab_utf8(slice: crate::shared_slab::SharedSlabSlice) -> Self {
        let size = emacs_char::chars_in_multibyte(slice.as_bytes());
        let size_byte = slice.len() as i64;
        Self::from_cow_slab_slice(slice, size, size_byte)
    }

    /// 便捷入口：由 `SharedSlabSlice` 构造单字节 CoW `LispString`。
    pub fn from_shared_slab_unibyte(slice: crate::shared_slab::SharedSlabSlice) -> Self {
        let size = slice.len();
        Self::from_cow_slab_slice(slice, size, SIZE_BYTE_UNIBYTE_NORMAL)
    }

    /// 若本串为 CoW `SharedByteSlab` 存储，O(1) 递增引用计数导出 `SharedSlabSlice`（零字节拷贝）。
    pub fn to_shared_slab_slice(&self) -> Option<crate::shared_slab::SharedSlabSlice> {
        if !self.is_cow_slab() {
            return None;
        }
        let data = self.ptr_data();
        let neg_cap = self.ptr_raw_cap() as i64;
        // SAFETY: `is_cow_slab()` 保证 `(data, neg_cap)` 来自存活的 `SharedByteSlab::into_raw_cow_parts`。
        let (slab, start) = unsafe { crate::shared_slab::SharedByteSlab::clone_from_raw_cow(data, neg_cap) };
        Some(crate::shared_slab::SharedSlabSlice::from_slab(
            slab,
            start,
            self.sbytes(),
        ))
    }

    // -- Constructors --------------------------------------------------------

    fn normalize_size_byte(size_byte: i64, static_rodata: bool) -> i64 {
        if size_byte == SIZE_BYTE_UNIBYTE_RODATA && !static_rodata {
            SIZE_BYTE_UNIBYTE_NORMAL
        } else {
            size_byte
        }
    }

    fn assert_valid_size_byte(size_byte: i64) {
        debug_assert!(
            size_byte >= 0
                || matches!(
                    size_byte,
                    SIZE_BYTE_UNIBYTE_NORMAL
                        | SIZE_BYTE_UNIBYTE_RODATA
                        | SIZE_BYTE_UNIBYTE_IMMOVABLE
                ),
            "invalid GNU Lisp_String size_byte {size_byte}"
        );
    }

    /// Only a multibyte string carries a supplied count: compiled `aref`/`aset`
    /// compare a unibyte string's size word with an index directly.
    fn assert_unibyte_count_has_no_proof(size: usize, size_byte: i64) {
        debug_assert!(
            size_byte >= 0 || size & !Self::CHARACTER_COUNT_MASK == 0,
            "unibyte string size word carries count proof metadata"
        );
    }

    fn payload_len_for(size: usize, size_byte: i64) -> usize {
        if size_byte < 0 {
            size & Self::CHARACTER_COUNT_MASK
        } else {
            size_byte as usize
        }
    }

    /// Copy `bytes` into a payload Vec with one spare slot so
    /// `from_owned_payload`'s trailing-NUL push never reallocates (an
    /// exact-capacity Vec would double and re-copy the whole payload there).
    fn copy_payload(bytes: &[u8]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(bytes.len() + 1);
        payload.extend_from_slice(bytes);
        payload
    }

    /// Append the NUL every owned payload carries. A producer that sized its
    /// buffer exactly (most do: `to_vec`, `with_capacity(len)`, an encoder's
    /// output) leaves no room for it, and a plain `push` would then double
    /// the capacity -- a fresh allocation and a copy of the whole payload.
    /// Growing by exactly one byte usually stays inside the allocation's
    /// size class, where the allocator extends it in place.
    #[inline]
    fn push_terminator(payload: &mut Vec<u8>) {
        if payload.len() == payload.capacity() {
            payload.reserve_exact(1);
        }
        payload.push(0);
    }

    /// 从 `neovm-valloc` 域 2 (`AuxiliaryHeap`) 分配含末尾 NUL 的字符串缓冲。
    fn alloc_aux_string_bytes(bytes: &[u8]) -> (*const u8, usize) {
        let need = bytes
            .len()
            .checked_add(1)
            .expect("LispString byte length overflow");
        let (ptr, cap) = neovm_valloc::AuxiliaryHeap::global()
            .alloc_usable(need, 1)
            .unwrap_or_else(|_| {
                std::alloc::handle_alloc_error(
                    std::alloc::Layout::from_size_align(need, 1).expect("string layout"),
                )
            });
        // SAFETY: `ptr` 容量 `cap >= bytes.len() + 1`，拷贝有效字节并写入末尾 NUL。
        unsafe {
            if !bytes.is_empty() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.as_ptr(), bytes.len());
            }
            *ptr.as_ptr().add(bytes.len()) = 0;
        }
        (ptr.as_ptr() as *const u8, cap)
    }

    /// 分配已含末尾 NUL 的完整字节切片至 `AuxiliaryHeap`。
    fn alloc_aux_string_bytes_with_nul(bytes_with_nul: &[u8]) -> (*const u8, usize) {
        let need = bytes_with_nul.len().max(1);
        let (ptr, cap) = neovm_valloc::AuxiliaryHeap::global()
            .alloc_usable(need, 1)
            .unwrap_or_else(|_| {
                std::alloc::handle_alloc_error(
                    std::alloc::Layout::from_size_align(need, 1).expect("string layout"),
                )
            });
        unsafe {
            if bytes_with_nul.is_empty() {
                *ptr.as_ptr() = 0;
            } else {
                std::ptr::copy_nonoverlapping(
                    bytes_with_nul.as_ptr(),
                    ptr.as_ptr(),
                    bytes_with_nul.len(),
                );
            }
        }
        (ptr.as_ptr() as *const u8, cap)
    }

    /// 将 Heap Owned 字符串缓冲归还 `neovm-valloc` `AuxiliaryHeap`。
    #[inline]
    unsafe fn dealloc_aux_string_bytes(ptr: *const u8) {
        if let Some(nn) = std::ptr::NonNull::new(ptr as *mut u8) {
            // SAFETY: `ptr` 来自 `alloc_aux_string_bytes*` 且当前无其他活跃借用。
            unsafe { neovm_valloc::AuxiliaryHeap::global().dealloc(nn) };
        }
    }

    fn from_owned_payload(payload: Vec<u8>, size: usize, size_byte: i64) -> Self {
        let size_byte = Self::normalize_size_byte(size_byte, false);
        Self::assert_valid_size_byte(size_byte);
        Self::assert_unibyte_count_has_no_proof(size, size_byte);
        assert_eq!(
            payload.len(),
            Self::payload_len_for(size, size_byte),
            "LispString storage length must match GNU size/size_byte fields"
        );
        let (data, storage_capacity) = Self::alloc_aux_string_bytes(&payload);
        Self {
            size,
            size_byte,
            intervals: AtomicPtr::new(std::ptr::null_mut()),
            storage: LispStringStorage::from_ptr(data, storage_capacity),
        }
    }

    unsafe fn from_borrowed_bytes(
        ptr: *const u8,
        len: usize,
        size: usize,
        size_byte: i64,
        static_rodata: bool,
    ) -> Self {
        let size_byte = Self::normalize_size_byte(size_byte, static_rodata);
        Self::assert_valid_size_byte(size_byte);
        Self::assert_unibyte_count_has_no_proof(size, size_byte);
        debug_assert_eq!(len, Self::payload_len_for(size, size_byte));
        debug_assert!(!ptr.is_null());
        debug_assert_eq!(unsafe { *ptr.add(len) }, 0);
        Self {
            size,
            size_byte,
            intervals: AtomicPtr::new(std::ptr::null_mut()),
            storage: LispStringStorage::from_ptr(ptr, 0),
        }
    }

    fn release_owned_storage(&mut self) {
        if self.is_heap_owned() {
            let old_data = self.ptr_data();
            self.storage = LispStringStorage::zeroed();
            // SAFETY: Heap Owned 字节缓冲全部由 `AuxiliaryHeap::global()` 分配。
            unsafe { Self::dealloc_aux_string_bytes(old_data) };
        } else if self.is_cow_slab() {
            let data = self.ptr_data();
            let neg_cap = self.ptr_raw_cap() as i64;
            unsafe { crate::shared_slab::SharedByteSlab::release_raw_cow(data, neg_cap) };
            self.storage = LispStringStorage::zeroed();
        } else if self.is_sso() {
            self.storage = LispStringStorage::zeroed();
        }
    }

    fn replace_owned_bytes_with_nul(&mut self, bytes_with_nul: &[u8]) {
        let (new_data, new_cap) = Self::alloc_aux_string_bytes_with_nul(bytes_with_nul);
        let was_heap = self.is_heap_owned();
        let was_cow = self.is_cow_slab();
        let old_data = self.ptr_data();
        let old_capacity = self.ptr_raw_cap();
        self.storage = LispStringStorage::from_ptr(new_data, new_cap);
        if was_heap {
            unsafe { Self::dealloc_aux_string_bytes(old_data) };
        } else if was_cow {
            unsafe {
                crate::shared_slab::SharedByteSlab::release_raw_cow(old_data, old_capacity as i64)
            };
        }
    }

    fn replace_owned_payload(&mut self, payload: Vec<u8>) {
        // 先完成新缓冲分配，再摘除旧缓冲，保证异常安全。
        let (new_data, new_cap) = Self::alloc_aux_string_bytes(&payload);
        let was_heap = self.is_heap_owned();
        let was_cow = self.is_cow_slab();
        let old_data = self.ptr_data();
        let old_capacity = self.ptr_raw_cap();
        self.storage = LispStringStorage::from_ptr(new_data, new_cap);
        if was_heap {
            // SAFETY: 旧缓冲由 `AuxiliaryHeap::global()` 独占分配。
            unsafe { Self::dealloc_aux_string_bytes(old_data) };
        } else if was_cow {
            unsafe {
                crate::shared_slab::SharedByteSlab::release_raw_cow(old_data, old_capacity as i64)
            };
        }
    }

    fn ensure_owned(&mut self) {
        if self.is_heap_owned() {
            return;
        }
        let payload = Self::copy_payload(self.as_bytes());
        self.replace_owned_payload(payload);
    }

    /// Materialize borrowed/CoW/SSO bytes into heap-owned storage for a published mutation.
    pub(crate) fn materialize_owned_storage(&mut self) -> usize {
        if self.is_heap_owned() {
            return 0;
        }
        self.ensure_owned();
        self.owned_capacity()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn owned_data_guard(&mut self) -> OwnedStringDataGuard<'_> {
        self.ensure_owned();
        let len = self.sbytes() + 1;
        let data = unsafe { std::slice::from_raw_parts(self.ptr_data(), len) }.to_vec();
        OwnedStringDataGuard {
            string: self,
            data,
        }
    }

    /// SATB write barrier for the interval table, ENFORCED IN CODE at the only
    /// two mutation choke points (`ensure_intervals` handing out `&mut`,
    /// `clear_intervals` freeing the table) so no call site — wrapper or raw —
    /// can drop a published string's interval children unlogged while the
    /// concurrent GC thread may already have claimed this string as
    /// interval-free (never to be re-traced this cycle). Logs the CURRENT
    /// (pre-mutation) child values to the shared SATB buffer, deduped once per
    /// string per cycle: the first pre-image is a superset of the
    /// start-of-cycle children, and later mutations only unlink already-logged
    /// or born-black values (same argument as
    /// `push_value_children_to_satb_shared`). For UNPUBLISHED strings (fresh
    /// locals under construction) this logs values that are live via the
    /// mutator anyway — harmless floating garbage at worst. No-op (one
    /// thread-local load) unless a concurrent mark is active.
    ///
    /// The typed `mutate.rs` wrappers remain the required route for PUBLISHED
    /// strings: they additionally maintain the dump remembered set and dirty-owner
    /// tracking for the owner value, which this value-only barrier cannot.
    fn note_interval_preimage_for_satb(&self) {
        if !crate::tagged::gc::concurrent_mark_active() {
            return;
        }
        let raw = self.intervals.load(Ordering::Acquire) as usize;
        if raw == 0 || (raw & STRING_INTERVAL_TAG_MASK) != 0 {
            return;
        }
        let ptr = raw as *mut TextPropertyTable;
        // Safety: we are on the mutator thread (the only thread that mutates
        // strings), called from a `&mut self` context; the table is live
        // because only `clear_intervals`/`Drop` (both `&mut self`) free it.
        let table = unsafe { &*ptr };
        crate::tagged::gc::note_string_interval_preimage(self as *const Self as usize, table);
    }

    fn ensure_intervals(&mut self) -> &mut TextPropertyTable {
        // Barrier BEFORE the mutation the returned `&mut` enables.
        self.note_interval_preimage_for_satb();
        let raw = self.intervals.load(Ordering::Acquire) as usize;
        let ptr = if raw == 0 || (raw & STRING_INTERVAL_TAG_MASK) != 0 {
            let boxed = Box::into_raw(Box::new(TextPropertyTable::new()));
            // Release-publish the fully-constructed (empty) table: the
            // concurrent GC thread's raw word load must never observe the
            // pointer before the table's memory is initialized.
            self.intervals.store(boxed, Ordering::Release);
            boxed
        } else {
            raw as *mut TextPropertyTable
        };
        // Safety: `ptr` is this string's live, uniquely-owned table (`&mut
        // self` excludes other mutator references; the GC thread never
        // dereferences it — see `intervals_ptr`).
        unsafe { &mut *ptr }
    }

    /// 4 态 `intervals` 快速查询：若本串携带零分配整串单属性 `PropDictId`（低 2 位 `0b01`）则返回之。
    #[inline]
    pub fn uniform_prop_dict_id(&self) -> Option<crate::value::prop_dict::PropDictId> {
        let raw = self.intervals.load(Ordering::Acquire) as usize;
        if (raw & STRING_INTERVAL_TAG_MASK) == STRING_INTERVAL_TAG_PROP_DICT {
            Some(crate::value::prop_dict::PropDictId((raw >> 2) as u32))
        } else {
            None
        }
    }

    /// 4 态 `intervals` 写入整串单属性 `PropDictId`（释放旧多区间表，零 `Box` / 零 cons 分配）。
    pub fn set_uniform_prop_dict_id(&mut self, id: crate::value::prop_dict::PropDictId) {
        self.clear_intervals();
        if !id.is_empty() {
            let tagged = ((id.as_u32() as usize) << 2) | STRING_INTERVAL_TAG_PROP_DICT;
            self.intervals
                .store(tagged as *mut TextPropertyTable, Ordering::Release);
        }
    }

    /// Backward-compat shim: create from a Rust `String` + multibyte flag.
    /// For multibyte, the bytes are already valid UTF-8 (standard Unicode ==
    /// Emacs encoding for Unicode codepoints).  For unibyte, each byte is one
    /// character.
    pub fn new(text: String, multibyte: bool) -> Self {
        if multibyte {
            Self::from_utf8(&text)
        } else {
            Self::from_unibyte(text.into_bytes())
        }
    }

    /// Create a multibyte string from raw Emacs-internal-encoding bytes.
    /// The caller must ensure the bytes are valid Emacs encoding.
    pub fn from_emacs_bytes(data: Vec<u8>) -> Self {
        let size = emacs_char::chars_in_multibyte(&data);
        let size_byte = data.len() as i64;
        Self::from_owned_payload(data, size, size_byte)
    }

    /// Preserve GNU `make_multibyte_string`'s supplied character count.
    ///
    /// GNU shorthand replacement calculates counts arithmetically, so the
    /// declared count may differ from a scan of the raw concatenated bytes
    /// (`lread.c:5004`, `alloc.c:2241-2247`). This constructor does not assert
    /// a decode-count invariant. Accessors must bound all payload reads.
    /// As GNU `alloc.c:2332` does, zero bytes select the empty multibyte shape.
    #[doc(hidden)]
    pub fn from_emacs_bytes_with_declared_chars(
        data: Vec<u8>,
        chars: GnuDeclaredCharacterCount,
    ) -> Self {
        let size = if data.is_empty() { 0 } else { chars.0 };
        let size_byte = data.len() as i64;
        let size = Self::encode_character_count(size, StringCharacterCountKind::Supplied);
        Self::from_owned_payload(data, size, size_byte)
    }

    /// [`Self::from_emacs_bytes`] for a caller that already knows the
    /// character count, so the bytes are not walked a second time to
    /// recover it.
    ///
    /// GNU builds a buffer substring this way: `make_uninit_multibyte_string
    /// (end - start, end_byte - start_byte)` (`editfns.c:1608`) takes both
    /// lengths as arithmetic on positions it already holds, then does one
    /// memcpy.  `size` must be the true character count of `data`; the
    /// `debug_assert` below is the check, because `from_owned_payload` only
    /// validates the BYTE length.
    pub fn from_emacs_bytes_with_chars(data: Vec<u8>, size: usize) -> Self {
        debug_assert_eq!(
            size,
            emacs_char::chars_in_multibyte(&data),
            "caller-supplied character count must match the bytes"
        );
        let size_byte = data.len() as i64;
        Self::from_owned_payload(data, size, size_byte)
    }

    /// Classify owned Emacs bytes as GNU `make_string` does (alloc.c:2209).
    ///
    /// Valid non-ASCII sequences select multibyte storage. ASCII-only data or
    /// any invalid sequence (including C0/C1 raw-byte pairs) stays unibyte,
    /// preserving every input byte. NUL is ordinary data at this explicit
    /// length boundary; C-string callers truncate before construction.
    pub fn from_auto_emacs_bytes(data: Vec<u8>) -> Self {
        let metrics = emacs_char::parse_str_as_multibyte(&data);
        if data.len() == metrics.chars || data.len() != metrics.nbytes {
            Self::from_unibyte(data)
        } else {
            Self::from_emacs_bytes_with_chars(data, metrics.chars)
        }
    }

    /// Reconstruct a `LispString` from pdump data with pre-computed fields.
    ///
    /// `data.len()` must be the byte count those fields name
    /// (`size_byte` when it is non-negative, otherwise the unibyte character
    /// count in `size`). A mismatch panics before the record is published.
    /// The character count itself may still disagree with a scan of the
    /// bytes: GNU image reconstruction stores the dumped count.
    pub fn from_dump(data: Vec<u8>, size: usize, size_byte: i64) -> Self {
        let size = Self::character_count_word_for_image(&data, size, size_byte);
        Self::from_owned_payload(data, size, size_byte)
    }

    /// Build a Lisp string whose bytes live in a mapped pdump image.
    ///
    /// A header whose byte count is not `len` is refused before any payload
    /// read. `sbytes` follows the header, so a release build that skipped
    /// this check would read past the mapping.
    ///
    /// # Safety
    /// On `Ok`, `ptr..ptr+len+1` must remain mapped and immutable for the
    /// lifetime of the returned `LispString`, with `ptr[len] == 0`. Mutation
    /// first copies these bytes into owned storage. `Err` does not
    /// dereference `ptr`.
    #[doc(hidden)]
    pub unsafe fn from_mapped_bytes(
        ptr: *const u8,
        len: usize,
        size: usize,
        size_byte: i64,
    ) -> Result<Self, MappedStringLengthError> {
        let header_len = Self::payload_len_for(size, Self::normalize_size_byte(size_byte, false));
        if len != header_len {
            return Err(MappedStringLengthError {
                mapped_len: len,
                header_len,
            });
        }
        let mut string = unsafe { Self::from_borrowed_bytes(ptr, len, size, size_byte, false) };
        string.size = Self::character_count_word_for_image(string.as_bytes(), size, size_byte);
        Ok(string)
    }

    /// `from_unibyte` from a borrowed slice: `<= 14B` 走 40B 内联 SSO 零堆分配，
    /// 否则一次性按 `len + 1` 分配堆缓冲避免重分配。
    #[doc(hidden)]
    pub fn from_unibyte_slice(bytes: &[u8]) -> Self {
        if bytes.len() <= Self::SSO_MAX_BYTES {
            Self::from_inline_sso(bytes, bytes.len(), SIZE_BYTE_UNIBYTE_NORMAL)
        } else {
            Self::from_unibyte(Self::copy_payload(bytes))
        }
    }

    /// Create a unibyte string.  Each byte is one character; `size_byte` = -1.
    pub fn from_unibyte(data: Vec<u8>) -> Self {
        let size = data.len();
        Self::from_owned_payload(data, size, SIZE_BYTE_UNIBYTE_NORMAL)
    }

    /// Create a unibyte string whose bytes live in static read-only storage.
    ///
    /// This mirrors GNU's `size_byte == -2` state for C string constants.  If
    /// later mutated, Neomacs copies the data and demotes it to ordinary
    /// unibyte storage because it no longer points at rodata.
    pub fn from_rodata_unibyte(data_with_nul: &'static [u8]) -> Self {
        assert!(
            data_with_nul.last().is_some_and(|byte| *byte == 0),
            "GNU rodata strings must include the trailing NUL"
        );
        let size = data_with_nul.len() - 1;
        register_static_rodata(data_with_nul);
        unsafe {
            Self::from_borrowed_bytes(
                data_with_nul.as_ptr(),
                size,
                size,
                SIZE_BYTE_UNIBYTE_RODATA,
                true,
            )
        }
    }

    #[doc(hidden)]
    pub fn from_registered_rodata_unibyte(key: u64, len: usize, size: usize) -> Option<Self> {
        if size != len {
            return None;
        }
        let ptr = lookup_static_rodata(key, len)?;
        Some(unsafe { Self::from_borrowed_bytes(ptr, len, size, SIZE_BYTE_UNIBYTE_RODATA, true) })
    }

    /// Install runtime ownership metadata for a raw string object loaded from
    /// a mapped pdump image.  The GNU-visible fields (`size`, `size_byte`,
    /// `data`) are expected to already have come from the mapped object image.
    ///
    /// # Safety
    /// `ptr..ptr+len+1` must remain mapped and immutable for the lifetime of
    /// this string, with `ptr[len] == 0`.
    #[cfg_attr(not(debug_assertions), allow(dead_code))] // debug-only verification caller (pdump convert.rs)
    #[doc(hidden)]
    pub unsafe fn install_mapped_storage_sidecar(
        &mut self,
        ptr: *const u8,
        len: usize,
    ) -> Result<(), String> {
        // SAFETY: `lookup_static_rodata` returns a NUL-terminated static slice of `len` bytes.
        unsafe { self.validate_storage_install(ptr, len)? };
        self.storage = LispStringStorage::from_ptr(ptr, 0);
        Ok(())
    }

    /// Install runtime ownership metadata for a raw rodata string object
    /// loaded from a mapped pdump image.
    #[doc(hidden)]
    pub fn install_registered_rodata_sidecar(
        &mut self,
        key: u64,
        len: usize,
    ) -> Result<(), String> {
        if self.size_byte != SIZE_BYTE_UNIBYTE_RODATA {
            return Err(format!(
                "static rodata string has non-rodata size_byte {}",
                self.size_byte
            ));
        }
        let ptr = lookup_static_rodata(key, len).ok_or_else(|| {
            format!("static rodata string key {key:#x} length {len} is not registered")
        })?;
        // SAFETY: `lookup_static_rodata` returns a NUL-terminated static slice of `len` bytes.
        unsafe { self.validate_storage_install(ptr, len)? };
        self.storage = LispStringStorage::from_ptr(ptr, 0);
        Ok(())
    }

    /// # Safety
    /// `ptr` must address `len + 1` initialized bytes (including the trailing NUL).
    unsafe fn validate_storage_install(&self, ptr: *const u8, len: usize) -> Result<(), String> {
        if ptr.is_null() {
            return Err("LispString storage pointer is null".into());
        }
        if len != self.sbytes() {
            return Err(format!(
                "LispString storage length {len} does not match SBYTES {}",
                self.sbytes()
            ));
        }
        let cur_data = self.ptr_data();
        if !self.is_sso() && !cur_data.is_null() && cur_data != ptr {
            return Err(format!(
                "LispString data pointer {:p} does not match sidecar pointer {:p}",
                cur_data, ptr
            ));
        }
        let trailing_nul = unsafe { *ptr.add(len) };
        if trailing_nul != 0 {
            return Err("GNU Lisp_String data is not NUL-terminated after SBYTES".into());
        }
        Ok(())
    }

    #[doc(hidden)]
    pub const fn data_field_offset() -> usize {
        std::mem::offset_of!(LispString, storage)
    }

    /// Rebuild a string from its raw internal bytes and character count.
    ///
    /// `schars == bytes.len()` means every byte is one character, which is
    /// the unibyte shape; anything else is Emacs's multibyte encoding.
    ///
    /// The multibyte FLAG is deliberately not recoverable here, and must not
    /// be: `equal` compares SCHARS, SBYTES and bytes (GNU `Fequal`), so an
    /// all-ASCII unibyte string and its multibyte twin are `equal` and are
    /// therefore the same hash key. Distinguishing them would be wrong.
    pub(crate) fn from_bytes_with_schars(bytes: &[u8], schars: usize) -> Self {
        if schars == bytes.len() {
            Self::from_unibyte_slice(bytes)
        } else {
            let data = Self::copy_payload(bytes);
            let size_byte = bytes.len() as i64;
            Self::from_dump(data, schars, size_byte)
        }
    }

    /// Create a multibyte string from valid UTF-8.
    /// `<= 14B` 走 40B 内联 SSO（零堆分配），否则拷贝入堆缓冲。
    pub fn from_utf8(s: &str) -> Self {
        let size = s.chars().count();
        let size_byte = s.len() as i64;
        if s.len() <= Self::SSO_MAX_BYTES {
            Self::from_inline_sso(s.as_bytes(), size, size_byte)
        } else {
            let data = Self::copy_payload(s.as_bytes());
            Self::from_owned_payload(data, size, size_byte)
        }
    }

    // -- Accessors -----------------------------------------------------------

    /// Raw byte access.
    pub fn as_bytes(&self) -> &[u8] {
        let len = self.sbytes();
        if len == 0 {
            &[]
        } else if self.is_sso() {
            unsafe { &self.storage.inline[..len] }
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr_data(), len) }
        }
    }

    /// Whether this string header has been RECLAIMED by the collector.
    #[inline]
    #[doc(hidden)]
    pub fn is_reclaimed(&self) -> bool {
        !self.is_sso() && !self.is_cow_slab() && self.ptr_data().is_null()
    }

    /// Try to view the data as a UTF-8 `&str`.
    /// Returns `None` if the bytes contain non-UTF-8 sequences (e.g. overlong
    /// C0/C1 raw-byte encodings from `.elc` files).
    ///
    /// Prefer `as_bytes()` for byte-level equality: two different non-UTF-8
    /// strings both return `None`, so `as_utf8_str() == as_utf8_str()` would
    /// silently treat them as equal.
    pub fn as_utf8_str(&self) -> Option<&str> {
        std::str::from_utf8(self.as_bytes()).ok()
    }

    #[inline]
    fn encode_character_count(count: usize, kind: StringCharacterCountKind) -> usize {
        debug_assert!(count <= Self::CHARACTER_COUNT_MASK);
        count
            | match kind {
                StringCharacterCountKind::Computed => StringCharacterCountFlags::empty().bits(),
                StringCharacterCountKind::Supplied => StringCharacterCountFlags::SUPPLIED.bits(),
            }
    }

    /// Regenerate count proof at a cold image/reconstruction boundary. Numeric
    /// dump sizes remain SCHARS; mapped images bake the encoded private word.
    /// The scan happens while building an image, never during regex lookup.
    #[doc(hidden)]
    pub fn character_count_word_for_image(payload: &[u8], count: usize, size_byte: i64) -> usize {
        let kind = if size_byte < 0 || Self::is_decoded_multibyte_count(payload, count) {
            StringCharacterCountKind::Computed
        } else {
            StringCharacterCountKind::Supplied
        };
        Self::encode_character_count(count, kind)
    }

    /// Whether COUNT is the decoded character count of the multibyte PAYLOAD.
    /// A count equal to the byte length is decoded only for ASCII bytes:
    /// every other character takes two or more bytes, and equal counts are
    /// what [`Self::has_one_byte_characters`] and compiled code test.
    fn is_decoded_multibyte_count(payload: &[u8], count: usize) -> bool {
        if count == payload.len() {
            payload.is_ascii()
        } else {
            emacs_char::chars_in_multibyte(payload) == count
        }
    }

    #[inline]
    #[doc(hidden)]
    pub fn character_count_kind(&self) -> StringCharacterCountKind {
        let flags = StringCharacterCountFlags::from_bits_truncate(self.size);
        if flags.contains(StringCharacterCountFlags::SUPPLIED) {
            StringCharacterCountKind::Supplied
        } else {
            StringCharacterCountKind::Computed
        }
    }

    /// Whether each character is one stored byte, so a character index is a
    /// byte index and the byte is the character: unibyte storage, or a
    /// multibyte string whose computed count equals its byte count (all
    /// ASCII). This compares the encoded size word, so a supplied count never
    /// qualifies, even one equal to the byte count. Compiled `aref`/`aset`
    /// test the same raw words.
    #[inline]
    #[doc(hidden)]
    pub fn has_one_byte_characters(&self) -> bool {
        self.size_byte < 0 || self.size == self.size_byte as usize
    }

    /// Character count, excluding immutable proof metadata.
    #[inline]
    pub fn schars(&self) -> usize {
        self.size & Self::CHARACTER_COUNT_MASK
    }

    /// Byte count.  For multibyte strings this is `data.len()`; for unibyte
    /// strings this is also `data.len()` (= size, since each byte is one char).
    pub fn sbytes(&self) -> usize {
        if self.size_byte < 0 {
            // Unibyte constructors keep the size word free of count-proof metadata.
            self.size
        } else {
            self.size_byte as usize
        }
    }

    /// Whether this is a multibyte string (`size_byte >= 0`).
    pub fn is_multibyte(&self) -> bool {
        self.size_byte >= 0
    }

    #[doc(hidden)]
    pub fn storage_kind(&self) -> LispStringStorageKind {
        if self.is_multibyte() {
            LispStringStorageKind::Multibyte
        } else {
            LispStringStorageKind::Unibyte
        }
    }

    /// Raw GNU `Lisp_String.u.s.size_byte` value.
    pub fn size_byte(&self) -> i64 {
        self.size_byte
    }

    #[doc(hidden)]
    pub fn rodata_key(&self) -> Option<u64> {
        if !self.is_rodata() {
            return None;
        }
        let bytes_with_nul =
            unsafe { std::slice::from_raw_parts(self.data_ptr_live(), self.sbytes() + 1) };
        Some(static_rodata_key(bytes_with_nul))
    }

    /// True for GNU's `size_byte == -2`: unibyte bytes in read-only storage.
    pub fn is_rodata(&self) -> bool {
        self.size_byte == SIZE_BYTE_UNIBYTE_RODATA
    }

    /// True for GNU's `size_byte == -3`: unibyte bytes that must not move.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn is_immovable(&self) -> bool {
        self.size_byte == SIZE_BYTE_UNIBYTE_IMMOVABLE
    }

    /// Mirror GNU `pin_string`: mark a unibyte string as immovable bytecode
    /// storage.  Multibyte strings cannot be pinned this way.
    pub fn pin_immovable(&mut self) {
        debug_assert!(
            !self.is_multibyte(),
            "GNU pin_string only accepts unibyte strings"
        );
        self.ensure_owned();
        self.size = self.sbytes();
        self.size_byte = SIZE_BYTE_UNIBYTE_IMMOVABLE;
    }

    /// Raw interval-table pointer word (null = no table). The ONLY string
    /// accessor the concurrent GC thread may use: reading the word is safe
    /// from any thread, but DEREFERENCING the result is mutator-side only
    /// (see `intervals`). Acquire pairs with `ensure_intervals`' Release
    /// publish — the null check alone would be sound Relaxed, but Acquire is
    /// the safe default (free on x86) and covers any reader that goes on to
    /// dereference.
    #[inline]
    pub(crate) fn intervals_ptr(&self) -> *mut TextPropertyTable {
        self.intervals.load(Ordering::Acquire)
    }

    /// Text-property interval tree attached to this string, like GNU's
    /// `Lisp_String.u.s.intervals`.
    /// An interval-free string returns a typed empty view without table
    /// storage; an attached table stays borrowed from this string.
    ///
    /// MUTATOR-SIDE ONLY: dereferences the interval table, which the mutator
    /// can free at any time via `clear_intervals` — the concurrent GC thread
    /// must never call this (it reads only the pointer word via
    /// `intervals_ptr`; a dereference here on the GC thread is a
    /// use-after-free).
    pub fn intervals(&self) -> TextPropertiesRef<'_> {
        let raw = self.intervals.load(Ordering::Acquire) as usize;
        if raw == 0 || (raw & STRING_INTERVAL_TAG_MASK) != 0 {
            EmptyTextProperties::new().view()
        } else {
            let ptr = raw as *const TextPropertyTable;
            // SAFETY: non-null 且低 2 位为 0 表示活体 Box 分配表；释放仅经 `&mut self`。
            TextPropertiesRef::from_table(unsafe { &*ptr })
        }
    }

    pub fn has_intervals(&self) -> bool {
        !self.intervals.load(Ordering::Acquire).is_null()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn clear_intervals(&mut self) {
        self.note_interval_preimage_for_satb();
        let raw = self.intervals.swap(std::ptr::null_mut(), Ordering::AcqRel) as usize;
        if raw != 0 && (raw & STRING_INTERVAL_TAG_MASK) == 0 {
            // Safety: the swap took the unique owning pointer.
            drop(unsafe { Box::from_raw(raw as *mut TextPropertyTable) });
        }
    }

    /// Erase owned bytes before they can be released or reused.
    ///
    /// Heap Owned 与 Inline SSO 均就地安全擦零；Borrowed 与 CoW 共享块绝不越权改写。
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn erase_owned_payload(&mut self) {
        let len = self.sbytes();
        let bytes: &mut [u8] = if self.is_sso() {
            unsafe { &mut self.storage.inline[..len] }
        } else if self.is_heap_owned() {
            unsafe { std::slice::from_raw_parts_mut(self.ptr_data() as *mut u8, len + 1) }
        } else {
            return;
        };
        #[cfg(all(target_os = "linux", any(target_env = "gnu", target_env = "musl")))]
        {
            // SAFETY: the entire slice is writable; explicit_bzero preserves
            // the erasure even when the allocation is immediately freed.
            unsafe { libc::explicit_bzero(bytes.as_mut_ptr().cast(), bytes.len()) };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: both lengths describe the writable slice exactly. Handle
            // a library rejection without leaving any sensitive bytes behind.
            if unsafe { libc::memset_s(bytes.as_mut_ptr().cast(), bytes.len(), 0, bytes.len()) }
                != 0
            {
                for byte in bytes {
                    // SAFETY: `byte` exclusively references a live payload byte.
                    unsafe { std::ptr::write_volatile(byte, 0) };
                }
            }
        }
        #[cfg(not(any(
            all(target_os = "linux", any(target_env = "gnu", target_env = "musl")),
            target_os = "macos"
        )))]
        for byte in bytes {
            // SAFETY: `byte` exclusively references a live payload byte.
            unsafe { std::ptr::write_volatile(byte, 0) };
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
    }

    /// Clear the bytes and properties, then expose every byte as a character.
    ///
    /// GNU `Fclear_string` erases the old contents. Small owned payloads stay
    /// in place; larger ordinary payloads are erased before replacement so
    /// subsequent copies can reuse their materialized storage before GC.
    /// Pinned bytecode storage stays in place for this mutation; GNU's unibyte
    /// conversion then demotes its marker. Borrowed dump or static bytes receive
    /// a separate zero payload.
    /// Published owners must use the `clear_string_contents` mutation wrapper.
    #[doc(hidden)]
    pub fn clear_contents_to_unibyte(&mut self) {
        self.clear_contents_to_unibyte_allocation();
    }

    /// Return newly allocated storage so a published owner can bill the
    /// operation without observing backing identities around an in-place edit.
    pub(crate) fn clear_contents_to_unibyte_allocation(&mut self) -> usize {
        let len = self.sbytes();
        let mut allocated = 0;
        self.clear_intervals();
        if len != 0 || self.is_multibyte() {
            if self.is_sso() {
                self.erase_owned_payload();
                unsafe {
                    self.storage.inline[len] = 0;
                    self.storage.inline[15] = Self::SSO_TAG_BASE | (len as u8);
                }
            } else if self.is_heap_owned()
                && (len <= CLEAR_STRING_RETAIN_BYTES || self.is_immovable())
            {
                self.erase_owned_payload();
            } else {
                // Every valid string already carries a NUL at `len`. Reserve
                // that byte with the zero allocation so replacement does not
                // grow and copy the payload merely to append its terminator.
                let mut replacement = vec![0; len + 1];
                replacement.truncate(len);
                self.erase_owned_payload();
                self.replace_owned_payload(replacement);
                allocated = self.owned_capacity();
            }
            self.size = len;
            self.size_byte = SIZE_BYTE_UNIBYTE_NORMAL;
        }
        note_string_bytes_changed();
        allocated
    }

    /// Mutable text-property interval tree attached to this string.
    ///
    /// SATB enforcement lives inside `ensure_intervals` (the pre-mutation
    /// child values are logged), so no caller can drop interval children
    /// unlogged. PUBLISHED strings must still be mutated via the `mutate.rs`
    /// typed wrappers, which also maintain the dump remembered set and
    /// dirty-owner tracking for the OWNER value. Direct calls are only
    /// appropriate on strings not yet reachable from the Lisp graph (fresh
    /// locals under construction).
    pub fn intervals_mut(&mut self) -> &mut TextPropertyTable {
        self.ensure_intervals()
    }

    /// Backward-compat accessor matching the old `pub multibyte` field.
    pub fn multibyte(&self) -> bool {
        self.is_multibyte()
    }

    #[doc(hidden)]
    pub fn byte_len(&self) -> usize {
        self.sbytes()
    }

    /// Return the byte offset for a character position.
    ///
    /// Mirrors GNU `string_char_to_byte`: when `SCHARS == SBYTES`, every
    /// character occupies one byte even if the string is marked multibyte, so
    /// the conversion is an O(1) identity operation.
    #[doc(hidden)]
    pub fn char_to_byte_pos(&self, char_pos: usize) -> usize {
        let schars = self.schars();
        let char_pos = char_pos.min(schars);
        if !self.is_multibyte() || schars == self.sbytes() {
            char_pos
        } else if char_pos > 0 && char_pos >= schars - char_pos {
            // GNU chooses the backward route on equal distances too
            // (fns.c:1220-1241). Keep zero at the initialized payload start.
            emacs_char::char_to_byte_pos_from_end(self.as_bytes(), schars - char_pos)
        } else {
            emacs_char::char_to_byte_pos(self.as_bytes(), char_pos)
        }
    }

    /// GNU's signed character coordinate for a physical byte offset.
    ///
    /// Like `string_byte_to_char` (fns.c:1260-1294), the nearest end and
    /// backward ties use supplied SCHARS rather than a payload recount.
    /// Negative results are valid GNU positions, not unsigned coordinates.
    /// String metadata must be representable by GNU ptrdiff_t: normal owned
    /// sizes are bounded by Vec's isize::MAX and supplied counts validate that
    /// bound. Existing dump constructors require valid GNU metadata too.
    /// Physical scans stay inside the initialized byte slice.
    #[doc(hidden)]
    pub fn byte_to_gnu_char_pos(&self, byte_pos: usize) -> GnuStringCharPos {
        let sbytes = self.sbytes();
        let byte_pos = byte_pos.min(sbytes);
        let char_pos = if !self.is_multibyte() || self.schars() == sbytes {
            byte_pos as i64
        } else if byte_pos < sbytes - byte_pos {
            emacs_char::byte_to_char_pos(self.as_bytes(), byte_pos) as i64
        } else {
            self.schars() as i64
                - emacs_char::byte_to_char_pos(&self.as_bytes()[byte_pos..], sbytes - byte_pos)
                    as i64
        };
        GnuStringCharPos::new(char_pos)
    }

    /// Heap bytes reserved by an owned byte backing, including capacity for
    /// GNU's trailing NUL. Mapped/static strings reserve no allocator-backed
    /// payload bytes in this process; their bytes belong to the pdump mapping
    /// or executable image instead.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn owned_capacity(&self) -> usize {
        if self.is_heap_owned() {
            self.ptr_raw_cap()
        } else {
            0
        }
    }

    /// Copy the identity of a published owned allocation for GC charging.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn owned_storage_identity(&self) -> Option<(usize, usize)> {
        self.is_heap_owned()
            .then(|| (self.ptr_data() as usize, self.ptr_raw_cap()))
    }

    pub(crate) fn has_owned_storage(&self) -> bool {
        self.is_heap_owned()
    }

    #[doc(hidden)]
    pub fn is_empty(&self) -> bool {
        self.sbytes() == 0
    }

    #[doc(hidden)]
    pub fn is_ascii(&self) -> bool {
        self.as_bytes().is_ascii()
    }

    /// Mutate the logical string bytes and restore GNU string invariants before
    /// returning: trailing NUL after `SBYTES`, direct data pointer, and cached
    /// character/byte sizes.
    /// Overwrite the byte at `byte_pos`, for a replacement that cannot change
    /// the character count: any byte of a unibyte string, or an ASCII byte
    /// over an ASCII byte of a multibyte one -- the only replacements `aset`
    /// makes. [`Self::mutate_bytes`] would pop and re-push the trailing NUL
    /// and recount a multibyte string's characters (a scan of the whole
    /// string per `aset`).
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn set_byte_same_char_count(&mut self, byte_pos: usize, byte: u8) {
        debug_assert!(byte_pos < self.sbytes(), "byte position in range");
        debug_assert!(
            !self.is_multibyte() || (byte < 0x80 && self.as_bytes()[byte_pos] < 0x80),
            "a multibyte string only takes ASCII over ASCII in place"
        );
        if self.is_rodata() {
            self.size_byte = SIZE_BYTE_UNIBYTE_NORMAL;
        }
        if self.is_sso() {
            unsafe { self.storage.inline[byte_pos] = byte };
            return;
        }
        self.ensure_owned();
        // SAFETY: owned storage holds `sbytes() + 1` initialized bytes.
        unsafe { *(self.ptr_data() as *mut u8).add(byte_pos) = byte };
    }

    /// Edit an existing byte extent without exposing capacity or its NUL.
    /// Restore cached character counts even when the caller unwinds.
    pub(crate) fn mutate_fixed_bytes<R>(&mut self, f: impl FnOnce(&mut [u8]) -> R) -> R {
        if self.is_rodata() {
            self.size_byte = SIZE_BYTE_UNIBYTE_NORMAL;
        }
        let byte_len = self.sbytes();
        if self.is_sso() {
            let guard = FixedStringBytesGuard {
                string: self,
                byte_len,
            };
            let bytes = unsafe { &mut guard.string.storage.inline[..byte_len] };
            return f(bytes);
        }
        self.ensure_owned();
        let guard = FixedStringBytesGuard {
            string: self,
            byte_len,
        };
        // SAFETY: owned storage has byte_len + 1 initialized bytes, and this
        // exclusive loan excludes the trailing NUL and cannot grow the backing.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(guard.string.ptr_data() as *mut u8, byte_len)
        };
        f(bytes)
    }

    pub fn mutate_bytes<R>(&mut self, f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
        if self.is_rodata() {
            self.size_byte = SIZE_BYTE_UNIBYTE_NORMAL;
        }
        let (result, byte_len) = {
            let mut data = self.owned_data_guard();
            debug_assert_eq!(
                data.last().copied(),
                Some(0),
                "owned LispString storage must include trailing NUL"
            );
            data.pop();
            let result = f(&mut data);
            let byte_len = data.len();
            data.push(0);
            (result, byte_len)
        };
        self.recompute_size(byte_len);
        result
    }

    /// Recompute cached `size` (and `size_byte`) from the current data.
    ///
    /// General byte mutations end here and invalidate cached positions.
    /// `clear_contents_to_unibyte` restores its known shape and invalidates
    /// the cache directly, without scanning the zeroed bytes.
    fn recompute_size(&mut self, byte_len: usize) {
        note_string_bytes_changed();
        if self.size_byte >= 0 {
            // multibyte
            let data = if byte_len == 0 {
                &[]
            } else if self.is_sso() {
                unsafe { &self.storage.inline[..byte_len] }
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr_data(), byte_len) }
            };
            let size = emacs_char::chars_in_multibyte(data);
            self.size = size;
            self.size_byte = byte_len as i64;
        } else {
            // unibyte
            self.size = byte_len;
        }
    }

    fn slice_bytes_no_properties_with_char_len(
        &self,
        start: usize,
        end: usize,
        char_len: Option<usize>,
    ) -> Option<Self> {
        if end > self.as_bytes().len() || start > end {
            return None;
        }
        let slice = &self.as_bytes()[start..end];
        Some(if self.size_byte >= 0 {
            // multibyte
            if let Some(char_len) = char_len {
                let count = Self::encode_character_count(char_len, self.character_count_kind());
                if slice.len() <= Self::SSO_MAX_BYTES {
                    Self::from_inline_sso(slice, count, slice.len() as i64)
                } else {
                    Self::from_owned_payload(Self::copy_payload(slice), count, slice.len() as i64)
                }
            } else if slice.len() <= Self::SSO_MAX_BYTES {
                let count = emacs_char::chars_in_multibyte(slice);
                Self::from_inline_sso(slice, count, slice.len() as i64)
            } else {
                Self::from_emacs_bytes(Self::copy_payload(slice))
            }
        } else {
            Self::from_unibyte_slice(slice)
        })
    }

    fn slice_bytes_no_properties(&self, start: usize, end: usize) -> Option<Self> {
        self.slice_bytes_no_properties_with_char_len(start, end, None)
    }

    /// Byte-index slice without text properties, matching GNU
    /// `substring-no-properties`.
    pub fn slice_no_properties(&self, start: usize, end: usize) -> Option<Self> {
        self.slice_bytes_no_properties(start, end)
    }

    /// The same text with every text property dropped.
    pub fn without_properties(&self) -> Self {
        if self.is_cow_slab() {
            let data = self.ptr_data();
            let neg_cap = self.ptr_raw_cap();
            unsafe {
                crate::shared_slab::SharedByteSlab::retain_raw_cow(data, neg_cap as i64);
            }
            return Self {
                size: self.size,
                size_byte: self.size_byte,
                intervals: AtomicPtr::new(std::ptr::null_mut()),
                storage: LispStringStorage::from_ptr(data, neg_cap),
            };
        }
        let bytes = self.as_bytes();
        if bytes.len() <= Self::SSO_MAX_BYTES && !self.is_rodata() && !self.is_immovable() {
            return Self::from_inline_sso(bytes, self.size, self.size_byte);
        }
        Self::from_owned_payload(Self::copy_payload(bytes), self.size, self.size_byte)
    }

    /// Byte-index slice without text properties when the caller already knows
    /// the corresponding character bounds.
    #[doc(hidden)]
    pub fn slice_no_properties_with_char_bounds(
        &self,
        start: usize,
        end: usize,
        char_start: usize,
        char_end: usize,
    ) -> Option<Self> {
        if char_start > char_end || char_end > self.schars() {
            return None;
        }
        self.slice_bytes_no_properties_with_char_len(start, end, Some(char_end - char_start))
    }

    /// Byte-index slice that preserves text properties, matching GNU
    /// `substring`/`substring_both`.
    pub fn slice(&self, start: usize, end: usize) -> Option<Self> {
        let (char_start, char_end) = if self.is_multibyte() {
            (
                CharPos0::try_from(self.byte_to_gnu_char_pos(start))
                    .ok()?
                    .get(),
                CharPos0::try_from(self.byte_to_gnu_char_pos(end))
                    .ok()?
                    .get(),
            )
        } else {
            (start, end)
        };
        self.slice_with_char_bounds(start, end, char_start, char_end)
    }

    /// Byte-index slice that preserves text properties when the caller already
    /// knows the corresponding character bounds, matching GNU
    /// `substring_both`.
    #[doc(hidden)]
    pub fn slice_with_char_bounds(
        &self,
        start: usize,
        end: usize,
        char_start: usize,
        char_end: usize,
    ) -> Option<Self> {
        let mut result =
            self.slice_no_properties_with_char_bounds(start, end, char_start, char_end)?;
        let intervals = self.intervals().slice_char_range(CharRange::new(
            CharPos0::new(char_start),
            CharPos0::new(char_end),
        ));
        if !intervals.is_empty() {
            *result.intervals_mut() = intervals;
        }
        Some(result)
    }

    pub fn concat(&self, other: &Self) -> Self {
        let multibyte = self.is_multibyte() || other.is_multibyte();
        // Issue #131: when unifying a unibyte piece into a multibyte result,
        // promote its raw bytes to the Emacs multibyte encoding (high bytes ->
        // eight-bit chars) like GNU `concat`, rather than splicing raw bytes
        // into a multibyte string and producing a malformed sequence.
        let mut data = if multibyte && !self.is_multibyte() {
            crate::emacs_char::str_to_multibyte(self.as_bytes())
        } else {
            self.as_bytes().to_vec()
        };
        if multibyte && !other.is_multibyte() {
            data.extend_from_slice(&crate::emacs_char::str_to_multibyte(other.as_bytes()));
        } else {
            data.extend_from_slice(other.as_bytes());
        }
        let mut result = if multibyte {
            Self::from_emacs_bytes(data)
        } else {
            Self::from_unibyte(data)
        };

        let mut intervals = self.intervals().to_owned_table();
        let empty;
        let other_intervals = match other.intervals().as_table() {
            Some(table) => table,
            None => {
                // Appending an empty source still advances the destination's
                // revision ticks. This local table has no heap allocation.
                empty = TextPropertyTable::new();
                &empty
            }
        };
        intervals.append_shifted_at_char_offset(other_intervals, CharLen::new(self.schars()));
        if !intervals.is_empty() {
            *result.intervals_mut() = intervals;
        }
        result
    }

    /// Replace the entire contents with a UTF-8 string, preserving the
    /// multibyte/unibyte flag.
    pub fn set_from_str(&mut self, s: &str) {
        let was_rodata = self.is_rodata();
        self.replace_owned_payload(Self::copy_payload(s.as_bytes()));
        if was_rodata {
            self.size_byte = SIZE_BYTE_UNIBYTE_NORMAL;
        }
        self.recompute_size(s.len());
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn has_trailing_nul(&self) -> bool {
        !self.is_reclaimed() && unsafe { *self.data_ptr_live().add(self.sbytes()) == 0 }
    }
}

impl LispString {
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn borrowed_alias(&self) -> Option<LispString> {
        if !self.is_borrowed() || self.has_intervals() {
            return None;
        }
        Some(LispString {
            size: self.size,
            size_byte: self.size_byte,
            intervals: AtomicPtr::new(std::ptr::null_mut()),
            storage: LispStringStorage::from_ptr(self.ptr_data(), 0),
        })
    }
}

impl Clone for LispString {
    /// Mutator-side only (dereferences the interval table via `intervals`).
    fn clone(&self) -> Self {
        let raw_iv = self.intervals.load(Ordering::Acquire) as usize;
        let intervals = if raw_iv == 0 {
            std::ptr::null_mut()
        } else if (raw_iv & STRING_INTERVAL_TAG_MASK) != 0 {
            raw_iv as *mut TextPropertyTable
        } else {
            Box::into_raw(Box::new(self.intervals().to_owned_table()))
        };
        let mut cloned = if self.is_cow_slab() {
            let data = self.ptr_data();
            let neg_cap = self.ptr_raw_cap();
            unsafe {
                crate::shared_slab::SharedByteSlab::retain_raw_cow(data, neg_cap as i64);
            }
            Self {
                size: self.size,
                size_byte: self.size_byte,
                intervals: AtomicPtr::new(std::ptr::null_mut()),
                storage: LispStringStorage::from_ptr(data, neg_cap),
            }
        } else if self.is_sso() {
            Self {
                size: self.size,
                size_byte: self.size_byte,
                intervals: AtomicPtr::new(std::ptr::null_mut()),
                storage: LispStringStorage {
                    inline: unsafe { self.storage.inline },
                },
            }
        } else {
            Self::from_owned_payload(
                Self::copy_payload(self.as_bytes()),
                self.size,
                self.size_byte,
            )
        };
        cloned.intervals = AtomicPtr::new(intervals);
        cloned
    }
}

/// Rust-owned string payloads retain the Lisp objects in their interval plists.
/// Heap strings and Context-held copies have the same tracing obligation.
impl crate::gc_trace::GcTrace for LispString {
    fn trace_roots(&self, roots: &mut Vec<crate::tagged::value::TaggedValue>) {
        self.intervals().for_each_root(|root| roots.push(root));
    }

    fn trace_roots_with(&self, visit: &mut dyn FnMut(crate::tagged::value::TaggedValue)) {
        self.intervals().for_each_root(visit);
    }
}

impl Drop for LispString {
    fn drop(&mut self) {
        let raw = *self.intervals.get_mut() as usize;
        if raw != 0 && (raw & STRING_INTERVAL_TAG_MASK) == 0 {
            drop(unsafe { Box::from_raw(raw as *mut TextPropertyTable) });
        }
        self.release_owned_storage();
        // 16 字节清零（`data == null && cap == 0 && !is_sso()`），对齐 GNU `sweep_strings` 回收哨兵。
        self.storage = LispStringStorage::zeroed();
    }
}

impl std::fmt::Debug for LispString {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text: String = self
            .as_utf8_str()
            .map(|s| s.to_owned())
            .unwrap_or_else(|| format!("<{} bytes>", self.as_bytes().len()));
        f.debug_struct("LispString")
            .field("text", &text)
            .field("multibyte", &self.is_multibyte())
            .finish()
    }
}

// Preserve the existing heap accessor seam; raw decoding belongs to the
// character module, which establishes the EmacsChar invariant.
#[doc(hidden)]
pub use crate::emacs_char::decode_declared_multibyte_char;

impl PartialEq for LispString {
    fn eq(&self, other: &Self) -> bool {
        self.is_multibyte() == other.is_multibyte() && self.as_bytes() == other.as_bytes()
    }
}

impl Eq for LispString {}

impl std::hash::Hash for LispString {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
        self.is_multibyte().hash(state);
    }
}

impl Serialize for LispString {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("LispString", 3)?;
        state.serialize_field("data", self.as_bytes())?;
        state.serialize_field("size", &self.schars())?;
        state.serialize_field("size_byte", &self.size_byte)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for LispString {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct LispStringOwned {
            data: Vec<u8>,
            size: usize,
            size_byte: i64,
        }

        let owned = LispStringOwned::deserialize(deserializer)?;
        Ok(Self::from_dump(owned.data, owned.size, owned.size_byte))
    }
}

#[cfg(test)]
#[path = "heap_types/tests/declared_character_count.rs"]
mod declared_character_count_tests;

/// Creation-order identity of one overlay, used only for the final
/// precedence tie-break in GNU `compare_overlays` (`src/buffer.c:3256-3282`).
///
/// GNU breaks a fully equal tie (same priority, same range, same secondary
/// priority) by the overlay object's address and documents that ordering as
/// arbitrary and possibly different between invocations. Neomacs keeps the
/// branch deterministic: every freshly created overlay is minted a strictly
/// larger serial from its World's counter, so later creation sorts later and
/// wins. Distinct-key precedence is untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct OverlaySerial(std::num::NonZeroU64);

impl OverlaySerial {
    /// An identity read back from an image. Zero was never a valid serial.
    #[inline]
    pub fn from_u64(raw: u64) -> Option<Self> {
        std::num::NonZeroU64::new(raw).map(Self)
    }

    #[inline]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

// The serial rides inside `OverlayData`; it must not grow the overlay object.
const _: () = assert!(std::mem::size_of::<OverlaySerial>() == 8);
const _: () = assert!(std::mem::size_of::<Option<OverlaySerial>>() == 8);
// The World-owned counter is one atomic word appended to the heap's tail.
const _: () = assert!(std::mem::size_of::<OverlaySerialCounter>() == 8);

/// Which precedence identity a not-yet-published overlay gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlaySerialSource {
    /// A new Lisp object: mint the World's next creation serial.
    Mint,
    /// A redisplay observer copy, buffered copy or loaded image keeps the
    /// identity it already carries.
    Preserved(OverlaySerial),
}

/// The World's overlay creation counter. Exactly one per `TaggedHeap`, which
/// is itself owned by the World allocation: not process-global, not TLS. It
/// is atomic so the World is ready for several mutators; ordering between
/// distinct serials only needs the atomic read-modify-write, hence `Relaxed`.
#[derive(Debug, Default)]
pub(crate) struct OverlaySerialCounter(std::sync::atomic::AtomicU64);

impl OverlaySerialCounter {
    pub const fn new() -> Self {
        Self(std::sync::atomic::AtomicU64::new(0))
    }

    /// Issue the next creation serial. The counter stores the last issued
    /// value; a `fetch_add` therefore yields the successor.
    #[inline]
    pub(crate) fn mint(&self) -> OverlaySerial {
        let next = self
            .0
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .checked_add(1)
            .expect("overlay serial space exhausted");
        OverlaySerial(
            std::num::NonZeroU64::new(next).expect("a minted overlay serial is never zero"),
        )
    }

    /// Resume above an image's largest preserved serial, so every later
    /// creation still sorts after every restored overlay.
    #[inline]
    pub fn observe(&self, serial: OverlaySerial) {
        self.0
            .fetch_max(serial.get(), std::sync::atomic::Ordering::Relaxed);
    }
}

#[derive(Debug)]
pub struct OverlayData {
    /// Creation-order identity for the final precedence tie-break. Minted
    /// before the owning mutator publishes a fresh allocation; observer
    /// copies and loaded images preserve it (see [`OverlaySerial`]).
    pub serial: OverlaySerial,
    pub plist: crate::tagged::value::TaggedValue,
    pub buffer: Option<BufferId>,
    pub start: usize,
    pub end: usize,
    /// Runtime-only authority for lazily shifted live endpoints. Detached and
    /// deserialized overlays materialize `start`/`end` and carry no handle.
    pub(crate) position_handle: Option<self::overlay_storage::OverlayPositionHandle>,
    pub front_advance: bool,
    pub rear_advance: bool,
}

/// Public construction state for an overlay that has not yet been attached to
/// an [`OverlayList`](crate::buffer::overlay::OverlayList).
///
/// Keeping this distinct from [`OverlayData`] makes it impossible for callers
/// outside `neovm-core` to forge or retain the runtime-only position handle.
/// [`Value::make_overlay`](crate::tagged::value::TaggedValue::make_overlay)
/// converts this value into the live heap representation with no position
/// authority until an overlay list attaches it.
#[derive(Clone, Debug)]
pub struct OverlayDataInit {
    /// `Mint` for a new Lisp object; `Preserved` for observer copies,
    /// buffered copies and image loads.
    pub serial: OverlaySerialSource,
    pub plist: crate::tagged::value::TaggedValue,
    pub buffer: Option<BufferId>,
    pub start: usize,
    pub end: usize,
    pub front_advance: bool,
    pub rear_advance: bool,
}

impl OverlayData {
    /// Build the live payload with the identity the allocator resolved for it.
    /// The serial is passed separately because `Mint` needs the World's
    /// counter, which only the heap owns.
    pub(crate) fn from_init(init: OverlayDataInit, serial: OverlaySerial) -> Self {
        Self {
            serial,
            plist: init.plist,
            buffer: init.buffer,
            start: init.start,
            end: init.end,
            position_handle: None,
            front_advance: init.front_advance,
            rear_advance: init.rear_advance,
        }
    }
}

impl Clone for OverlayData {
    fn clone(&self) -> Self {
        let (start, end) = self.current_range();
        Self {
            serial: self.serial,
            plist: self.plist,
            buffer: self.buffer,
            start,
            end,
            position_handle: None,
            front_advance: self.front_advance,
            rear_advance: self.rear_advance,
        }
    }
}

impl OverlayData {
    #[doc(hidden)]
    pub fn current_range(&self) -> (usize, usize) {
        self::overlay_storage::current_overlay_range(self)
            .map(|range| (range.start().get(), range.end().get()))
            .unwrap_or((self.start, self.end))
    }
}

/// Where a marker points, in one 8-byte word: `None` (the whole word is
/// zero) or the owning buffer's id as a `NonZeroU64`.
///
/// `BufferManager` ids start at 1 (`next_id: 1`) and only real buffers get
/// one, so every attached marker's id has a nonzero niche. The constructor
/// keeps that as a debug assertion instead of a checked return because the
/// alternative -- storing `Option<BufferId>` -- costs a second word on every
/// marker, and rejecting a null buffer id is a caller bug, never a runtime
/// condition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct MarkerBuffer(Option<std::num::NonZeroU64>);

impl MarkerBuffer {
    /// A marker that points nowhere (GNU `marker->buffer == NULL`).
    pub const DETACHED: Self = Self(None);

    #[inline]
    pub fn attached(buffer: BufferId) -> Self {
        debug_assert_ne!(
            buffer.0, 0,
            "BufferId(0) is not a live buffer; a marker buffer must name a real buffer"
        );
        Self(std::num::NonZeroU64::new(buffer.0))
    }

    #[inline]
    pub(crate) const fn is_attached(self) -> bool {
        self.0.is_some()
    }

    #[inline]
    pub fn buffer_id(self) -> Option<BufferId> {
        self.0.map(|id| BufferId(id.get()))
    }

    #[inline]
    pub fn detach(&mut self) {
        self.0 = None;
    }
}

/// The intrusive marker-chain link, 8 bytes: three flag bits in an
/// 8-byte-aligned `MarkerObj` pointer. A null pointer with flags set is the
/// chain tail of a marker whose flags are on; it is a valid encoded value.
///
/// All pointer/flag bit arithmetic lives here. Marker objects are allocated
/// by `ObjectArena<MarkerObj>` (64-byte slots) or mapped by the pdump at a
/// `MarkerObj` alignment boundary, so the low three bits are always free.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct MarkerLink(usize);

const MARKER_LINK_FLAG_BITS: usize = 0b111;
const MARKER_LINK_INSERTION_TYPE: usize = 0b001;
const MARKER_LINK_LAST_POSITION_VALID: usize = 0b010;
const MARKER_LINK_CHAINED: usize = 0b100;

impl MarkerLink {
    pub(crate) const NONE: Self = Self(0);

    #[inline]
    pub(crate) fn from_ptr(next: *mut crate::tagged::header::MarkerObj) -> Self {
        debug_assert_eq!(
            next as usize & MARKER_LINK_FLAG_BITS,
            0,
            "MarkerObj pointer must be 8-byte aligned for flag tagging"
        );
        Self(next as usize)
    }

    #[inline]
    pub(crate) const fn next_ptr(self) -> *mut crate::tagged::header::MarkerObj {
        (self.0 & !MARKER_LINK_FLAG_BITS) as *mut _
    }

    /// GNU `Lisp_Marker.insertion_type`: true advances over text inserted at
    /// the marker's position.
    #[inline]
    pub const fn insertion_type(self) -> bool {
        self.0 & MARKER_LINK_INSERTION_TYPE != 0
    }

    /// True once the marker has had a real position (GNU keeps `charpos`
    /// across detach; this bit separates "never positioned" from position 0).
    #[inline]
    pub const fn last_position_valid(self) -> bool {
        self.0 & MARKER_LINK_LAST_POSITION_VALID != 0
    }

    /// Whether this marker is currently spliced into a buffer's chain. The
    /// tail's null `next` cannot answer this, so the bit is maintained at
    /// every chain-membership change.
    #[inline]
    pub const fn chained(self) -> bool {
        self.0 & MARKER_LINK_CHAINED != 0
    }

    #[inline]
    pub(crate) fn with_next(self, next: *mut crate::tagged::header::MarkerObj) -> Self {
        debug_assert_eq!(
            next as usize & MARKER_LINK_FLAG_BITS,
            0,
            "MarkerObj pointer must be 8-byte aligned for flag tagging"
        );
        Self((self.0 & MARKER_LINK_FLAG_BITS) | next as usize)
    }

    #[inline]
    pub(crate) const fn with_insertion_type(self, value: bool) -> Self {
        if value {
            Self(self.0 | MARKER_LINK_INSERTION_TYPE)
        } else {
            Self(self.0 & !MARKER_LINK_INSERTION_TYPE)
        }
    }

    #[inline]
    pub(crate) const fn with_last_position_valid(self, value: bool) -> Self {
        if value {
            Self(self.0 | MARKER_LINK_LAST_POSITION_VALID)
        } else {
            Self(self.0 & !MARKER_LINK_LAST_POSITION_VALID)
        }
    }

    #[inline]
    pub(crate) const fn with_chained(self, value: bool) -> Self {
        if value {
            Self(self.0 | MARKER_LINK_CHAINED)
        } else {
            Self(self.0 & !MARKER_LINK_CHAINED)
        }
    }
}

/// One marker object's Lisp-visible state: 32 bytes, so `MarkerObj` (24-byte
/// header + this) is 56 bytes and fits the zero-slack 64-byte arena class.
///
/// GNU's `struct Lisp_Marker` (lisp.h) is the same shape: a buffer identity,
/// a chain link carrying `insertion_type`/`need_adjustment`, `charpos` and
/// `bytepos`. Marker identity is the `MarkerObj` pointer; the object carries
/// no integer id. Dump/load allocates ephemeral ids (see pdump convert) and
/// the loader resolves them to these pointers.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct LispMarker {
    /// Owning buffer, or detached.
    pub buffer: MarkerBuffer,
    /// Intrusive chain link plus the three marker flags. `next_ptr()` is null
    /// at the chain tail. `unchain_dead_markers` walks these before
    /// `sweep_objects` frees unmarked markers. Crate-private: the link's
    /// representation (pointer + flag bits) may only be handled by
    /// [`MarkerLink`], never by a struct-literal field write.
    pub(crate) next_marker: MarkerLink,
    /// Char offset in buffer (0-based; authoritative after T6/T7).
    pub charpos: CharPos0,
    /// Byte offset in buffer (0-based Emacs byte position; authoritative).
    pub bytepos: EmacsBytePos,
}

impl LispMarker {
    pub fn new(
        buffer: MarkerBuffer,
        charpos: CharPos0,
        bytepos: EmacsBytePos,
        insertion_type: bool,
        last_position_valid: bool,
    ) -> Self {
        Self {
            buffer,
            next_marker: MarkerLink::NONE
                .with_insertion_type(insertion_type)
                .with_last_position_valid(last_position_valid),
            charpos,
            bytepos,
        }
    }

    #[inline]
    pub const fn insertion_type(&self) -> bool {
        self.next_marker.insertion_type()
    }

    #[inline]
    pub fn set_insertion_type(&mut self, value: bool) {
        self.next_marker = self.next_marker.with_insertion_type(value);
    }

    #[inline]
    pub const fn last_position_valid(&self) -> bool {
        self.next_marker.last_position_valid()
    }

    #[inline]
    pub fn set_last_position_valid(&mut self, value: bool) {
        self.next_marker = self.next_marker.with_last_position_valid(value);
    }

    #[inline]
    pub const fn chained(&self) -> bool {
        self.next_marker.chained()
    }

    #[inline]
    pub fn set_chained(&mut self, value: bool) {
        self.next_marker = self.next_marker.with_chained(value);
    }

    #[inline]
    pub const fn next_marker_ptr(&self) -> *mut crate::tagged::header::MarkerObj {
        self.next_marker.next_ptr()
    }

    #[inline]
    pub fn set_next_marker(&mut self, next: *mut crate::tagged::header::MarkerObj) {
        self.next_marker = self.next_marker.with_next(next);
    }

    #[inline]
    pub fn buffer_id(&self) -> Option<BufferId> {
        self.buffer.buffer_id()
    }

    #[inline]
    pub fn attach_to(&mut self, buffer: BufferId) {
        self.buffer = MarkerBuffer::attached(buffer);
    }

    #[inline]
    pub fn detach(&mut self) {
        self.buffer.detach();
    }
}

const _: () = {
    assert!(std::mem::size_of::<LispMarker>() == 32);
    assert!(std::mem::align_of::<LispMarker>() >= 8);
    assert!(std::mem::size_of::<MarkerBuffer>() == 8);
    assert!(std::mem::size_of::<MarkerLink>() == 8);
    assert!(std::mem::size_of::<crate::tagged::header::MarkerObj>() <= 56);
    assert!(std::mem::align_of::<crate::tagged::header::MarkerObj>() >= 8);
};

#[cfg(test)]
#[path = "heap_types/tests/signed_string_positions.rs"]
mod signed_string_positions_tests;

#[cfg(test)]
#[path = "heap_types/tests/character_count_kind.rs"]
mod character_count_kind_tests;

#[cfg(test)]
#[path = "heap_types/tests/mapped_dump_len.rs"]
mod mapped_dump_len_tests;

#[cfg(test)]
#[path = "heap_types/tests/string_dump_contract.rs"]
mod string_dump_contract;

/// Unique identifier for a process.
///
/// This is identity data only. The process layer owns ID issuance, process
/// table access and OS operations; an ID grants none of that authority.
pub type ProcessId = u64;

impl OverlayData {
    #[inline]
    #[doc(hidden)]
    pub fn position_handle(&self) -> &Option<self::overlay_storage::OverlayPositionHandle> {
        &self.position_handle
    }
    #[inline]
    #[doc(hidden)]
    pub fn position_handle_mut(
        &mut self,
    ) -> &mut Option<self::overlay_storage::OverlayPositionHandle> {
        &mut self.position_handle
    }
}

impl OverlayData {
    #[doc(hidden)]
    pub fn new(
        serial: OverlaySerial,
        plist: crate::tagged::value::TaggedValue,
        buffer: Option<BufferId>,
        start: usize,
        end: usize,
        front_advance: bool,
        rear_advance: bool,
    ) -> Self {
        Self {
            serial,
            plist,
            buffer,
            start,
            end,
            front_advance,
            rear_advance,
            position_handle: None,
        }
    }
}

#[cfg(feature = "test-support")]
pub(crate) mod __test_support {
    use super::*;

    // VALUE-A3-COLLAPSE: the copied A3 v2/R8 payload delegates collapsed onto
    // the field / A-prime / production routes; only the owned-storage
    // predicate (no other route) and the private-constructor mint remain.
    pub(crate) fn lisp_string_has_owned_storage(s: &LispString) -> bool {
        s.has_owned_storage()
    }

    /// # Safety
    /// Same contract as [`LispString::from_borrowed_bytes`].
    pub(crate) unsafe fn lisp_string_from_borrowed_bytes(
        ptr: *const u8,
        len: usize,
        size: usize,
        size_byte: i64,
        static_rodata: bool,
    ) -> LispString {
        unsafe { LispString::from_borrowed_bytes(ptr, len, size, size_byte, static_rodata) }
    }
}

/// VIS read rows (lead #1052): the string layout fields stay private in
/// every arm; these copy-only getters are the cross-crate test route.  The
/// JIT layout constants remain the public offset surface.
#[cfg(any(test, feature = "test-support"))]
impl LispString {
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn size(&self) -> usize {
        self.size
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn data(&self) -> *const u8 {
        self.data_ptr_live()
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn storage_capacity(&self) -> usize {
        self.owned_capacity()
    }
}

#[cfg(test)]
mod sso_and_cow_slab_tests {
    use super::*;
    use crate::shared_slab::{SharedByteSlab, SharedSlabSlice};
    use crate::value::prop_dict::PropDictId;

    #[test]
    fn lisp_string_40b_sso_14b_inline_and_in_place_mutation_zero_alloc() {
        assert_eq!(std::mem::size_of::<LispString>(), 40);
        assert_eq!(LispString::JIT_DATA_OFFSET, 24);
        assert_eq!(LispString::JIT_STORAGE_CAPACITY_OFFSET, 32);
        assert_eq!(LispString::JIT_SSO_TAG_OFFSET, 39);

        // 空串与 14B 边界串均走内联 SSO（0 堆分配、带末尾 NUL、非 reclaimed）
        let empty = LispString::from_utf8("");
        assert!(empty.is_sso());
        assert!(!empty.is_reclaimed());
        assert!(empty.has_trailing_nul());
        assert_eq!(empty.owned_capacity(), 0);

        let mut s14 = LispString::from_utf8("0123456789abcd");
        assert!(s14.is_sso());
        assert!(!s14.is_cow_slab());
        assert!(!s14.is_borrowed());
        assert!(s14.has_trailing_nul());
        assert_eq!(s14.as_bytes(), b"0123456789abcd");

        // SSO 原地单字节改写不升级堆分配
        s14.set_byte_same_char_count(0, b'Z');
        assert!(s14.is_sso());
        assert_eq!(s14.as_bytes(), b"Z123456789abcd");

        // 超过 14B 扩容时平滑升格为 Heap Owned
        s14.mutate_bytes(|b| b.extend_from_slice(b"_overflow"));
        assert!(!s14.is_sso());
        assert!(s14.has_owned_storage());
        assert_eq!(s14.as_bytes(), b"Z123456789abcd_overflow");
        assert!(s14.has_trailing_nul());

        // 15B 直接走堆分配
        let s15 = LispString::from_utf8("0123456789abcde");
        assert!(!s15.is_sso());
        assert!(s15.has_owned_storage());
    }

    #[test]
    fn lisp_string_cow_shared_slab_zero_copy_clone_detach_and_4state_intervals() {
        let payload = "hello-shared-slab-".repeat(100);
        let slab = SharedByteSlab::from_bytes(payload.as_bytes());
        assert_eq!(slab.refcount(), 1);
        let slice = SharedSlabSlice::from_slab(slab.clone(), 0, payload.len());
        assert_eq!(slab.refcount(), 2);

        // 零拷贝挂入 LispString，Clone 仅递增原子引用计数
        let mut s1 = LispString::from_shared_slab_utf8(slice);
        assert!(s1.is_cow_slab());
        assert!(!s1.is_sso());
        assert!(!s1.has_owned_storage());
        assert!(!s1.is_borrowed());
        assert!(s1.has_trailing_nul());
        assert_eq!(slab.refcount(), 2);

        let s2 = s1.clone();
        assert!(s2.is_cow_slab());
        assert_eq!(slab.refcount(), 3);
        assert_eq!(s2.as_bytes(), payload.as_bytes());

        // 反向导出 SharedSlabSlice（供 RopeLeaf::SharedSlice 零拷贝挂回 Buffer）
        let exported = s1.to_shared_slab_slice().unwrap();
        assert_eq!(slab.refcount(), 4);
        assert_eq!(exported.as_bytes(), payload.as_bytes());
        drop(exported);
        assert_eq!(slab.refcount(), 3);

        // 写时脱离 CoW：仅 s1 拷贝成独立堆缓冲并释放旧 Slab 引用，s2 保持原内容零影响
        s1.set_byte_same_char_count(0, b'X');
        assert!(s1.has_owned_storage());
        assert!(!s1.is_cow_slab());
        assert_eq!(s1.as_bytes()[0], b'X');
        assert_eq!(s2.as_bytes()[0], b'h');
        assert_eq!(slab.refcount(), 2);

        // 4 态 intervals 零分配整串单属性 PropDictId 验证
        s1.set_uniform_prop_dict_id(PropDictId(77));
        assert!(s1.has_intervals());
        assert_eq!(s1.uniform_prop_dict_id(), Some(PropDictId(77)));
        let s1_clone = s1.clone();
        assert_eq!(s1_clone.uniform_prop_dict_id(), Some(PropDictId(77)));
        s1.clear_intervals();
        assert!(!s1.has_intervals());
        assert_eq!(s1.uniform_prop_dict_id(), None);

        drop(s2);
        assert_eq!(slab.refcount(), 1);
    }
}

#[cfg(test)]
#[path = "heap_types/tests/auto_emacs_bytes.rs"]
mod auto_emacs_bytes_tests;
