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
use std::sync::atomic::Ordering;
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
/// `None` for those strings. Bytes are stored with exact `SBYTES` length (no
/// trailing NUL terminator); C/OS FFI boundaries needing a NUL-terminated buffer
/// use [`with_nul_terminated`].
///
/// - **Multibyte:** `size_byte >= 0`. Masked `size` is the char count.
/// - **Unibyte:**   `size_byte < 0`. `size` = byte count (each byte is one char).
///   GNU distinguishes `-1` normally allocated, `-2` rodata, and `-3`
///   immovable bytecode storage.
/// 极罕见溢出串载荷（`byte_len >= u32::MAX` 或 GNU 外部声明 `char_len >= u32::MAX`）。
struct OverflowStringStorage {
    byte_len: usize,
    char_len: usize,
    bytes: Box<[u8]>,
}

/// 24 字节 `LispString` 的 Non-SSO 视图（3 个干净 64 位字，零指针打包）：
/// - `data` (0..8)：常规指向独占 `Box<[u8]>` / Borrowed / Rodata 首字节；`META_OVERFLOW_LEN` 置位时指向 `Box<OverflowStringStorage>`；
/// - `byte_len` (8..12)：常规 `0..=u32::MAX-1`；`META_OVERFLOW_LEN` 置位时恒为 `0`（使 JIT `i < byte_len` 零分支退回慢路径）；
/// - `char_len` (12..16)：常规 `0..=u32::MAX-1`；`META_OVERFLOW_LEN` 置位时恒为 `u32::MAX`（供 JIT `length` 单比较判溢出）；
/// - `_reserved` (16..20)：保留 4 字节（恒为 `0`，保持与 pdump `RawStringObj` 偏移对齐）；
/// - `meta_flags` (20..24)：最高位 bit 31（即第 23 字节 bit 7）恒为 `0`，与 Inline SSO 严格正交：
///   - bits 0..2：`StorageKind`（`0=Swept`, `1=Owned`, `2=Borrowed`, `3=Rodata`）
///   - bit 2 (`0x04`)：`META_MULTIBYTE`
///   - bit 3 (`0x08`)：`META_IMMOVABLE`（GNU `size_byte == -3`）
///   - bit 4 (`0x10`)：`META_SUPPLIED_COUNT`（GNU 外部声明字符数）
///   - bit 5 (`0x20`)：`META_OVERFLOW_LEN`（`>= 4 GiB` 或超大声明字符数，真实 64 位长度存 `OverflowStringStorage`）
///   - bit 6 (`0x40`)：`META_ALL_ASCII`（已验证纯 ASCII 快路径见证，保证 `!META_SUPPLIED_COUNT`）
#[repr(C)]
struct LispStringNonSso {
    data: *const u8,
    byte_len: u32,
    char_len: u32,
    _reserved: u32,
    meta_flags: u32,
}

/// 24 字节 `LispString` 联合体：由第 23 字节最高位 bit 7 判别 Inline SSO 与 Non-SSO：
/// - `inline[23] & 0x80 != 0`：Inline SSO
///   - `bit 6`：编码（`0 = Unibyte`, `1 = Multibyte`）
///   - `bit 5 == 0`：单字节或纯 ASCII 多字节（上限 23B，`byte_len = char_len = tag & 0x1F`，落 `0x80..=0x97` / `0xC0..=0xD7`）
///   - `bit 5 == 1`：非 ASCII 多字节（上限 22B，`inline[22] = char_len`，`byte_len = tag & 0x1F`，落 `0xE0..=0xF6`）
/// - `inline[23] & 0x80 == 0`：Non-SSO（`LispStringNonSso`）
#[repr(C, align(8))]
union LispStringRepr {
    non_sso: std::mem::ManuallyDrop<LispStringNonSso>,
    inline: [u8; 24],
}

impl LispStringRepr {
    #[inline(always)]
    const fn zeroed() -> Self {
        Self { inline: [0u8; 24] }
    }

    #[inline(always)]
    const fn from_non_sso(
        data: *const u8,
        byte_len: u32,
        char_len: u32,
        meta_flags: u32,
    ) -> Self {
        Self {
            non_sso: std::mem::ManuallyDrop::new(LispStringNonSso {
                data,
                byte_len,
                char_len,
                _reserved: 0,
                meta_flags,
            }),
        }
    }
}

const _: () = assert!(cfg!(target_endian = "little"));
const _: () = assert!(std::mem::size_of::<LispStringNonSso>() == 24);
const _: () = assert!(std::mem::align_of::<LispStringNonSso>() == 8);
const _: () = assert!(std::mem::size_of::<LispStringRepr>() == 24);
const _: () = assert!(std::mem::align_of::<LispStringRepr>() == 8);
const _: () = assert!(std::mem::offset_of!(LispStringNonSso, data) == 0);
const _: () = assert!(std::mem::offset_of!(LispStringNonSso, byte_len) == 8);
const _: () = assert!(std::mem::offset_of!(LispStringNonSso, char_len) == 12);
const _: () = assert!(std::mem::offset_of!(LispStringNonSso, _reserved) == 16);
const _: () = assert!(std::mem::offset_of!(LispStringNonSso, meta_flags) == 20);

#[repr(C)]
pub struct LispString {
    /// 24 字节紧凑纯文本存储（支持 23B/22B Inline SSO、独占 `Box<[u8]>`、Borrowed/Rodata 与溢出串）。
    /// 文本属性已剥离至 `TaggedHeap::string_props` ParkingLot 侧表，仅钉死在 GC 堆的
    /// `StringObj` 可挂接属性，彻底消除可移动 `LispString` 的属性地址失联风险。
    repr: LispStringRepr,
}

const _: () = assert!(std::mem::size_of::<LispString>() == 24);
const _: () = assert!(std::mem::align_of::<LispString>() == 8);

/// 栈上携带可选文本属性表的过渡字符串载体（专用于尚未装箱到 GC 堆 `StringObj` 前的
/// 临时构造/转换/拼接路径，装箱时通过 `Value::heap_propertized_string` 登记侧表并置位 `HAS_PROPS`）。
///
/// 属性表以 `Option<Box<TextPropertyTable>>` 存放：无属性时零堆分配且本体仅 `size_of::<LispString>() + 8` 字节。
#[derive(Clone, Debug)]
pub struct PropertizedString {
    pub text: LispString,
    pub props: Option<Box<TextPropertyTable>>,
}

impl PartialEq for PropertizedString {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl Eq for PropertizedString {}

impl PropertizedString {
    #[inline]
    pub fn plain(text: LispString) -> Self {
        Self { text, props: None }
    }

    #[inline]
    pub fn new(text: LispString, props: Option<TextPropertyTable>) -> Self {
        let props = props.filter(|t| !t.is_empty()).map(Box::new);
        Self { text, props }
    }

    #[inline]
    pub fn from_parts(text: LispString, props: Option<TextPropertyTable>) -> Self {
        Self::new(text, props)
    }

    #[inline]
    pub fn from_utf8(s: &str) -> Self {
        Self::plain(LispString::from_utf8(s))
    }

    #[inline]
    pub fn from_value(value: crate::value::Value) -> Option<Self> {
        let text = value.as_lisp_string()?.clone();
        let props = crate::value::get_string_text_properties_table_for_value(value);
        Some(Self::new(text, props))
    }

    #[inline]
    pub fn into_value(self) -> crate::value::Value {
        crate::value::Value::heap_propertized_string(self)
    }

    #[inline]
    pub fn as_lisp_string(&self) -> &LispString {
        &self.text
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.text.as_bytes()
    }

    #[inline]
    pub fn as_utf8_str(&self) -> Option<&str> {
        self.text.as_utf8_str()
    }

    #[inline]
    pub fn is_multibyte(&self) -> bool {
        self.text.is_multibyte()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.text.byte_len()
    }

    #[inline]
    pub fn sbytes(&self) -> usize {
        self.text.sbytes()
    }

    #[inline]
    pub fn schars(&self) -> usize {
        self.text.schars()
    }

    #[inline]
    pub fn has_intervals(&self) -> bool {
        self.props.as_deref().is_some_and(|t| !t.is_empty())
    }

    #[inline]
    pub fn intervals(&self) -> TextPropertiesRef<'_> {
        match self.props.as_deref() {
            Some(table) if !table.is_empty() => TextPropertiesRef::from_table(table),
            _ => EmptyTextProperties::new().view(),
        }
    }

    #[inline]
    pub fn intervals_mut(&mut self) -> &mut TextPropertyTable {
        self.props
            .get_or_insert_with(|| Box::new(TextPropertyTable::new()))
    }

    #[inline]
    pub fn clear_intervals(&mut self) {
        self.props = None;
    }

    #[inline]
    pub fn into_plain_text(self) -> LispString {
        self.text
    }

    pub fn slice(&self, start: usize, end: usize) -> Option<Self> {
        let (char_start, char_end) = if self.text.is_multibyte() {
            (
                CharPos0::try_from(self.text.byte_to_gnu_char_pos(start))
                    .ok()?
                    .get(),
                CharPos0::try_from(self.text.byte_to_gnu_char_pos(end))
                    .ok()?
                    .get(),
            )
        } else {
            (start, end)
        };
        self.slice_with_char_bounds(start, end, char_start, char_end)
    }

    pub fn slice_no_properties(&self, start: usize, end: usize) -> Option<Self> {
        self.text.slice_no_properties(start, end).map(Self::plain)
    }

    pub fn slice_with_char_bounds(
        &self,
        start: usize,
        end: usize,
        char_start: usize,
        char_end: usize,
    ) -> Option<Self> {
        let text = self
            .text
            .slice_no_properties_with_char_bounds(start, end, char_start, char_end)?;
        let props = self.props.as_deref().and_then(|table| {
            let sliced = table.slice_char_range(CharRange::new(
                CharPos0::new(char_start),
                CharPos0::new(char_end),
            ));
            (!sliced.is_empty()).then(|| Box::new(sliced))
        });
        Some(Self { text, props })
    }

    pub fn concat(&self, other: &Self) -> Self {
        let text = self.text.concat(&other.text);
        let props = if self.props.is_none() && other.props.is_none() {
            None
        } else {
            let mut intervals = self.intervals().to_owned_table();
            let empty;
            let other_intervals = match other.props.as_deref() {
                Some(table) => table,
                None => {
                    empty = TextPropertyTable::new();
                    &empty
                }
            };
            intervals
                .append_shifted_at_char_offset(other_intervals, CharLen::new(self.text.schars()));
            (!intervals.is_empty()).then(|| Box::new(intervals))
        };
        Self { text, props }
    }

    pub fn concat_lisp_string(&self, other: &LispString) -> Self {
        let text = self.text.concat(other);
        Self {
            text,
            props: self.props.clone(),
        }
    }
}

impl From<LispString> for PropertizedString {
    #[inline]
    fn from(text: LispString) -> Self {
        Self::plain(text)
    }
}

impl crate::gc_trace::GcTrace for PropertizedString {
    fn trace_roots(&self, roots: &mut Vec<crate::tagged::value::TaggedValue>) {
        if let Some(table) = self.props.as_ref() {
            table.for_each_root(|root| roots.push(root));
        }
    }

    fn trace_roots_with(&self, visit: &mut dyn FnMut(crate::tagged::value::TaggedValue)) {
        if let Some(table) = self.props.as_ref() {
            table.for_each_root(visit);
        }
    }
}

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

/// 仅在 C / OS FFI 边界按需构造 NUL 结尾字节缓冲：
/// `<= 255B` 走栈上 `[u8; 256]` 零堆分配，`> 255B` 退化为 `Vec<u8>`。
pub fn with_nul_terminated<R>(bytes: &[u8], f: impl FnOnce(*const std::ffi::c_char) -> R) -> R {
    if bytes.len() < 256 {
        let mut stack = [0u8; 256];
        stack[..bytes.len()].copy_from_slice(bytes);
        stack[bytes.len()] = 0;
        f(stack.as_ptr().cast())
    } else {
        let mut heap = Vec::with_capacity(bytes.len() + 1);
        heap.extend_from_slice(bytes);
        heap.push(0);
        f(heap.as_ptr().cast())
    }
}

fn static_rodata_key(bytes: &[u8]) -> u64 {
    // Stable FNV-1a over the exact executable rodata bytes.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn register_static_rodata(data: &'static [u8]) -> u64 {
    let key = static_rodata_key(data);
    let len = data.len();
    let mut registry = static_rodata_registry()
        .lock()
        .expect("static rodata registry poisoned");
    if let Some(existing) = registry.get(&key) {
        let existing_bytes = if existing.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(existing.ptr as *const u8, existing.len) }
        };
        assert_eq!(existing_bytes, data, "static rodata string key collision");
    } else {
        registry.insert(
            key,
            StaticRoDataEntry {
                ptr: data.as_ptr() as usize,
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
        if self.string.is_owned_heap() && self.data.len() == self.string.sbytes() {
            // 等长原地回写，避免多余分配。
            if !self.data.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.data.as_ptr(),
                        self.string.non_sso_payload_mut_ptr(),
                        self.data.len(),
                    );
                }
            }
        } else {
            let bytes = std::mem::take(&mut self.data);
            self.string.replace_owned_payload(bytes);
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
    // -- Layout for compiled code (Phase 6a: 24B LispString / 32B StringObj) --

    /// Non-SSO `data` 指针与 SSO 内联字节区起点（相对 `LispString` 偏移 0）。
    #[doc(hidden)]
    pub const JIT_DATA_OFFSET: usize = std::mem::offset_of!(LispStringNonSso, data);
    /// Non-SSO `byte_len: u32` 偏移（8；`OVERFLOW_LEN` 置位时恒为 0）。
    #[doc(hidden)]
    pub const JIT_BYTE_LEN_OFFSET: usize = std::mem::offset_of!(LispStringNonSso, byte_len);
    /// Non-SSO `char_len: u32` 偏移（12；`OVERFLOW_LEN` 置位时恒为 `u32::MAX`）。
    #[doc(hidden)]
    pub const JIT_CHAR_LEN_OFFSET: usize = std::mem::offset_of!(LispStringNonSso, char_len);
    /// Non-SSO `meta_flags: u32` 偏移（20；最高位 bit 31 恒为 0）。
    #[doc(hidden)]
    pub const JIT_META_FLAGS_OFFSET: usize = std::mem::offset_of!(LispStringNonSso, meta_flags);
    /// SSO 非 ASCII 多字节串内联 `char_len: u8` 偏移（22）。
    #[doc(hidden)]
    pub const JIT_SSO_CHAR_LEN_OFFSET: usize = 22;
    /// 24B SSO / Non-SSO 判别末字节偏移（23；bit 7 == 1 为 SSO，bit 7 == 0 为 Non-SSO）。
    #[doc(hidden)]
    pub const JIT_SSO_TAG_OFFSET: usize = 23;
    /// SSO tag 标志位常量（供 JIT `length` / `aref` / `aset` 内联路径复用）。
    #[doc(hidden)]
    pub const JIT_SSO_FLAG_BIT: u8 = Self::SSO_FLAG_BIT;
    #[doc(hidden)]
    pub const JIT_SSO_MULTIBYTE_BIT: u8 = Self::SSO_MULTIBYTE_BIT;
    #[doc(hidden)]
    pub const JIT_SSO_NON_ASCII_BIT: u8 = Self::SSO_NON_ASCII_BIT;
    #[doc(hidden)]
    pub const JIT_SSO_LEN_MASK: u8 = Self::SSO_LEN_MASK;
    /// Non-SSO `meta_flags` 位掩码常量。
    #[doc(hidden)]
    pub const JIT_META_MULTIBYTE: u32 = Self::META_MULTIBYTE;
    /// 单字节字符快路径判别：`(meta_flags & JIT_META_ONE_BYTE_MASK) != JIT_META_ONE_BYTE_REJECT`。
    #[doc(hidden)]
    pub const JIT_META_ONE_BYTE_MASK: u32 = Self::META_MULTIBYTE | Self::META_ALL_ASCII;
    #[doc(hidden)]
    pub const JIT_META_ONE_BYTE_REJECT: u32 = Self::META_MULTIBYTE;
    /// 可原地写独占 `Box<[u8]>` 判别：
    /// `(meta_flags & JIT_META_WRITABLE_OWNED_MASK) == JIT_META_WRITABLE_OWNED_EXPECTED`。
    #[doc(hidden)]
    pub const JIT_META_WRITABLE_OWNED_MASK: u32 =
        Self::META_STORAGE_MASK | Self::META_IMMOVABLE | Self::META_OVERFLOW_LEN;
    #[doc(hidden)]
    pub const JIT_META_WRITABLE_OWNED_EXPECTED: u32 = Self::STORAGE_OWNED;
}

const _: () = assert!(LispString::JIT_DATA_OFFSET == 0);
const _: () = assert!(LispString::JIT_BYTE_LEN_OFFSET == 8);
const _: () = assert!(LispString::JIT_CHAR_LEN_OFFSET == 12);
const _: () = assert!(LispString::JIT_META_FLAGS_OFFSET == 20);
const _: () = assert!(LispString::JIT_SSO_CHAR_LEN_OFFSET == 22);
const _: () = assert!(LispString::JIT_SSO_TAG_OFFSET == 23);

/// Mapped pdump bytes whose length is not the length named by the string header.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedStringLengthError {
    /// Bytes actually present in the mapping.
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
    /// 24B `LispString` 单字节或纯 ASCII 多字节内联 SSO 最大字节数（第 23 字节为 tag，无末尾 `'\0'`）。
    pub const SSO_MAX_BYTES: usize = 23;
    /// 24B `LispString` 非 ASCII 多字节内联 SSO 最大字节数（第 22 字节存 `char_len`，第 23 字节存 tag）。
    pub const SSO_MULTIBYTE_NON_ASCII_MAX_BYTES: usize = 22;

    const SSO_FLAG_BIT: u8 = 0x80;
    const SSO_MULTIBYTE_BIT: u8 = 0x40;
    const SSO_NON_ASCII_BIT: u8 = 0x20;
    const SSO_LEN_MASK: u8 = 0x1F;

    const META_STORAGE_MASK: u32 = 0b11;
    const STORAGE_SWEPT: u32 = 0;
    const STORAGE_OWNED: u32 = 1;
    const STORAGE_BORROWED: u32 = 2;
    const STORAGE_RODATA: u32 = 3;

    const META_MULTIBYTE: u32 = 1 << 2;
    const META_IMMOVABLE: u32 = 1 << 3;
    const META_SUPPLIED_COUNT: u32 = 1 << 4;
    const META_OVERFLOW_LEN: u32 = 1 << 5;
    const META_ALL_ASCII: u32 = 1 << 6;

    /// The character count bits of the encoded size word (compatible helper for dump/tests).
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) const CHARACTER_COUNT_MASK: usize = !StringCharacterCountFlags::all().bits();

    #[inline(always)]
    fn tag_byte(&self) -> u8 {
        unsafe { self.repr.inline[23] }
    }

    /// 是否为 23B/22B 内联 SSO 短串（零堆分配、零指针解引用、零 GC 额外载荷）。
    #[inline(always)]
    pub fn is_sso(&self) -> bool {
        (self.tag_byte() & Self::SSO_FLAG_BIT) != 0
    }

    #[inline(always)]
    fn non_sso_flags(&self) -> u32 {
        debug_assert!(!self.is_sso());
        unsafe { self.repr.non_sso.meta_flags }
    }

    #[inline(always)]
    fn non_sso_storage_kind(&self) -> u32 {
        self.non_sso_flags() & Self::META_STORAGE_MASK
    }

    #[inline(always)]
    fn non_sso_data(&self) -> *const u8 {
        debug_assert!(!self.is_sso());
        unsafe { self.repr.non_sso.data }
    }

    #[inline(always)]
    fn non_sso_byte_len_raw(&self) -> u32 {
        debug_assert!(!self.is_sso());
        unsafe { self.repr.non_sso.byte_len }
    }

    #[inline(always)]
    fn is_overflow_len(&self) -> bool {
        !self.is_sso() && (self.non_sso_flags() & Self::META_OVERFLOW_LEN) != 0
    }

    #[inline(always)]
    fn non_sso_payload_ptr(&self) -> *const u8 {
        debug_assert!(!self.is_sso());
        let data = self.non_sso_data();
        if (self.non_sso_flags() & Self::META_OVERFLOW_LEN) == 0 {
            data
        } else {
            unsafe { (*(data as *const OverflowStringStorage)).bytes.as_ptr() }
        }
    }

    #[inline(always)]
    fn non_sso_payload_mut_ptr(&mut self) -> *mut u8 {
        debug_assert!(self.is_owned_heap());
        let data = self.non_sso_data();
        if (self.non_sso_flags() & Self::META_OVERFLOW_LEN) == 0 {
            data as *mut u8
        } else {
            unsafe { (*(data as *mut OverflowStringStorage)).bytes.as_mut_ptr() }
        }
    }

    #[inline(always)]
    fn build_meta_flags(
        storage_kind: u32,
        multibyte: bool,
        immovable: bool,
        supplied: bool,
        overflow: bool,
        all_ascii: bool,
    ) -> u32 {
        debug_assert!(storage_kind <= Self::STORAGE_RODATA);
        debug_assert!(!multibyte || !immovable);
        debug_assert!(multibyte || !supplied);
        debug_assert!(!supplied || !all_ascii);
        let mut flags = storage_kind;
        if multibyte {
            flags |= Self::META_MULTIBYTE;
        }
        if immovable {
            flags |= Self::META_IMMOVABLE;
        }
        if supplied {
            flags |= Self::META_SUPPLIED_COUNT;
        }
        if overflow {
            flags |= Self::META_OVERFLOW_LEN;
        }
        if all_ascii {
            flags |= Self::META_ALL_ASCII;
        }
        debug_assert_eq!(flags & (1u32 << 31), 0);
        flags
    }

    #[inline(always)]
    fn can_fit_sso(
        byte_len: usize,
        char_len: usize,
        multibyte: bool,
        supplied: bool,
        rodata: bool,
        immovable: bool,
    ) -> bool {
        if supplied || rodata || immovable {
            return false;
        }
        if !multibyte || char_len == byte_len {
            byte_len <= Self::SSO_MAX_BYTES
        } else {
            byte_len <= Self::SSO_MULTIBYTE_NON_ASCII_MAX_BYTES
                && char_len <= Self::SSO_MULTIBYTE_NON_ASCII_MAX_BYTES
        }
    }

    /// 是否为独占堆分配（`Box<[u8]>`）动态串。
    #[inline(always)]
    pub fn is_owned_heap(&self) -> bool {
        !self.is_sso() && self.non_sso_storage_kind() == Self::STORAGE_OWNED
    }

    /// 是否为只读借用（pdump 映射或静态 rodata）存储。
    #[inline(always)]
    pub fn is_borrowed(&self) -> bool {
        if self.is_sso() {
            return false;
        }
        let kind = self.non_sso_storage_kind();
        (kind == Self::STORAGE_BORROWED || kind == Self::STORAGE_RODATA)
            && !self.non_sso_data().is_null()
    }

    /// 能否在不分配新堆缓冲的情况下原地覆写等长字节（Inline SSO 或独占 `Box<[u8]>`）。
    #[inline(always)]
    pub(crate) fn is_writable_in_place(&self) -> bool {
        self.is_sso() || self.is_owned_heap()
    }

    #[inline(always)]
    fn data_ptr_live(&self) -> *const u8 {
        if self.is_sso() {
            unsafe { self.repr.inline.as_ptr() }
        } else {
            self.non_sso_payload_ptr()
        }
    }

    /// 构造 23B/22B 内联 SSO 短串（零堆分配，精确长度无末尾 `'\0'`）。
    fn from_inline_sso_parts(bytes: &[u8], char_len: usize, multibyte: bool) -> Self {
        let len = bytes.len();
        let mut inline = [0u8; 24];
        if !multibyte {
            debug_assert!(len <= Self::SSO_MAX_BYTES);
            debug_assert_eq!(char_len, len);
            inline[..len].copy_from_slice(bytes);
            inline[23] = Self::SSO_FLAG_BIT | (len as u8);
        } else if char_len == len {
            debug_assert!(len <= Self::SSO_MAX_BYTES);
            inline[..len].copy_from_slice(bytes);
            inline[23] = Self::SSO_FLAG_BIT | Self::SSO_MULTIBYTE_BIT | (len as u8);
        } else {
            debug_assert!(len <= Self::SSO_MULTIBYTE_NON_ASCII_MAX_BYTES);
            debug_assert!(char_len <= Self::SSO_MULTIBYTE_NON_ASCII_MAX_BYTES);
            inline[..len].copy_from_slice(bytes);
            inline[22] = char_len as u8;
            inline[23] = Self::SSO_FLAG_BIT
                | Self::SSO_MULTIBYTE_BIT
                | Self::SSO_NON_ASCII_BIT
                | (len as u8);
        }
        Self {
            repr: LispStringRepr { inline },
        }
    }

    /// 返回当前 `LispString` 的权威编码模式。
    #[inline]
    pub fn encoding(&self) -> crate::text_meta::TextEncoding {
        crate::text_meta::TextEncoding::from_multibyte(self.is_multibyte())
    }

    /// 将独占 `Box<[u8]>` 编码为 Non-SSO `LispStringRepr`（长度/字符数 `>= u32::MAX` 自动包装为 `OverflowStringStorage`）。
    fn alloc_owned_repr(
        bytes: Box<[u8]>,
        char_len: usize,
        multibyte: bool,
        immovable: bool,
        supplied: bool,
    ) -> LispStringRepr {
        let byte_len = bytes.len();
        let all_ascii = multibyte && !supplied && byte_len == char_len;
        if byte_len >= u32::MAX as usize || char_len >= u32::MAX as usize {
            let boxed = Box::new(OverflowStringStorage {
                byte_len,
                char_len,
                bytes,
            });
            let data = Box::into_raw(boxed) as *const u8;
            let meta_flags = Self::build_meta_flags(
                Self::STORAGE_OWNED,
                multibyte,
                immovable,
                supplied,
                true,
                all_ascii,
            );
            LispStringRepr::from_non_sso(data, 0, u32::MAX, meta_flags)
        } else {
            let data = Box::into_raw(bytes) as *mut u8 as *const u8;
            let meta_flags = Self::build_meta_flags(
                Self::STORAGE_OWNED,
                multibyte,
                immovable,
                supplied,
                false,
                all_ascii,
            );
            LispStringRepr::from_non_sso(data, byte_len as u32, char_len as u32, meta_flags)
        }
    }

    #[inline]
    unsafe fn release_owned_raw(data: *const u8, byte_len: u32, overflow: bool) {
        if overflow {
            drop(unsafe { Box::from_raw(data as *mut OverflowStringStorage) });
        } else {
            let slice_ptr =
                std::ptr::slice_from_raw_parts_mut(data as *mut u8, byte_len as usize);
            drop(unsafe { Box::from_raw(slice_ptr) });
        }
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

    /// Only a multibyte string carries a supplied count.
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

    /// 从切片构造动态 `LispString`：可内联短串（ASCII/unibyte `<= 23B` 或非 ASCII `<= 22B`）
    /// 直接走 24B SSO（零堆分配），否则分配独占 `Box<[u8]>`（长度或声明字符数 `>= u32::MAX` 时自动升级 `OverflowStringStorage`）。
    fn from_owned_bytes(bytes: &[u8], size: usize, size_byte: i64) -> Self {
        let size_byte = Self::normalize_size_byte(size_byte, false);
        Self::assert_valid_size_byte(size_byte);
        Self::assert_unibyte_count_has_no_proof(size, size_byte);
        assert_eq!(
            bytes.len(),
            Self::payload_len_for(size, size_byte),
            "LispString storage length must match GNU size/size_byte fields"
        );
        let multibyte = size_byte >= 0;
        let supplied = (size & !Self::CHARACTER_COUNT_MASK) != 0;
        let char_len = size & Self::CHARACTER_COUNT_MASK;
        let immovable = size_byte == SIZE_BYTE_UNIBYTE_IMMOVABLE;
        if Self::can_fit_sso(bytes.len(), char_len, multibyte, supplied, false, immovable) {
            return Self::from_inline_sso_parts(bytes, char_len, multibyte);
        }
        let boxed: Box<[u8]> = bytes.into();
        Self {
            repr: Self::alloc_owned_repr(boxed, char_len, multibyte, immovable, supplied),
        }
    }

    /// 接管 `Vec<u8>` 构造动态 `LispString`：可内联短串（ASCII/unibyte `<= 23B` 或非 ASCII `<= 22B`）
    /// 走 24B 内联 SSO（避免常驻堆小块与 GC Drop 开销），否则经 `into_boxed_slice()` 零二次拷贝转为独占 `Box<[u8]>`。
    fn from_owned_payload(payload: Vec<u8>, size: usize, size_byte: i64) -> Self {
        let size_byte = Self::normalize_size_byte(size_byte, false);
        Self::assert_valid_size_byte(size_byte);
        Self::assert_unibyte_count_has_no_proof(size, size_byte);
        assert_eq!(
            payload.len(),
            Self::payload_len_for(size, size_byte),
            "LispString storage length must match GNU size/size_byte fields"
        );
        let multibyte = size_byte >= 0;
        let supplied = (size & !Self::CHARACTER_COUNT_MASK) != 0;
        let char_len = size & Self::CHARACTER_COUNT_MASK;
        let immovable = size_byte == SIZE_BYTE_UNIBYTE_IMMOVABLE;
        if Self::can_fit_sso(payload.len(), char_len, multibyte, supplied, false, immovable) {
            return Self::from_inline_sso_parts(&payload, char_len, multibyte);
        }
        let boxed: Box<[u8]> = payload.into_boxed_slice();
        Self {
            repr: Self::alloc_owned_repr(boxed, char_len, multibyte, immovable, supplied),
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
        let multibyte = size_byte >= 0;
        let supplied = (size & !Self::CHARACTER_COUNT_MASK) != 0;
        let char_len = size & Self::CHARACTER_COUNT_MASK;
        let immovable = size_byte == SIZE_BYTE_UNIBYTE_IMMOVABLE;
        let storage_kind = if size_byte == SIZE_BYTE_UNIBYTE_RODATA {
            Self::STORAGE_RODATA
        } else {
            Self::STORAGE_BORROWED
        };
        if len >= u32::MAX as usize || char_len >= u32::MAX as usize {
            let slice = if len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr, len) }
            };
            return Self::from_owned_bytes(slice, size, size_byte);
        }
        let all_ascii = multibyte && !supplied && len == char_len;
        let meta_flags = Self::build_meta_flags(
            storage_kind,
            multibyte,
            immovable,
            supplied,
            false,
            all_ascii,
        );
        Self {
            repr: LispStringRepr::from_non_sso(ptr, len as u32, char_len as u32, meta_flags),
        }
    }

    fn release_owned_storage(&mut self) {
        if self.is_owned_heap() {
            let data = self.non_sso_data();
            let byte_len = self.non_sso_byte_len_raw();
            let overflow = self.is_overflow_len();
            unsafe {
                Self::release_owned_raw(data, byte_len, overflow);
            }
            self.repr = LispStringRepr::zeroed();
        } else if self.is_sso() {
            self.repr = LispStringRepr::zeroed();
        }
    }

    fn replace_owned_payload(&mut self, bytes: Vec<u8>) {
        let multibyte = self.is_multibyte();
        let immovable = self.is_immovable();
        let supplied = self.character_count_kind() == StringCharacterCountKind::Supplied;
        let char_len = if multibyte && supplied {
            self.schars()
        } else {
            bytes.len()
        };
        let was_owned = self.is_owned_heap();
        let (old_data, old_byte_len, old_overflow) = if was_owned {
            (
                self.non_sso_data(),
                self.non_sso_byte_len_raw(),
                self.is_overflow_len(),
            )
        } else {
            (std::ptr::null(), 0, false)
        };
        // 先构造新 Box<[u8]> 再释放旧载荷，保证异常安全。
        let new_repr = Self::alloc_owned_repr(
            bytes.into_boxed_slice(),
            char_len,
            multibyte,
            immovable,
            supplied,
        );
        self.repr = new_repr;
        if was_owned {
            unsafe {
                Self::release_owned_raw(old_data, old_byte_len, old_overflow);
            }
        }
    }

    fn replace_owned_bytes(&mut self, bytes: &[u8]) {
        self.replace_owned_payload(bytes.to_vec());
    }

    #[inline(always)]
    fn ensure_owned(&mut self) {
        if self.is_owned_heap() {
            return;
        }
        self.materialize_to_owned_box();
    }

    #[cold]
    #[inline(never)]
    fn materialize_to_owned_box(&mut self) {
        let bytes: Box<[u8]> = self.as_bytes().into();
        let char_len = self.schars();
        let multibyte = self.is_multibyte();
        let immovable = self.is_immovable();
        let supplied = self.character_count_kind() == StringCharacterCountKind::Supplied;
        debug_assert!(!self.is_owned_heap());
        self.repr = Self::alloc_owned_repr(bytes, char_len, multibyte, immovable, supplied);
    }

    /// Materialize borrowed/rodata/SSO bytes into unique owned `Box<[u8]>` storage for a published mutation.
    pub(crate) fn materialize_owned_storage(&mut self) -> usize {
        if self.is_owned_heap() {
            return 0;
        }
        self.ensure_owned();
        self.owned_capacity()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn owned_data_guard(&mut self) -> OwnedStringDataGuard<'_> {
        self.ensure_owned();
        let len = self.sbytes();
        let data = if len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(self.non_sso_payload_ptr(), len) }.to_vec()
        };
        OwnedStringDataGuard {
            string: self,
            data,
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

    /// 由已知字符数的多字节切片直接构造 `LispString`：纯 ASCII `<= 23B` 或非 ASCII `<= 22B`
    /// 走 24B 内联 SSO（零堆分配），否则直接一次拷入独占 `Box<[u8]>`。
    pub fn from_emacs_bytes_slice_with_chars(bytes: &[u8], size: usize) -> Self {
        debug_assert_eq!(
            size,
            emacs_char::chars_in_multibyte(bytes),
            "caller-supplied character count must match the bytes"
        );
        if Self::can_fit_sso(bytes.len(), size, true, false, false, false) {
            Self::from_inline_sso_parts(bytes, size, true)
        } else {
            Self::from_owned_bytes(bytes, size, bytes.len() as i64)
        }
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
    /// On `Ok`, `ptr..ptr+len` must remain mapped and immutable for the
    /// lifetime of the returned `LispString`. Mutation first copies these bytes
    /// into owned storage. `Err` does not dereference `ptr`.
    #[doc(hidden)]
    pub unsafe fn from_mapped_bytes(
        ptr: *const u8,
        len: usize,
        size: usize,
        size_byte: i64,
    ) -> Result<Self, MappedStringLengthError> {
        let size_byte_norm = Self::normalize_size_byte(size_byte, false);
        let header_len = Self::payload_len_for(size, size_byte_norm);
        if len != header_len {
            return Err(MappedStringLengthError {
                mapped_len: len,
                header_len,
            });
        }
        let payload = if len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(ptr, len) }
        };
        let encoded_size = Self::character_count_word_for_image(payload, size, size_byte_norm);
        Ok(unsafe { Self::from_borrowed_bytes(ptr, len, encoded_size, size_byte_norm, false) })
    }

    /// `from_unibyte` from a borrowed slice: `<= 23B` 走 24B 内联 SSO 零堆分配，
    /// 否则直接一次拷入独占 `Box<[u8]>`。
    #[doc(hidden)]
    pub fn from_unibyte_slice(bytes: &[u8]) -> Self {
        if bytes.len() <= Self::SSO_MAX_BYTES {
            Self::from_inline_sso_parts(bytes, bytes.len(), false)
        } else {
            Self::from_owned_bytes(bytes, bytes.len(), SIZE_BYTE_UNIBYTE_NORMAL)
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
    pub fn from_rodata_unibyte(data: &'static [u8]) -> Self {
        let size = data.len();
        register_static_rodata(data);
        unsafe {
            Self::from_borrowed_bytes(
                data.as_ptr(),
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
    /// `ptr..ptr+len` must remain mapped and immutable for the lifetime of
    /// this string.
    #[cfg_attr(not(debug_assertions), allow(dead_code))] // debug-only verification caller (pdump convert.rs)
    #[doc(hidden)]
    pub unsafe fn install_mapped_storage_sidecar(
        &mut self,
        ptr: *const u8,
        len: usize,
    ) -> Result<(), String> {
        unsafe { self.validate_storage_install(ptr, len)? };
        unsafe {
            let ns = &mut *self.repr.non_sso;
            ns.data = ptr;
            ns._reserved = 0;
            ns.meta_flags = (ns.meta_flags & !Self::META_STORAGE_MASK) | Self::STORAGE_BORROWED;
        }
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
        if !self.is_rodata() {
            return Err(format!(
                "static rodata string has non-rodata size_byte {}",
                self.size_byte()
            ));
        }
        let ptr = lookup_static_rodata(key, len).ok_or_else(|| {
            format!("static rodata string key {key:#x} length {len} is not registered")
        })?;
        unsafe {
            self.validate_storage_install(ptr, len)?;
            let ns = &mut *self.repr.non_sso;
            ns.data = ptr;
            ns._reserved = 0;
        }
        Ok(())
    }

    /// # Safety
    /// `ptr` must be valid for `len` initialized bytes.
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
        if !self.is_sso() {
            let cur_data = self.non_sso_data();
            if !cur_data.is_null() && cur_data != ptr {
                return Err(format!(
                    "LispString data pointer {:p} does not match sidecar pointer {:p}",
                    cur_data, ptr
                ));
            }
        }
        Ok(())
    }

    #[doc(hidden)]
    pub const fn data_field_offset() -> usize {
        std::mem::offset_of!(LispStringNonSso, data)
    }

    /// 为 pdump 映射镜像中的 `RawStringObj` 预计算 `meta_flags`（24B Non-SSO 布局）。
    #[doc(hidden)]
    pub fn mapped_meta_flags_for_image(
        payload: &[u8],
        count: usize,
        size_byte: i64,
        static_rodata: bool,
    ) -> u32 {
        if static_rodata {
            return Self::build_meta_flags(Self::STORAGE_RODATA, false, false, false, false, false);
        }
        let size_byte = Self::normalize_size_byte(size_byte, false);
        let multibyte = size_byte >= 0;
        let immovable = size_byte == SIZE_BYTE_UNIBYTE_IMMOVABLE;
        let supplied = multibyte && !Self::is_decoded_multibyte_count(payload, count);
        let all_ascii = multibyte && !supplied && payload.len() == count;
        Self::build_meta_flags(
            Self::STORAGE_BORROWED,
            multibyte,
            immovable,
            supplied,
            false,
            all_ascii,
        )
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
            let size_byte = bytes.len() as i64;
            let size = Self::character_count_word_for_image(bytes, schars, size_byte);
            let supplied = (size & !Self::CHARACTER_COUNT_MASK) != 0;
            if Self::can_fit_sso(bytes.len(), schars, true, supplied, false, false) {
                Self::from_inline_sso_parts(bytes, schars, true)
            } else {
                Self::from_owned_bytes(bytes, size, size_byte)
            }
        }
    }

    /// Create a multibyte string from valid UTF-8.
    /// 纯 ASCII `<= 23B` 或非 ASCII `<= 22B` 走 24B 内联 SSO（零堆分配），否则一次拷入独占 `Box<[u8]>`。
    pub fn from_utf8(s: &str) -> Self {
        let bytes = s.as_bytes();
        let size = s.chars().count();
        if Self::can_fit_sso(bytes.len(), size, true, false, false, false) {
            Self::from_inline_sso_parts(bytes, size, true)
        } else {
            Self::from_owned_bytes(bytes, size, bytes.len() as i64)
        }
    }

    // -- Accessors -----------------------------------------------------------

    /// Raw byte access.
    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        let tag = self.tag_byte();
        if (tag & Self::SSO_FLAG_BIT) != 0 {
            let len = (tag & Self::SSO_LEN_MASK) as usize;
            unsafe { &self.repr.inline[..len] }
        } else {
            let (data, byte_len, flags) = unsafe {
                let ns = &*self.repr.non_sso;
                (ns.data, ns.byte_len, ns.meta_flags)
            };
            if (flags & Self::META_OVERFLOW_LEN) == 0 {
                let len = byte_len as usize;
                if len == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(data, len) }
                }
            } else {
                unsafe { &(*(data as *const OverflowStringStorage)).bytes }
            }
        }
    }

    /// Whether this string header has been RECLAIMED by the collector.
    #[inline]
    #[doc(hidden)]
    pub fn is_reclaimed(&self) -> bool {
        !self.is_sso() && self.non_sso_storage_kind() == Self::STORAGE_SWEPT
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

    /// Regenerate count proof at a cold image/reconstruction boundary.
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
        if self.is_sso() || (self.non_sso_flags() & Self::META_SUPPLIED_COUNT) == 0 {
            StringCharacterCountKind::Computed
        } else {
            StringCharacterCountKind::Supplied
        }
    }

    /// Whether each character is one stored byte (Unibyte or Computed all-ASCII Multibyte).
    #[inline]
    #[doc(hidden)]
    pub fn has_one_byte_characters(&self) -> bool {
        let tag = self.tag_byte();
        if (tag & Self::SSO_FLAG_BIT) != 0 {
            (tag & Self::SSO_NON_ASCII_BIT) == 0
        } else {
            (self.non_sso_flags() & (Self::META_MULTIBYTE | Self::META_ALL_ASCII))
                != Self::META_MULTIBYTE
        }
    }

    /// Character count, excluding immutable proof metadata.
    #[inline(always)]
    pub fn schars(&self) -> usize {
        let tag = self.tag_byte();
        if (tag & Self::SSO_FLAG_BIT) != 0 {
            if (tag & Self::SSO_NON_ASCII_BIT) == 0 {
                (tag & Self::SSO_LEN_MASK) as usize
            } else {
                unsafe { self.repr.inline[22] as usize }
            }
        } else {
            let (data, char_len, flags) = unsafe {
                let ns = &*self.repr.non_sso;
                (ns.data, ns.char_len, ns.meta_flags)
            };
            if (flags & Self::META_OVERFLOW_LEN) == 0 {
                char_len as usize
            } else {
                unsafe { (*(data as *const OverflowStringStorage)).char_len }
            }
        }
    }

    /// Byte count.
    #[inline(always)]
    pub fn sbytes(&self) -> usize {
        let tag = self.tag_byte();
        if (tag & Self::SSO_FLAG_BIT) != 0 {
            (tag & Self::SSO_LEN_MASK) as usize
        } else {
            let (data, byte_len, flags) = unsafe {
                let ns = &*self.repr.non_sso;
                (ns.data, ns.byte_len, ns.meta_flags)
            };
            if (flags & Self::META_OVERFLOW_LEN) == 0 {
                byte_len as usize
            } else {
                unsafe { (*(data as *const OverflowStringStorage)).byte_len }
            }
        }
    }

    /// Whether this is a multibyte string (`size_byte >= 0`).
    #[inline(always)]
    pub fn is_multibyte(&self) -> bool {
        let tag = self.tag_byte();
        if (tag & Self::SSO_FLAG_BIT) != 0 {
            (tag & Self::SSO_MULTIBYTE_BIT) != 0
        } else {
            (self.non_sso_flags() & Self::META_MULTIBYTE) != 0
        }
    }

    #[doc(hidden)]
    pub fn storage_kind(&self) -> LispStringStorageKind {
        if self.is_multibyte() {
            LispStringStorageKind::Multibyte
        } else {
            LispStringStorageKind::Unibyte
        }
    }

    /// Raw GNU `Lisp_String.u.s.size_byte` value (`>= 0` multibyte, `-1` normal unibyte, `-2` rodata, `-3` immovable).
    #[inline]
    pub fn size_byte(&self) -> i64 {
        if self.is_multibyte() {
            self.sbytes() as i64
        } else if self.is_rodata() {
            SIZE_BYTE_UNIBYTE_RODATA
        } else if self.is_immovable() {
            SIZE_BYTE_UNIBYTE_IMMOVABLE
        } else {
            SIZE_BYTE_UNIBYTE_NORMAL
        }
    }

    #[doc(hidden)]
    pub fn rodata_key(&self) -> Option<u64> {
        if !self.is_rodata() {
            return None;
        }
        Some(static_rodata_key(self.as_bytes()))
    }

    /// True for GNU's `size_byte == -2`: unibyte bytes in read-only storage.
    #[inline]
    pub fn is_rodata(&self) -> bool {
        !self.is_sso() && self.non_sso_storage_kind() == Self::STORAGE_RODATA
    }

    /// True for GNU's `size_byte == -3`: unibyte bytes that must not move.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline]
    pub(crate) fn is_immovable(&self) -> bool {
        !self.is_sso() && (self.non_sso_flags() & Self::META_IMMOVABLE) != 0
    }

    /// Mirror GNU `pin_string`: mark a unibyte string as immovable bytecode
    /// storage. Multibyte strings cannot be pinned this way.
    pub fn pin_immovable(&mut self) {
        debug_assert!(
            !self.is_multibyte(),
            "GNU pin_string only accepts unibyte strings"
        );
        self.ensure_owned();
        unsafe {
            (*self.repr.non_sso).meta_flags |= Self::META_IMMOVABLE;
        }
    }

    /// Erase owned bytes before they can be released or reused.
    ///
    /// Heap Owned (`Box<[u8]>`) 与 Inline SSO 均就地安全擦零；Borrowed/Rodata 绝不越权改写。
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn erase_owned_payload(&mut self) {
        let len = self.sbytes();
        if len == 0 {
            return;
        }
        let bytes: &mut [u8] = if self.is_sso() {
            unsafe { &mut self.repr.inline[..len] }
        } else if self.is_owned_heap() {
            unsafe { std::slice::from_raw_parts_mut(self.non_sso_payload_mut_ptr(), len) }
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
        if len != 0 || self.is_multibyte() {
            if self.is_sso() {
                self.erase_owned_payload();
                unsafe {
                    self.repr.inline[23] = Self::SSO_FLAG_BIT | (len as u8);
                }
            } else if self.is_owned_heap()
                && (len <= CLEAR_STRING_RETAIN_BYTES || self.is_immovable())
            {
                self.erase_owned_payload();
                if self.is_overflow_len() {
                    let data = self.non_sso_data();
                    unsafe {
                        let ov = &mut *(data as *mut OverflowStringStorage);
                        ov.byte_len = len;
                        ov.char_len = len;
                        let ns = &mut *self.repr.non_sso;
                        ns.byte_len = 0;
                        ns.char_len = u32::MAX;
                        ns.meta_flags = Self::STORAGE_OWNED | Self::META_OVERFLOW_LEN;
                    }
                } else {
                    unsafe {
                        let ns = &mut *self.repr.non_sso;
                        ns.byte_len = len as u32;
                        ns.char_len = len as u32;
                        ns.meta_flags = Self::STORAGE_OWNED;
                    }
                }
            } else {
                self.erase_owned_payload();
                let was_owned = self.is_owned_heap();
                let (old_data, old_byte_len, old_overflow) = if was_owned {
                    (
                        self.non_sso_data(),
                        self.non_sso_byte_len_raw(),
                        self.is_overflow_len(),
                    )
                } else {
                    (std::ptr::null(), 0, false)
                };
                let replacement = vec![0u8; len].into_boxed_slice();
                self.repr = Self::alloc_owned_repr(replacement, len, false, false, false);
                if was_owned {
                    unsafe {
                        Self::release_owned_raw(old_data, old_byte_len, old_overflow);
                    }
                }
                allocated = self.owned_capacity();
            }
        }
        note_string_bytes_changed();
        allocated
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

    /// Heap bytes owned by an exclusive `Box<[u8]>` backing. SSO and mapped/static
    /// strings report 0 here.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn owned_capacity(&self) -> usize {
        if self.is_owned_heap() {
            self.sbytes()
        } else {
            0
        }
    }

    /// Copy the identity of a published owned allocation for GC charging.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn owned_storage_identity(&self) -> Option<(usize, usize)> {
        self.is_owned_heap()
            .then(|| (self.non_sso_payload_ptr() as usize, self.owned_capacity()))
    }

    pub(crate) fn has_owned_storage(&self) -> bool {
        self.is_owned_heap()
    }

    #[doc(hidden)]
    pub fn is_empty(&self) -> bool {
        self.sbytes() == 0
    }

    #[doc(hidden)]
    pub fn is_ascii(&self) -> bool {
        self.as_bytes().is_ascii()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline(always)]
    pub(crate) fn set_byte_same_char_count(&mut self, byte_pos: usize, byte: u8) {
        debug_assert!(byte_pos < self.sbytes(), "byte position in range");
        debug_assert!(
            !self.is_multibyte() || (byte < 0x80 && self.as_bytes()[byte_pos] < 0x80),
            "a multibyte string only takes ASCII over ASCII in place"
        );
        if self.is_sso() {
            unsafe { self.repr.inline[byte_pos] = byte };
            return;
        }
        self.ensure_owned();
        // SAFETY: owned storage holds at least `sbytes()` initialized bytes.
        unsafe { *self.non_sso_payload_mut_ptr().add(byte_pos) = byte };
    }

    /// Edit an existing byte extent without exposing capacity.
    /// Restore cached character counts even when the caller unwinds.
    pub(crate) fn mutate_fixed_bytes<R>(&mut self, f: impl FnOnce(&mut [u8]) -> R) -> R {
        let byte_len = self.sbytes();
        if self.is_sso() {
            let guard = FixedStringBytesGuard {
                string: self,
                byte_len,
            };
            let bytes = unsafe { &mut guard.string.repr.inline[..byte_len] };
            return f(bytes);
        }
        self.ensure_owned();
        let mut guard = FixedStringBytesGuard {
            string: self,
            byte_len,
        };
        // SAFETY: owned storage has at least `byte_len` initialized bytes, and
        // this exclusive loan cannot grow the backing.
        let bytes = if byte_len == 0 {
            &mut []
        } else {
            unsafe {
                std::slice::from_raw_parts_mut(guard.string.non_sso_payload_mut_ptr(), byte_len)
            }
        };
        f(bytes)
    }

    pub fn mutate_bytes<R>(&mut self, f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
        let (result, byte_len) = {
            let mut data = self.owned_data_guard();
            let result = f(&mut data);
            let byte_len = data.len();
            (result, byte_len)
        };
        self.recompute_size(byte_len);
        result
    }

    /// Recompute cached `byte_len`/`char_len` (and `META_ALL_ASCII`) from the current data.
    fn recompute_size(&mut self, byte_len: usize) {
        note_string_bytes_changed();
        if self.is_sso() {
            debug_assert!(byte_len <= Self::SSO_MAX_BYTES);
            if self.is_multibyte() {
                let data = unsafe { &self.repr.inline[..byte_len] };
                let char_len = emacs_char::chars_in_multibyte(data);
                if char_len == byte_len {
                    unsafe {
                        self.repr.inline[23] =
                            Self::SSO_FLAG_BIT | Self::SSO_MULTIBYTE_BIT | (byte_len as u8);
                    }
                } else if byte_len <= Self::SSO_MULTIBYTE_NON_ASCII_MAX_BYTES {
                    unsafe {
                        self.repr.inline[22] = char_len as u8;
                        self.repr.inline[23] = Self::SSO_FLAG_BIT
                            | Self::SSO_MULTIBYTE_BIT
                            | Self::SSO_NON_ASCII_BIT
                            | (byte_len as u8);
                    }
                } else {
                    // 23B 纯 ASCII 多字节 SSO 被原地改写为 23B 非 ASCII 多字节串：
                    // 超出 22B 非 ASCII SSO 上限，平滑升格至独占 Box<[u8]>。
                    let mut copy = [0u8; Self::SSO_MAX_BYTES];
                    copy[..byte_len].copy_from_slice(data);
                    let boxed: Box<[u8]> = (&copy[..byte_len]).into();
                    self.repr = Self::alloc_owned_repr(boxed, char_len, true, false, false);
                }
            } else {
                unsafe {
                    self.repr.inline[23] = Self::SSO_FLAG_BIT | (byte_len as u8);
                }
            }
            return;
        }

        debug_assert!(self.is_owned_heap());
        let multibyte = self.is_multibyte();
        let immovable = self.is_immovable();
        let was_overflow = self.is_overflow_len();
        let payload_ptr = self.non_sso_payload_ptr();
        let data = if byte_len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(payload_ptr, byte_len) }
        };
        let char_len = if multibyte {
            emacs_char::chars_in_multibyte(data)
        } else {
            byte_len
        };
        let all_ascii = multibyte && char_len == byte_len;
        if was_overflow {
            let ov_ptr = self.non_sso_data() as *mut OverflowStringStorage;
            unsafe {
                let ov = &mut *ov_ptr;
                debug_assert_eq!(ov.bytes.len(), byte_len);
                ov.byte_len = byte_len;
                ov.char_len = char_len;
            }
            let flags = Self::build_meta_flags(
                Self::STORAGE_OWNED,
                multibyte,
                immovable,
                false,
                true,
                all_ascii,
            );
            unsafe {
                let ns = &mut *self.repr.non_sso;
                ns.byte_len = 0;
                ns.char_len = u32::MAX;
                ns.meta_flags = flags;
            }
        } else {
            debug_assert_eq!(self.non_sso_byte_len_raw() as usize, byte_len);
            debug_assert!(byte_len < u32::MAX as usize && char_len < u32::MAX as usize);
            let flags = Self::build_meta_flags(
                Self::STORAGE_OWNED,
                multibyte,
                immovable,
                false,
                false,
                all_ascii,
            );
            unsafe {
                let ns = &mut *self.repr.non_sso;
                ns.byte_len = byte_len as u32;
                ns.char_len = char_len as u32;
                ns.meta_flags = flags;
            }
        }
    }

    fn slice_bytes_no_properties_with_char_len(
        &self,
        start: usize,
        end: usize,
        char_len: Option<usize>,
    ) -> Option<Self> {
        let total = self.sbytes();
        if end > total || start > end {
            return None;
        }
        let slice_len = end - start;
        let slice = &self.as_bytes()[start..end];
        let multibyte = self.is_multibyte();
        let supplied =
            multibyte && char_len.is_some() && self.character_count_kind() == StringCharacterCountKind::Supplied;
        let count_raw = if multibyte {
            match char_len {
                Some(c) => c,
                None => emacs_char::chars_in_multibyte(slice),
            }
        } else {
            slice_len
        };
        if Self::can_fit_sso(slice_len, count_raw, multibyte, supplied, false, false) {
            return Some(Self::from_inline_sso_parts(slice, count_raw, multibyte));
        }
        let encoded_count = if multibyte {
            Self::encode_character_count(
                count_raw,
                if supplied {
                    StringCharacterCountKind::Supplied
                } else {
                    StringCharacterCountKind::Computed
                },
            )
        } else {
            slice_len
        };
        let size_byte = if multibyte {
            slice_len as i64
        } else {
            SIZE_BYTE_UNIBYTE_NORMAL
        };
        Some(Self::from_owned_bytes(slice, encoded_count, size_byte))
    }

    fn slice_bytes_no_properties(&self, start: usize, end: usize) -> Option<Self> {
        self.slice_bytes_no_properties_with_char_len(start, end, None)
    }

    /// Byte-index slice without text properties, matching GNU
    /// `substring-no-properties`.
    pub fn slice_no_properties(&self, start: usize, end: usize) -> Option<Self> {
        self.slice_bytes_no_properties(start, end)
    }

    /// The same text with every text property dropped (`LispString` 本身即纯文本无属性).
    #[inline]
    pub fn without_properties(&self) -> Self {
        self.clone()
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

    /// Byte-index slice (纯文本切片，无属性；需保留属性时请使用 `Value::slice_string_bytes_with_properties` 或 `PropertizedString::slice`).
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
        self.slice_no_properties_with_char_bounds(start, end, char_start, char_end)
    }

    /// Byte-index slice when the caller already knows character bounds (纯文本).
    #[doc(hidden)]
    pub fn slice_with_char_bounds(
        &self,
        start: usize,
        end: usize,
        char_start: usize,
        char_end: usize,
    ) -> Option<Self> {
        self.slice_no_properties_with_char_bounds(start, end, char_start, char_end)
    }

    pub fn concat(&self, other: &Self) -> Self {
        let multibyte = self.is_multibyte() || other.is_multibyte();
        if self.is_multibyte() == other.is_multibyte() {
            let a = self.as_bytes();
            let b = other.as_bytes();
            if let Some(total) = a.len().checked_add(b.len())
                && total <= Self::SSO_MAX_BYTES
            {
                let mut stack = [0u8; Self::SSO_MAX_BYTES];
                stack[..a.len()].copy_from_slice(a);
                stack[a.len()..total].copy_from_slice(b);
                if !multibyte {
                    return Self::from_unibyte_slice(&stack[..total]);
                }
                let chars = if self.has_one_byte_characters() && other.has_one_byte_characters() {
                    total
                } else {
                    emacs_char::chars_in_multibyte(&stack[..total])
                };
                return Self::from_emacs_bytes_slice_with_chars(&stack[..total], chars);
            }
        }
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
        if multibyte {
            Self::from_emacs_bytes(data)
        } else {
            Self::from_unibyte(data)
        }
    }

    /// Replace the entire contents with a UTF-8 string, preserving the
    /// multibyte/unibyte flag.
    pub fn set_from_str(&mut self, s: &str) {
        self.replace_owned_bytes(s.as_bytes());
        self.recompute_size(s.len());
    }
}

impl LispString {
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn borrowed_alias(&self) -> Option<LispString> {
        if !self.is_borrowed() {
            return None;
        }
        let (data, byte_len, char_len, flags) = unsafe {
            let ns = &*self.repr.non_sso;
            (ns.data, ns.byte_len, ns.char_len, ns.meta_flags)
        };
        Some(LispString {
            repr: LispStringRepr::from_non_sso(data, byte_len, char_len, flags),
        })
    }
}

impl Clone for LispString {
    fn clone(&self) -> Self {
        if self.is_sso() {
            Self {
                repr: LispStringRepr {
                    inline: unsafe { self.repr.inline },
                },
            }
        } else {
            let bytes = self.as_bytes();
            let multibyte = self.is_multibyte();
            let schars = self.schars();
            let supplied = self.character_count_kind() == StringCharacterCountKind::Supplied;
            let immovable = self.is_immovable();
            if Self::can_fit_sso(bytes.len(), schars, multibyte, supplied, false, immovable) {
                Self::from_inline_sso_parts(bytes, schars, multibyte)
            } else {
                let size_byte = if multibyte {
                    bytes.len() as i64
                } else if immovable {
                    SIZE_BYTE_UNIBYTE_IMMOVABLE
                } else {
                    SIZE_BYTE_UNIBYTE_NORMAL
                };
                let size = Self::encode_character_count(
                    schars,
                    if supplied {
                        StringCharacterCountKind::Supplied
                    } else {
                        StringCharacterCountKind::Computed
                    },
                );
                Self::from_owned_bytes(bytes, size, size_byte)
            }
        }
    }
}

/// 纯文本 `LispString` 不携带任何 Lisp 子对象引用（属性均由 `StringObj` 侧表追踪）。
impl crate::gc_trace::GcTrace for LispString {
    #[inline(always)]
    fn trace_roots(&self, _roots: &mut Vec<crate::tagged::value::TaggedValue>) {}

    #[inline(always)]
    fn trace_roots_with(&self, _visit: &mut dyn FnMut(crate::tagged::value::TaggedValue)) {}
}

impl Drop for LispString {
    fn drop(&mut self) {
        self.release_owned_storage();
        // 24 字节清零（`STORAGE_SWEPT == 0`），对齐 GNU `sweep_strings` 回收哨兵。
        self.repr = LispStringRepr::zeroed();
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
        state.serialize_field("size_byte", &self.size_byte())?;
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
        Self::encode_character_count(self.schars(), self.character_count_kind())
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
mod sso_and_boxed_storage_tests {
    use super::*;

    #[test]
    fn lisp_string_24b_sso_23b_ascii_22b_cjk_and_boxed_storage() {
        assert_eq!(std::mem::size_of::<LispString>(), 24);
        assert_eq!(LispString::JIT_DATA_OFFSET, 0);
        assert_eq!(LispString::JIT_BYTE_LEN_OFFSET, 8);
        assert_eq!(LispString::JIT_CHAR_LEN_OFFSET, 12);
        assert_eq!(LispString::JIT_META_FLAGS_OFFSET, 20);
        assert_eq!(LispString::JIT_SSO_CHAR_LEN_OFFSET, 22);
        assert_eq!(LispString::JIT_SSO_TAG_OFFSET, 23);

        // 空串（多字节与单字节）与 23B 纯 ASCII 边界串均走内联 SSO
        let empty_mb = LispString::from_utf8("");
        assert!(empty_mb.is_sso());
        assert!(empty_mb.is_multibyte());
        assert!(!empty_mb.is_reclaimed());
        assert_eq!(empty_mb.owned_capacity(), 0);
        assert_eq!(empty_mb.size_byte(), 0);

        let empty_uni = LispString::from_unibyte_slice(&[]);
        assert!(empty_uni.is_sso());
        assert!(!empty_uni.is_multibyte());
        assert!(!empty_uni.is_reclaimed());
        assert_eq!(empty_uni.size_byte(), -1);

        let mut s23 = LispString::from_utf8("0123456789abcdefghijklm");
        assert_eq!(s23.sbytes(), 23);
        assert_eq!(s23.schars(), 23);
        assert!(s23.is_sso());
        assert!(s23.is_multibyte());
        assert!(s23.has_one_byte_characters());
        assert!(!s23.is_owned_heap());
        assert!(!s23.is_borrowed());
        assert_eq!(s23.as_bytes(), b"0123456789abcdefghijklm");

        // 23B 单字节 SSO（含高字节）
        let u23 = LispString::from_unibyte_slice(&[0xFFu8; 23]);
        assert!(u23.is_sso());
        assert!(!u23.is_multibyte());
        assert!(u23.has_one_byte_characters());
        assert_eq!(u23.sbytes(), 23);
        assert_eq!(u23.schars(), 23);

        // 22B 非 ASCII 多字节（7 个中文字符 = 21B + 1B ASCII = 22B）走内联 SSO
        let cjk22 = LispString::from_utf8("测试字符串性能!");
        assert_eq!(cjk22.sbytes(), 22);
        assert_eq!(cjk22.schars(), 8);
        assert!(cjk22.is_sso());
        assert!(cjk22.is_multibyte());
        assert!(!cjk22.has_one_byte_characters());
        assert_eq!(cjk22.as_utf8_str(), Some("测试字符串性能!"));

        // 23B 非 ASCII 多字节（7 个中文字符 21B + 2B ASCII = 23B）自动升级独占 Box<[u8]>
        let cjk23 = LispString::from_utf8("测试字符串性能!!");
        assert_eq!(cjk23.sbytes(), 23);
        assert_eq!(cjk23.schars(), 9);
        assert!(!cjk23.is_sso());
        assert!(cjk23.is_owned_heap());
        assert_eq!(cjk23.owned_capacity(), 23);
        assert!(!cjk23.has_one_byte_characters());

        // Vec 构造路径（from_emacs_bytes / from_emacs_bytes_with_chars / from_unibyte /
        // from_auto_emacs_bytes / from_dump）短串均必须命中内联 SSO，不泄漏常驻堆小块
        let vec_ascii = LispString::from_emacs_bytes(b"0123456789abcdefghijklm".to_vec());
        assert!(vec_ascii.is_sso());
        assert!(vec_ascii.is_multibyte());
        assert_eq!(vec_ascii.owned_capacity(), 0);

        let vec_cjk = LispString::from_emacs_bytes("测试字符串性能!".as_bytes().to_vec());
        assert!(vec_cjk.is_sso());
        assert!(vec_cjk.is_multibyte());
        assert_eq!(vec_cjk.sbytes(), 22);
        assert_eq!(vec_cjk.schars(), 8);

        let vec_uni = LispString::from_unibyte(b"*scratch*".to_vec());
        assert!(vec_uni.is_sso());
        assert!(!vec_uni.is_multibyte());
        assert_eq!(vec_uni.owned_capacity(), 0);
        assert_eq!(vec_uni.as_bytes(), b"*scratch*");

        let vec_auto = LispString::from_auto_emacs_bytes("中文词条".as_bytes().to_vec());
        assert!(vec_auto.is_sso());
        assert!(vec_auto.is_multibyte());
        assert_eq!(vec_auto.schars(), 4);

        let vec_dump = LispString::from_dump(b"cl-seq".to_vec(), 6, -1);
        assert!(vec_dump.is_sso());
        assert!(!vec_dump.is_multibyte());

        // immovable 标记不可走 SSO（必须保留堆身份）
        let immov_short = LispString::from_dump(b"abc".to_vec(), 3, SIZE_BYTE_UNIBYTE_IMMOVABLE);
        assert!(!immov_short.is_sso());
        assert!(immov_short.is_owned_heap());
        assert!(immov_short.is_immovable());

        // 23B ASCII SSO 原地单字节改写不升级堆分配
        s23.set_byte_same_char_count(0, b'Z');
        s23.set_byte_same_char_count(22, b'Y');
        assert!(s23.is_sso());
        assert_eq!(s23.as_bytes(), b"Z123456789abcdefghijklY");

        // 23B ASCII 多字节 SSO 通过 mutate_fixed_bytes 原地改成非 ASCII 时平滑升格为 Box<[u8]>
        let mut promote23 = LispString::from_utf8("0123456789abcdefghijklm");
        promote23.mutate_fixed_bytes(|bytes| {
            bytes[0..3].copy_from_slice("中".as_bytes());
        });
        assert!(!promote23.is_sso());
        assert!(promote23.is_owned_heap());
        assert_eq!(promote23.sbytes(), 23);
        assert_eq!(promote23.schars(), 21);
        assert!(!promote23.has_one_byte_characters());
        assert_eq!(promote23.as_utf8_str(), Some("中3456789abcdefghijklm"));

        // 超过 23B 扩容时平滑升格为独占 Box<[u8]>
        s23.mutate_bytes(|b| b.extend_from_slice(b"_overflow"));
        assert!(!s23.is_sso());
        assert!(s23.is_owned_heap());
        assert!(s23.has_owned_storage());
        assert_eq!(s23.owned_capacity(), 32);
        assert_eq!(s23.as_bytes(), b"Z123456789abcdefghijklY_overflow");

        // 24B 直接走独占 Box<[u8]>
        let s24 = LispString::from_utf8("0123456789abcdefghijklmn");
        assert!(!s24.is_sso());
        assert!(s24.is_owned_heap());
        assert!(s24.has_owned_storage());
        assert_eq!(s24.owned_capacity(), 24);

        // 大串切片与克隆均为独立独占 Box<[u8]>（零钉死、各自独立可写）
        let mut big = LispString::from_utf8(&"abcdef0123456789".repeat(512));
        assert!(big.is_owned_heap());
        assert_eq!(big.owned_capacity(), 8192);
        let mid = big.slice_no_properties(1024, 3072).unwrap();
        assert!(mid.is_owned_heap());
        assert_eq!(mid.as_bytes().len(), 2048);
        assert_eq!(mid.owned_capacity(), 2048);
        assert_ne!(mid.as_bytes().as_ptr(), unsafe { big.as_bytes().as_ptr().add(1024) });
        assert!(big.has_owned_storage());
        assert!(mid.has_owned_storage());
        big.set_byte_same_char_count(1024, b'X');
        assert_eq!(big.as_bytes()[1024], b'X');
        assert_eq!(mid.as_bytes()[0], b'a');

        // OVERFLOW_LEN 溢出载荷回环验证（isize::MAX 声明字符数）
        let mut overflow = LispString::from_emacs_bytes_with_declared_chars(
            b"a".to_vec(),
            GnuDeclaredCharacterCount::try_from(isize::MAX as i128).unwrap(),
        );
        assert!(!overflow.is_sso());
        assert!(overflow.is_owned_heap());
        assert!(overflow.is_overflow_len());
        assert_eq!(overflow.sbytes(), 1);
        assert_eq!(overflow.schars(), isize::MAX as usize);
        assert!(!overflow.has_one_byte_characters());
        let ov_clone = overflow.clone();
        assert!(overflow.has_owned_storage());
        assert!(ov_clone.has_owned_storage());
        assert_eq!(ov_clone.schars(), isize::MAX as usize);
        overflow.set_byte_same_char_count(0, b'z');
        assert_eq!(overflow.as_bytes(), b"z");
        assert_eq!(ov_clone.as_bytes(), b"a");
        assert_eq!(overflow.schars(), isize::MAX as usize);
    }
}

#[cfg(test)]
#[path = "heap_types/tests/auto_emacs_bytes.rs"]
mod auto_emacs_bytes_tests;
