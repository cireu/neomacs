//! 纯 Rust 跨线程 CoW 字节块（`SharedByteSlab`、`SharedSlabSlice` 与 `UniqueSlabBuf`）。
//!
//! 统一服务 `LispString`（CoW 零拷贝）与 `RopeLeaf`（冷热叶子双向零拷贝互通），
//! 底层物理内存全部经 `neovm_valloc::AuxiliaryHeap::global()` 分配与回收，自动纳入
//! Riptide GC 内存压力账本：
//! 1. **16 字节 `#[repr(C, align(8))]` 前置头**：`{ refcount: AtomicUsize, cap_and_flags: u64 }`，
//!    后接精确长度载荷与 `alloc_usable` 提供的对齐尾余量（无强制末尾 `'\0'`）；
//! 2. **40B `LispString` 负容量编码互通**：`storage_capacity = -(16 + slice_start)`，
//!    使得 `LispString.data` 直指切片首字节（JIT `aref` 零间接跳转），`Drop` / `aset` 仅需
//!    `data - (-cap)` 即可 $O(1)$ 定位 Slab 头读写 `refcount`；
//! 3. **双向零拷贝 CoW 状态机**：`SharedSlabSlice` ↔ `UniqueSlabBuf` 在独占（`rc == 1`）时
//!    零分配原地切换，共享（`rc > 1`）时仅按当前有效窗口 `detach`；
//! 4. **防内存钉死（SubBinary Pinning）**：大块按 **64 KiB 封顶分页**；切出的短切片
//!    `< 512 B` 且原 Slab 较大（`>= 4 KiB`）时自动拷贝脱钩，杜绝 10 字节子串钉死 64 KiB 内存。

use std::alloc::{Layout, handle_alloc_error};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering, fence};

/// 前置头固定字节数。
pub const SHARED_SLAB_HEADER_BYTES: usize = 16;
/// 扩展前置头固定字节数（用于 `>= 4 GiB` 或超大 `GnuDeclaredCharacterCount` 字符串）。
pub const SHARED_SLAB_EXTENDED_HEADER_BYTES: usize = 32;
/// `refcount` 字段在 [`SharedByteSlabHeader`] 中的偏移（供 JIT 内联 `aset` 检查 `rc == 1`）。
pub const SHARED_SLAB_REFCOUNT_OFFSET: usize = 0;
/// 单块 Slab 分页上限（64 KiB），防止 50 MB 大文件整块被局部子串钉死。
pub const SHARED_SLAB_MAX_BYTES: usize = 64 * 1024;
/// 子切片防钉死阈值：低于此字节数且原块 `>= 4 KiB` 时自动拷贝脱钩。
pub const SHARED_SLAB_PIN_THRESHOLD: usize = 512;
const SHARED_SLAB_LARGE_PIN_FLOOR: usize = 4096;

/// `cap_and_flags` 低 56 位为物理可用载荷容量（最大 72 PB）。
const SLAB_CAP_MASK: u64 = (1u64 << 56) - 1;
/// 高 8 位标志：不可变封印提示。
pub const SLAB_FLAG_IMMUTABLE_SEALED: u64 = 1u64 << 56;
/// 高 8 位标志：已验证纯 ASCII 提示（原地写入时自动清除）。
pub const SLAB_FLAG_ALL_ASCII_HINT: u64 = 1u64 << 57;
/// 高 8 位标志：极罕见 `>= 4 GiB` 串扩展长度头标记。
pub const SLAB_FLAG_EXTENDED_LEN_HEADER: u64 = 1u64 << 58;

/// 16 字节前置头（紧跟 `payload_cap` 字节载荷，无强制末尾 `'\0'`）。
#[repr(C, align(8))]
struct SharedByteSlabHeader {
    refcount: AtomicUsize,
    /// 低 56 位为 `AuxiliaryHeap::alloc_usable` 返回的物理可用载荷容量（`usable - 16`），
    /// 高 8 位为标志位。
    cap_and_flags: u64,
}

const _: () = assert!(std::mem::size_of::<SharedByteSlabHeader>() == SHARED_SLAB_HEADER_BYTES);
const _: () = assert!(std::mem::align_of::<SharedByteSlabHeader>() == 8);
const _: () =
    assert!(std::mem::offset_of!(SharedByteSlabHeader, refcount) == SHARED_SLAB_REFCOUNT_OFFSET);

/// 32 字节扩展前置头（`base` 位于偏移 0，故 `release_header` 与 `refcount` 寻址与 16B 常规头兼容；
/// 载荷紧随其后始于 `header + 32`）。
#[repr(C, align(8))]
struct ExtendedSharedByteSlabHeader {
    base: SharedByteSlabHeader,
    ext_byte_len: usize,
    ext_char_len: usize,
}

const _: () = assert!(
    std::mem::size_of::<ExtendedSharedByteSlabHeader>() == SHARED_SLAB_EXTENDED_HEADER_BYTES
);
const _: () = assert!(std::mem::align_of::<ExtendedSharedByteSlabHeader>() == 8);
const _: () = assert!(std::mem::offset_of!(ExtendedSharedByteSlabHeader, base) == 0);

impl SharedByteSlabHeader {
    #[inline(always)]
    fn payload_cap(&self) -> usize {
        (self.cap_and_flags & SLAB_CAP_MASK) as usize
    }

    #[inline(always)]
    fn flags(&self) -> u64 {
        self.cap_and_flags & !SLAB_CAP_MASK
    }

    #[inline(always)]
    fn clear_mutated_hints(&mut self) {
        const MASK: u64 = SLAB_FLAG_ALL_ASCII_HINT | SLAB_FLAG_IMMUTABLE_SEALED;
        if (self.cap_and_flags & MASK) != 0 {
            self.cap_and_flags &= !MASK;
        }
    }
}

#[inline]
fn alloc_slab_header(min_payload_cap: usize) -> (NonNull<SharedByteSlabHeader>, usize) {
    let total = SHARED_SLAB_HEADER_BYTES
        .checked_add(min_payload_cap)
        .expect("SharedByteSlab layout size overflow");
    let (raw, usable) = neovm_valloc::AuxiliaryHeap::global()
        .alloc_usable(total, 8)
        .unwrap_or_else(|_| {
            handle_alloc_error(
                Layout::from_size_align(total, 8).expect("valid SharedByteSlab layout"),
            )
        });
    debug_assert!(usable >= total);
    let payload_cap = usable - SHARED_SLAB_HEADER_BYTES;
    debug_assert!((payload_cap as u64) <= SLAB_CAP_MASK);
    let header = raw.cast::<SharedByteSlabHeader>();
    // SAFETY: `raw` 至少有 `usable >= 16` 字节且 8 字节对齐，独占写入头部。
    unsafe {
        header.as_ptr().write(SharedByteSlabHeader {
            refcount: AtomicUsize::new(1),
            cap_and_flags: payload_cap as u64,
        });
    }
    (header, payload_cap)
}

#[inline]
fn alloc_extended_slab_header(
    min_payload_cap: usize,
    ext_byte_len: usize,
    ext_char_len: usize,
) -> (NonNull<ExtendedSharedByteSlabHeader>, usize) {
    let total = SHARED_SLAB_EXTENDED_HEADER_BYTES
        .checked_add(min_payload_cap)
        .expect("ExtendedSharedByteSlab layout size overflow");
    let (raw, usable) = neovm_valloc::AuxiliaryHeap::global()
        .alloc_usable(total, 8)
        .unwrap_or_else(|_| {
            handle_alloc_error(
                Layout::from_size_align(total, 8).expect("valid ExtendedSharedByteSlab layout"),
            )
        });
    debug_assert!(usable >= total);
    let payload_cap = usable - SHARED_SLAB_EXTENDED_HEADER_BYTES;
    debug_assert!((payload_cap as u64) <= SLAB_CAP_MASK);
    let header = raw.cast::<ExtendedSharedByteSlabHeader>();
    // SAFETY: `raw` 至少有 `usable >= 32` 字节且 8 字节对齐，独占写入扩展头部。
    unsafe {
        header.as_ptr().write(ExtendedSharedByteSlabHeader {
            base: SharedByteSlabHeader {
                refcount: AtomicUsize::new(1),
                cap_and_flags: (payload_cap as u64) | SLAB_FLAG_EXTENDED_LEN_HEADER,
            },
            ext_byte_len,
            ext_char_len,
        });
    }
    (header, payload_cap)
}

#[inline(always)]
unsafe fn raw_cow_header_at(
    data: *const u8,
    slice_start: usize,
    extended: bool,
) -> *mut SharedByteSlabHeader {
    let back = if extended {
        debug_assert_eq!(slice_start, 0);
        SHARED_SLAB_EXTENDED_HEADER_BYTES
    } else {
        SHARED_SLAB_HEADER_BYTES + slice_start
    };
    unsafe { data.sub(back) as *mut SharedByteSlabHeader }
}

#[inline]
unsafe fn release_header(header: *mut SharedByteSlabHeader) {
    // 遵循 Arc 标准 Release / Acquire 内存序，防止最后一次析构与其它线程读重排。
    if unsafe { (*header).refcount.fetch_sub(1, Ordering::Release) } == 1 {
        fence(Ordering::Acquire);
        // SAFETY: `header` 由 `AuxiliaryHeap::global().alloc_usable(..., 8)` 分配且引用归零。
        unsafe {
            neovm_valloc::AuxiliaryHeap::global()
                .dealloc(NonNull::new_unchecked(header.cast::<u8>()));
        }
    }
}

/// 跨线程 CoW 共享字节块（`Send + Sync`，零 GC 根，内存归属 `AuxiliaryHeap`）。
pub struct SharedByteSlab {
    header: NonNull<SharedByteSlabHeader>,
    /// 已初始化逻辑字节长度（`<= header.payload_cap()`）。
    len: usize,
}

// SAFETY: 共享态（`refcount > 1`）严格只读；独占写前经 `Acquire` 校验 `refcount == 1`。
unsafe impl Send for SharedByteSlab {}
unsafe impl Sync for SharedByteSlab {}

impl fmt::Debug for SharedByteSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedByteSlab")
            .field("len", &self.len)
            .field("capacity", &self.capacity())
            .field("refcount", &self.refcount())
            .finish()
    }
}

impl SharedByteSlab {
    /// 分配并拷贝一份新 Slab（精确长度，自动白嫖 `AuxiliaryHeap::alloc_usable` 尾余量）。
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let len = bytes.len();
        let (header, _cap) = alloc_slab_header(len);
        unsafe {
            let data = header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES);
            if len > 0 {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, len);
            }
        }
        Self { header, len }
    }

    /// 按指定最小载荷容量分配清零的独占 Slab（`len` 字节初始化为 `0`）。
    pub fn from_zeroed(len: usize) -> Self {
        let (header, _cap) = alloc_slab_header(len);
        unsafe {
            let data = header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES);
            if len > 0 {
                std::ptr::write_bytes(data, 0, len);
            }
        }
        Self { header, len }
    }

    /// 将任意大字节序列按 `<= 64 KiB` 上限分页构建多个独立 Slab（防内存钉死）。
    pub fn from_bytes_paged(bytes: &[u8]) -> Vec<Self> {
        if bytes.is_empty() {
            return Vec::new();
        }
        bytes
            .chunks(SHARED_SLAB_MAX_BYTES)
            .map(Self::from_bytes)
            .collect()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 底层物理可用载荷容量（不含 16B 头，包含 `alloc_usable` 提供的尾部对齐余量）。
    #[inline]
    pub fn capacity(&self) -> usize {
        unsafe { self.header.as_ref().payload_cap() }
    }

    #[inline]
    pub fn flags(&self) -> u64 {
        unsafe { self.header.as_ref().flags() }
    }

    #[inline]
    pub fn refcount(&self) -> usize {
        unsafe { self.header.as_ref().refcount.load(Ordering::Acquire) }
    }

    /// 原子 `Acquire` 校验当前句柄是否为唯一持有者（与 `release_header` 的 `Release` 配对）。
    #[inline]
    pub fn is_unique(&self) -> bool {
        self.refcount() == 1
    }

    #[inline]
    pub fn data_ptr(&self) -> *const u8 {
        unsafe { self.header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES) }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.data_ptr(), self.len) }
        }
    }

    /// 若当前独占（`refcount == 1`），零拷贝返回可写载荷切片并清除只读提示标志。
    #[inline]
    pub fn try_as_mut_bytes(&mut self) -> Option<&mut [u8]> {
        if !self.is_unique() {
            return None;
        }
        unsafe {
            self.header.as_mut().clear_mutated_hints();
            if self.len == 0 {
                Some(&mut [])
            } else {
                let ptr = self.header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES);
                Some(std::slice::from_raw_parts_mut(ptr, self.len))
            }
        }
    }

    /// 转为独占可变 [`UniqueSlabBuf`]：若 `is_unique() && capacity() >= min_cap` 则零分配接管。
    pub fn into_unique_buffer(self, min_cap: usize) -> UniqueSlabBuf {
        let cap = self.capacity();
        if self.is_unique() && cap >= min_cap {
            let header = self.header;
            let len = self.len;
            unsafe {
                (*header.as_ptr()).clear_mutated_hints();
            }
            std::mem::forget(self);
            return UniqueSlabBuf { header, len, cap };
        }
        let target_cap = min_cap.max(self.len);
        let mut buf = UniqueSlabBuf::with_capacity(target_cap);
        buf.extend_from_slice(self.as_bytes());
        buf
    }

    /// 消费当前持有权，导出嵌入 40B `LispString` 所需的 `(slice_data_ptr, negative_storage_capacity)`。
    ///
    /// 调用方必须最终通过 [`Self::release_raw_cow`]（或 [`Self::take_raw_cow_as_unique_buf`]）归还该次引用计数。
    #[inline]
    pub fn into_raw_cow_parts(self, slice_start: usize) -> (*const u8, i64) {
        debug_assert!(slice_start <= self.len);
        let data = unsafe { self.data_ptr().add(slice_start) };
        let offset_from_header = SHARED_SLAB_HEADER_BYTES + slice_start;
        let encoded_cap = -(offset_from_header as i64);
        debug_assert!(encoded_cap < 0);
        std::mem::forget(self);
        (data, encoded_cap)
    }

    /// 从 `LispString` 的 `(data, encoded_neg_cap)` 还原 Slab 头并递增引用计数（O(1) 零拷贝克隆）。
    ///
    /// # Safety
    /// `(data, encoded_neg_cap)` 必须来自仍存活的 [`Self::into_raw_cow_parts`] 或此前一次 `retain_raw_cow`。
    #[inline]
    pub unsafe fn retain_raw_cow(data: *const u8, encoded_neg_cap: i64) {
        debug_assert!(encoded_neg_cap <= -(SHARED_SLAB_HEADER_BYTES as i64));
        let back = (-encoded_neg_cap) as usize;
        let header = unsafe { data.sub(back).cast::<SharedByteSlabHeader>() };
        unsafe {
            (*header).refcount.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// 检查裸 CoW 句柄是否为唯一持有者（`Acquire` 内存序，供原地修改快路径判断）。
    ///
    /// # Safety
    /// `(data, encoded_neg_cap)` 必须指向存活的 `SharedByteSlab`。
    #[inline]
    pub unsafe fn is_unique_raw_cow(data: *const u8, encoded_neg_cap: i64) -> bool {
        debug_assert!(encoded_neg_cap <= -(SHARED_SLAB_HEADER_BYTES as i64));
        let back = (-encoded_neg_cap) as usize;
        let header = unsafe { data.sub(back).cast::<SharedByteSlabHeader>() };
        unsafe { (*header).refcount.load(Ordering::Acquire) == 1 }
    }

    /// 查询裸 CoW 句柄底层物理载荷容量（不含 16B 头）。
    ///
    /// # Safety
    /// `(data, encoded_neg_cap)` 必须指向存活的 `SharedByteSlab`。
    #[inline]
    pub unsafe fn raw_cow_capacity(data: *const u8, encoded_neg_cap: i64) -> usize {
        debug_assert!(encoded_neg_cap <= -(SHARED_SLAB_HEADER_BYTES as i64));
        let back = (-encoded_neg_cap) as usize;
        let header = unsafe { data.sub(back).cast::<SharedByteSlabHeader>() };
        unsafe { (*header).payload_cap() }
    }

    /// 查询裸 CoW 句柄切片起点之后可用容量（`payload_cap - slice_start`）。
    ///
    /// # Safety
    /// `(data, encoded_neg_cap)` 必须指向存活的 `SharedByteSlab`。
    #[inline]
    pub unsafe fn raw_cow_tail_capacity(data: *const u8, encoded_neg_cap: i64) -> usize {
        debug_assert!(encoded_neg_cap <= -(SHARED_SLAB_HEADER_BYTES as i64));
        let back = (-encoded_neg_cap) as usize;
        let slice_start = back - SHARED_SLAB_HEADER_BYTES;
        let header = unsafe { data.sub(back).cast::<SharedByteSlabHeader>() };
        unsafe { (*header).payload_cap().saturating_sub(slice_start) }
    }

    /// 在确认 `is_unique_raw_cow` 后清除只读提示标志（准备原地写）。
    ///
    /// # Safety
    /// 调用方必须持有唯一活跃引用（`refcount == 1` 且无并发读者）。
    #[inline]
    pub unsafe fn clear_raw_cow_mutated_hints(data: *const u8, encoded_neg_cap: i64) {
        debug_assert!(encoded_neg_cap <= -(SHARED_SLAB_HEADER_BYTES as i64));
        let back = (-encoded_neg_cap) as usize;
        let header = unsafe { data.sub(back) as *mut SharedByteSlabHeader };
        unsafe {
            (*header).clear_mutated_hints();
        }
    }

    /// 从 `LispString` 的 `(data, encoded_neg_cap, slice_len)` 借用构建一个新的安全
    /// [`SharedByteSlab`] 句柄（递增引用计数），严格限定已初始化长度 `slice_start + slice_len`。
    ///
    /// # Safety
    /// `(data, encoded_neg_cap)` 必须指向存活的 `SharedByteSlab`，且 `data[..slice_len]` 全部已初始化。
    #[inline]
    pub unsafe fn clone_from_raw_cow(
        data: *const u8,
        encoded_neg_cap: i64,
        slice_len: usize,
    ) -> (Self, usize) {
        debug_assert!(encoded_neg_cap <= -(SHARED_SLAB_HEADER_BYTES as i64));
        let back = (-encoded_neg_cap) as usize;
        let slice_start = back - SHARED_SLAB_HEADER_BYTES;
        let header_ptr = unsafe { data.sub(back) as *mut SharedByteSlabHeader };
        unsafe {
            (*header_ptr).refcount.fetch_add(1, Ordering::Relaxed);
            let total_len = slice_start + slice_len;
            debug_assert!(total_len <= (*header_ptr).payload_cap());
            (
                Self {
                    header: NonNull::new_unchecked(header_ptr),
                    len: total_len,
                },
                slice_start,
            )
        }
    }

    /// 消费一份裸 CoW 句柄并转为独占 [`UniqueSlabBuf`]：
    /// 若 `refcount == 1` 则零分配就地接管（必要时 `memmove` 至偏移 0），否则拷贝有效切片并释放旧引用。
    ///
    /// # Safety
    /// 调用方将所有权移交本函数，返回后不得再使用旧 `(data, encoded_neg_cap)`。
    pub unsafe fn take_raw_cow_as_unique_buf(
        data: *const u8,
        encoded_neg_cap: i64,
        slice_len: usize,
        min_cap: usize,
    ) -> UniqueSlabBuf {
        debug_assert!(encoded_neg_cap <= -(SHARED_SLAB_HEADER_BYTES as i64));
        let back = (-encoded_neg_cap) as usize;
        let slice_start = back - SHARED_SLAB_HEADER_BYTES;
        let header_ptr = unsafe { data.sub(back) as *mut SharedByteSlabHeader };
        let cap = unsafe { (*header_ptr).payload_cap() };
        if unsafe { (*header_ptr).refcount.load(Ordering::Acquire) } == 1 && cap >= min_cap {
            unsafe {
                (*header_ptr).clear_mutated_hints();
                let payload_base = header_ptr.cast::<u8>().add(SHARED_SLAB_HEADER_BYTES);
                if slice_start > 0 && slice_len > 0 {
                    std::ptr::copy(data, payload_base, slice_len);
                }
                return UniqueSlabBuf {
                    header: NonNull::new_unchecked(header_ptr),
                    len: slice_len,
                    cap,
                };
            }
        }
        let target_cap = min_cap.max(slice_len);
        let mut buf = UniqueSlabBuf::with_capacity(target_cap);
        if slice_len > 0 {
            let src = unsafe { std::slice::from_raw_parts(data, slice_len) };
            buf.extend_from_slice(src);
        }
        unsafe {
            release_header(header_ptr);
        }
        buf
    }

    /// 释放一份由 [`Self::into_raw_cow_parts`] / [`Self::retain_raw_cow`] 持有的引用计数；归零时归还 `AuxiliaryHeap`。
    ///
    /// # Safety
    /// 必须与 `into_raw_cow_parts` / `retain_raw_cow` 一一配对，释放后不得再访问 `data`。
    #[inline]
    pub unsafe fn release_raw_cow(data: *const u8, encoded_neg_cap: i64) {
        debug_assert!(encoded_neg_cap <= -(SHARED_SLAB_HEADER_BYTES as i64));
        let back = (-encoded_neg_cap) as usize;
        let header = unsafe { data.sub(back) as *mut SharedByteSlabHeader };
        unsafe {
            release_header(header);
        }
    }

    // -- 24B `LispString` 裸 CoW (`slice_start: u32` + 扩展长度头) 桥接原语 ----------

    /// 消费当前常规 16B 头 Slab 持有权，导出 `(slice_data_ptr, slice_start)`。
    /// 调用方最终须通过 [`Self::release_raw_cow_at`] (`extended = false`) 归还引用。
    #[inline]
    pub fn into_raw_data_ptr(self, slice_start: usize) -> (*const u8, usize) {
        debug_assert!(slice_start <= self.len);
        let data = unsafe { self.data_ptr().add(slice_start) };
        std::mem::forget(self);
        (data, slice_start)
    }

    /// 分配 32B 扩展头独占 Slab 并拷贝 `bytes`，将完整 64 位 `(ext_byte_len, ext_char_len)`
    /// 存入扩展头，直接返回载荷首指针（引用计数初始化为 1，须配对 `release_raw_cow_at(data, 0, true)`）。
    pub fn from_bytes_extended(
        bytes: &[u8],
        ext_byte_len: usize,
        ext_char_len: usize,
    ) -> *const u8 {
        debug_assert_eq!(bytes.len(), ext_byte_len);
        let (header, _cap) = alloc_extended_slab_header(bytes.len(), ext_byte_len, ext_char_len);
        unsafe {
            let data = header
                .as_ptr()
                .cast::<u8>()
                .add(SHARED_SLAB_EXTENDED_HEADER_BYTES);
            if !bytes.is_empty() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len());
            }
            data
        }
    }

    /// 分配 32B 扩展头清零独占 Slab，返回载荷首指针（须配对 `release_raw_cow_at(data, 0, true)`）。
    pub fn from_zeroed_extended(ext_byte_len: usize, ext_char_len: usize) -> *const u8 {
        let (header, _cap) = alloc_extended_slab_header(ext_byte_len, ext_byte_len, ext_char_len);
        unsafe {
            let data = header
                .as_ptr()
                .cast::<u8>()
                .add(SHARED_SLAB_EXTENDED_HEADER_BYTES);
            if ext_byte_len > 0 {
                std::ptr::write_bytes(data, 0, ext_byte_len);
            }
            data
        }
    }

    /// 读取 32B 扩展头中记录的完整 64 位 `(ext_byte_len, ext_char_len)`。
    ///
    /// # Safety
    /// `data` 必须来自存活的 [`Self::from_bytes_extended`] / [`Self::from_zeroed_extended`]。
    #[inline]
    pub unsafe fn extended_lens_from_data(data: *const u8) -> (usize, usize) {
        let ext = unsafe {
            data.sub(SHARED_SLAB_EXTENDED_HEADER_BYTES)
                .cast::<ExtendedSharedByteSlabHeader>()
        };
        unsafe { ((*ext).ext_byte_len, (*ext).ext_char_len) }
    }

    /// 独占更新 32B 扩展头中的 `(ext_byte_len, ext_char_len)`。
    ///
    /// # Safety
    /// `data` 必须指向当前唯一持有（`refcount == 1`）的扩展头 Slab。
    #[inline]
    pub unsafe fn set_extended_lens_from_data(
        data: *const u8,
        ext_byte_len: usize,
        ext_char_len: usize,
    ) {
        let ext = unsafe {
            data.sub(SHARED_SLAB_EXTENDED_HEADER_BYTES) as *mut ExtendedSharedByteSlabHeader
        };
        unsafe {
            debug_assert_eq!((*ext).base.refcount.load(Ordering::Acquire), 1);
            (*ext).ext_byte_len = ext_byte_len;
            (*ext).ext_char_len = ext_char_len;
        }
    }

    /// 按 `(data, slice_start, extended)` 递增引用计数（O(1) 零拷贝克隆）。
    ///
    /// # Safety
    /// `(data, slice_start, extended)` 必须指向存活的 `SharedByteSlab`。
    #[inline]
    pub unsafe fn retain_raw_cow_at(data: *const u8, slice_start: usize, extended: bool) {
        let header = unsafe { raw_cow_header_at(data, slice_start, extended) };
        unsafe {
            (*header).refcount.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// 按 `(data, slice_start, extended)` 以 `Acquire` 校验是否唯一持有（`refcount == 1`）。
    ///
    /// # Safety
    /// `(data, slice_start, extended)` 必须指向存活的 `SharedByteSlab`。
    #[inline]
    pub unsafe fn is_unique_raw_cow_at(data: *const u8, slice_start: usize, extended: bool) -> bool {
        let header = unsafe { raw_cow_header_at(data, slice_start, extended) };
        unsafe { (*header).refcount.load(Ordering::Acquire) == 1 }
    }

    /// 查询 `(data, slice_start, extended)` 切片起点之后的物理可用容量。
    ///
    /// # Safety
    /// `(data, slice_start, extended)` 必须指向存活的 `SharedByteSlab`。
    #[inline]
    pub unsafe fn raw_cow_tail_capacity_at(
        data: *const u8,
        slice_start: usize,
        extended: bool,
    ) -> usize {
        let header = unsafe { raw_cow_header_at(data, slice_start, extended) };
        unsafe { (*header).payload_cap().saturating_sub(slice_start) }
    }

    /// 独占确认后清除只读提示标志（准备原地写）。
    ///
    /// # Safety
    /// 调用方必须持有唯一活跃引用（`refcount == 1` 且无并发读者）。
    #[inline]
    pub unsafe fn clear_raw_cow_mutated_hints_at(
        data: *const u8,
        slice_start: usize,
        extended: bool,
    ) {
        let header = unsafe { raw_cow_header_at(data, slice_start, extended) };
        unsafe {
            (*header).clear_mutated_hints();
        }
    }

    /// 从常规 16B 头 `(data, slice_start, slice_len)` 借用构建 [`SharedByteSlab`] 句柄。
    ///
    /// # Safety
    /// `(data, slice_start)` 必须指向存活的常规 16B 头 Slab，且 `data[..slice_len]` 已初始化。
    #[inline]
    pub unsafe fn clone_from_raw_cow_at(
        data: *const u8,
        slice_start: usize,
        slice_len: usize,
    ) -> (Self, usize) {
        let header_ptr = unsafe { raw_cow_header_at(data, slice_start, false) };
        unsafe {
            (*header_ptr).refcount.fetch_add(1, Ordering::Relaxed);
            let total_len = slice_start + slice_len;
            debug_assert!(total_len <= (*header_ptr).payload_cap());
            (
                Self {
                    header: NonNull::new_unchecked(header_ptr),
                    len: total_len,
                },
                slice_start,
            )
        }
    }

    /// 按 `(data, slice_start, extended)` 释放一次引用计数；归零时归还 `AuxiliaryHeap`。
    ///
    /// # Safety
    /// 必须与 `into_raw_data_ptr` / `from_*_extended` / `retain_raw_cow_at` 一一配对。
    #[inline]
    pub unsafe fn release_raw_cow_at(data: *const u8, slice_start: usize, extended: bool) {
        let header = unsafe { raw_cow_header_at(data, slice_start, extended) };
        unsafe {
            release_header(header);
        }
    }
}

impl Clone for SharedByteSlab {
    #[inline]
    fn clone(&self) -> Self {
        unsafe {
            self.header.as_ref().refcount.fetch_add(1, Ordering::Relaxed);
        }
        Self {
            header: self.header,
            len: self.len,
        }
    }
}

impl Drop for SharedByteSlab {
    #[inline]
    fn drop(&mut self) {
        unsafe {
            release_header(self.header.as_ptr());
        }
    }
}

/// 指向 [`SharedByteSlab`] 内部窗口的 CoW 切片视图（24 字节，`Send + Sync`）。
///
/// 统一收口 `LispString` 与 `RopeLeaf` 的共享只读、零拷贝切窗与写时分离策略。
#[derive(Clone, Debug)]
pub struct SharedSlabSlice {
    slab: SharedByteSlab,
    start: u32,
    len: u32,
}

static_assertions::assert_impl_all!(SharedSlabSlice: Send, Sync, Clone);
const _: () = assert!(std::mem::size_of::<SharedSlabSlice>() == 24);

impl SharedSlabSlice {
    pub fn from_slab(slab: SharedByteSlab, start: usize, len: usize) -> Self {
        debug_assert!(start + len <= slab.len());
        Self {
            slab,
            start: u32::try_from(start).expect("slice start fits u32"),
            len: u32::try_from(len).expect("slice len fits u32"),
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Self {
        let slab = SharedByteSlab::from_bytes(bytes);
        let len = slab.len();
        Self::from_slab(slab, 0, len)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        let s = self.start as usize;
        let l = self.len as usize;
        &self.slab.as_bytes()[s..s + l]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn slab(&self) -> &SharedByteSlab {
        &self.slab
    }

    #[inline]
    pub fn start_offset(&self) -> usize {
        self.start as usize
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slab.capacity()
    }

    #[inline]
    pub fn is_unique(&self) -> bool {
        self.slab.is_unique()
    }

    /// 切片尾部可用的物理余量（仅当切片紧贴 `slab.len` 末尾且独占时可直接原地尾追）。
    #[inline]
    pub fn tail_spare_capacity(&self) -> usize {
        let end = self.start as usize + self.len as usize;
        if end == self.slab.len() {
            self.slab.capacity().saturating_sub(end)
        } else {
            0
        }
    }

    /// 定长原地写 CoW 原语：
    /// - 独占（`refcount == 1`）时直接返回 `&mut [u8]`（零分配、零拷贝）；
    /// - 共享（`refcount > 1`）时仅拷贝当前切片窗口到新 Slab 后返回 `&mut [u8]`。
    pub fn make_mut_slice(&mut self) -> &mut [u8] {
        if !self.slab.is_unique() {
            let fresh = SharedByteSlab::from_bytes(self.as_bytes());
            self.slab = fresh;
            self.start = 0;
        }
        let s = self.start as usize;
        let l = self.len as usize;
        let all = self
            .slab
            .try_as_mut_bytes()
            .expect("detached or unique slab must be uniquely writable");
        &mut all[s..s + l]
    }

    /// 尝试在独占且尾余量足够时原地尾追加字节（专供 `Rope` 冷叶流式追尾零拷贝）。
    pub fn try_append_in_place(&mut self, extra: &[u8]) -> bool {
        if extra.is_empty() {
            return true;
        }
        let end = self.start as usize + self.len as usize;
        let Some(new_len) = (self.len as usize).checked_add(extra.len()) else {
            return false;
        };
        if new_len > u32::MAX as usize {
            return false;
        }
        if !self.slab.is_unique()
            || end != self.slab.len()
            || self.slab.capacity().saturating_sub(end) < extra.len()
        {
            return false;
        }
        unsafe {
            self.slab.header.as_mut().clear_mutated_hints();
            let dst = self
                .slab
                .header
                .as_ptr()
                .cast::<u8>()
                .add(SHARED_SLAB_HEADER_BYTES + end);
            std::ptr::copy_nonoverlapping(extra.as_ptr(), dst, extra.len());
        }
        self.slab.len = end + extra.len();
        self.len = new_len as u32;
        true
    }

    /// 消费当前切片并转为独占可变 [`UniqueSlabBuf`]（供 `Rope` 热叶与变长编辑）：
    /// 若独占且底层容量 `>= min_cap`，零分配就地接管（必要时 `memmove` 至偏移 0）。
    pub fn into_unique_buffer(self, min_cap: usize) -> UniqueSlabBuf {
        let s = self.start as usize;
        let l = self.len as usize;
        let cap = self.slab.capacity();
        if self.slab.is_unique() && cap >= min_cap {
            let header = self.slab.header;
            unsafe {
                (*header.as_ptr()).clear_mutated_hints();
                if s > 0 && l > 0 {
                    let base = header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES);
                    std::ptr::copy(base.add(s), base, l);
                }
            }
            std::mem::forget(self.slab);
            return UniqueSlabBuf {
                header,
                len: l,
                cap,
            };
        }
        let target_cap = min_cap.max(l);
        let mut buf = UniqueSlabBuf::with_capacity(target_cap);
        buf.extend_from_slice(self.as_bytes());
        buf
    }

    /// 消费当前切片，导出嵌入 40B `LispString` 所需的 `(data_ptr, encoded_neg_cap)`。
    #[inline]
    pub fn into_raw_cow_parts(self) -> (*const u8, i64) {
        self.slab.into_raw_cow_parts(self.start as usize)
    }

    /// 消费当前切片，导出嵌入 24B `LispString` 所需的 `(data_ptr, slice_start)`。
    #[inline]
    pub fn into_raw_data_ptr(self) -> (*const u8, u32) {
        let start = self.start;
        let (ptr, _) = self.slab.into_raw_data_ptr(start as usize);
        (ptr, start)
    }

    /// 零拷贝切出任意中段子窗口（无尾 NUL 限制）；
    /// 若窗口 `< 512 B` 且原 Slab 容量 `>= 4 KiB`，自动拷贝脱钩防内存钉死。
    pub fn subslice(&self, local_start: usize, local_len: usize) -> Self {
        debug_assert!(local_start + local_len <= self.len());
        if local_len < SHARED_SLAB_PIN_THRESHOLD
            && self.slab.capacity() >= SHARED_SLAB_LARGE_PIN_FLOOR
        {
            return Self::from_bytes(&self.as_bytes()[local_start..local_start + local_len]);
        }
        Self {
            slab: self.slab.clone(),
            start: self.start + local_start as u32,
            len: local_len as u32,
        }
    }
}

/// 独占可变 Slab 缓冲区（底层即 `refcount == 1` 的 `SharedByteSlab`，归属 `AuxiliaryHeap`）。
///
/// 专为 `Rope` 热叶 `UniqueGap` 与 `LispString` 变长编辑设计：
/// - 编辑期支持 `reserve` / `resize` / `copy_within` / 原地微 gap；
/// - 需要共享或导出子串时，`freeze_to_slice()` **零拷贝、零分配**直接变回 [`SharedSlabSlice`]。
pub struct UniqueSlabBuf {
    header: NonNull<SharedByteSlabHeader>,
    len: usize,
    cap: usize,
}

// SAFETY: `UniqueSlabBuf` 始终独占 `refcount == 1` 的 Slab，无别名共享。
unsafe impl Send for UniqueSlabBuf {}
unsafe impl Sync for UniqueSlabBuf {}

impl fmt::Debug for UniqueSlabBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UniqueSlabBuf")
            .field("len", &self.len)
            .field("cap", &self.cap)
            .finish()
    }
}

impl UniqueSlabBuf {
    /// 分配至少能容纳 `min_cap` 字节载荷的独占缓冲区（初始 `len = 0`）。
    pub fn with_capacity(min_cap: usize) -> Self {
        let (header, cap) = alloc_slab_header(min_cap);
        Self {
            header,
            len: 0,
            cap,
        }
    }

    /// 拷贝字节切片构造独占缓冲区。
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let (header, cap) = alloc_slab_header(bytes.len());
        unsafe {
            let dst = header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES);
            if !bytes.is_empty() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            }
        }
        Self {
            header,
            len: bytes.len(),
            cap,
        }
    }

    /// 拼接两段切片构造独占缓冲区（用于 Rope 叶子合并/分裂）。
    pub fn from_two_slices(a: &[u8], b: &[u8]) -> Self {
        let total = a.len().checked_add(b.len()).expect("UniqueSlabBuf len overflow");
        let (header, cap) = alloc_slab_header(total);
        unsafe {
            let dst = header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES);
            if !a.is_empty() {
                std::ptr::copy_nonoverlapping(a.as_ptr(), dst, a.len());
            }
            if !b.is_empty() {
                std::ptr::copy_nonoverlapping(b.as_ptr(), dst.add(a.len()), b.len());
            }
        }
        Self {
            header,
            len: total,
            cap,
        }
    }

    /// 分配 `len` 字节全零独占缓冲区。
    pub fn from_zeroed(len: usize) -> Self {
        let (header, cap) = alloc_slab_header(len);
        unsafe {
            let dst = header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES);
            if len > 0 {
                std::ptr::write_bytes(dst, 0, len);
            }
        }
        Self { header, len, cap }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        unsafe { self.header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES) }
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        unsafe { self.header.as_ptr().cast::<u8>().add(SHARED_SLAB_HEADER_BYTES) }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
        }
    }

    #[inline(always)]
    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.len) }
        }
    }

    /// 至少预留额外 `additional` 字节空闲容量（按 2 倍策略平滑扩容）。
    pub fn reserve(&mut self, additional: usize) {
        let required = self
            .len
            .checked_add(additional)
            .expect("UniqueSlabBuf reserve overflow");
        if required <= self.cap {
            return;
        }
        let target = required.max(self.cap.saturating_mul(2));
        self.reallocate(target);
    }

    /// 精确扩容到至少 `required` 字节（避免 Rope 固定上限叶过度翻倍）。
    pub fn reserve_exact_total(&mut self, required: usize) {
        if required <= self.cap {
            return;
        }
        self.reallocate(required);
    }

    fn reallocate(&mut self, min_cap: usize) {
        let (new_header, new_cap) = alloc_slab_header(min_cap);
        unsafe {
            if self.len > 0 {
                let dst = new_header
                    .as_ptr()
                    .cast::<u8>()
                    .add(SHARED_SLAB_HEADER_BYTES);
                std::ptr::copy_nonoverlapping(self.as_ptr(), dst, self.len);
            }
            let old_header = self.header.as_ptr();
            self.header = new_header;
            self.cap = new_cap;
            release_header(old_header);
        }
    }

    #[inline]
    pub fn extend_from_slice(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.reserve(bytes.len());
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.as_mut_ptr().add(self.len), bytes.len());
        }
        self.len += bytes.len();
    }

    #[inline]
    pub fn resize(&mut self, new_len: usize, value: u8) {
        if new_len > self.len {
            let add = new_len - self.len;
            self.reserve(add);
            unsafe {
                std::ptr::write_bytes(self.as_mut_ptr().add(self.len), value, add);
            }
        }
        self.len = new_len;
    }

    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// # Safety
    /// 调用方必须确保 `new_len <= self.capacity()` 且 `0..new_len` 均已初始化。
    #[inline]
    pub unsafe fn set_len(&mut self, new_len: usize) {
        debug_assert!(new_len <= self.cap);
        self.len = new_len;
    }

    /// 零拷贝、零分配冻结为共享 [`SharedByteSlab`]。
    #[inline]
    pub fn freeze_to_slab(self) -> SharedByteSlab {
        let header = self.header;
        let len = self.len;
        std::mem::forget(self);
        SharedByteSlab { header, len }
    }

    /// 零拷贝、零分配冻结为共享 [`SharedSlabSlice`]。
    #[inline]
    pub fn freeze_to_slice(self) -> SharedSlabSlice {
        let len = self.len;
        SharedSlabSlice::from_slab(self.freeze_to_slab(), 0, len)
    }

    /// 零拷贝导出为 `LispString` 裸 CoW `(data_ptr, -16)` 载荷。
    #[inline]
    pub fn into_raw_cow_parts(self) -> (*const u8, i64) {
        self.freeze_to_slab().into_raw_cow_parts(0)
    }
}

impl Clone for UniqueSlabBuf {
    fn clone(&self) -> Self {
        Self::from_bytes(self.as_bytes())
    }
}

impl Deref for UniqueSlabBuf {
    type Target = [u8];

    #[inline(always)]
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl DerefMut for UniqueSlabBuf {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_bytes()
    }
}

impl Drop for UniqueSlabBuf {
    #[inline]
    fn drop(&mut self) {
        unsafe {
            release_header(self.header.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_byte_slab_cow_refcount_raw_roundtrip_and_anti_pinning() {
        let big = vec![b'x'; 8192];
        let slab = SharedByteSlab::from_bytes(&big);
        assert_eq!(slab.refcount(), 1);
        assert!(slab.capacity() >= big.len());
        assert_eq!(slab.as_bytes(), big.as_slice());

        // 1. 导出裸 CoW 指针并模拟 LispString 克隆、查询容量与释放
        let (ptr, neg_cap) = slab.clone().into_raw_cow_parts(100);
        assert_eq!(slab.refcount(), 2);
        assert_eq!(neg_cap, -(116i64));
        unsafe {
            assert!(!SharedByteSlab::is_unique_raw_cow(ptr, neg_cap));
            assert!(SharedByteSlab::raw_cow_capacity(ptr, neg_cap) >= 8192);
            SharedByteSlab::retain_raw_cow(ptr, neg_cap);
            assert_eq!(slab.refcount(), 3);
            let (cloned, off) = SharedByteSlab::clone_from_raw_cow(ptr, neg_cap, 500);
            assert_eq!(off, 100);
            assert_eq!(cloned.len(), 600);
            assert_eq!(slab.refcount(), 4);
            drop(cloned);
            SharedByteSlab::release_raw_cow(ptr, neg_cap);
            SharedByteSlab::release_raw_cow(ptr, neg_cap);
        }
        assert_eq!(slab.refcount(), 1);

        // 2. 子切片防钉死：大窗口零拷贝共享，短窗口(< 512B)自动脱钩
        let slice = SharedSlabSlice::from_slab(slab.clone(), 0, slab.len());
        let big_sub = slice.subslice(1000, 2048);
        assert_eq!(slab.refcount(), 3);
        assert_eq!(big_sub.as_bytes().len(), 2048);

        let tiny_sub = slice.subslice(1000, 32);
        assert_eq!(slab.refcount(), 3, "短切片必须拷贝脱钩，不能钉死大 Slab");
        assert_eq!(tiny_sub.as_bytes(), &big[1000..1032]);
        assert_eq!(tiny_sub.slab().refcount(), 1);
    }

    #[test]
    fn shared_slab_slice_cow_make_mut_append_and_bidirectional_unique_buf() {
        let mut s1 = SharedSlabSlice::from_bytes(b"hello world");
        assert!(s1.is_unique());
        let orig_ptr = s1.as_bytes().as_ptr();

        // 独占时原地修改，零重分配
        s1.make_mut_slice()[0] = b'H';
        assert_eq!(s1.as_bytes(), b"Hello world");
        assert_eq!(s1.as_bytes().as_ptr(), orig_ptr);

        // 利用 AuxiliaryHeap::alloc_usable 尾余量原地尾追（16+11=27B 落在 32B/48B size class）
        let spare = s1.tail_spare_capacity();
        if spare >= 3 {
            assert!(s1.try_append_in_place(b"!!!"));
            assert_eq!(s1.as_bytes(), b"Hello world!!!");
            assert_eq!(s1.as_bytes().as_ptr(), orig_ptr);
        }

        // 共享后再写触发 detach，不影响原克隆体
        let s2 = s1.clone();
        assert!(!s1.is_unique());
        assert!(!s1.try_append_in_place(b"?"));
        s1.make_mut_slice()[0] = b'J';
        assert_eq!(s1.as_bytes()[0], b'J');
        assert_eq!(s2.as_bytes()[0], b'H');
        assert_ne!(s1.as_bytes().as_ptr(), s2.as_bytes().as_ptr());

        // UniqueSlabBuf <-> SharedSlabSlice 独占双向零拷贝往返
        let p_before = s1.as_bytes().as_ptr();
        let mut ubuf = s1.into_unique_buffer(0);
        assert_eq!(ubuf.as_ptr(), p_before);
        ubuf.extend_from_slice(b"-extended-payload-for-cow-test");
        let p_after_grow = ubuf.as_ptr();
        let frozen = ubuf.freeze_to_slice();
        assert_eq!(frozen.as_bytes().as_ptr(), p_after_grow);
        assert!(frozen.as_bytes().ends_with(b"-extended-payload-for-cow-test"));
    }

    #[test]
    fn shared_slab_multithread_readers_and_aux_heap_zero_leak() {
        let aux = neovm_valloc::AuxiliaryHeap::global();
        let live_before = aux.live_bytes();

        {
            let base = SharedSlabSlice::from_bytes(&vec![b'A'; 4096]);
            assert!(aux.live_bytes() >= live_before + 4096);

            let mut handles = Vec::new();
            for t in 0..4usize {
                let sub = base.subslice(t * 512, 1024);
                handles.push(std::thread::spawn(move || {
                    for _ in 0..200 {
                        assert_eq!(sub.len(), 1024);
                        assert!(sub.as_bytes().iter().all(|&b| b == b'A'));
                    }
                    let mut detached = sub;
                    detached.make_mut_slice()[0] = b'Z';
                    assert_eq!(detached.as_bytes()[0], b'Z');
                }));
            }
            for h in handles {
                h.join().expect("reader thread panicked");
            }
            assert!(base.is_unique());
            let mut ubuf = base.into_unique_buffer(4096);
            ubuf[0] = b'B';
            assert_eq!(ubuf[0], b'B');
        }

        assert_eq!(
            aux.live_bytes(),
            live_before,
            "AuxiliaryHeap live_bytes 必须归位至初始值（零泄漏）"
        );
    }

    #[test]
    fn extended_slab_header_and_raw_cow_at_roundtrip() {
        let aux = neovm_valloc::AuxiliaryHeap::global();
        let live_before = aux.live_bytes();

        let data = SharedByteSlab::from_bytes_extended(b"abc", 3, isize::MAX as usize);
        unsafe {
            assert!(SharedByteSlab::is_unique_raw_cow_at(data, 0, true));
            assert_eq!(
                SharedByteSlab::extended_lens_from_data(data),
                (3, isize::MAX as usize)
            );
            assert!(SharedByteSlab::raw_cow_tail_capacity_at(data, 0, true) >= 3);
            assert_eq!(std::slice::from_raw_parts(data, 3), b"abc");

            SharedByteSlab::retain_raw_cow_at(data, 0, true);
            assert!(!SharedByteSlab::is_unique_raw_cow_at(data, 0, true));
            SharedByteSlab::release_raw_cow_at(data, 0, true);
            assert!(SharedByteSlab::is_unique_raw_cow_at(data, 0, true));

            SharedByteSlab::set_extended_lens_from_data(data, 3, 42);
            assert_eq!(SharedByteSlab::extended_lens_from_data(data), (3, 42));
            SharedByteSlab::clear_raw_cow_mutated_hints_at(data, 0, true);
            SharedByteSlab::release_raw_cow_at(data, 0, true);
        }

        assert_eq!(aux.live_bytes(), live_before, "扩展头释放后须零泄漏");
    }
}
