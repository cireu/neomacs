//! 纯 Rust 跨线程 CoW 字节块（`SharedByteSlab` 与 `SharedSlabSlice`）。
//!
//! 统一服务 `LispString`（大串 CoW 零拷贝）与 `RopeLeaf::SharedSlice`（冷叶零拷贝挂树）：
//! 1. **16 字节 `#[repr(C)]` 前置头**：`{ refcount: AtomicUsize, capacity: usize }`，
//!    后接连续载荷字节与 GNU 末尾 `'\0'`（`SDATA` 兼容）；
//! 2. **40B `LispString` 负容量编码互通**：`storage_capacity = -(16 + slice_start)`，
//!    使得 `LispString.data` 仍直指切片首字节（JIT `aref` 零间接跳转），`Drop` 时仅需
//!    `data - (-cap)` 即可 $O(1)$ 找回 Slab 头递减引用计数；
//! 3. **防内存钉死（SubBinary Pinning）**：大块按 **64 KiB 封顶分页**；切出的短切片
//!    `< 512 B` 且原 Slab 较大时自动拷贝脱钩，杜绝 10 字节子串钉死 64 KiB 内存。

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::fmt;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering, fence};

/// 前置头固定字节数。
pub const SHARED_SLAB_HEADER_BYTES: usize = 16;
/// 单块 Slab 分页上限（64 KiB），防止 50 MB 大文件整块被局部子串钉死。
pub const SHARED_SLAB_MAX_BYTES: usize = 64 * 1024;
/// 子切片防钉死阈值：低于此字节数且原块 `>= 4 KiB` 时自动拷贝脱钩。
pub const SHARED_SLAB_PIN_THRESHOLD: usize = 512;
const SHARED_SLAB_LARGE_PIN_FLOOR: usize = 4096;

/// 16 字节前置头（紧跟 `payload_len + 1` 字节载荷，含末尾 `'\0'`）。
#[repr(C, align(8))]
struct SharedByteSlabHeader {
    refcount: AtomicUsize,
    /// 已分配载荷字节数（不含 16B 头，包含末尾预留的 1B `'\0'` 终止符）。
    alloc_payload_cap: usize,
}

const _: () = assert!(std::mem::size_of::<SharedByteSlabHeader>() == SHARED_SLAB_HEADER_BYTES);
const _: () = assert!(std::mem::align_of::<SharedByteSlabHeader>() == 8);

#[inline]
fn slab_layout(alloc_payload_cap: usize) -> Layout {
    let total = SHARED_SLAB_HEADER_BYTES
        .checked_add(alloc_payload_cap)
        .expect("SharedByteSlab layout size overflow");
    Layout::from_size_align(total, 8).expect("valid SharedByteSlab layout")
}

/// 跨线程只读 CoW 共享字节块（`Send + Sync`，零 GC 根）。
pub struct SharedByteSlab {
    header: NonNull<SharedByteSlabHeader>,
    /// 逻辑字节长度（不含末尾 `'\0'`）。
    len: usize,
}

// SAFETY: `SharedByteSlab` 一经发布即内容不可变，引用计数由 `AtomicUsize` 保护。
unsafe impl Send for SharedByteSlab {}
unsafe impl Sync for SharedByteSlab {}

impl fmt::Debug for SharedByteSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedByteSlab")
            .field("len", &self.len)
            .field("refcount", &self.refcount())
            .finish()
    }
}

impl SharedByteSlab {
    /// 分配并拷贝一份新 Slab（自动追加 GNU 兼容末尾 `'\0'`）。
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let len = bytes.len();
        let alloc_payload_cap = len.checked_add(1).expect("slab len + 1 overflow");
        let layout = slab_layout(alloc_payload_cap);
        // SAFETY: `layout.size() >= 17 > 0` 且 8 字节对齐。
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        let header = ptr.cast::<SharedByteSlabHeader>();
        unsafe {
            header.as_ptr().write(SharedByteSlabHeader {
                refcount: AtomicUsize::new(1),
                alloc_payload_cap,
            });
            let data = raw.add(SHARED_SLAB_HEADER_BYTES);
            if len > 0 {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, len);
            }
            *data.add(len) = 0;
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

    #[inline]
    pub fn refcount(&self) -> usize {
        unsafe { self.header.as_ref().refcount.load(Ordering::Acquire) }
    }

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
        unsafe { std::slice::from_raw_parts(self.data_ptr(), self.len) }
    }

    /// 消费当前持有权，导出嵌入 40B `LispString` 所需的 `(slice_data_ptr, negative_storage_capacity)`。
    ///
    /// 调用方必须最终通过 [`Self::release_raw_cow`] 归还该次引用计数。
    #[inline]
    pub fn into_raw_cow_parts(self, slice_start: usize) -> (*const u8, i64) {
        debug_assert!(slice_start <= self.len);
        let data = unsafe { self.data_ptr().add(slice_start) };
        let offset_from_header = SHARED_SLAB_HEADER_BYTES + slice_start;
        let encoded_cap = -(offset_from_header as i64);
        debug_assert!(encoded_cap < 0);
        // 转移所有权给裸 CoW 消费者，跳过本句柄 Drop。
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

    /// 从 `LispString` 的 `(data, encoded_neg_cap)` 借用构建一个新的安全 [`SharedByteSlab`] 句柄（递增引用计数）。
    ///
    /// # Safety
    /// `(data, encoded_neg_cap)` 必须指向存活的 `SharedByteSlab`。
    #[inline]
    pub unsafe fn clone_from_raw_cow(
        data: *const u8,
        encoded_neg_cap: i64,
    ) -> (Self, usize) {
        debug_assert!(encoded_neg_cap <= -(SHARED_SLAB_HEADER_BYTES as i64));
        let back = (-encoded_neg_cap) as usize;
        let slice_start = back - SHARED_SLAB_HEADER_BYTES;
        let header_ptr = unsafe { data.sub(back) as *mut SharedByteSlabHeader };
        unsafe {
            (*header_ptr).refcount.fetch_add(1, Ordering::Relaxed);
            let total_len = (*header_ptr).alloc_payload_cap - 1;
            (
                Self {
                    header: NonNull::new_unchecked(header_ptr),
                    len: total_len,
                },
                slice_start,
            )
        }
    }

    /// 释放一份由 [`Self::into_raw_cow_parts`] / [`Self::retain_raw_cow`] 持有的引用计数；归零时释放内存。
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

#[inline]
unsafe fn release_header(header: *mut SharedByteSlabHeader) {
    // 遵循 Arc 标准 Release / Acquire 内存序，防止最后一次析构与其它线程读重排。
    if unsafe { (*header).refcount.fetch_sub(1, Ordering::Release) } == 1 {
        fence(Ordering::Acquire);
        let cap = unsafe { (*header).alloc_payload_cap };
        let layout = slab_layout(cap);
        unsafe {
            dealloc(header.cast::<u8>(), layout);
        }
    }
}

/// 指向 [`SharedByteSlab`] 内部窗口的不可变切片视图（供 `RopeLeaf::SharedSlice` 与大串零拷贝切片使用）。
#[derive(Clone, Debug)]
pub struct SharedSlabSlice {
    slab: SharedByteSlab,
    start: u32,
    len: u32,
}

static_assertions::assert_impl_all!(SharedSlabSlice: Send, Sync, Clone);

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

    /// 检查该窗口末尾紧跟的下一个字节是否为 GNU 兼容 `'\0'`（位于 Slab 末尾恒为 `true`）。
    #[inline]
    pub fn has_trailing_nul(&self) -> bool {
        let end = (self.start as usize) + (self.len as usize);
        if end == self.slab.len() {
            true
        } else {
            self.slab.as_bytes().get(end).copied() == Some(0)
        }
    }

    /// 消费当前切片，导出嵌入 40B `LispString` 所需的 `(data_ptr, encoded_neg_cap)`。
    #[inline]
    pub fn into_raw_cow_parts(self) -> (*const u8, i64) {
        self.slab.into_raw_cow_parts(self.start as usize)
    }

    /// 零拷贝切出子窗口；若窗口 `< 512 B` 且原 Slab `>= 4 KiB`，自动拷贝脱钩防内存钉死。
    pub fn subslice(&self, local_start: usize, local_len: usize) -> Self {
        debug_assert!(local_start + local_len <= self.len());
        if local_len < SHARED_SLAB_PIN_THRESHOLD && self.slab.len() >= SHARED_SLAB_LARGE_PIN_FLOOR {
            return Self::from_bytes(&self.as_bytes()[local_start..local_start + local_len]);
        }
        Self {
            slab: self.slab.clone(),
            start: self.start + local_start as u32,
            len: local_len as u32,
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
        assert_eq!(slab.as_bytes(), big.as_slice());
        // 验证末尾 NUL 终止符存在
        unsafe {
            assert_eq!(*slab.data_ptr().add(big.len()), 0);
        }

        // 1. 导出裸 CoW 指针并模拟 LispString 克隆与释放
        let (ptr, neg_cap) = slab.clone().into_raw_cow_parts(100);
        assert_eq!(slab.refcount(), 2);
        assert_eq!(neg_cap, -(116i64));
        unsafe {
            SharedByteSlab::retain_raw_cow(ptr, neg_cap);
            assert_eq!(slab.refcount(), 3);
            let (cloned, off) = SharedByteSlab::clone_from_raw_cow(ptr, neg_cap);
            assert_eq!(off, 100);
            assert_eq!(slab.refcount(), 4);
            drop(cloned);
            SharedByteSlab::release_raw_cow(ptr, neg_cap);
            SharedByteSlab::release_raw_cow(ptr, neg_cap);
        }
        assert_eq!(slab.refcount(), 1);

        // 2. 子切片防钉死：< 512B 从 8 KiB Slab 切出应自动脱钩成独立小 Slab
        let full_slice = SharedSlabSlice::from_slab(slab.clone(), 0, big.len());
        let big_sub = full_slice.subslice(100, 1024);
        assert_eq!(slab.refcount(), 3); // 共享原 Slab
        let tiny_sub = full_slice.subslice(100, 32);
        assert_eq!(slab.refcount(), 3); // 未增加原 Slab 引用计数（已自动脱钩！）
        assert_eq!(tiny_sub.slab().refcount(), 1);
        assert_eq!(tiny_sub.as_bytes().len(), 32);
        drop(big_sub);
        drop(full_slice);
        assert_eq!(slab.refcount(), 1);
    }

    #[test]
    fn shared_byte_slab_pages_large_buffers_at_64kib() {
        let huge = vec![b'A'; 150_000];
        let pages = SharedByteSlab::from_bytes_paged(&huge);
        assert_eq!(pages.len(), 3);
        assert_eq!(pages[0].len(), SHARED_SLAB_MAX_BYTES);
        assert_eq!(pages[1].len(), SHARED_SLAB_MAX_BYTES);
        assert_eq!(pages[2].len(), 150_000 - 2 * SHARED_SLAB_MAX_BYTES);
    }
}
