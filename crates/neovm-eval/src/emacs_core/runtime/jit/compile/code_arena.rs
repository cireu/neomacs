//! Executable memory for the persistent JIT module (P2.4 B4 = P0.6 L4-C4).
//!
//! Cranelift's default `SystemMemoryProvider` maps a fresh anonymous region
//! for every leaf (mmap, first-touch fault, mprotect to read+execute), and
//! the region is leaked on purpose when the leaf's module drops: code is
//! never freed while the process lives, because a raw entry pointer may
//! outlive its leaf (spec slots, retired leaves). The arena keeps exactly
//! that lifetime rule — nothing it hands out is ever unmapped or written
//! again after it is sealed — and removes the per-leaf mapping:
//!
//! - [`CodeArena`] reserves large read+write regions once
//!   (`MAP_NORESERVE`: untouched pages cost nothing) and hands out whole
//!   pages by bumping a pointer; pages are pre-faulted a window at a time
//!   (`MADV_POPULATE_WRITE`) instead of one fault per leaf;
//! - an [`ArenaHandle`] (one per module generation, all of one thread's
//!   handles sharing its arena) is the module's `JITMemoryProvider`: code
//!   is bump-allocated into the pages it holds, and `finalize` seals every
//!   page written since the last seal read+execute with ONE mprotect. A
//!   sealed page is never handed out or written again, so the next leaf
//!   starts on a fresh page and code already running is never touched.
//!
//! Per synchronous compile that is one mprotect and no mmap, and the pages
//! of consecutive leaves are adjacent (one mapping, better iTLB locality).
//! Pages are not shared between leaves, so resident code memory is what it
//! was (a page per small leaf).
//!
//! x86-64 Linux only: there, instruction fetch is coherent with the data
//! writes of the same thread and cross-thread visibility of fresh code is
//! not needed (a leaf runs on the thread that compiled it). Other targets
//! keep Cranelift's provider, which does the cache maintenance they need.

use std::collections::VecDeque;
use std::io;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use cranelift_jit::{BranchProtection, JITMemoryKind, JITMemoryProvider, SystemMemoryProvider};
use cranelift_module::{ModuleError, ModuleResult};
use neovm_valloc::{OsVmBackend, PageAccess, VmBackend};

/// Bytes reserved per region (virtual; pages are committed on use).
const REGION_BYTES: usize = 64 << 20;

/// Pages pre-faulted at a time as the bump pointer advances.
const POPULATE_BYTES: usize = 64 << 10;

fn page_size() -> usize {
    OsVmBackend::new().os_page_size()
}

fn page_ceil(n: usize) -> usize {
    let page = page_size();
    n.div_ceil(page) * page
}

fn align_up(n: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (n + align - 1) & !(align - 1)
}

/// Counters of one arena (the exit report's `code_memory` line).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ArenaStats {
    /// Regions reserved.
    pub(crate) regions: u64,
    /// Bytes handed out to modules (whole pages).
    pub(crate) page_bytes: u64,
    /// Bytes of code actually allocated.
    pub(crate) code_bytes: u64,
    /// Seal (mprotect) calls.
    pub(crate) seals: u64,
}

struct ArenaState {
    /// The region pages are being handed out from: `[next, end)` is free.
    next: usize,
    end: usize,
    /// The pre-fault watermark in the current region.
    populated: usize,
    /// Bytes per region (a test knob shrinks it).
    region_bytes: usize,
    stats: ArenaStats,
}

impl ArenaState {
    /// `bytes` (page-aligned) of fresh read+write pages.
    #[doc(hidden)]
    pub fn take(&mut self, bytes: usize) -> io::Result<(usize, usize)> {
        debug_assert_eq!(bytes % page_size(), 0);
        if self.end - self.next < bytes {
            self.reserve(bytes)?;
        }
        let start = self.next;
        let ptr = NonNull::new(start as *mut u8).expect("code arena start non-null");
        // SAFETY: `[start, start + bytes)` 落在刚通过 `OsVmBackend::reserve_aligned` 保留的区域内，
        // 按页提交为 `ReadWrite`（Windows `MEM_COMMIT` / \*nix `mprotect`），确保跨平台一致可用。
        unsafe {
            OsVmBackend::new().commit(ptr, bytes, PageAccess::ReadWrite)?;
        }
        self.next += bytes;
        self.stats.page_bytes += bytes as u64;
        if self.next > self.populated {
            self.prefault();
        }
        Ok((start, start + bytes))
    }

    /// Reserve a new region able to hold `bytes`. The rest of the old one is
    /// abandoned (address space only: its pages were never touched).
    #[doc(hidden)]
    pub fn reserve(&mut self, bytes: usize) -> io::Result<()> {
        let backend = OsVmBackend::new();
        let len = page_ceil(self.region_bytes.max(bytes));
        // 通过 `neovm-valloc` 统一跨平台保留可执行虚拟地址段（未提交页 0 物理内存、0 Commit）。
        let resv = backend.reserve_aligned(len, backend.allocation_granularity(), true)?;
        let base = resv.base_addr();
        self.next = base;
        self.end = resv.end_addr();
        self.populated = base;
        self.stats.regions += 1;
        Ok(())
    }

    /// Fault in the next window of the region in one call instead of one
    /// fault per new page. Best effort: an old kernel refuses the advice
    /// and the pages fault in on first write as before.
    #[doc(hidden)]
    pub fn prefault(&mut self) {
        let from = self.populated;
        let to = align_up(self.next, POPULATE_BYTES).min(self.next);
        if to > from {
            if let Some(ptr) = NonNull::new(from as *mut u8) {
                // SAFETY: `[from, to)` 均已在 `take()` 中提交为可写。
                unsafe {
                    OsVmBackend::new().prefault(ptr, to - from);
                }
            }
        }
        self.populated = to;
    }
}

/// One thread's code arena, shared by the handles of every module
/// generation it creates. Cheap to clone (an `Arc`).
#[derive(Clone)]
pub(crate) struct CodeArena {
    state: Arc<Mutex<ArenaState>>,
}

impl CodeArena {
    #[doc(hidden)]
    pub fn new() -> CodeArena {
        CodeArena::with_region_bytes(REGION_BYTES)
    }

    /// An arena whose regions are `region_bytes` long (tests exercise the
    /// region rollover with a few pages).
    #[doc(hidden)]
    pub fn with_region_bytes(region_bytes: usize) -> CodeArena {
        CodeArena {
            state: Arc::new(Mutex::new(ArenaState {
                next: 0,
                end: 0,
                populated: 0,
                region_bytes: page_ceil(region_bytes.max(1)),
                stats: ArenaStats::default(),
            })),
        }
    }

    /// A memory provider for one module, drawing pages from this arena.
    #[doc(hidden)]
    pub fn handle(&self) -> ArenaHandle {
        ArenaHandle {
            arena: self.clone(),
            open: None,
            unsealed: VecDeque::new(),
            other: SystemMemoryProvider::new(),
        }
    }

    #[doc(hidden)]
    pub fn stats(&self) -> ArenaStats {
        self.lock().stats
    }

    #[doc(hidden)]
    pub fn lock(&self) -> std::sync::MutexGuard<'_, ArenaState> {
        // Poison-tolerant: the state is plain integers, consistent between
        // statements.
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// A run of pages a handle holds: `[start, bump)` written, `[bump, end)`
/// free, nothing sealed.
#[derive(Debug)]
struct Run {
    start: usize,
    bump: usize,
    end: usize,
}

/// The `JITMemoryProvider` of one module. See the module docs.
pub(crate) struct ArenaHandle {
    arena: CodeArena,
    /// The run new code goes into.
    open: Option<Run>,
    /// Earlier runs written since the last seal (not contiguous with
    /// `open`).
    unsealed: VecDeque<Run>,
    /// Non-code kinds (data objects; the JIT defines none).
    other: SystemMemoryProvider,
}

impl ArenaHandle {
    #[doc(hidden)]
    pub fn allocate_code(&mut self, size: usize, align: usize) -> io::Result<*mut u8> {
        if !align.is_power_of_two() || align > page_size() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "code alignment must be a power of two no larger than the page size",
            ));
        }
        let placement = super::code_placement::take_allocation_hint();
        if let Some(offset) = placement {
            offset
                .validate_alignment(align as u64)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        }
        // A staged entry offset applies to this allocation only. Every address
        // remains aligned for Cranelift's constant pool and machine operands.
        let placed_address = |bump: usize| -> io::Result<usize> {
            match placement {
                None => Ok(align_up(bump, align)),
                Some(_) if align >= 64 => Ok(align_up(bump, align)),
                Some(offset) => {
                    let offset = offset.bytes();
                    let within_line = bump & 63;
                    let skip = (offset + 64 - within_line) & 63;
                    bump.checked_add(skip).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "code address overflow")
                    })
                }
            }
        };
        if let Some(run) = &mut self.open {
            let at = placed_address(run.bump)?;
            if let Some(end) = at.checked_add(size)
                && end <= run.end
            {
                run.bump = end;
                self.arena.lock().stats.code_bytes += size as u64;
                return Ok(at as *mut u8);
            }
        }
        // A fresh run starts at a page boundary. Include the requested entry
        // offset in its reservation, including the contiguous-growth case.
        let reservation = size
            .max(1)
            .checked_add(placement.map_or(0, |offset| offset.bytes()))
            .and_then(|bytes| bytes.checked_add(page_size() - 1))
            .map(|bytes| bytes / page_size() * page_size())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "code reservation overflow")
            })?;
        let mut arena = self.arena.lock();
        let (start, end) = arena.take(reservation)?;
        arena.stats.code_bytes += size as u64;
        drop(arena);
        match &mut self.open {
            // Contiguous with the open run: grow it (one seal later).
            Some(run) if run.end == start => {
                let at = placed_address(run.bump)?;
                debug_assert!(at + size <= end);
                run.end = end;
                run.bump = at + size;
                Ok(at as *mut u8)
            }
            open => {
                let at = placed_address(start)?;
                if let Some(run) = open.take()
                    && run.bump > run.start
                {
                    self.unsealed.push_back(run);
                }
                *open = Some(Run {
                    start,
                    bump: at + size,
                    end,
                });
                Ok(at as *mut u8)
            }
        }
    }

    /// Make every page written since the last seal read+execute. The open
    /// run's unwritten whole pages stay writable for the next leaf.
    #[doc(hidden)]
    pub fn seal(&mut self) -> io::Result<()> {
        self.seal_with(protect_run)
    }

    /// One protection operation per pending run. The generic operation is
    /// the real mprotect in production and an injected failure in unit tests;
    /// no process-wide or thread-local failure state is introduced.
    #[inline]
    #[doc(hidden)]
    pub fn seal_with(&mut self, mut protect: impl FnMut(&Run) -> io::Result<()>) -> io::Result<()> {
        // A run has exactly one owner. Successful earlier runs are retired
        // immediately; a failed operation leaves its owner in place. No open
        // run is copied into the pending queue, including on retry/unwind.
        while let Some(run) = self.unsealed.front() {
            protect(run)?;
            let _ = self.unsealed.pop_front();
            self.arena.lock().stats.seals += 1;
        }
        if let Some(run) = &mut self.open
            && run.bump > run.start
        {
            protect(run)?;
            let sealed_end = page_ceil(run.bump);
            if sealed_end >= run.end {
                self.open = None;
            } else {
                run.start = sealed_end;
                run.bump = sealed_end;
            }
            self.arena.lock().stats.seals += 1;
        }
        Ok(())
    }
}

/// Seal only the written pages of one exclusively owned pending run.
#[inline]
fn protect_run(run: &Run) -> io::Result<()> {
    let sealed_end = page_ceil(run.bump);
    let len = sealed_end - run.start;
    let ptr = NonNull::new(run.start as *mut u8).expect("sealed run start non-null");
    let backend = OsVmBackend::new();
    // SAFETY: `[start, sealed_end)` 已按页提交且当前仅由本编译线程独占写入完毕；
    // 切换为 `ReadExecute` 并刷新指令缓存（Windows `FlushInstructionCache` / ARM64 icache）。
    unsafe {
        backend.protect(ptr, len, PageAccess::ReadExecute)?;
        backend.flush_icache(ptr, len);
    }
    Ok(())
}

impl JITMemoryProvider for ArenaHandle {
    fn allocate(&mut self, size: usize, align: u64, kind: JITMemoryKind) -> io::Result<*mut u8> {
        match kind {
            JITMemoryKind::Executable => {
                let align = usize::try_from(align).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "code alignment too large")
                })?;
                self.allocate_code(size, align.max(1))
            }
            JITMemoryKind::Writable | JITMemoryKind::ReadOnly => {
                self.other.allocate(size, align, kind)
            }
        }
    }

    unsafe fn free_memory(&mut self) {
        // Code pages are never returned (see the module docs); only the
        // data provider has anything of its own to free.
        // SAFETY: forwarded under the caller's contract.
        unsafe { self.other.free_memory() };
    }

    fn finalize(&mut self, branch_protection: BranchProtection) -> ModuleResult<()> {
        // The sealing mprotect is the arena's only fallible finalize step;
        // it fails like an allocation (address-space or mapping limits).
        self.seal().map_err(|err| ModuleError::Allocation { err })?;
        self.other.finalize(branch_protection)
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "code_arena/tests/retry_test.rs"]
mod retry_tests;
