//! 跨平台低扰动线程栈采样器与 OS 进程/线程 CPU、物理内存指标采集。
//!
//! Windows x64 下采用 `kernel32` 原生 `.pdata` (`RtlLookupFunctionEntry` + `RtlVirtualUnwind`)
//! 结合 Cranelift/JIT 帧指针链（通过 `ReadProcessMemory` 安全读取，杜绝非法指针崩溃）实现微秒级
//! 跨线程栈展开，并通过 `GetThreadTimes` 精确区分 On-CPU 活跃执行与 Off-CPU 等待阻塞。

/// 单次调用栈最大采集深度。
pub const MAX_STACK_DEPTH: usize = 48;

/// 进程级 OS 资源快照。
#[derive(Debug, Clone, Copy, Default)]
pub struct OsProcessMetrics {
    /// 进程累计 CPU 时间（用户态 + 内核态，微秒）。
    pub cpu_time_us: u64,
    /// 进程物理内存常驻集（Windows WorkingSetSize / Linux VmRSS，字节）。
    pub rss_bytes: u64,
    /// 进程私有提交内存（Windows PrivateUsage / Linux VmSize，字节）。
    pub commit_bytes: u64,
}

/// 被采样目标线程的不透明平台句柄封装。
pub struct SampledThreadHandle {
    pub tid: u32,
    #[cfg(all(windows, target_arch = "x86_64"))]
    raw_handle: usize,
}

#[cfg(all(windows, target_arch = "x86_64"))]
impl Drop for SampledThreadHandle {
    fn drop(&mut self) {
        if self.raw_handle != 0 {
            // SAFETY: `raw_handle` 由 `DuplicateHandle` 复制所得，归当前对象独占。
            unsafe {
                let _ = win64::CloseHandle(self.raw_handle);
            }
        }
    }
}

/// 单次线程采样结果（栈帧顺序为从外层 root 到内层 leaf）。
pub struct ThreadStackCapture {
    pub on_cpu: bool,
    pub thread_cpu_time_us: u64,
    /// 从调用根（outermost）到当前执行点（innermost leaf）的指令地址列表。
    pub frames_root_to_leaf: Vec<u64>,
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod win64 {
    use std::ffi::c_void;
    use std::mem::{offset_of, size_of};
    use std::ptr;

    use super::{MAX_STACK_DEPTH, OsProcessMetrics, SampledThreadHandle, ThreadStackCapture};

    pub(super) type Handle = usize;

    const THREAD_SUSPEND_RESUME: u32 = 0x0002;
    const THREAD_GET_CONTEXT: u32 = 0x0008;
    const THREAD_QUERY_INFORMATION: u32 = 0x0040;

    const CONTEXT_AMD64: u32 = 0x0010_0000;
    const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x0001;
    const CONTEXT_INTEGER: u32 = CONTEXT_AMD64 | 0x0002;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low_date_time: u32,
        high_date_time: u32,
    }

    impl FileTime {
        #[inline]
        fn to_100ns(self) -> u64 {
            ((self.high_date_time as u64) << 32) | (self.low_date_time as u64)
        }
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    /// Windows x64 `CONTEXT` 结构（严格 16 字节对齐，共 1232 字节）。
    #[repr(C, align(16))]
    struct Win64Context {
        p1_home: u64,
        p2_home: u64,
        p3_home: u64,
        p4_home: u64,
        p5_home: u64,
        p6_home: u64,
        context_flags: u32,
        mx_csr: u32,
        seg_cs: u16,
        seg_ds: u16,
        seg_es: u16,
        seg_fs: u16,
        seg_gs: u16,
        seg_ss: u16,
        eflags: u32,
        dr0: u64,
        dr1: u64,
        dr2: u64,
        dr3: u64,
        dr6: u64,
        dr7: u64,
        rax: u64,
        rcx: u64,
        rdx: u64,
        rbx: u64,
        rsp: u64,
        rbp: u64,
        rsi: u64,
        rdi: u64,
        r8: u64,
        r9: u64,
        r10: u64,
        r11: u64,
        r12: u64,
        r13: u64,
        r14: u64,
        r15: u64,
        rip: u64,
        flt_save_and_tail: [u8; 0x4D0 - 0x100],
    }

    const _: () = assert!(size_of::<Win64Context>() == 0x4D0);
    const _: () = assert!(offset_of!(Win64Context, context_flags) == 0x30);
    const _: () = assert!(offset_of!(Win64Context, rsp) == 0x98);
    const _: () = assert!(offset_of!(Win64Context, rbp) == 0xA0);
    const _: () = assert!(offset_of!(Win64Context, rip) == 0xF8);

    impl Win64Context {
        fn zeroed_for_unwind() -> Self {
            Self {
                p1_home: 0,
                p2_home: 0,
                p3_home: 0,
                p4_home: 0,
                p5_home: 0,
                p6_home: 0,
                context_flags: CONTEXT_CONTROL | CONTEXT_INTEGER,
                mx_csr: 0,
                seg_cs: 0,
                seg_ds: 0,
                seg_es: 0,
                seg_fs: 0,
                seg_gs: 0,
                seg_ss: 0,
                eflags: 0,
                dr0: 0,
                dr1: 0,
                dr2: 0,
                dr3: 0,
                dr6: 0,
                dr7: 0,
                rax: 0,
                rcx: 0,
                rdx: 0,
                rbx: 0,
                rsp: 0,
                rbp: 0,
                rsi: 0,
                rdi: 0,
                r8: 0,
                r9: 0,
                r10: 0,
                r11: 0,
                r12: 0,
                r13: 0,
                r14: 0,
                r15: 0,
                rip: 0,
                flt_save_and_tail: [0u8; 0x4D0 - 0x100],
            }
        }
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn GetCurrentThread() -> Handle;
        pub(super) fn GetCurrentThreadId() -> u32;
        fn DuplicateHandle(
            source_process: Handle,
            source_handle: Handle,
            target_process: Handle,
            target_handle: *mut Handle,
            desired_access: u32,
            inherit_handle: i32,
            options: u32,
        ) -> i32;
        pub(super) fn CloseHandle(object: Handle) -> i32;
        fn SuspendThread(thread: Handle) -> u32;
        fn ResumeThread(thread: Handle) -> u32;
        fn GetThreadContext(thread: Handle, context: *mut Win64Context) -> i32;
        fn GetProcessTimes(
            process: Handle,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetThreadTimes(
            thread: Handle,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn K32GetProcessMemoryInfo(
            process: Handle,
            counters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
        fn ReadProcessMemory(
            process: Handle,
            base_address: *const c_void,
            buffer: *mut c_void,
            size: usize,
            number_of_bytes_read: *mut usize,
        ) -> i32;
        fn RtlCaptureStackBackTrace(
            frames_to_skip: u32,
            frames_to_capture: u32,
            back_trace: *mut *mut c_void,
            back_trace_hash: *mut u32,
        ) -> u16;
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut c_void,
        ) -> *mut c_void;
        fn RtlVirtualUnwind(
            handler_type: u32,
            image_base: u64,
            control_pc: u64,
            function_entry: *mut c_void,
            context_record: *mut Win64Context,
            handler_data: *mut *mut c_void,
            establisher_frame: *mut u64,
            context_pointers: *mut c_void,
        ) -> *mut c_void;
    }

    struct ResumeGuard(Handle);
    impl Drop for ResumeGuard {
        fn drop(&mut self) {
            // SAFETY: 与成功的 `SuspendThread` 一一配对恢复目标线程。
            unsafe {
                let _ = ResumeThread(self.0);
            }
        }
    }

    /// # Safety
    ///
    /// `process` 必须为有效当前进程伪句柄，通过内核 `ReadProcessMemory` 探测目标虚拟地址，
    /// 即使 `addr` 非法也仅返回 `None`，不会触发用户态访问违例。
    #[inline]
    unsafe fn safe_read_u64_pair(process: Handle, addr: u64) -> Option<(u64, u64)> {
        if addr < 0x10000 || (addr & 0x7) != 0 {
            return None;
        }
        let mut buf = [0u64; 2];
        let mut read = 0usize;
        let ok = unsafe {
            ReadProcessMemory(
                process,
                addr as usize as *const c_void,
                buf.as_mut_ptr().cast::<c_void>(),
                size_of::<[u64; 2]>(),
                &mut read,
            )
        };
        if ok != 0 && read == size_of::<[u64; 2]>() {
            Some((buf[0], buf[1]))
        } else {
            None
        }
    }

    /// # Safety
    ///
    /// 同 [`safe_read_u64_pair`]，安全读取单个 64 位返回地址。
    #[inline]
    unsafe fn safe_read_u64(process: Handle, addr: u64) -> Option<u64> {
        if addr < 0x10000 || (addr & 0x7) != 0 {
            return None;
        }
        let mut val = 0u64;
        let mut read = 0usize;
        let ok = unsafe {
            ReadProcessMemory(
                process,
                addr as usize as *const c_void,
                (&raw mut val).cast::<c_void>(),
                size_of::<u64>(),
                &mut read,
            )
        };
        if ok != 0 && read == size_of::<u64>() {
            Some(val)
        } else {
            None
        }
    }

    pub(super) fn query_thread_cpu_us(handle: Handle) -> u64 {
        let mut creation = FileTime::default();
        let mut exit = FileTime::default();
        let mut kernel = FileTime::default();
        let mut user = FileTime::default();
        // SAFETY: 传入有效线程句柄及栈上初始化的 `FileTime` 指针。
        let ok = unsafe { GetThreadTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) };
        if ok != 0 {
            (kernel.to_100ns().saturating_add(user.to_100ns())) / 10
        } else {
            0
        }
    }

    pub(super) fn capture_current_thread_handle() -> Option<SampledThreadHandle> {
        // SAFETY: 获取当前线程 ID 与伪句柄并复制到当前进程。
        unsafe {
            let tid = GetCurrentThreadId();
            let proc_h = GetCurrentProcess();
            let cur_t = GetCurrentThread();
            let mut dup: Handle = 0;
            let access = THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION;
            let ok = DuplicateHandle(proc_h, cur_t, proc_h, &mut dup, access, 0, 0);
            if ok != 0 && dup != 0 {
                Some(SampledThreadHandle {
                    tid,
                    raw_handle: dup,
                })
            } else {
                None
            }
        }
    }

    pub(super) fn sample_thread(
        target: &SampledThreadHandle,
        last_cpu_us: u64,
    ) -> Option<ThreadStackCapture> {
        // SAFETY: 采样线程不能挂起自身。
        let self_tid = unsafe { GetCurrentThreadId() };
        if target.tid == self_tid || target.raw_handle == 0 {
            return None;
        }

        let cpu_us = query_thread_cpu_us(target.raw_handle);
        let on_cpu = cpu_us > last_cpu_us;

        let mut raw_pcs = [0u64; MAX_STACK_DEPTH];
        let mut depth = 0usize;

        // SAFETY: 挂起期间仅做栈上纯寄存器与页表安全的 `.pdata` / RBP 展开，不分配堆内存、不加锁。
        unsafe {
            let suspend_res = SuspendThread(target.raw_handle);
            if suspend_res == u32::MAX {
                return None;
            }
            let _resume = ResumeGuard(target.raw_handle);

            let mut ctx = Win64Context::zeroed_for_unwind();
            if GetThreadContext(target.raw_handle, &mut ctx) == 0 {
                return None;
            }

            let proc_h = GetCurrentProcess();
            while depth < MAX_STACK_DEPTH {
                let rip = ctx.rip;
                if rip < 0x10000 {
                    break;
                }
                raw_pcs[depth] = if depth == 0 { rip } else { rip.saturating_sub(1) };
                depth += 1;

                let prev_rsp = ctx.rsp;
                let mut image_base = 0u64;
                let fn_entry = RtlLookupFunctionEntry(rip, &mut image_base, ptr::null_mut());

                if !fn_entry.is_null() {
                    let mut handler_data: *mut c_void = ptr::null_mut();
                    let mut establisher_frame = 0u64;
                    let _ = RtlVirtualUnwind(
                        0,
                        image_base,
                        rip,
                        fn_entry,
                        &mut ctx,
                        &mut handler_data,
                        &mut establisher_frame,
                        ptr::null_mut(),
                    );
                    if ctx.rip < 0x10000 || (ctx.rip == rip && ctx.rsp == prev_rsp) {
                        break;
                    }
                } else {
                    // 未命中 PE `.pdata`：优先走 Cranelift/JIT 标准 `[rbp, ret_addr]` 帧指针链。
                    if let Some((next_rbp, ret_rip)) = safe_read_u64_pair(proc_h, ctx.rbp)
                        && ret_rip >= 0x10000
                        && next_rbp > ctx.rbp
                        && next_rbp.saturating_sub(ctx.rbp) < (16 * 1024 * 1024)
                    {
                        ctx.rsp = ctx.rbp.wrapping_add(16);
                        ctx.rbp = next_rbp;
                        ctx.rip = ret_rip;
                        continue;
                    }
                    // 若刚停在无序言叶子首指令，尝试读取 `[rsp]` 处的直接返回地址。
                    if depth == 1
                        && let Some(ret_rip) = safe_read_u64(proc_h, ctx.rsp)
                        && ret_rip >= 0x10000
                    {
                        let mut probe_base = 0u64;
                        if !RtlLookupFunctionEntry(ret_rip, &mut probe_base, ptr::null_mut())
                            .is_null()
                        {
                            ctx.rsp = ctx.rsp.wrapping_add(8);
                            ctx.rip = ret_rip;
                            continue;
                        }
                    }
                    break;
                }
            }
        }

        if depth == 0 {
            return None;
        }
        // `raw_pcs[0..depth]` 为 leaf -> root，反转为 root -> leaf 便于直接构建火焰图。
        let mut frames = Vec::with_capacity(depth);
        for i in (0..depth).rev() {
            frames.push(raw_pcs[i]);
        }
        Some(ThreadStackCapture {
            on_cpu,
            thread_cpu_time_us: cpu_us,
            frames_root_to_leaf: frames,
        })
    }

    pub(super) fn capture_current_backtrace_root_to_leaf(max_frames: usize) -> Vec<u64> {
        let cap = max_frames.min(MAX_STACK_DEPTH);
        let mut ptrs: [*mut c_void; MAX_STACK_DEPTH] = [ptr::null_mut(); MAX_STACK_DEPTH];
        // SAFETY: 传入栈上有效指针缓冲区，跳过当前函数与外层钩子 2 帧。
        let count = unsafe {
            RtlCaptureStackBackTrace(2, cap as u32, ptrs.as_mut_ptr(), ptr::null_mut()) as usize
        };
        let mut out = Vec::with_capacity(count);
        for i in (0..count).rev() {
            let addr = ptrs[i] as usize as u64;
            if addr >= 0x10000 {
                out.push(addr.saturating_sub(1));
            }
        }
        out
    }

    pub(super) fn read_os_process_metrics() -> OsProcessMetrics {
        // SAFETY: 查询当前进程 CPU 时间与内存工作集信息。
        unsafe {
            let proc_h = GetCurrentProcess();
            let mut creation = FileTime::default();
            let mut exit = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            let cpu_time_us =
                if GetProcessTimes(proc_h, &mut creation, &mut exit, &mut kernel, &mut user) != 0 {
                    (kernel.to_100ns().saturating_add(user.to_100ns())) / 10
                } else {
                    0
                };

            let mut mem = ProcessMemoryCountersEx {
                cb: size_of::<ProcessMemoryCountersEx>() as u32,
                ..ProcessMemoryCountersEx::default()
            };
            let (rss_bytes, commit_bytes) = if K32GetProcessMemoryInfo(
                proc_h,
                &mut mem,
                size_of::<ProcessMemoryCountersEx>() as u32,
            ) != 0
            {
                (mem.working_set_size as u64, mem.private_usage as u64)
            } else {
                (0, 0)
            };

            OsProcessMetrics {
                cpu_time_us,
                rss_bytes,
                commit_bytes,
            }
        }
    }
}

/// 获取当前 OS 线程 ID。
#[inline]
pub fn current_tid() -> u32 {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        // SAFETY: Win32 标准无副作用调用。
        unsafe { win64::GetCurrentThreadId() }
    }
    #[cfg(unix)]
    {
        // SAFETY: POSIX `pthread_self` 始终安全。
        (unsafe { libc::pthread_self() as usize }) as u32
    }
    #[cfg(not(any(all(windows, target_arch = "x86_64"), unix)))]
    {
        0
    }
}

/// 复制当前线程的采样句柄供后台采样线程使用。
pub fn capture_current_thread_handle() -> Option<SampledThreadHandle> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::capture_current_thread_handle()
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        Some(SampledThreadHandle { tid: current_tid() })
    }
}

/// 查询目标线程累计消耗的内核+用户 CPU 微秒数。
pub fn query_thread_cpu_us(target: &SampledThreadHandle) -> u64 {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::query_thread_cpu_us(target.raw_handle)
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = target;
        0
    }
}

/// 对目标工作线程执行一次低扰动调用栈采样。
pub fn sample_thread_stack(
    target: &SampledThreadHandle,
    last_cpu_us: u64,
) -> Option<ThreadStackCapture> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::sample_thread(target, last_cpu_us)
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = (target, last_cpu_us);
        None
    }
}

/// 在当前线程原地抓取调用栈（root -> leaf），用于内存分配抽样归因。
pub fn capture_current_backtrace(max_frames: usize) -> Vec<u64> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::capture_current_backtrace_root_to_leaf(max_frames)
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = max_frames;
        Vec::new()
    }
}

/// 读取当前进程级 CPU 累计微秒数与物理内存 RSS / Commit 占用。
pub fn read_os_process_metrics() -> OsProcessMetrics {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::read_os_process_metrics()
    }
    #[cfg(target_os = "linux")]
    {
        let mut cpu_time_us = 0u64;
        // SAFETY: `getrusage(RUSAGE_SELF)` 为标准只读系统调用。
        unsafe {
            let mut usage: libc::rusage = std::mem::zeroed();
            if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
                let u = (usage.ru_utime.tv_sec as u64)
                    .saturating_mul(1_000_000)
                    .saturating_add(usage.ru_utime.tv_usec as u64);
                let s = (usage.ru_stime.tv_sec as u64)
                    .saturating_mul(1_000_000)
                    .saturating_add(usage.ru_stime.tv_usec as u64);
                cpu_time_us = u.saturating_add(s);
            }
        }
        let mut rss_bytes = 0u64;
        let mut commit_bytes = 0u64;
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            let mut parts = statm.split_whitespace();
            let vm_pages = parts
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let rss_pages = parts
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            // SAFETY: `sysconf(_SC_PAGESIZE)` 标准只读查询。
            let page_size = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).max(4096) as u64;
            commit_bytes = vm_pages.saturating_mul(page_size);
            rss_bytes = rss_pages.saturating_mul(page_size);
        }
        OsProcessMetrics {
            cpu_time_us,
            rss_bytes,
            commit_bytes,
        }
    }
    #[cfg(not(any(all(windows, target_arch = "x86_64"), target_os = "linux")))]
    {
        OsProcessMetrics::default()
    }
}
