//! 指令地址（PC）离线符号解析器：融合双层 JIT 动态代码区间表与 Windows `DbgHelp` PDB 解析。

use rustc_hash::FxHashMap;
use serde::Serialize;

/// 符号所属子系统分类，供 HTML 火焰图做语义配色与过滤。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolSubsystem {
    /// 双层 JIT 编译生成的 Elisp 函数机器码（Baseline / MIR / Opt / OSR）。
    Jit,
    /// `neovm-*` 求值器、字节码解释器与 Riptide/Tagged GC。
    VmGc,
    /// `neomacs-layout-engine` / `xdisp` 排版与字体材料化。
    Layout,
    /// `neomacs-renderer-wgpu` / `wgpu` / `naga` 渲染管线。
    Render,
    /// `neomacs-display-runtime` / `winit` 窗口事件循环与帧调度。
    Display,
    /// `neomacs` 顶层宿主胶水与基础库。
    App,
    /// 操作系统内核/Win32/图形驱动（D3D12/DXGI/Vulkan）或未知模块。
    System,
}

/// 解析后的单帧符号元数据。
#[derive(Debug, Clone, Serialize)]
pub struct ResolvedSymbol {
    pub name: String,
    pub location: String,
    pub subsystem: SymbolSubsystem,
}

/// 已注册的一段动态 JIT 机器码地址区间。
#[derive(Debug, Clone)]
pub struct JitCodeEntry {
    pub start: u64,
    pub end: u64,
    pub tier: String,
    pub label: String,
}

/// 根据函数全名与源文件路径判定所属子系统。
pub fn classify_symbol(name: &str, location: &str) -> SymbolSubsystem {
    if name.starts_with("[JIT") {
        return SymbolSubsystem::Jit;
    }
    let hay = format!("{name} {location}");
    if hay.contains("neomacs_layout_engine")
        || hay.contains("neomacs-layout-engine")
        || hay.contains("neomacs_font_materializer")
        || hay.contains("xdisp")
    {
        SymbolSubsystem::Layout
    } else if hay.contains("neomacs_renderer_wgpu")
        || hay.contains("neomacs-renderer-wgpu")
        || hay.contains("wgpu")
        || hay.contains("naga")
        || hay.contains("d3d12")
        || hay.contains("dxgi")
        || hay.contains("vulkan")
    {
        SymbolSubsystem::Render
    } else if hay.contains("neomacs_display_runtime")
        || hay.contains("neomacs-display-runtime")
        || hay.contains("neomacs_display_protocol")
        || hay.contains("winit")
    {
        SymbolSubsystem::Display
    } else if hay.contains("neovm_")
        || hay.contains("neovm-")
        || hay.contains("emacs_core")
        || hay.contains("cranelift")
    {
        SymbolSubsystem::VmGc
    } else if hay.contains("neomacs::") || hay.contains("crates\\neomacs\\") || hay.contains("crates/neomacs/") {
        SymbolSubsystem::App
    } else {
        SymbolSubsystem::System
    }
}

/// 解码 Rust Legacy (`_ZN...E` / `ZN...E`) 与精简 Rust v0 (`_R...` / `R...`) 符号名，
/// 并剥离尾部 `.llvm.<hash>` 与 `::h<16hex>` 哈希后缀。
pub fn demangle_rust_symbol(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(dot_llvm) = s.find(".llvm.") {
        s = &s[..dot_llvm];
    }

    // 1) Rust Legacy mangling: `_ZN...E` 或 `DbgHelp` 剥离前导下划线后的 `ZN...E`
    let legacy_body = s
        .strip_prefix("_ZN")
        .or_else(|| s.strip_prefix("ZN"));
    if let Some(body) = legacy_body
        && let Some(decoded) = decode_rust_legacy(body)
    {
        return decoded;
    }

    // 2) 常见 Rust v0 符号（提取可读标识符段，如 `RNvCs..._7___rustc12___rust_alloc`）
    let v0_body = s.strip_prefix("_R").or_else(|| {
        (s.starts_with("RN") || s.starts_with("RM") || s.starts_with("RI")).then_some(&s[1..])
    });
    if let Some(body) = v0_body
        && let Some(decoded) = decode_rust_v0_idents(body)
    {
        return decoded;
    }

    clean_legacy_hash(s)
}

fn clean_legacy_hash(trimmed: &str) -> String {
    if trimmed.len() > 19 {
        let split_at = trimmed.len() - 19;
        if trimmed.is_char_boundary(split_at) && trimmed[split_at..].starts_with("::h") {
            let hex_part = &trimmed[split_at + 3..];
            if hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
                return trimmed[..split_at].to_string();
            }
        }
    }
    trimmed.to_string()
}

fn unescape_rust_legacy_segment(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    let bytes = seg.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' {
            if let Some(end_rel) = seg[i + 1..].find('$') {
                let code = &seg[i + 1..i + 1 + end_rel];
                let repl = match code {
                    "SP" => "@",
                    "BP" => "*",
                    "RF" => "&",
                    "LT" => "<",
                    "GT" => ">",
                    "LP" => "(",
                    "RP" => ")",
                    "C" => ",",
                    "u20" => " ",
                    "u22" => "\"",
                    "u27" => "'",
                    "u2b" => "+",
                    "u3b" => ";",
                    "u5b" => "[",
                    "u5d" => "]",
                    "u7b" => "{",
                    "u7d" => "}",
                    "u7e" => "~",
                    _ => "",
                };
                if !repl.is_empty() {
                    out.push_str(repl);
                    i += end_rel + 2;
                    continue;
                }
            }
        }
        if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1] == b'.' {
            out.push_str("::");
            i += 2;
            continue;
        }
        let ch = seg[i..].chars().next().unwrap_or('?');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn decode_rust_legacy(mut rest: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    while !rest.is_empty() {
        if rest == "E" {
            break;
        }
        let digit_end = rest
            .bytes()
            .position(|b| !b.is_ascii_digit())
            .unwrap_or(rest.len());
        if digit_end == 0 {
            return None;
        }
        let len: usize = rest[..digit_end].parse().ok()?;
        let after_len = &rest[digit_end..];
        if len == 0 || len > after_len.len() || !after_len.is_char_boundary(len) {
            return None;
        }
        let seg = &after_len[..len];
        rest = &after_len[len..];
        // 丢弃末尾 17 字节 Rust 哈希段 `h<16 hex>`
        if rest == "E"
            && seg.len() == 17
            && seg.starts_with('h')
            && seg[1..].bytes().all(|b| b.is_ascii_hexdigit())
        {
            break;
        }
        let seg_clean = seg.strip_prefix("_$").map_or(seg, |_| &seg[1..]);
        parts.push(unescape_rust_legacy_segment(seg_clean));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("::"))
    }
}

fn decode_rust_v0_idents(body: &str) -> Option<String> {
    let bytes = body.as_bytes();
    let mut i = 0;
    let mut idents = Vec::new();
    while i < bytes.len() {
        // 跳过 RFC 2603 disambiguator `s<base62>_`
        if bytes[i] == b's' && i > 0 && matches!(bytes[i - 1], b'C' | b'N' | b'v' | b't' | b'c') {
            if let Some(rel) = body[i + 1..].find('_') {
                i += rel + 2;
                continue;
            }
        }
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(len) = body[start..i].parse::<usize>()
                && len > 0
            {
                // RFC 2603: 以 `_` 或数字开头的标识符前有一个不计入长度的分隔符 `_`。
                let mut seg_start = i;
                if seg_start < bytes.len() && bytes[seg_start] == b'_' {
                    seg_start += 1;
                }
                if seg_start + len <= bytes.len()
                    && body.is_char_boundary(seg_start)
                    && body.is_char_boundary(seg_start + len)
                {
                    let seg = &body[seg_start..seg_start + len];
                    if seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                        idents.push(seg.to_string());
                        i = seg_start + len;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    if idents.is_empty() {
        None
    } else {
        Some(idents.join("::"))
    }
}

/// 判断该符号是否属于底层内存分配器外壳帧（用于在内存分配火焰图中剥离，直指业务调用者）。
pub fn is_allocator_shell_symbol(name: &str) -> bool {
    name.contains("__rust_alloc")
        || name.contains("__rust_realloc")
        || name.contains("__rust_dealloc")
        || name.contains("neomacs_allocator::")
        || name.contains("on_alloc_sample_callback")
        || name.contains("on_alloc_growth")
        || name.starts_with("alloc::alloc::")
        || name.starts_with("__rdl_")
        || name.starts_with("mi_malloc")
        || name.starts_with("mi_realloc")
}

fn clean_symbol_name(raw: &str) -> String {
    demangle_rust_symbol(raw)
}

/// 截取精简文件名：`.../crates/neomacs-layout-engine/src/engine.rs` -> `neomacs-layout-engine/src/engine.rs:123`
fn short_source_location(file_path: &str, line: u32) -> String {
    if file_path.is_empty() {
        return String::new();
    }
    let norm = file_path.replace('\\', "/");
    let short = if let Some(idx) = norm.find("/crates/") {
        &norm[idx + 8..]
    } else if let Some(idx) = norm.rfind('/') {
        &norm[idx + 1..]
    } else {
        norm.as_str()
    };
    if line > 0 {
        format!("{short}:{line}")
    } else {
        short.to_string()
    }
}

fn lookup_jit_entry(sorted_jit: &[JitCodeEntry], pc: u64) -> Option<ResolvedSymbol> {
    let idx = sorted_jit.partition_point(|e| e.start <= pc);
    if idx == 0 {
        return None;
    }
    // 向前回看若干可能重叠/重新编译覆盖的区间，优先取最近匹配项。
    for cand in sorted_jit[..idx].iter().rev().take(8) {
        if pc >= cand.start && pc < cand.end {
            let clean_fn = cand
                .label
                .strip_prefix("lisp:")
                .unwrap_or(cand.label.as_str());
            return Some(ResolvedSymbol {
                name: format!("[JIT:{}] {clean_fn}", cand.tier),
                location: format!("jit@{:#x}+{}", cand.start, pc - cand.start),
                subsystem: SymbolSubsystem::Jit,
            });
        }
    }
    None
}

/// 批量解析一组唯一指令地址。
pub fn resolve_addresses(
    unique_pcs: &[u64],
    jit_entries: &[JitCodeEntry],
) -> FxHashMap<u64, ResolvedSymbol> {
    let mut sorted_jit = jit_entries.to_vec();
    sorted_jit.sort_by_key(|e| e.start);

    let mut map = FxHashMap::with_capacity_and_hasher(unique_pcs.len(), Default::default());
    let mut native_pcs = Vec::with_capacity(unique_pcs.len());

    for &pc in unique_pcs {
        if let Some(jit_sym) = lookup_jit_entry(&sorted_jit, pc) {
            map.insert(pc, jit_sym);
        } else {
            native_pcs.push(pc);
        }
    }

    resolve_native_batch(&native_pcs, &mut map);
    map
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn resolve_native_batch(pcs: &[u64], out: &mut FxHashMap<u64, ResolvedSymbol>) {
    use std::mem::size_of;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;
    use std::sync::Mutex;

    static DBGHELP_LOCK: Mutex<()> = Mutex::new(());

    const SYMOPT_UNDNAME: u32 = 0x0000_0002;
    const SYMOPT_DEFERRED_LOADS: u32 = 0x0000_0004;
    const SYMOPT_LOAD_LINES: u32 = 0x0000_0010;
    const MAX_SYM_NAME: usize = 512;

    #[repr(C)]
    struct SymbolInfoWHeader {
        size_of_struct: u32,
        type_index: u32,
        reserved: [u64; 2],
        index: u32,
        size: u32,
        mod_base: u64,
        flags: u32,
        value: u64,
        address: u64,
        register: u32,
        scope: u32,
        tag: u32,
        name_len: u32,
        max_name_len: u32,
        name: [u16; MAX_SYM_NAME],
    }

    const _: () = assert!(std::mem::offset_of!(SymbolInfoWHeader, name) == 84);
    const _: () = assert!(size_of::<SymbolInfoWHeader>() - MAX_SYM_NAME * 2 == 88);

    #[repr(C)]
    struct ImageHlpLineW64 {
        size_of_struct: u32,
        key: usize,
        line_number: u32,
        file_name: *const u16,
        address: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> usize;
    }

    #[link(name = "dbghelp")]
    unsafe extern "system" {
        fn SymSetOptions(sym_options: u32) -> u32;
        fn SymInitializeW(process: usize, user_search_path: *const u16, invade_process: i32)
        -> i32;
        fn SymCleanup(process: usize) -> i32;
        fn SymFromAddrW(
            process: usize,
            address: u64,
            displacement: *mut u64,
            symbol: *mut SymbolInfoWHeader,
        ) -> i32;
        fn SymGetLineFromAddrW64(
            process: usize,
            addr: u64,
            displacement: *mut u32,
            line: *mut ImageHlpLineW64,
        ) -> i32;
    }

    /// # Safety
    ///
    /// `ptr` 必须为 `DbgHelp` 返回的以 NUL 结尾的有效 UTF-16 字符串指针。
    unsafe fn utf16_ptr_to_string(ptr: *const u16) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        while len < 1024 {
            // SAFETY: 在最大长度上限内扫描 NUL 终止符。
            if unsafe { *ptr.add(len) } == 0 {
                break;
            }
            len += 1;
        }
        // SAFETY: `[ptr .. ptr + len]` 为有效 UTF-16 切片。
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        String::from_utf16_lossy(slice)
    }

    if pcs.is_empty() {
        return;
    }

    let _guard = DBGHELP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let search_path_w: Option<Vec<u16>> = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|dir| dir.as_os_str().encode_wide().chain(Some(0)).collect()));

    // SAFETY: `DBGHELP_LOCK` 串行保护单线程 `DbgHelp` 初始化、查询与清理生命周期。
    unsafe {
        let proc_h = GetCurrentProcess();
        let _ = SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
        let search_ptr = search_path_w
            .as_ref()
            .map_or(ptr::null(), |v| v.as_ptr());
        let inited = SymInitializeW(proc_h, search_ptr, 1) != 0;

        for &pc in pcs {
            if !inited {
                out.insert(
                    pc,
                    ResolvedSymbol {
                        name: format!("0x{pc:x}"),
                        location: String::new(),
                        subsystem: SymbolSubsystem::System,
                    },
                );
                continue;
            }

            let mut sym = SymbolInfoWHeader {
                // `SizeOfStruct` 按微软契约不包含末尾可变长 `Name` 数组，固定为 `88` 字节。
                size_of_struct: (size_of::<SymbolInfoWHeader>() - MAX_SYM_NAME * 2) as u32,
                type_index: 0,
                reserved: [0; 2],
                index: 0,
                size: 0,
                mod_base: 0,
                flags: 0,
                value: 0,
                address: 0,
                register: 0,
                scope: 0,
                tag: 0,
                name_len: 0,
                max_name_len: MAX_SYM_NAME as u32,
                name: [0u16; MAX_SYM_NAME],
            };
            let mut disp = 0u64;
            let name = if SymFromAddrW(proc_h, pc, &mut disp, &mut sym) != 0 && sym.name_len > 0 {
                let nlen = (sym.name_len as usize).min(MAX_SYM_NAME - 1);
                clean_symbol_name(&String::from_utf16_lossy(&sym.name[..nlen]))
            } else {
                format!("0x{pc:x}")
            };

            let mut line_info = ImageHlpLineW64 {
                size_of_struct: size_of::<ImageHlpLineW64>() as u32,
                key: 0,
                line_number: 0,
                file_name: ptr::null(),
                address: 0,
            };
            let mut line_disp = 0u32;
            let location =
                if SymGetLineFromAddrW64(proc_h, pc, &mut line_disp, &mut line_info) != 0 {
                    let file_str = utf16_ptr_to_string(line_info.file_name);
                    short_source_location(&file_str, line_info.line_number)
                } else if sym.mod_base != 0 {
                    format!("mod@{:#x}", sym.mod_base)
                } else {
                    String::new()
                };

            let subsystem = classify_symbol(&name, &location);
            out.insert(
                pc,
                ResolvedSymbol {
                    name,
                    location,
                    subsystem,
                },
            );
        }

        if inited {
            let _ = SymCleanup(proc_h);
        }
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn resolve_native_batch(pcs: &[u64], out: &mut FxHashMap<u64, ResolvedSymbol>) {
    for &pc in pcs {
        out.insert(
            pc,
            ResolvedSymbol {
                name: format!("0x{pc:x}"),
                location: String::new(),
                subsystem: SymbolSubsystem::System,
            },
        );
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demangles_rust_legacy_and_v0_symbols() {
        assert_eq!(
            demangle_rust_symbol(
                "ZN10neovm_eval10emacs_core8bytecode2vm2Vm8op_point17hbc8d9a31ac236ee2E"
            ),
            "neovm_eval::emacs_core::bytecode::vm::Vm::op_point"
        );
        assert_eq!(
            demangle_rust_symbol(
                "ZN11neovm_value6intern15NameAtomStorage4push17he8cce12474603448E.llvm.17735059133366736397"
            ),
            "neovm_value::intern::NameAtomStorage::push"
        );
        let v0 = demangle_rust_symbol("RNvCs4SDFJOLwvtW_7___rustc12___rust_alloc");
        assert_eq!(v0, "__rustc::__rust_alloc");
        assert!(is_allocator_shell_symbol(&v0));
    }
}
