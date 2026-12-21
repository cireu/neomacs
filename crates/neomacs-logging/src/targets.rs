//! Neomacs 中心化日志 Target 注册表、预设别名与过渡期旧环境变量映射。
//!
//! 对标 JVM Unified Logging（JEP 158）设计思路：
//! - 全仓所有诊断日志必须挂在集中注册的层级 target 下，禁止新增特设 `*_DEBUG` / `*_TRACE` 环境变量；
//! - `EnvFilter` 原生支持前缀匹配（例如 `neomacs::render=debug` 覆盖所有渲染子 target）；
//! - 常用排查组合收敛为 `@preset` 预设别名（例如 `NEOMACS_LOG=@frame`、`NEOMACS_LOG=@gc`）；
//! - 历史遗留环境变量统一集中在 [`LEGACY_ENV_MAPPINGS`] 中完成过渡映射，热路径模块不再直接读 `env::var`。

use serde::Serialize;

// ============================================================================
// 1. 中心化 Target 常量定义
// ============================================================================

/// 渲染帧全链路分段耗时（Layout / Prepare / Render / Present）。
pub const RENDER_FRAME: &str = "neomacs::render::frame";
/// 渲染线程启动与窗口后端选择（Wayland / X11 / Windows）。
pub const RENDER_BOOTSTRAP: &str = "neomacs::render::bootstrap";
/// 渲染字形图集与纹理上传诊断。
pub const RENDER_ATLAS: &str = "neomacs::render::atlas";
/// 帧字形树转储（替代 `NEOMACS_DUMP_FRAME_GLYPHS` 文本输出）。
pub const RENDER_GLYPHS: &str = "neomacs::render::glyphs";
/// 光标几何遥测（保持历史字符串字面量，供 `neomacs-dump-display-state` 与 GUI 测试消费）。
pub const CURSOR_GEOMETRY: &str = "neomacs::cursor_geometry";
/// Frame 几何尺寸与缩放追踪。
pub const FRAME_GEOMETRY: &str = "neomacs::frame::geometry";
/// 异步 xdisp 镜像布局遥测。
pub const LAYOUT_ASYNC: &str = "neomacs::layout::async_xdisp";
/// TTY 字形/脏区转储。
pub const TTY_GLYPHS: &str = "neomacs::tty::glyphs";

/// VM 启动阶段与初始状态追踪。
pub const VM_STARTUP: &str = "neomacs::vm::startup";
/// Lisp 引导加载（`loadup.el`）步骤追踪。
pub const VM_BOOTSTRAP: &str = "neomacs::vm::bootstrap";
/// 字节码异常与非法指令诊断。
pub const VM_BYTECODE: &str = "neomacs::vm::bytecode";
/// Quit / 输入通道断开诊断。
pub const VM_QUIT: &str = "neomacs::vm::quit";
/// 求值核心事件。
pub const VM_EVAL: &str = "neomacs::vm::eval";
/// 宏展开性能追踪。
pub const VM_MACRO_PERF: &str = "neomacs::vm::macro_perf";
/// `characterp` 收到 `nil` 的类型检查堆栈追踪。
pub const VM_CHAR_CHECK: &str = "neomacs::vm::char_check";
/// 宿主同步协议追踪。
pub const VM_HOST_SYNC: &str = "neomacs::vm::host_sync";

/// 垃圾回收主 target（保持历史字面量 `"neovm::gc"` 以兼容 `NEOVM_GC_TRACE` 解析器）。
pub const GC: &str = "neovm::gc";
/// 增量 GC 标记窗口与清扫切片明细。
pub const GC_INCREMENTAL: &str = "neovm::gc::incremental";
/// GC 停顿时长记录。
pub const GC_PAUSE: &str = "neovm::gc::pause";
/// Riptide 并发 GC 调度器周期统计。
pub const GC_RIPTIDE: &str = "neovm::gc::riptide";

/// JIT OSR（On-Stack Replacement）准入与迁移诊断。
pub const JIT_OSR: &str = "neovm::jit::osr";
/// Tier-2 MiniJIT 编译统计与拒绝原因。
pub const JIT_MINI: &str = "neovm::jit::mini";
/// JIT 编译与降级事件。
pub const JIT_COMPILE: &str = "neovm::jit::compile";
/// JIT 去优化事件。
pub const JIT_DEOPT: &str = "neovm::jit::deopt";

/// 本地诊断 HTTP 服务控制面日志。
pub const DIAGNOSTICS: &str = "neomacs::diagnostics";
/// 日志基础设施自身状态变更。
pub const LOGGING: &str = "neomacs::logging";

/// 注册的 Target 元数据条目（供 `/logs/filter` 控制面自描述展示）。
#[derive(Debug, Clone, Copy, Serialize)]
pub struct TargetDescriptor {
    pub target: &'static str,
    pub category: &'static str,
    pub description: &'static str,
}

/// 全仓已注册的核心日志 Target 清单。
pub const REGISTERED_TARGETS: &[TargetDescriptor] = &[
    TargetDescriptor {
        target: RENDER_FRAME,
        category: "render",
        description: "帧级全链路分段耗时（WARN=慢帧，DEBUG=逐帧汇总，TRACE=全子阶段明细）",
    },
    TargetDescriptor {
        target: RENDER_BOOTSTRAP,
        category: "render",
        description: "渲染线程初始化与显示后端回退",
    },
    TargetDescriptor {
        target: RENDER_ATLAS,
        category: "render",
        description: "字形图集光栅化与上传",
    },
    TargetDescriptor {
        target: RENDER_GLYPHS,
        category: "render",
        description: "帧字形内容转储",
    },
    TargetDescriptor {
        target: CURSOR_GEOMETRY,
        category: "render",
        description: "光标几何遥测（兼容 neomacs-dump-display-state 内存捕获）",
    },
    TargetDescriptor {
        target: FRAME_GEOMETRY,
        category: "render",
        description: "Frame 尺寸与缩放事件追踪",
    },
    TargetDescriptor {
        target: LAYOUT_ASYNC,
        category: "layout",
        description: "异步 xdisp 镜像提交与复用统计",
    },
    TargetDescriptor {
        target: TTY_GLYPHS,
        category: "tty",
        description: "TTY 脏区与字形转储",
    },
    TargetDescriptor {
        target: VM_STARTUP,
        category: "vm",
        description: "启动阶段与初始窗口/缓冲状态",
    },
    TargetDescriptor {
        target: VM_BOOTSTRAP,
        category: "vm",
        description: "引导加载步骤追踪",
    },
    TargetDescriptor {
        target: VM_BYTECODE,
        category: "vm",
        description: "非法字节码与指令窗口转储",
    },
    TargetDescriptor {
        target: VM_QUIT,
        category: "vm",
        description: "输入通道断开与退出信号追踪",
    },
    TargetDescriptor {
        target: VM_EVAL,
        category: "vm",
        description: "Elisp 求值核心事件",
    },
    TargetDescriptor {
        target: VM_MACRO_PERF,
        category: "vm",
        description: "宏展开性能追踪",
    },
    TargetDescriptor {
        target: VM_CHAR_CHECK,
        category: "vm",
        description: "characterp 收到 nil 时的调用栈诊断",
    },
    TargetDescriptor {
        target: VM_HOST_SYNC,
        category: "vm",
        description: "宿主同步通道诊断",
    },
    TargetDescriptor {
        target: GC,
        category: "gc",
        description: "垃圾回收周期主事件",
    },
    TargetDescriptor {
        target: GC_INCREMENTAL,
        category: "gc",
        description: "增量 GC 标记窗口与清扫切片明细",
    },
    TargetDescriptor {
        target: GC_PAUSE,
        category: "gc",
        description: "GC 停顿时间记录",
    },
    TargetDescriptor {
        target: GC_RIPTIDE,
        category: "gc",
        description: "Riptide 并发 GC 调度器统计",
    },
    TargetDescriptor {
        target: JIT_OSR,
        category: "jit",
        description: "JIT OSR 准入、拒绝与迁移结果",
    },
    TargetDescriptor {
        target: JIT_MINI,
        category: "jit",
        description: "MiniJIT 编译命中与拒绝原因汇总",
    },
    TargetDescriptor {
        target: JIT_COMPILE,
        category: "jit",
        description: "JIT 编译管线事件",
    },
    TargetDescriptor {
        target: JIT_DEOPT,
        category: "jit",
        description: "JIT 去优化事件",
    },
    TargetDescriptor {
        target: DIAGNOSTICS,
        category: "infra",
        description: "本地诊断服务与控制面事件",
    },
    TargetDescriptor {
        target: LOGGING,
        category: "infra",
        description: "日志过滤器热更新与写盘状态",
    },
];

// ============================================================================
// 2. `@preset` 预设别名定义
// ============================================================================

/// 预设别名条目（可在 `NEOMACS_LOG` 或 `/logs/filter` 中使用，例如 `@frame`、`info,@gc`）。
#[derive(Debug, Clone, Copy, Serialize)]
pub struct PresetDescriptor {
    pub name: &'static str,
    pub directives: &'static str,
    pub description: &'static str,
}

/// 常用排障预设组合。
pub const PRESETS: &[PresetDescriptor] = &[
    PresetDescriptor {
        name: "@quiet",
        directives: "warn",
        description: "默认静默模式（仅输出警告与错误）",
    },
    PresetDescriptor {
        name: "@frame",
        directives: "warn,neomacs::render::frame=debug",
        description: "记录慢帧与每帧汇总耗时",
    },
    PresetDescriptor {
        name: "@frame-detail",
        directives: "warn,neomacs::render::frame=trace",
        description: "记录每帧全链路子阶段微秒级明细",
    },
    PresetDescriptor {
        name: "@render",
        directives: "warn,neomacs::render=debug,neomacs::layout=debug,neomacs::frame=debug",
        description: "渲染、布局与窗口几何综合调试",
    },
    PresetDescriptor {
        name: "@gc",
        directives: "warn,neovm::gc=debug",
        description: "全量 GC 周期、增量切片、停顿与 Riptide 调度日志",
    },
    PresetDescriptor {
        name: "@jit",
        directives: "warn,neovm::jit=debug",
        description: "JIT OSR、MiniJIT、编译与去优化日志",
    },
    PresetDescriptor {
        name: "@startup",
        directives: "warn,neomacs::vm::startup=debug,neomacs::vm::bootstrap=debug,neomacs::render::bootstrap=info",
        description: "启动、引导加载与渲染后端初始化追踪",
    },
    PresetDescriptor {
        name: "@all-debug",
        directives: "warn,neomacs=debug,neovm=debug",
        description: "开启全部 Neomacs / NeoVM 内部调试日志（仍抑制第三方库噪音）",
    },
];

/// 按名称查找预设别名对应的 `EnvFilter` 指令串。
pub fn lookup_preset(token: &str) -> Option<&'static str> {
    let trimmed = token.trim();
    PRESETS
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(trimmed))
        .map(|p| p.directives)
}

// ============================================================================
// 3. 过渡期旧环境变量集中兼容映射
// ============================================================================

/// 旧环境变量的触发判定规则。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyMatchRule {
    /// 环境变量非空即触发（常见如 `=1` 或任意值）。
    NonEmpty,
    /// 严格等于 `"1"` / `"true"` / `"on"` / `"yes"`。
    Truthy,
    /// 能解析为有效无符号整数（如 `NEOMACS_SLOW_FRAME_MS=16`）。
    UnsignedInt,
    /// 包含逗号分隔的指定关键词（如 `NEOMACS_RENDER_DEBUG=log,hud` 中的 `log`）。
    ContainsToken(&'static str),
}

/// 单个旧调试环境变量到新 `tracing` target 指令的过渡映射。
#[derive(Debug, Clone, Copy)]
pub struct LegacyEnvMapping {
    pub env_var: &'static str,
    pub rule: LegacyMatchRule,
    pub directive: &'static str,
}

/// 全仓集中维护的过渡期旧调试环境变量映射表。
///
/// 这样既能保证历史压测/排障脚本平滑兼容，又彻底消灭各子模块热路径里重复调用 `env::var` 的坏味道。
pub const LEGACY_ENV_MAPPINGS: &[LegacyEnvMapping] = &[
    LegacyEnvMapping {
        env_var: "NEOMACS_OSR_DEBUG",
        rule: LegacyMatchRule::NonEmpty,
        directive: "neovm::jit::osr=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOVM_RIPTIDE_TRACE",
        rule: LegacyMatchRule::Truthy,
        directive: "neovm::gc::riptide=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOVM_TRACE_CHARACTERP_NIL",
        rule: LegacyMatchRule::Truthy,
        directive: "neomacs::vm::char_check=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOVM_DEBUG_QUIT",
        rule: LegacyMatchRule::NonEmpty,
        directive: "neomacs::vm::quit=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOMACS_TRACE_STARTUP_STATE",
        rule: LegacyMatchRule::Truthy,
        directive: "neomacs::vm::startup=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOVM_TRACE_BOOTSTRAP_STEPS",
        rule: LegacyMatchRule::NonEmpty,
        directive: "neomacs::vm::bootstrap=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOMACS_TRACE_INVALID_BYTECODE",
        rule: LegacyMatchRule::NonEmpty,
        directive: "neomacs::vm::bytecode=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOVM_GC_PAUSE_LOG",
        rule: LegacyMatchRule::NonEmpty,
        directive: "neovm::gc::pause=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOMACS_TRACE_FRAME_GEOMETRY",
        rule: LegacyMatchRule::Truthy,
        directive: "neomacs::frame::geometry=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOMACS_ASYNC_XDISP",
        rule: LegacyMatchRule::Truthy,
        directive: "neomacs::layout::async_xdisp=debug",
    },
    LegacyEnvMapping {
        env_var: "NEOMACS_SLOW_FRAME_MS",
        rule: LegacyMatchRule::UnsignedInt,
        directive: "neomacs::render::frame=info",
    },
    LegacyEnvMapping {
        env_var: "NEOMACS_RENDER_DEBUG",
        rule: LegacyMatchRule::ContainsToken("log"),
        directive: "neomacs::render::frame=trace",
    },
    LegacyEnvMapping {
        env_var: "NEOVM_MINI_JIT_STATS",
        rule: LegacyMatchRule::Truthy,
        directive: "neovm::jit::mini=info",
    },
];

impl LegacyMatchRule {
    pub fn matches(self, raw: &str) -> bool {
        let trimmed = raw.trim();
        match self {
            Self::NonEmpty => !trimmed.is_empty(),
            Self::Truthy => matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            ),
            Self::UnsignedInt => trimmed.parse::<u64>().is_ok(),
            Self::ContainsToken(expected) => trimmed.split([',', ';', ' ']).any(|part| {
                let tok = part.trim();
                tok.eq_ignore_ascii_case(expected)
                    || tok.eq_ignore_ascii_case("all")
                    || tok
                        .split_once('=')
                        .is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case("min_ms"))
            }),
        }
    }
}
