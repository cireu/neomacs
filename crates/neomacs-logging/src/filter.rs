//! 日志过滤器构建、预设展开、旧环境变量过渡映射与运行期热更新（`reload`）。

use std::sync::OnceLock;

use parking_lot::Mutex;
use tracing_subscriber::EnvFilter;

use crate::targets::{
    CURSOR_GEOMETRY, LEGACY_ENV_MAPPINGS, LegacyEnvMapping, lookup_preset,
};

/// `Cargo.lock` 中所有 Cranelift crate 列表（连字符转为模块路径下划线）。
///
/// Cranelift 在 INFO/DEBUG 下会对每个编译的 Lisp 函数输出整段 CLIF IR（#865，大配置启动约 1MB 噪音）。
/// 除非用户显式点名某个 `cranelift_*` target，否则统一压低至 `WARN`。
pub(crate) const CRANELIFT_CRATES: &[&str] = &[
    "cranelift_assembler_x64",
    "cranelift_assembler_x64_meta",
    "cranelift_bforest",
    "cranelift_bitset",
    "cranelift_codegen",
    "cranelift_codegen_meta",
    "cranelift_codegen_shared",
    "cranelift_control",
    "cranelift_entity",
    "cranelift_frontend",
    "cranelift_isle",
    "cranelift_jit",
    "cranelift_module",
    "cranelift_native",
    "cranelift_object",
    "cranelift_srcgen",
];

/// `fontdb` 会对系统里每个无法解析的位图字体输出一条 WARN（#883），默认压低至 ERROR。
pub(crate) const FONTDB_CRATES: &[&str] = &["fontdb"];

/// `neomacs::render::frame` 在慢机/CI 软件渲染下可能偶发超 16ms 帧；除非用户显式点名
/// `neomacs::render::frame` / `neomacs::render` / `neomacs` 或通过 `@frame` / `NEOMACS_SLOW_FRAME_MS` 开启，
/// 否则默认压低至 ERROR，保证默认零噪音且热路径 `is_enabled()` 短路为零开销。
const RENDER_FRAME_PREFIXES: &[&str] = &["neomacs::render::frame", "neomacs::render", "neomacs"];

type ReloadFn = Box<dyn Fn(&EnvFilter) -> Result<(), String> + Send + Sync>;

static RELOAD_HANDLES: OnceLock<Mutex<Vec<ReloadFn>>> = OnceLock::new();
static CURRENT_FILTER_SPEC: OnceLock<Mutex<String>> = OnceLock::new();

fn reload_handles() -> &'static Mutex<Vec<ReloadFn>> {
    RELOAD_HANDLES.get_or_init(|| Mutex::new(Vec::new()))
}

fn current_filter_slot() -> &'static Mutex<String> {
    CURRENT_FILTER_SPEC.get_or_init(|| Mutex::new("warn,fontdb=error".to_string()))
}

/// 注册一个可热更新的 filter 回调（由 `init_inner` 在装配每个输出层时调用）。
pub(crate) fn register_reload_handle(f: ReloadFn) {
    reload_handles().lock().push(f);
}

/// 记录当前生效的过滤器指令串。
pub(crate) fn set_current_filter_spec(spec: String) {
    *current_filter_slot().lock() = spec;
}

/// 读取当前生效的过滤器指令串（供诊断控制面 `/logs/filter` 展示）。
pub fn current_filter_spec() -> String {
    current_filter_slot().lock().clone()
}

/// 判断指令串 `spec` 是否显式配置了 `crates` 中的任意一个目标（含 `-target` 静默写法）。
pub(crate) fn spec_names_any(spec: &str, crates: &[&str]) -> bool {
    spec.split(',').any(|directive| {
        let target = directive
            .split('=')
            .next()
            .unwrap_or("")
            .trim()
            .trim_start_matches('-')
            .replace('-', "_");
        crates.iter().any(|crate_name| {
            target == *crate_name || target.starts_with(&format!("{crate_name}::"))
        })
    })
}

/// 判断用户配置中是否已显式指定某个精确 target（或其前缀、或 `-target`）。
fn spec_names_target(spec: &str, target_name: &str) -> bool {
    let target_norm = target_name.replace('-', "_");
    spec.split(',').any(|directive| {
        let raw = directive
            .split('=')
            .next()
            .unwrap_or("")
            .trim()
            .trim_start_matches('-')
            .replace('-', "_");
        raw == target_norm
    })
}

/// 展开指令串中的 `@preset` 预设别名（例如 `info,@gc` -> `info,warn,neovm::gc=debug`）。
///
/// 当第一个 token 就是 `@preset` 时直接展开其完整指令；当 `@preset` 出现在用户自定义级别之后
/// （如 `info,@gc`）时，仅附加预设中的定向 target 指令，避免预设前导 `warn` 覆盖用户的全局级别。
pub fn expand_presets(raw: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut has_global_level = false;

    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(expanded) = lookup_preset(trimmed) {
            for sub in expanded.split(',') {
                let s = sub.trim();
                if s.is_empty() {
                    continue;
                }
                let is_bare_level = !s.contains('=') && !s.starts_with('-');
                if is_bare_level && has_global_level {
                    continue;
                }
                if is_bare_level {
                    has_global_level = true;
                }
                parts.push(s.to_string());
            }
        } else {
            if !trimmed.contains('=') && !trimmed.starts_with('-') {
                has_global_level = true;
            }
            parts.push(trimmed.to_string());
        }
    }

    parts.join(",")
}

/// 读取进程环境中的主日志配置：`NEOMACS_LOG` 优先于 `RUST_LOG`。
pub(crate) fn read_primary_log_env() -> Option<String> {
    std::env::var("NEOMACS_LOG")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("RUST_LOG")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
}

/// 从当前进程环境变量收集命中的过渡期旧调试开关指令。
pub(crate) fn collect_legacy_env_directives() -> Vec<&'static str> {
    collect_legacy_directives_from(LEGACY_ENV_MAPPINGS, |name| std::env::var(name).ok())
}

pub(crate) fn collect_legacy_directives_from<F>(
    mappings: &[LegacyEnvMapping],
    mut get_env: F,
) -> Vec<&'static str>
where
    F: FnMut(&str) -> Option<String>,
{
    let mut out = Vec::new();
    for m in mappings {
        if let Some(val) = get_env(m.env_var)
            && m.rule.matches(&val)
        {
            out.push(m.directive);
        }
    }
    out
}

/// 构建最终的 `EnvFilter` 规范串（不含进程外部 legacy 环境变量，便于确定性单测）。
///
/// 规则保持与原 `neovm-value::logging::env_filter_spec` 100% 一致：
/// - 展开 `@preset`；
/// - 未配置时默认 `warn`；
/// - 未显式点名 Cranelift 时，若存在用户配置则将所有 Cranelift crate 钉在 `warn`；
/// - 未显式点名 `fontdb` 时，一律将 `fontdb` 钉在 `error`。
pub fn env_filter_spec(user_spec: Option<&str>) -> String {
    env_filter_spec_with_legacy(user_spec, &[])
}

/// 在 [`env_filter_spec`] 基础上附加过渡期 legacy 指令（用户显式写明的 target 不会被覆盖）。
pub(crate) fn env_filter_spec_with_legacy(
    user_spec: Option<&str>,
    legacy_directives: &[&str],
) -> String {
    let expanded = user_spec.map(expand_presets);
    let effective_user = expanded.as_deref().filter(|s| !s.is_empty());

    let mut out = effective_user.unwrap_or("warn").to_string();

    for &directive in legacy_directives {
        let target_name = directive.split('=').next().unwrap_or("").trim();
        if !effective_user.is_some_and(|spec| spec_names_target(spec, target_name))
            && !spec_names_target(&out, target_name)
        {
            out.push(',');
            out.push_str(directive);
        }
    }

    if let Some(spec) = effective_user
        && !spec_names_any(spec, CRANELIFT_CRATES)
    {
        for crate_name in CRANELIFT_CRATES {
            out.push(',');
            out.push_str(crate_name);
            out.push_str("=warn");
        }
    }
    if !effective_user.is_some_and(|spec| spec_names_any(spec, FONTDB_CRATES)) {
        for crate_name in FONTDB_CRATES {
            out.push(',');
            out.push_str(crate_name);
            out.push_str("=error");
        }
    }
    out
}

/// 从当前进程环境变量构造默认 `EnvFilter` 及规范串。
pub(crate) fn build_initial_env_filter() -> (EnvFilter, String) {
    let primary = read_primary_log_env();
    let legacy = collect_legacy_env_directives();
    let spec = append_default_frame_pin(env_filter_spec_with_legacy(primary.as_deref(), &legacy));
    match EnvFilter::try_new(&spec) {
        Ok(filter) => (filter, spec),
        Err(_) => (
            EnvFilter::new("warn,fontdb=error,neomacs::render::frame=error"),
            "warn,fontdb=error,neomacs::render::frame=error".to_string(),
        ),
    }
}

/// 若规范串中未显式启用 `neomacs::render::frame`（及其父级前缀），默认钉死在 `error`。
fn append_default_frame_pin(mut spec: String) -> String {
    if !spec_names_any(&spec, RENDER_FRAME_PREFIXES) {
        spec.push(',');
        spec.push_str(crate::targets::RENDER_FRAME);
        spec.push_str("=error");
    }
    spec
}

/// 判断指令串是否显式为 `neomacs::cursor_geometry` 开启了 DEBUG/TRACE（或全局 debug/trace）。
pub(crate) fn spec_enables_cursor_geometry(spec: &str) -> bool {
    let expanded = expand_presets(spec);
    expanded.split(',').any(|raw| {
        let tok = raw.trim();
        if tok.eq_ignore_ascii_case("debug") || tok.eq_ignore_ascii_case("trace") {
            return true;
        }
        if let Some((target, level)) = tok.split_once('=') {
            let target = target.trim();
            (target == CURSOR_GEOMETRY || target == "neomacs")
                && (level.trim().eq_ignore_ascii_case("debug")
                    || level.trim().eq_ignore_ascii_case("trace"))
        } else {
            false
        }
    })
}

/// 运行期动态热更新全进程所有输出层的日志过滤规则。
///
/// 支持标准 `EnvFilter` 语法及 `@preset` 别名（例如 `"@frame"`、`"warn,neovm::gc=debug"`、
/// `"@quiet"`）。成功后立即重建 `tracing` callsite interest cache，热路径即刻生效。
pub fn reload_filter(raw_spec: &str) -> Result<String, String> {
    let trimmed = raw_spec.trim();
    if trimmed.is_empty() {
        return Err("日志过滤规则不能为空".to_string());
    }
    let normalized = append_default_frame_pin(env_filter_spec(Some(trimmed)));
    let parsed = EnvFilter::try_new(&normalized)
        .map_err(|err| format!("无效的日志过滤规则 `{trimmed}` (展开后 `{normalized}`): {err}"))?;

    let handles = reload_handles().lock();
    for handle in handles.iter() {
        handle(&parsed)?;
    }
    drop(handles);

    set_current_filter_spec(normalized.clone());
    if spec_enables_cursor_geometry(&normalized) {
        let _ = crate::ring::set_cursor_geometry_capture(true);
    }
    tracing::callsite::rebuild_interest_cache();
    tracing::info!(
        target: crate::targets::LOGGING,
        spec = %normalized,
        "日志过滤器已热更新"
    );
    Ok(normalized)
}
