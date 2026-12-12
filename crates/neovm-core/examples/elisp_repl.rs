//! 基于 `neovm-core` 的纯无头 Elisp 交互式 REPL。
//!
//! 特点：
//! - 完全不依赖 GUI / wgpu / Info 文档；
//! - 默认通过 `load_boot::create_bootstrap_evaluator_cached()` 自动加载完整 GNU Emacs 31.1
//!   Elisp 标准库并复用 pdump 缓存（首次自动引导，后续毫秒秒启），也支持 `--bare` 裸原语模式；
//! - 内置完整 `neovm-core` 求值器、字节码 VM 与 Speculative JIT；
//! - 支持多行 S-表达式自动配平、`:load`、`:bc`、`:time`、`:bench`、`:jit` 等调试命令；
//! - 支持命令行 `--load <file>` 与 `--eval <expr>` 非交互运行。
//!
//! 运行方式（在仓库根目录执行）：
//! ```text
//! cargo run -p neovm-core --profile release-fast --no-default-features --features jit --example elisp_repl
//! ```

use neovm_core::emacs_core::eval::Context;
use neovm_core::emacs_core::eval_hook_installers;
use neovm_core::emacs_core::load_boot;
use neovm_core::emacs_core::print::{format_eval_result_with_eval, print_value_with_eval};
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// 启动镜像模式。
enum BootMode {
    /// 默认：走 `create_bootstrap_evaluator_cached()`（带完整标准库与自动 pdump 缓存）。
    CachedBootstrap,
    /// 裸内核：仅 Rust 内置原语，不加载 `lisp/loadup.el`。
    Bare,
    /// 从显式指定的 `.pdmp` 镜像恢复。
    DumpFile(PathBuf),
}

/// 命令行启动参数。
struct CliArgs {
    boot: BootMode,
    /// 启动时依次加载的 `.el` 文件。
    loads: Vec<String>,
    /// 命令行直接求值的表达式（提供后若未显式 `--repl` 则求值完毕退出）。
    evals: Vec<String>,
    /// 是否强制进入交互式 REPL。
    force_repl: bool,
    /// 启动时是否开启词法作用域（`lexical-binding`）。
    lexical: bool,
}

fn parse_cli() -> Result<CliArgs, String> {
    let mut cli = CliArgs {
        boot: BootMode::CachedBootstrap,
        loads: Vec::new(),
        evals: Vec::new(),
        force_repl: false,
        lexical: true,
    };
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_cli_usage();
                std::process::exit(0);
            }
            "--bare" => cli.boot = BootMode::Bare,
            "--dump" => {
                let path = args
                    .next()
                    .ok_or_else(|| "参数 `--dump` 缺少 .pdmp 文件路径".to_string())?;
                cli.boot = BootMode::DumpFile(PathBuf::from(path));
            }
            "-l" | "--load" => {
                let path = args
                    .next()
                    .ok_or_else(|| format!("参数 `{arg}` 缺少文件路径"))?;
                cli.loads.push(path);
            }
            "-e" | "--eval" => {
                let expr = args
                    .next()
                    .ok_or_else(|| format!("参数 `{arg}` 缺少 Elisp 表达式"))?;
                cli.evals.push(expr);
            }
            "--repl" => cli.force_repl = true,
            "--dynamic" => cli.lexical = false,
            "--lexical" => cli.lexical = true,
            other => {
                return Err(format!("未知参数: `{other}`（使用 `--help` 查看说明）"));
            }
        }
    }
    Ok(cli)
}

fn print_cli_usage() {
    println!(
        "\
neomacs Elisp REPL（纯无头 neovm-core + Speculative JIT）

用法:
  elisp_repl [选项]

选项:
  --bare              仅启动裸 Rust 内置原语（不加载 loadup.el，瞬启）
  --dump <PDMP>       从指定 .pdmp 便携转储文件启动
  -l, --load <FILE>   启动时加载指定 .el 文件（可重复）
  -e, --eval <EXPR>   求值指定 Elisp 表达式（可重复；默认求值完即退出）
  --repl              配合 --eval 使用，求值后继续进入交互模式
  --lexical           默认开启 lexical-binding（默认）
  --dynamic           默认关闭 lexical-binding（动态作用域）
  -h, --help          显示本帮助信息

环境变量示例:
  NEOVM_JIT=0                 关闭 JIT（纯解释器基线）
  NEOVM_JIT_TIER2=on          开启 Tier-2 升级通道
  NEOVM_JIT_INLINE2=all       开启具名/闭包/HOF 内联前端
  NEOVM_JIT_COMPILE_STATS=1   退出时打印 JIT 编译统计"
    );
}

fn print_repl_help() {
    println!(
        "\
REPL 内置命令:
  :help, :h              显示本帮助
  :quit, :q              退出 REPL
  :clear                 清空当前未闭合的多行输入缓冲
  :load <path>           调用 Elisp `(load ...)` 加载文件
  :bc <fn-sym>           按需加载 bytecomp 并字节编译指定函数（触发字节码 VM / JIT）
  :time <expr>           求值表达式并打印耗时
  :bench <N> <expr>      循环执行 N 次并输出总耗时与单次平均耗时
  :lexical [on|off]      查看或切换顶层 lexical-binding
  :jit                   查看当前进程生效的 NEOVM_* 环境变量"
    );
}

/// 探测仓库 `lisp/` 根目录（优先 `CARGO_WORKSPACE_DIR`，兜底当前目录与上级目录）。
fn discover_lisp_root() -> Option<PathBuf> {
    if let Ok(ws) = env::var("CARGO_WORKSPACE_DIR") {
        let p = PathBuf::from(ws).join("lisp");
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors().take(4) {
            let p = ancestor.join("lisp");
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    None
}

/// 将字符串转义为 Elisp 字符串字面量内容。
fn escape_elisp_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(ch),
        }
    }
    out
}

fn path_to_elisp_str(p: &Path) -> String {
    let normalized = p.to_string_lossy().replace('\\', "/");
    escape_elisp_string(&normalized)
}

/// 按启动模式构建求值器并设置基础 `load-path` 与 `lexical-binding`。
fn build_evaluator(cli: &CliArgs) -> Result<(Context, &'static str, Duration), String> {
    let t0 = Instant::now();
    let (mut eval, label) = match &cli.boot {
        BootMode::CachedBootstrap => {
            let ctx = load_boot::create_bootstrap_evaluator_cached()
                .map_err(|e| format!("引导标准库失败: {e}"))?;
            (ctx, "bootstrap-cached")
        }
        BootMode::Bare => {
            let mut ctx = eval_hook_installers::new_context();
            if let Some(root) = discover_lisp_root() {
                let subdirs = [
                    root.clone(),
                    root.join("emacs-lisp"),
                    root.join("progmodes"),
                    root.join("international"),
                ];
                for dir in subdirs.iter().rev() {
                    if dir.is_dir() {
                        let form = format!(
                            "(setq load-path (cons \"{}\" load-path))",
                            path_to_elisp_str(dir)
                        );
                        let _ = ctx.eval_str(&form);
                    }
                }
            }
            (ctx, "bare")
        }
        BootMode::DumpFile(path) => {
            let ctx = load_boot::load_from_dump(path)
                .map_err(|e| format!("加载 pdump `{}` 失败: {e}", path.display()))?;
            (ctx, "pdump")
        }
    };
    set_lexical_binding(&mut eval, cli.lexical);
    Ok((eval, label, t0.elapsed()))
}

fn set_lexical_binding(eval: &mut Context, on: bool) {
    // 同步 Rust 求值器内部标志与 Lisp 符号 `lexical-binding`，确保闭包与 byte-compile 生效
    eval.set_lexical_binding(on);
    let val = if on { "t" } else { "nil" };
    let _ = eval.eval_str(&format!("(setq lexical-binding {val})"));
}

fn get_lexical_binding(eval: &mut Context) -> bool {
    eval.lexical_binding()
}

/// 判断一段可能跨多行的 Elisp 输入是否已经语法闭合。
fn check_sexp_complete(src: &str) -> Result<bool, &'static str> {
    let mut paren_depth: i32 = 0;
    let mut bracket_depth: i32 = 0;
    let mut in_string = false;
    let mut in_comment = false;

    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if in_comment {
            if c == '\n' {
                in_comment = false;
            }
            i += 1;
            continue;
        }
        if in_string {
            if c == '\\' {
                i += 2;
                continue;
            }
            if c == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        match c {
            ';' => in_comment = true,
            '"' => in_string = true,
            // 处理 Elisp 字符字面量（如 `?\(`、`?\"`、`?(`）避免干扰括号配平
            '?' => {
                if i + 1 < chars.len() {
                    if chars[i + 1] == '\\' && i + 2 < chars.len() {
                        i += 3;
                        continue;
                    }
                    if !chars[i + 1].is_whitespace() {
                        i += 2;
                        continue;
                    }
                }
            }
            '(' => paren_depth += 1,
            ')' => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    return Err("发现多余的 `)`");
                }
            }
            '[' => bracket_depth += 1,
            ']' => {
                bracket_depth -= 1;
                if bracket_depth < 0 {
                    return Err("发现多余的 `]`");
                }
            }
            _ => {}
        }
        i += 1;
    }

    Ok(!in_string && paren_depth == 0 && bracket_depth == 0)
}

fn format_duration(d: Duration) -> String {
    let us = d.as_micros();
    if us < 1_000 {
        format!("{us} µs")
    } else if us < 1_000_000 {
        format!("{:.3} ms", d.as_secs_f64() * 1_000.0)
    } else {
        format!("{:.3} s", d.as_secs_f64())
    }
}

fn print_jit_env() {
    let mut vars: Vec<(String, String)> = env::vars()
        .filter(|(k, _)| k.starts_with("NEOVM_"))
        .collect();
    vars.sort_by(|a, b| a.0.cmp(&b.0));
    if vars.is_empty() {
        println!("当前未设置 NEOVM_* 环境变量（默认开启 Tier-1 Cranelift JIT + lists48-osr）。");
    } else {
        println!("当前生效的 NEOVM_* 环境变量:");
        for (k, v) in vars {
            println!("  {k}={v}");
        }
    }
}

/// 执行单次求值并打印结果（可选显示耗时）。
fn eval_and_print(eval: &mut Context, code: &str, show_time: bool) -> bool {
    let t0 = Instant::now();
    let res = eval.eval_str(code);
    let dt = t0.elapsed();
    match res {
        Ok(val) => {
            let printed = print_value_with_eval(eval, &val);
            if show_time {
                println!("=> {printed}  [{}]", format_duration(dt));
            } else {
                println!("=> {printed}");
            }
            true
        }
        Err(_) => {
            let formatted = format_eval_result_with_eval(eval, &res);
            if show_time {
                eprintln!("!! {formatted}  [{}]", format_duration(dt));
            } else {
                eprintln!("!! {formatted}");
            }
            false
        }
    }
}

/// 处理以 `:` 开头的 REPL 元命令。返回 `true` 表示继续循环，`false` 表示退出。
fn handle_meta_command(eval: &mut Context, line: &str) -> bool {
    let trimmed = line.trim();
    let (cmd, rest) = match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    };

    match cmd {
        ":quit" | ":q" | ":exit" => return false,
        ":help" | ":h" => print_repl_help(),
        ":jit" => print_jit_env(),
        ":lexical" => match rest {
            "" => println!(
                "lexical-binding = {}",
                if get_lexical_binding(eval) { "t" } else { "nil" }
            ),
            "on" | "t" | "1" | "true" => {
                set_lexical_binding(eval, true);
                println!("lexical-binding = t");
            }
            "off" | "nil" | "0" | "false" => {
                set_lexical_binding(eval, false);
                println!("lexical-binding = nil");
            }
            other => eprintln!("用法: :lexical [on|off]（收到 `{other}`）"),
        },
        ":load" => {
            if rest.is_empty() {
                eprintln!("用法: :load <path-or-library>");
            } else {
                let normalized = rest.trim_matches('"').replace('\\', "/");
                let form = format!("(load \"{}\")", escape_elisp_string(&normalized));
                eval_and_print(eval, &form, true);
            }
        }
        ":bc" => {
            let sym = rest.trim_start_matches('\'');
            if sym.is_empty() {
                eprintln!("用法: :bc <函数符号名>");
            } else {
                let form = format!("(progn (require 'bytecomp) (byte-compile '{sym}))");
                eval_and_print(eval, &form, true);
            }
        }
        ":time" => {
            if rest.is_empty() {
                eprintln!("用法: :time <expr>");
            } else {
                eval_and_print(eval, rest, true);
            }
        }
        ":bench" => {
            let Some((n_str, expr)) = rest.split_once(char::is_whitespace) else {
                eprintln!("用法: :bench <次数> <expr>");
                return true;
            };
            let expr = expr.trim();
            let Ok(n) = n_str.parse::<u64>() else {
                eprintln!("无效的循环次数: `{n_str}`");
                return true;
            };
            if n == 0 || expr.is_empty() {
                eprintln!("用法: :bench <正整数次数> <expr>");
                return true;
            }
            let wrapped = format!(
                "(let ((__neovm_bench_i 0) (__neovm_bench_last nil)) \
                   (while (< __neovm_bench_i {n}) \
                     (setq __neovm_bench_last (progn {expr})) \
                     (setq __neovm_bench_i (1+ __neovm_bench_i))) \
                   __neovm_bench_last)"
            );
            let t0 = Instant::now();
            let res = eval.eval_str(&wrapped);
            let dt = t0.elapsed();
            match res {
                Ok(val) => {
                    let per_iter_ns = dt.as_secs_f64() * 1e9 / (n as f64);
                    let printed = print_value_with_eval(eval, &val);
                    println!(
                        "=> {printed}\n   [bench: {n} 次 | 总计 {} | 单次 {:.1} ns]",
                        format_duration(dt),
                        per_iter_ns
                    );
                }
                Err(_) => {
                    eprintln!("!! {}", format_eval_result_with_eval(eval, &res));
                }
            }
        }
        other => {
            eprintln!("未知命令 `{other}`，输入 `:help` 查看可用命令。");
        }
    }
    true
}

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("错误: {msg}");
            std::process::exit(2);
        }
    };

    let (mut eval, boot_label, boot_dt) = match build_evaluator(&cli) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("初始化失败: {err}");
            std::process::exit(1);
        }
    };

    // 1. 依次执行启动 --load
    for path in &cli.loads {
        let normalized = path.replace('\\', "/");
        let form = format!("(load \"{}\")", escape_elisp_string(&normalized));
        if !eval_and_print(&mut eval, &form, false) {
            std::process::exit(1);
        }
    }

    // 2. 依次执行启动 --eval
    if !cli.evals.is_empty() {
        let mut all_ok = true;
        for expr in &cli.evals {
            if !eval_and_print(&mut eval, expr, false) {
                all_ok = false;
            }
        }
        if !cli.force_repl {
            std::process::exit(if all_ok { 0 } else { 1 });
        }
    }

    // 3. 进入交互式 REPL 循环
    println!(
        "neomacs Elisp REPL (neovm-core {} | mode={boot_label} [{}] | lexical-binding={} | 输入 :help 查看帮助)",
        neovm_core::GNU_EMACS_VERSION,
        format_duration(boot_dt),
        if cli.lexical { "t" } else { "nil" }
    );

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = io::stdout();
    let mut buffer = String::new();
    let mut line = String::new();

    loop {
        let prompt = if buffer.is_empty() { "elisp> " } else { "  ...> " };
        let _ = stdout.write_all(prompt.as_bytes());
        let _ = stdout.flush();

        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                if !buffer.trim().is_empty() {
                    println!();
                    eval_and_print(&mut eval, &buffer, false);
                } else {
                    println!();
                }
                break;
            }
            Ok(_) => {}
            Err(err) => {
                eprintln!("读取标准输入失败: {err}");
                break;
            }
        }

        let trimmed = line.trim();
        if trimmed == ":clear" {
            buffer.clear();
            println!("(已清空多行输入缓冲)");
            continue;
        }
        if buffer.is_empty() {
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with(':') {
                if !handle_meta_command(&mut eval, trimmed) {
                    break;
                }
                continue;
            }
        }

        buffer.push_str(&line);
        match check_sexp_complete(&buffer) {
            Ok(true) => {
                eval_and_print(&mut eval, &buffer, false);
                buffer.clear();
            }
            Ok(false) => {}
            Err(msg) => {
                eprintln!("!! 语法错误: {msg}");
                buffer.clear();
            }
        }
    }
}
