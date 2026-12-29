//! Core integration suites in one test binary.
//!
//! Each former per-file binary linked neovm-core and Cranelift again.
//! nextest runs every test in its own process, so one binary is equivalent
//! at run time. Tests that need a custom harness or a process-wide global
//! allocator stay separate targets in Cargo.toml.

mod common;

#[path = "pentry_inventory_generator.rs"]
mod pentry_inventory_generator;

#[path = "dump_environment.rs"]
mod dump_environment;

#[path = "compat_all.rs"]
mod compat_all;

#[path = "fringe_standard_indicators.rs"]
mod fringe_standard_indicators;

#[path = "gdm_casing.rs"]
mod gdm_casing;

#[path = "gdm_columns.rs"]
mod gdm_columns;

#[path = "gdm_region.rs"]
mod gdm_region;

#[path = "gdm_widths.rs"]
mod gdm_widths;

#[path = "pixel_measurement.rs"]
mod pixel_measurement;

#[path = "qsbr_f6_blocking_waits.rs"]
mod qsbr_f6_blocking_waits;

#[path = "coding_safety.rs"]
mod coding_safety;

#[path = "coding_detection.rs"]
mod coding_detection;

#[path = "font_coverage.rs"]
mod font_coverage;

#[path = "thread_soak.rs"]
mod thread_soak;

// Fast-track regression for the eval-split self-recursion in
// EditHost::sync_window_positions: a buffer edit must refresh the window
// position caches instead of overflowing the stack.
#[path = "sync_window_positions_regression.rs"]
mod sync_window_positions_regression;

// Warn-delta P2 oracle: minibuffer exit restores the previous mini-window
// buffer/start/point under the GNU redisplay-hooks policy (GNU minibuf.c
// minibuffer_unwind / read_minibuf_unwind).
#[path = "warn_delta_minibuffer_restore.rs"]
mod warn_delta_minibuffer_restore;

// Warn-delta P2 row 4 oracles: file-user-uid / file-group-gid are GNU Lisp
// functions (simple.el:4826/:4838), not subrs.
#[path = "warn_delta_identity.rs"]
mod warn_delta_identity;

// Phase C3 / Stage D3：后台增量物化视图跨线程唤醒主循环与 CML 优先级抢占端到端验证。
#[path = "incremental_wait_loop.rs"]
mod incremental_wait_loop;
