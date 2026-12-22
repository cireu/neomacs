//! Retired collection-journal JIT shim stubs kept solely so `shim_names.rs`
//! AOT index tables remain aligned while zero JIT leaves import or call them.

/// Retired eager string-write recorder (never emitted after Phase 4C).
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn neovm_jit_string_collection_write(_bits: i64) {}

/// Retired GEN0 observation-gap refinement shim (never emitted after Phase 4C).
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn neovm_jit_unobserved_collection_owner(_owner_bits: i64) -> i8 {
    0
}
