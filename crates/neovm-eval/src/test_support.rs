//! Test-support surface for callers ABOVE this crate.
//!
//! `authority` is the TA2 fence (peer rulings 06:0xZ, S-1/S-2, 07:3xZ
//! Variant B and 10:1xZ Option B'): the items in it are V1 constructors and
//! fixture entry points that stay unwidened at their original paths, and the
//! core `test_support_authority_fence_test` TA2 scan restricts every
//! reference to `crates/neovm-core/core_tests/**` (a fully test-gated `src`
//! file may name a LOWER crate's fence, B2). Nothing here may be called from
//! product code or from another crate's ungated `src/`.

/// Hosted execution-fixture helpers (SHAPE (B), LEAD 10:4xZ): the
/// Context-free execution home adapter, built only from value primitives.
pub mod execution_fixtures;

/// C5 JIT attribution probe: the pub(crate) original behind the authority
/// fence. Eval's own tests call this directly; display (a higher crate) calls
/// the signed fence.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn c5_function_epoch_probe() -> Option<fn() -> u64> {
    #[cfg(feature = "jit")]
    {
        Some(c5_jit_epoch_total)
    }
    #[cfg(not(feature = "jit"))]
    {
        None
    }
}

#[cfg(all(any(test, feature = "test-support"), feature = "jit"))]
fn c5_jit_epoch_total() -> u64 {
    0
}


/// TA2 authority fence.
pub mod authority {
    /// FENCE (#77u both-config rows): force the single-point production
    /// admission switch OFF for the duration of `body`, so a re-homed test can
    /// assert the Baton-fallback arm of the primitive whose admitted arm it
    /// covers. Delegates only to the crate-private seam; the compiled constant
    /// stays the sole production switch.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn with_parallel_admission_disabled_for_test<R>(body: impl FnOnce() -> R) -> R {
        crate::emacs_core::threads::with_parallel_admission_disabled_for_test(body)
    }
    /// FENCE (#77u both-config rows): the ON direction of the same seam, so a
    /// re-homed row that must exercise the admitted arm keeps meaning if the
    /// compiled constant is ever flipped back.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn with_parallel_admission_enabled_for_test<R>(body: impl FnOnce() -> R) -> R {
        crate::emacs_core::threads::with_parallel_admission_enabled_for_test(body)
    }
    // PEER5726: private leaf contracts execute with core canonical factories.
    #[cfg(all(feature = "test-support", feature = "vm-profile"))]
    pub fn run_buffer_local_value_leaf_matches_the_builtin_on_every_variable_shape_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::builtins::leaves::run_buffer_local_value_leaf_matches_the_builtin_on_every_variable_shape_fixture(make_context);
    }

    #[cfg(feature = "test-support")]
    pub fn run_every_bcall_leaf_is_attached_to_its_registered_subr_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::subr::leaf::run_every_bcall_leaf_is_attached_to_its_registered_subr_fixture(make_context);
    }

    /// R0 / lead 4450: classify entries from core's full production registry.
    #[cfg(feature = "test-support")]
    pub fn run_inline_subr_kinds_follow_the_gnu_inline_opcode_shape_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::builtins::run_inline_subr_kinds_follow_the_gnu_inline_opcode_shape_fixture(make_context);
    }


    /// Peer 5699: run the private-state fixture with core's real Context factory.
    /// The driver retains the original assertions; no private handle escapes.
    #[cfg(feature = "test-support")]
    pub fn run_vm_kmacro_builtins_use_shared_runtime_state_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::bytecode::vm::run_vm_kmacro_builtins_use_shared_runtime_state_fixture(
            make_context,
        );
    }

    /// Peer 5699: run the private-state fixture with core's real Context factory.
    /// The driver retains the original assertions; no private handle escapes.
    #[cfg(all(feature = "test-support", target_os = "linux"))]
    pub fn run_inotify_rename_delivers_an_ordered_cookie_pair_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::builtins::file_notify::run_inotify_rename_delivers_an_ordered_cookie_pair_fixture(make_context);
    }

    /// Peer 5699: run the private-state fixture with core's real Context factory.
    /// The driver retains the original assertions; no private handle escapes.
    #[cfg(all(
        feature = "test-support",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    pub fn run_native_callback_can_remove_its_own_watch_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::builtins::file_notify::run_native_callback_can_remove_its_own_watch_fixture(make_context);
    }

    /// Peer 5699: run the private-state fixture with core's real Context factory.
    /// The driver retains the original assertions; no private handle escapes.
    #[cfg(feature = "test-support")]
    pub fn run_gc_tls_ownership_window_snapshot_reset_discards_a_dropped_heap_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::builtins::hooks::run_gc_tls_ownership_window_snapshot_reset_discards_a_dropped_heap_fixture(make_context);
    }

    /// Peer 5699: run the private-state fixture with core's real Context factory.
    /// The driver retains the original assertions; no private handle escapes.
    #[cfg(feature = "test-support")]
    pub fn run_a_sim_worlds_waits_never_slice_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::eval::run_a_sim_worlds_waits_never_slice_fixture(make_context);
    }

    /// Peer 5699: run the private-state fixture with core's real Context factory.
    /// The driver retains the original assertions; no private handle escapes.
    #[cfg(feature = "test-support")]
    pub fn run_fd_readiness_wakes_a_green_select_while_a_peer_yields_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::eval::run_fd_readiness_wakes_a_green_select_while_a_peer_yields_fixture(
            make_context,
        );
    }

    /// Peer 5699: run the private-state fixture with core's real Context factory.
    /// The driver retains the original assertions; no private handle escapes.
    #[cfg(feature = "test-support")]
    pub fn run_gui_service_keeps_deadline_and_pending_input_order_for_test(
        make_context: fn() -> crate::emacs_core::eval::Context,
    ) {
        crate::emacs_core::eval::Context::run_gui_service_keeps_deadline_and_pending_input_order_fixture(make_context);
    }

    /// AutoSaveHooks observation fence: route the calling thread's
    /// `Fdo_auto_save` upcalls (the shutdown and command-loop auto-save
    /// boundaries) to `body` until the returned guard drops. Installing a
    /// body is a write to a test-only static, so the fence is the only
    /// cross-crate route; the original stays pub(crate). Opt-in, owned
    /// thread: other threads keep the installed canonical body.
    pub fn auto_save_body_scope_for_test(
        body: crate::emacs_core::eval::auto_save_hooks::DoAutoSave,
    ) -> impl Drop {
        crate::emacs_core::eval::auto_save_hooks::test_body_override::install_for_current_thread(
            body,
        )
    }

    /// P1-CLASSES-ALL-CRATES FENCE: reset the symbol writer thread-locals.
    /// A reset is a write (N2), so the fence is the only cross-crate route.
    pub fn reset_symbols_thread_locals_for_test() {
        crate::emacs_core::builtins::symbols::reset_symbols_thread_locals();
    }

    /// P1 EVAL wave F1 fence (N2 counter reset): zero the continuous
    /// print-number TLS index used by the production printer.  The original
    /// stays pub(crate); this fence is the sole cross-crate route.
    pub fn reset_print_number_index() {
        crate::emacs_core::print::reset_print_number_index();
    }

    /// P1 EVAL wave F1 fence (N2 counter advance): step the continuous
    /// print-number TLS index used by the production printer.  The original
    /// stays pub(crate); this fence is the sole cross-crate route.
    pub fn next_print_number_index() -> i64 {
        crate::emacs_core::print::next_print_number_index()
    }

    /// platform-table fence (lead 14:0xZ, N2): the `DEFVAR_BOOL` rows the
    /// CURRENT reference surface declares, as `(name, expected default)`
    /// pairs. The table, its `SurfaceSet` field and `platform_surface()` stay
    /// `pub(crate)`; core's every-GNU-bool oracle iterates this instead of the
    /// unfiltered static, so one test asserts the X11 surface on a Linux build
    /// and the NS surface on a mac build.
    pub fn gnu_bool_rows_for_surface_for_test() -> Vec<(&'static str, bool)> {
        let surface = crate::platform_surface::platform_surface();
        crate::emacs_core::defvar_bool::GNU_BOOL_VARIABLES
            .iter()
            .filter(|var| var.surfaces.contains(surface))
            .map(|var| {
                (
                    var.name,
                    // A Context is past `main`, so a main-decided row shows
                    // its running value; the rest show the surface's own
                    // declaration value.
                    var.main_value.unwrap_or_else(|| var.value_on(surface)),
                )
            })
            .collect()
    }

    /// platform-table fence (lead 14:0xZ, N2): run `f` with a scoped,
    /// thread-local surface override, restored on return (nested scopes
    /// compose). Production never reads a runtime override; the override
    /// module exists only under `cfg(any(test, feature = "test-support"))`.
    pub fn with_platform_surface_for_test(surface: &str, f: &mut dyn FnMut()) {
        use crate::platform_surface::{PlatformSurface, test_override};
        let surface = match surface {
            "x11" => PlatformSurface::X11,
            "ns" => PlatformSurface::Ns,
            "w32" => PlatformSurface::W32,
            other => panic!("unknown platform surface {other:?}"),
        };
        let guard = test_override::install(surface);
        f();
        drop(guard);
    }

    /// platform-table fence (class (e), memq 11-08): the surface name the
    /// production constructor is using right now ("x11" / "ns" / "w32").
    /// `platform_surface()` stays `pub(crate)`; host-keyed expectations use
    /// this to choose their arm on whatever host runs the test.
    pub fn platform_surface_name_for_test() -> &'static str {
        use crate::platform_surface::PlatformSurface;
        match crate::platform_surface::platform_surface() {
            PlatformSurface::X11 => "x11",
            PlatformSurface::Ns => "ns",
            PlatformSurface::W32 => "w32",
        }
    }

    /// print_buffer F1 fence (lead 13:08Z): the prepare token is `Copy` so a
    /// caller can retain it after its recorded unwind. Reusing it must fail
    /// LOUDLY in every profile; the pre-fix path returned silently in release
    /// (`debug_assert!(false); return`) and `pending` answered stale retained
    /// bytes. The accumulator, its token and its operations stay `pub(crate)`;
    /// this fixture is the one cross-crate route, called only by the
    /// print-accumulator pin in neovm-core's moved print tests.
    pub fn print_accumulator_stale_token_for_test(context: &mut crate::emacs_core::eval::Context) {
        let active = context.world_print().prepare();
        context.world_print().unwind(active);
        // A stale `Copy` token after the unwind: post-fix the accumulator is
        // Idle and the operation panics instead of silently dropping bytes.
        context.world_print().append(active, b"x");
    }

    /// print_buffer F1-a fence (lead 13:58Z, ABA): a token from an EARLIER
    /// prepare used while a NEWER print is Active must panic. The state's top
    /// is an (epoch, depth) pair; "something is active" alone would let this
    /// stale token corrupt the newer print's cursor.
    pub fn print_accumulator_aba_stale_for_test(context: &mut crate::emacs_core::eval::Context) {
        let first = context.world_print().prepare();
        context.world_print().unwind(first);
        let _second = context.world_print().prepare();
        context.world_print().append(first, b"x");
    }

    /// print_buffer F1-a fence (lead 13:58Z): an OUTER token is rejected while
    /// an inner `prepare` owns the cursor (the LIFO top is the inner epoch).
    pub fn print_accumulator_outer_while_inner_active_for_test(
        context: &mut crate::emacs_core::eval::Context,
    ) {
        let outer = context.world_print().prepare();
        let _inner = context.world_print().prepare();
        context.world_print().append(outer, b"x");
    }

    /// print_buffer F1-a fence (lead 13:58Z): the outer token must become
    /// valid again once the inner print unwinds (GNU's `print_unwind` restores
    /// the outer epoch). Returns the bytes pending under the outer token: with
    /// the accumulator's GNU nested-save quirk the result is "oO".
    pub fn print_accumulator_outer_after_inner_unwind_for_test(
        context: &mut crate::emacs_core::eval::Context,
    ) -> Vec<u8> {
        let outer = context.world_print().prepare();
        context.world_print().append(outer, b"o");
        let inner = context.world_print().prepare();
        context.world_print().append(inner, b"i");
        context.world_print().unwind(inner);
        context.world_print().append(outer, b"O");
        let pending = context.world_print().pending(outer).to_vec();
        context.world_print().unwind(outer);
        pending
    }
    /// P1 F1 FILE-NOTIFY FENCE (peer 12:57Z (c)): reset the file-notify
    /// thread-local registry.  A reset is a TLS write (N2); the fence is the
    /// only cross-crate route and the original stays `pub(crate)` with no
    /// A-prime.
    pub fn reset_file_notify_thread_locals_for_test() {
        crate::emacs_core::builtins::file_notify::reset_file_notify_thread_locals();
    }

    /// CG-1 fence (peer 11-08): raise the whole-table function clock through
    /// the audited writer proxy.  The adapter method is `pub(crate)`; this
    /// fence is the only cross-crate test route.
    pub fn invalidate_all_function_bindings_for_test(
        context: &mut Context,
        why: FunctionEpochBump,
    ) {
        context.obarray_mut().invalidate_all_function_bindings(why);
    }

    /// Renamed-to w32 event forge. Linux unit builds compile the windows
    /// module; the event fields stay private.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub use crate::emacs_core::builtins::file_notify::authority::w32_renamed_to_event_lisp_for_test;
    /// P1 F1 FILE-NOTIFY FENCES (peer 12:57Z (c)): the event-injection and
    /// thread-local-registry fixtures stay authority-only.  The
    /// implementations live in the owning module, where the private fields
    /// and the private thread-local are reachable; the originals stay
    /// unwidened.
    pub use crate::emacs_core::builtins::file_notify::authority::{
        drain_batch_for_test, file_notify_register_for_test, file_notify_unregister_for_test,
    };
    #[cfg(target_os = "linux")]
    pub use crate::emacs_core::builtins::file_notify::authority::{
        inotify_event_native_name_lisp_for_test, inotify_event_registered_name_lisp_for_test,
    };

    use crate::emacs_core::bytecode::vm::resumed_chain_probe::{ChainObservation, FireRequest};
    use crate::emacs_core::eval::Context;
    use crate::emacs_core::eval::GreenStartError;
    use crate::emacs_core::eval::hooks_proof::EvalHooksInstalled;
    use crate::emacs_core::eval::world::Baton;
    use crate::emacs_core::eval::world::WorldView;
    use crate::emacs_core::eval::{CconvMemoEvent, CconvMemoMode, TrustRefusal};
    use crate::host_effect::wake::{ControlNudgePublisher, ControlWake, HostSessionControl};
    use neovm_value::intern::SymId;
    use neovm_value::symbol::{FunctionEpochBump, Obarray};
    use neovm_value::tagged::gc::{
        AllStopped, FacadeEpochRetention, FacadeMarkExclusionError, FrozenLegacyRoots,
        PlainSymbolBacking, RegistrationError, RendezvousError,
    };
    use neovm_value::value::Value;
    use std::sync::Arc;

    /// C1 FENCE (peer 22:11Z shape): the ONE cross-crate route for owned-proof
    /// parallel admission in re-homed tests. Delegates ONLY to
    /// `Context::admit_owned_proof_parallel` (ProofPlan): no generic plan
    /// parameter, no ProductionPlan/WeakProofPlan route, and `admit_owned_with`
    /// stays `pub(crate)`. Safe because the real admission transaction (keeper
    /// issue, legacy-root capture, drain_to_quiescent, recovery) runs under
    /// `&mut Context`; the projection is lifetime-bound and consumed by finish.
    /// The projection/error types gain A' `make(pub)` only in this build; no
    /// field or constructor is exposed.
    /// FENCE: enter the real serial keeper scope. The original stays
    /// `pub(crate)`; `Baton` is !Clone and !Copy, and the keeper is borrowed
    /// only for the scope, so no keeper escapes.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn with_weak_sweep_keeper_for_test<R>(
        context: &mut Context,
        body: impl FnOnce(&mut Context, &Baton) -> R,
    ) -> R {
        context.with_weak_sweep_keeper_for_test(body)
    }

    #[doc(hidden)]
    pub fn admit_owned_proof_parallel_for_test<R>(
        context: &mut Context,
        body: impl for<'heap> FnOnce(
            crate::emacs_core::eval::world::OwnedProofProjection<'heap>,
        )
            -> (neovm_value::tagged::gc::QuiescentCollector<'heap>, Baton, R),
    ) -> Result<R, crate::emacs_core::eval::world::OwnedParallelError> {
        context.admit_owned_proof_parallel(body)
    }

    /// FENCE (oracleb value-tables re-home): weak-table proof admission for
    /// the re-homed B8 table tests. Delegates ONLY to the closed-fixture
    /// `Context::admit_owned_parallel_with_weak_tables_for_test`
    /// (WeakProofPlan); the original stays `pub(crate)`. The real admission
    /// transaction runs under `&mut Context` and the projection is consumed
    /// by finish, exactly as in the owned-proof fence.
    #[doc(hidden)]
    pub fn admit_owned_weak_tables_parallel_for_test<R>(
        context: &mut Context,
        tables: &[neovm_value::tagged::value::TaggedValue],
        body: impl for<'heap> FnOnce(
            crate::emacs_core::eval::world::OwnedProofProjection<'heap>,
        )
            -> (neovm_value::tagged::gc::QuiescentCollector<'heap>, Baton, R),
    ) -> Result<R, crate::emacs_core::eval::world::OwnedParallelError> {
        context.admit_owned_parallel_with_weak_tables_for_test(tables, body)
    }

    /// FENCE (oracleb worker re-home): the Context-free puthash builtin used
    /// by the re-homed Tier-H cold-mutation test. The original stays
    /// `pub(crate)` and this fence is the only cross-crate route.
    #[doc(hidden)]
    pub fn builtin_puthash_with_symbols_for_test(
        args: Vec<neovm_value::value::Value>,
        symbols_with_pos_enabled: bool,
    ) -> neovm_value::error::EvalResult {
        crate::emacs_core::builtins::builtin_puthash_with_symbols(args, symbols_with_pos_enabled)
    }

    /// S-2: the V1 minimal VM harness, reached only with the REAL boot proof.
    ///
    /// The constructor stays `pub(crate)` and unwidened; this fence is the one
    /// route a re-homed core test may use. `proof` must come from an existing
    /// Context (`Context::hooks_installed`), i.e. from core's test_utils boot
    /// through `CORE_EVAL_HOOK_SET`; the forged `EvalHooksInstalled::mint()`
    /// path is private again (S-1).
    pub fn new_minimal_vm_harness(proof: EvalHooksInstalled) -> Context {
        Context::new_minimal_vm_harness(proof)
    }

    /// S-5: pair a fresh bare `ControlWake` with its publisher for the
    /// re-homed host-input tests.
    ///
    /// `ControlWake::paired` is `pub(crate)` again at its defining path (the
    /// pre-split S6-1 owner seal); a fully test-gated core file may reach it
    /// only through this fence.
    pub fn paired_control_wake() -> (Arc<ControlWake>, ControlNudgePublisher) {
        ControlWake::paired()
    }

    /// Copied identity of the World retained by a Baton: the `Arc` pointer as
    /// a scalar. Not a World handle; holding the token neither retains nor
    /// frees the World, and observing it never clones the `Arc`.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct WorldIdentity(usize);

    /// Observe the retained World identity without cloning the `Arc`.
    pub fn baton_world_identity(keeper: &Baton) -> WorldIdentity {
        WorldIdentity(keeper.world_identity_ptr())
    }

    /// Whether two observations name the same retained World.
    pub fn same_world(left: WorldIdentity, right: WorldIdentity) -> bool {
        left == right
    }

    /// One-parameter fence spelling of the restricted proof era for this
    /// World's `Baton` keeper (peer 07:3xZ amendment (a)). The original
    /// `world::era` aliases stay crate-private; this is the signed R6
    /// exception, never a VIS widening of the era type.
    pub type WorldProofEra<'heap> = neovm_value::test_support::authority::ProofEra<'heap, Baton>;

    /// Finish refusal of [`WorldProofEra`]; same item as the value fence's
    /// `ProofEraFinishFailure` with this World's keeper.
    pub type WorldProofEraFinishFailure<'heap> =
        neovm_value::test_support::authority::ProofEraFinishFailure<'heap, Baton>;

    /// C5 intern-growth JIT attribution probe (LEAD 05:3xZ).
    ///
    /// The value-layer C5 bridge records no function-epoch facts itself; the
    /// evaluator owns the counter type. Callers pass this probe to
    /// `neovm_value::test_support::authority::c5_intern_growth_for_test`; the
    /// bridge calls it on each actor thread immediately before and after the
    /// real intern operations, so a bump is attributed to the committing
    /// thread. Without the JIT feature the historic shape has no counter.
    ///
    /// This fence delegates to the pub(crate) original at the test_support
    /// module level: eval's own tests call the original (a crate may not name
    /// its own fence; TA2_OWN_FENCE_REFERENCE).
    pub fn c5_function_epoch_probe_for_test() -> Option<fn() -> u64> {
        super::c5_function_epoch_probe()
    }

    /// B1: the twelve symbol-fixture entry points stay in eval's gated
    /// `symbol_fixture` body; these delegators are the only cross-crate route.
    pub fn with_test_symbol_era<R>(
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, SymId) -> R,
    ) -> R {
        Context::with_test_symbol_era(body)
    }

    pub fn try_with_test_symbol_era<R>(
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, SymId) -> R,
    ) -> Result<R, RegistrationError> {
        Context::try_with_test_symbol_era(body)
    }

    pub fn try_with_test_symbol_backing_init_era<R>(
        kind: PlainSymbolBacking,
        init: impl FnOnce(&mut Obarray, SymId),
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, SymId) -> R,
    ) -> Result<R, RegistrationError> {
        Context::try_with_test_symbol_backing_init_era(kind, init, body)
    }

    pub fn with_test_symbol_backing_era<R>(
        kind: PlainSymbolBacking,
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, SymId) -> R,
    ) -> R {
        Context::with_test_symbol_backing_era(kind, body)
    }

    pub fn with_test_symbol_backings_era<R>(
        kinds: &[PlainSymbolBacking],
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, Vec<SymId>) -> R,
    ) -> R {
        Context::with_test_symbol_backings_era(kinds, body)
    }

    pub fn with_test_symbol_functions_era<R>(
        kind: PlainSymbolBacking,
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, Vec<SymId>) -> R,
    ) -> R {
        Context::with_test_symbol_functions_era(kind, body)
    }

    pub fn with_test_symbol_functions_init_era<R>(
        kind: PlainSymbolBacking,
        init: impl FnOnce(&mut Obarray, &[SymId]),
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, Vec<SymId>) -> R,
    ) -> R {
        Context::with_test_symbol_functions_init_era(kind, init, body)
    }

    pub fn with_test_symbol_name_inputs_era<R>(
        kind: PlainSymbolBacking,
        spelling: &str,
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, Vec<SymId>) -> R,
    ) -> R {
        Context::with_test_symbol_name_inputs_era(kind, spelling, body)
    }

    pub fn with_test_symbol_name_inputs_init_era<R>(
        kind: PlainSymbolBacking,
        spelling: &str,
        init: impl FnOnce(&mut Obarray, &[SymId]),
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, Vec<SymId>) -> R,
    ) -> R {
        Context::with_test_symbol_name_inputs_init_era(kind, spelling, init, body)
    }

    pub fn with_test_symbol_intern_race_era<R>(
        kind: PlainSymbolBacking,
        spellings: &[String],
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, Vec<SymId>) -> R,
    ) -> R {
        Context::with_test_symbol_intern_race_era(kind, spellings, body)
    }

    pub fn with_test_symbol_backings_init_era<R>(
        kinds: &[PlainSymbolBacking],
        init: impl FnOnce(&mut Obarray, &[SymId]),
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, Vec<SymId>) -> R,
    ) -> R {
        Context::with_test_symbol_backings_init_era(kinds, init, body)
    }

    pub fn try_with_test_symbol_backings_init_era<R>(
        kinds: &[PlainSymbolBacking],
        init: impl FnOnce(&mut Obarray, &[SymId]),
        body: impl for<'heap> FnOnce(WorldProofEra<'heap>, Vec<SymId>) -> R,
    ) -> Result<R, RegistrationError> {
        Context::try_with_test_symbol_backings_init_era(kinds, init, body)
    }

    // K1-ORPHAN (b) follow-up (peer 09:5xZ): the nine authority-class test
    // consumers delegate through these identical-signature fence functions.
    // The original methods are pub(crate) at their defining paths; the
    // re-homed core tests reach them only through this fence. WorldView and
    // GreenStartError are crate-visible types, so the interface lint is
    // allowed here rather than widening either type.

    /// Delegate for `WorldView<TaggedHeap>::heap_root`.
    #[allow(private_interfaces)]
    pub fn world_view_heap_root(
        view: &WorldView<neovm_value::tagged::gc::TaggedHeap>,
    ) -> std::ptr::NonNull<neovm_value::tagged::gc::TaggedHeap> {
        view.heap_root()
    }

    /// Delegate for `WorldView<TaggedHeap>::install_tagged_heap`.
    #[allow(private_interfaces)]
    pub fn world_view_install_tagged_heap(
        view: &mut WorldView<neovm_value::tagged::gc::TaggedHeap>,
    ) {
        view.install_tagged_heap()
    }

    /// Delegate for `Context::issue_green_baton`.
    #[allow(private_interfaces)]
    pub fn context_issue_green_baton(context: &mut Context) -> Result<Baton, GreenStartError> {
        context.issue_green_baton()
    }

    /// Delegate for `Baton::parallel_epoch_retention`.
    pub fn baton_parallel_epoch_retention(
        baton: &Baton,
    ) -> Result<FacadeEpochRetention, FacadeMarkExclusionError> {
        baton.parallel_epoch_retention()
    }

    /// Delegate for `Baton::parallel_symbol_backing`.
    pub fn baton_parallel_symbol_backing(
        baton: &Baton,
    ) -> neovm_value::symbol::parallel::SymbolBacking {
        baton.parallel_symbol_backing()
    }

    /// Delegate for `Context::capture_parallel_legacy_roots`.
    pub fn context_capture_parallel_legacy_roots(
        context: &Context,
        keeper: &Baton,
    ) -> Result<FrozenLegacyRoots, RendezvousError> {
        context.capture_parallel_legacy_roots(keeper)
    }

    /// P1-CLASSES-ALL-CRATES r2 (N3/N5): typed thread-creation fence for the
    /// re-homed load oracle. The ThreadManager (heap Values, id issuer) never
    /// leaves eval; the test gets only this typed operation.
    pub fn create_thread_for_test(
        context: &mut Context,
        function: neovm_value::value::Value,
        name: crate::emacs_core::threads::ThreadName,
    ) {
        context.create_thread_for_test(function, name)
    }

    /// r2 (N3/N5): typed feature-insert fence for the re-homed load oracle.
    /// `Vec<SymId>` is plain owned data, so the delegate mutates it in place.
    pub fn feature_insert_for_test(context: &mut Context, index: usize, feature: SymId) {
        context.insert_feature_for_test(index, feature)
    }

    /// r2 (N3/N5): typed require-stack push fence for the re-homed load oracle.
    pub fn require_stack_push_for_test(context: &mut Context, sym: SymId) {
        context.push_require_stack_for_test(sym)
    }

    /// r2 (N3/N5): typed loads-in-progress push fence for the re-homed load
    /// oracle. The vector is plain owned data; no manager view escapes.
    pub fn loads_in_progress_push_for_test(
        context: &mut Context,
        value: neovm_value::heap_types::LispString,
    ) {
        context.push_loads_in_progress_for_test(value)
    }

    /// Delegate for `Baton::keeper_designator`.
    pub fn baton_keeper_designator(
        baton: &Baton,
    ) -> Result<neovm_value::symbol::parallel::KeeperWorldDesignator<'_>, RegistrationError> {
        baton.keeper_designator()
    }

    /// Delegate for `Baton::collect_parallel_world_roots`.
    pub fn baton_collect_parallel_world_roots(
        baton: &Baton,
        stopped: &mut AllStopped<'_>,
        out: &mut Vec<neovm_value::tagged::value::TaggedValue>,
    ) -> Result<Vec<*mut *mut neovm_value::tagged::header::MarkerObj>, RendezvousError> {
        baton.collect_parallel_world_roots(stopped, out)
    }

    /// Delegate for `ControlWake::attach_host_session`.
    pub fn control_wake_attach_host_session(wake: &Arc<ControlWake>) -> HostSessionControl {
        wake.attach_host_session()
    }

    // ---- P1-SUBR (peer 15:2xZ; LEAD 15:1xZ items 5-7): global subr
    // registration is authority-class, so it lives in this fence. The
    // originals stay pub(crate); SubrEntry is pub(crate) with a test-support
    // visibility::make(pub) in the crate-private subr_abi chain (the
    // WorldSlot pattern), so this `pub use` is its only public path. Every
    // field stays pub(crate).
    use neovm_value::tagged::gc::HofOperation;
    use neovm_value::tagged::header::SubrDispatchKind;
    use neovm_value::tagged::header::SubrMetadata;
    use neovm_value::tagged::value::TaggedValue;

    /// Fence route for the authoritative subr entry type (item 5).
    pub use crate::emacs_core::eval::subr_abi::SubrEntry;

    /// Identical delegate for the registry read (item 5).
    pub fn lookup_global_subr_entry(sym: SymId) -> Option<SubrEntry> {
        crate::emacs_core::eval::lookup_global_subr_entry(sym)
    }

    /// Identical delegate for the registry write (item 6).
    pub fn register_global_subr_entry(sym: SymId, entry: SubrEntry) {
        crate::emacs_core::eval::register_global_subr_entry(sym, entry)
    }

    /// Constructor fence for `SubrEntry` (peer #816): the ONLY cross-crate
    /// test construction path. Every field is explicit; there are no hidden
    /// defaults. Consumers replace struct literals (including the
    /// functional-update `SubrEntry { field: X, ..orig }` form) with this call
    /// and spell the preserved values out. `SubrFn` lives in the crate-private
    /// subr_abi chain, so the fence interface is private by design.
    #[allow(private_interfaces)]
    pub fn subr_entry_for_test(
        function: Option<crate::emacs_core::eval::subr_abi::SubrFn>,
        min_args: u16,
        max_args: Option<u16>,
        dispatch_kind: SubrDispatchKind,
        interactive_spec: Option<
            crate::emacs_core::eval::interactive_registry::BuiltinInteractiveSpec,
        >,
    ) -> SubrEntry {
        SubrEntry {
            function,
            min_args,
            max_args,
            dispatch_kind,
            interactive_spec,
        }
    }

    /// Copied read of the entry's dispatch class; the field stays pub(crate)
    /// (item 6).
    pub fn subr_entry_dispatch_kind(entry: &SubrEntry) -> SubrDispatchKind {
        entry.dispatch_kind
    }

    /// Copied bool read of the registered entry's function shape (the
    /// `ManySlice` arm), for core's commandp oracle. The `function` field
    /// stays pub(crate) and no function pointer crosses the fence (item 5
    /// family).
    /// N2 counter reset (LEAD 10:1xZ): zero the per-thread subr-lookup
    /// counter for the moved commandp oracle. The original fn stays
    /// pub(crate) with no A-prime widening; this fence is its only
    /// cross-crate route.
    pub fn reset_global_subr_lookup_count() {
        crate::emacs_core::eval::reset_global_subr_lookup_count();
    }

    /// N2 counter reset (LEAD 10:1xZ): zero the obarray materialization
    /// counter for the moved completion oracle. The original fn stays
    /// pub(crate) with no A-prime widening; this fence is its only
    /// cross-crate route.
    pub fn reset_global_obarray_symbol_value_materializations() {
        crate::emacs_core::builtins::symbols::reset_global_obarray_symbol_value_materializations();
    }

    pub fn subr_entry_function_is_many_slice(entry: &SubrEntry) -> bool {
        matches!(
            entry.function,
            Some(crate::emacs_core::eval::subr_abi::SubrFn::ManySlice(_))
        )
    }

    /// One typed change for the forged-registration tests (item 6).
    /// `BodyFrom` can only splice a REAL HOF builtin body, never an
    /// arbitrary fn pointer.
    pub enum SubrEntryChange {
        BodyFrom(HofOperation),
        MinArgs(u16),
        DispatchKind(SubrDispatchKind),
    }

    /// Apply exactly one typed change to a copied entry (item 6).
    pub fn with_subr_entry_change(entry: SubrEntry, change: SubrEntryChange) -> SubrEntry {
        let mut entry = entry;
        match change {
            SubrEntryChange::BodyFrom(operation) => {
                let source =
                    crate::emacs_core::eval::subr_abi::builtin_hof_entry_for_test(operation);
                entry.function = source.function;
            }
            SubrEntryChange::MinArgs(min_args) => entry.min_args = min_args,
            SubrEntryChange::DispatchKind(kind) => entry.dispatch_kind = kind,
        }
        entry
    }

    /// Fence delegate for the HOF fixture (item 7).
    pub fn builtin_hof_entry_for_test(operation: HofOperation) -> SubrEntry {
        crate::emacs_core::eval::subr_abi::builtin_hof_entry_for_test(operation)
    }

    // ---- peer #816 write-arm fences: construction for the two remaining
    // parent types and setters for the fields whose moved tests write them.

    /// Constructor fence for `InternalEventEffects`: every field explicit.
    pub fn internal_event_effects_for_test(
        redisplay_needed: bool,
    ) -> crate::emacs_core::eval::frontend_events::InternalEventEffects {
        crate::emacs_core::eval::frontend_events::InternalEventEffects { redisplay_needed }
    }

    /// Setter fence for `Context::gc_driver_active` (the moved panic
    /// containment test arms and disarms the GC driver flag).
    pub fn set_gc_driver_active_for_test(context: &mut Context, active: bool) {
        context.gc_driver_active = active;
    }

    /// Setter fence for `Context::gc_stress` (peer #982/#1005): the field is
    /// private in every arm now, so a cross-crate write is a compile error and
    /// every legitimate writer goes through this fence.
    pub fn set_gc_stress_for_test(context: &mut Context, enabled: bool) {
        context.set_gc_stress_for_test(enabled);
    }

    /// Reset fence for `Context::abbrevs`: the moved root-retention test
    /// replaces the manager, a write to the world slot.
    pub fn reset_abbrevs_for_test(context: &mut Context) {
        set_abbrevs_manager_for_test(
            context,
            crate::emacs_core::eval::data::abbrev::AbbrevManager::new(),
        );
    }

    /// Setter fence for `Context::abbrevs` (peer #1005 field remediation):
    /// the moved root-retention test installs a `from_dump` manager.
    pub fn set_abbrevs_manager_for_test(
        context: &mut Context,
        manager: crate::emacs_core::eval::data::abbrev::AbbrevManager,
    ) {
        *context.abbrevs = manager;
    }

    /// Read fence for the dynamic-module registry (peer #1005 field
    /// remediation): the registry handle is interior-mutable
    /// (`HeapRegistryHandle::borrow_mut` takes `&self`), so handing
    /// `&Handle` across the crate boundary would be an unfenced write
    /// route.  This fence borrows the registry inside the defining crate
    /// and copies only the GC root `Value`s.
    pub fn dynamic_module_registry_gc_roots_for_test(
        context: &Context,
        roots: &mut Vec<neovm_value::value::Value>,
    ) {
        crate::emacs_core::eval::data::dynamic_module_registry::collect_dynamic_module_registry_gc_roots(
            &context.dynamic_module_registry,
            roots,
        );
    }

    /// Constructor fence for `ModuleSuffixes` (peer #1005 field
    /// remediation): every field explicit; the moved lread oracle's struct
    /// literals switch to it and the fields stay `pub(crate)`.
    pub fn module_suffixes_for_test(
        primary: &'static str,
        secondary: Option<&'static str>,
    ) -> crate::emacs_core::lread::ModuleSuffixes {
        crate::emacs_core::lread::ModuleSuffixes { primary, secondary }
    }

    /// Setter fence for `Context::gc_count` (peer #1005 field remediation):
    /// the field is `pub(crate)` in every arm and this is the only
    /// cross-crate test write route.
    pub fn set_gc_count_for_test(context: &mut Context, count: u64) {
        context.set_gc_count_for_test(count);
    }

    /// Setter fence for `Context::gc_inhibit_depth` (peer #1005 field
    /// remediation).
    pub fn set_gc_inhibit_depth_for_test(context: &mut Context, depth: usize) {
        context.set_gc_inhibit_depth_for_test(depth);
    }

    /// Guard fence: enter a GC-inhibit bracket. The moved regex fixture
    /// builders raise the inhibit depth while Rc/Value locals must not be
    /// collected; `leave_gc_inhibit_depth_for_test` closes the bracket.
    pub fn enter_gc_inhibit_depth_for_test(context: &mut Context) {
        let depth = context.gc_inhibit_depth_for_test();
        context.set_gc_inhibit_depth_for_test(depth + 1);
    }

    /// Guard fence: leave a GC-inhibit bracket opened by
    /// `enter_gc_inhibit_depth_for_test`.
    pub fn leave_gc_inhibit_depth_for_test(context: &mut Context) {
        let depth = context.gc_inhibit_depth_for_test();
        context.set_gc_inhibit_depth_for_test(depth - 1);
    }

    /// Setter fence for `Context::gc_pending` (peer #1005 field
    /// remediation).
    pub fn set_gc_pending_for_test(context: &mut Context, pending: bool) {
        context.set_gc_pending_for_test(pending);
    }

    /// Borrow-scoped mutable access to `Context::bc_buf` (peer #1005 field
    /// remediation): the moved bytecode-backtrace tests build and edit the
    /// operand stack, so push/extend/truncate/index writes go through this
    /// fence while plain reads use `Context::bc_buf_for_test`.
    pub fn with_bc_buf_mut_for_test<R>(
        context: &mut Context,
        f: impl FnOnce(&mut Vec<neovm_value::value::Value>) -> R,
    ) -> R {
        f(&mut context.bc_buf)
    }

    /// Setter fence for `Context::lexenv`: the moved quit test installs a
    /// crafted lexical environment to observe the discard path.
    pub fn set_lexenv_for_test(context: &mut Context, lexenv: neovm_value::value::Value) {
        context.lexenv = lexenv;
    }

    /// Borrow-scoped mutable access to `AbbrevManager::tables` (peer #816
    /// setter fence): `get_mut` on the field's map is a write; the field
    /// itself stays a read surface.
    pub fn with_abbrev_tables_mut_for_test<R>(
        manager: &mut crate::emacs_core::eval::data::abbrev::AbbrevManager,
        f: impl FnOnce(
            &mut std::collections::HashMap<
                SymId,
                crate::emacs_core::eval::data::abbrev::AbbrevTable,
            >,
        ) -> R,
    ) -> R {
        f(&mut manager.tables)
    }

    /// Fence delegate for the metadata fixture (item 7).
    pub fn leaked_subr_metadata_for_test() -> (TaggedValue, *mut SubrMetadata) {
        crate::emacs_core::eval::subr_abi::leaked_subr_metadata_for_test()
    }

    /// Fence route for sealing hand-assembled bytecode (peer 15:30Z item 8b;
    /// consumer: core_tests issue554_throw_roundtrip). Runs the real `seal_ops`
    /// normalizer plus `verify_stack_effects`, exactly like the crate-private
    /// `ByteCodeFunctionExt::seal_hand_assembled_ops`; sealing gates the
    /// unchecked-fetch driver, so it is SEAL-domain and fence-only, not VIS.
    pub fn seal_hand_assembled_ops_for_test(
        function: &mut crate::emacs_core::bytecode::ByteCodeFunction,
    ) {
        crate::emacs_core::bytecode::ByteCodeFunctionExt::seal_hand_assembled_ops(function)
    }

    /// Typed key-echo state write for the re-homed keyboard oracle. The
    /// KBoard field stays private (N1); this fence is the only cross-crate
    /// route and exposes no manager view.
    #[allow(private_interfaces)]
    pub fn set_key_echo_state_for_test(
        context: &mut Context,
        state: crate::emacs_core::eval::data::command_loop::KeyEchoState,
    ) {
        context.command_loop_mut().keyboard.kboard.key_echo_state = state;
    }

    /// P1-CLASSES-ALL-CRATES FENCE (peer 17:50Z autoload pilot): replace a
    /// Context's autoload manager with an owned manager.  The manager lives in a
    /// WorldView and holds heap Values, so N3 forbids exposing `&mut`/`&`; this
    /// typed replacement is the only cross-crate write route.
    ///
    /// # Safety
    ///
    /// Every `Value` stored in `manager` must have been allocated in
    /// `context`'s heap, and no collection may have run since those values
    /// were last rooted. After the call `context` is their sole owner.
    pub unsafe fn replace_autoloads_for_test(
        context: &mut crate::emacs_core::Context,
        manager: crate::emacs_core::autoload::AutoloadManager,
    ) {
        // SAFETY: the caller upholds the value-ownership contract above; the
        // raw helper has the identical contract and stays crate-private.
        unsafe { context.replace_autoloads_raw(manager) };
    }

    /// P1-CLASSES-ALL-CRATES FENCE (peer 19:24Z wave3 condition): seed the
    /// treesit language cache for the moved builtins fixture.
    /// `TreeSitterManager` is a WorldView and N3 forbids handing out `&mut`,
    /// so this typed operation is the only cross-crate route; the manager
    /// stays inside eval.
    pub fn cache_loaded_language_for_test(
        context: &mut Context,
        key: SymId,
        language: tree_sitter::Language,
        filename: Option<String>,
    ) {
        context.treesit_mut().cache_loaded_language(
            key,
            neovm_text::emacs_core::treesit::LoadedLanguage::from_loaded_parts(
                language, filename, None,
            ),
        );
    }

    /// P1-CLASSES-ALL-CRATES FENCE (peer 19:24Z wave3 condition): install the
    /// moved editfns line/column cache through a typed operation, so
    /// `Context::treesit_mut` keeps no test-support exposure.
    pub fn set_linecol_cache_for_test(
        context: &mut Context,
        buffer: neovm_edit::buffer::BufferId,
        line: i64,
        col: i64,
        bytepos: usize,
    ) {
        context.treesit_mut().set_linecol_cache(
            buffer,
            neovm_text::emacs_core::treesit::LineColCache::from_parts(line, col, bytepos),
        );
    }








    /// Fence delegate: arm the next Main select park for one pending connect.
    /// `Control` and the park types stay crate-private. The channels and the
    /// wake closure are the only values that leave eval.
    pub fn arm_main_connect_select_park_for_test(
        context: &mut crate::emacs_core::eval::Context,
        process: neovm_value::heap_types::ProcessId,
    ) -> (
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
        std::sync::mpsc::Receiver<Result<(), String>>,
        Box<dyn Fn() + Send>,
    ) {
        context.arm_main_connect_select_park_for_test(process)
    }

    /// Fence delegate: arm the next Main select park as an ordinary park.
    /// Same channel contract as the connect arm above.
    pub fn arm_main_ordinary_select_park_for_test(
        context: &mut crate::emacs_core::eval::Context,
    ) -> (
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
        std::sync::mpsc::Receiver<Result<(), String>>,
        Box<dyn Fn() + Send>,
    ) {
        context.arm_main_ordinary_select_park_for_test()
    }

    /// Fence delegate: whether Main's scheduler peer set reads Blocked.
    pub fn main_select_peers_blocked_for_test(
        context: &mut crate::emacs_core::eval::Context,
    ) -> bool {
        context.main_select_peers_blocked_for_test()
    }




    /// Fence delegate for the pending-timer service (runs Lisp callbacks;
    /// state-changing, so it is fence-only).
    pub fn service_pending_timers_for_test(
        ctx: &mut crate::emacs_core::eval::Context,
    ) -> Result<(), neovm_value::error::Flow> {
        crate::emacs_core::eval::hooks_proof::wait::service_timers_without_redisplay(ctx)
    }

    // ---- eval_test re-home providers (P1-CLASSES-ALL-CRATES; peer 19:17Z
    // early feedback applied: reads copy out, writes are FENCE). ----





    /// Data-only audited legacy value write on the Context's obarray view
    /// (N3 FENCE).
    ///
    /// # Safety
    /// `write` must perform only the data-only effects audited on
    /// `ObarrayView::with_legacy_value_write`: no Lisp, no function-cell,
    /// descriptor, storage-identity or generation mutation, and no raw or
    /// interior mutable authority may escape or overlap another phase.
    pub unsafe fn with_legacy_value_write_for_test<R>(
        ctx: &mut crate::emacs_core::eval::Context,
        write: impl for<'manager> FnOnce(&'manager mut neovm_value::symbol::Obarray) -> R,
    ) -> R {
        // SAFETY: the caller upholds the audited data-only contract; the
        // exclusive Context borrow keeps the sole view phase non-overlapping.
        unsafe { ctx.obarray.with_legacy_value_write(write) }
    }

    /// FENCE delegate: enter the panic-safe unwind-cleanup scope (C3 write).
    #[allow(private_interfaces)]
    pub fn enter_unwind_cleanup_guard_for_test(
        ctx: &mut crate::emacs_core::eval::Context,
    ) -> crate::emacs_core::eval::UnwindCleanupGuard<'_> {
        crate::emacs_core::eval::UnwindCleanupGuard::enter(ctx)
    }

    /// FENCE delegate: ITU test policy writes.
    pub fn configure_itu_for_test(
        ctx: &mut crate::emacs_core::eval::Context,
        mode: crate::emacs_core::eval::ItuMode,
        trigger: crate::emacs_core::eval::ItuTrigger,
    ) {
        ctx.set_itu_mode_for_test(Some(mode));
        ctx.set_itu_trigger_for_test(Some(trigger));
    }

    /// FENCE delegate: plant a stale named-call cache entry (dispatch-cache
    /// write; the entry type and the map stay private).
    pub fn plant_stale_named_call_cache_entry_for_test(
        ctx: &mut crate::emacs_core::eval::Context,
        sym: SymId,
    ) {
        let function_epoch = ctx.obarray().function_epoch();
        ctx.named_call_cache.insert(
            sym,
            crate::emacs_core::eval::NamedCallCacheEntry {
                function_epoch,
                target: crate::emacs_core::eval::NamedCallTarget::Void,
            },
        );
    }






    /// FENCE delegate: set the eval-depth limit for the re-homed test (N2/N3
    /// write; the field stays private and the read copies out).
    pub fn set_max_depth_for_test(ctx: &mut crate::emacs_core::eval::Context, max_depth: usize) {
        ctx.max_depth = max_depth;
    }

    /// Setter fence for `Context::depth` (peer #982/#1005): the field is
    /// private in every arm now; consumers write it through this fence and
    /// read it through `Context::depth_for_test`.
    pub fn set_depth_for_test(ctx: &mut crate::emacs_core::eval::Context, depth: usize) {
        ctx.depth = depth;
    }

    /// FENCE delegate: set the noninteractive flag for the re-homed test (N2
    /// write; the field stays private).
    pub fn set_noninteractive_for_test(
        ctx: &mut crate::emacs_core::eval::Context,
        noninteractive: bool,
    ) {
        ctx.noninteractive = noninteractive;
    }




    /// FENCE delegate: publish a Rust-local fixture value as a GC root.
    ///
    /// # Safety
    /// `value` must be a live heap value owned by `context`'s World and not
    /// collected; the push publishes it for the rest of the Context's life.
    pub unsafe fn push_eval_temp_root_for_test(
        context: &mut crate::emacs_core::eval::Context,
        value: neovm_value::value::Value,
    ) {
        // SAFETY: the caller upholds the live-heap-value contract above.
        unsafe { context.push_eval_temp_root_for_test(value) }
    }

    /// FENCE delegate: install the retained pdump mapping the rows-authority
    /// fixture owns.
    ///
    /// # Safety
    /// `image` must be a genuinely mmapped, process-retained image whose rows
    /// authority the Context may adopt; it must outlive the Context and not be
    /// mutated or unmapped while installed.
    #[allow(private_interfaces)]
    pub unsafe fn install_pdump_image_for_test(
        context: &mut crate::emacs_core::eval::Context,
        image: Option<&'static crate::emacs_core::pdump::mmap_image::LoadedMmapImage>,
    ) {
        // SAFETY: the caller upholds the retained-mapping contract above.
        unsafe { context.install_pdump_image_for_test(image) }
    }

    /// Closure-scoped, panic-safe GC inhibition for the re-homed stack-boundary
    /// oracle. The guard holds the sole Context borrow and restores the depth
    /// on drop, including when the body panics.
    pub fn with_gc_inhibited_for_test<R>(
        context: &mut crate::emacs_core::eval::Context,
        body: impl FnOnce(&mut crate::emacs_core::eval::Context) -> R,
    ) -> R {
        let mut guard = crate::emacs_core::eval::GcInhibitGuard::enter(context);
        body(guard.context())
    }

    /// P1-HOOKS-2 write rule: `load_symbol_table` interns the dump's names and
    /// installs the thread-local PDUMP_LOAD_*_REMAP tables. That is a
    /// logic-state write of names and remaps, not GC/heap memory, so the
    /// cross-crate route is a SAFE fence and the converter stays pub(crate).
    pub fn load_symbol_table_for_test(
        table: &crate::emacs_core::pdump::types::DumpSymbolTable,
    ) -> Result<(), crate::emacs_core::pdump::DumpError> {
        crate::emacs_core::pdump::convert::load_symbol_table(table)
    }

    /// P1-HOOKS-2 write rule: installs the dumped fontset snapshot into the
    /// fontset registry (logic-state write; safe fence, converter stays
    /// pub(crate)).
    pub fn load_fontset_registry_for_test(
        dfr: &crate::emacs_core::pdump::types::DumpFontsetRegistry,
    ) {
        crate::emacs_core::pdump::convert::load_fontset_registry(dfr)
    }

    /// P1-HOOKS-2 write rule: clears the thread-local PDUMP_LOAD_* remaps
    /// (logic-state write; safe fence, converter stays pub(crate)).
    pub fn finish_load_interner_for_test() {
        crate::emacs_core::pdump::convert::finish_load_interner();
    }

    // ---- vm_test STOP-subset exact-tier JIT fixture (P1 vm_test re-home) ----

    /// The exact JIT code producer a moved oracle wishes to exercise.
    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ExactTier {
        Baseline,
        Mir,
        Opt,
    }




    /// P1-CLASSES-ALL-CRATES C3 FENCE (value wave-2 V1 r2): disjoint borrows
    /// of the Context's obarray and its mutable tagged-heap view, for the
    /// re-homed obarray-claim test. Same contract as `Context::tagged_heap_mut`;
    /// the accessor itself stays pub(crate) and this fence is its only public
    /// path.
    ///
    /// # Safety
    ///
    /// The caller must be the owning thread of this Context's World. The heap
    /// view must only be used for in-place heap operations through its
    /// `DerefMut` target; it must never be replaced, swapped with another
    /// Context's view, or moved across Worlds. The two returned borrows are
    /// disjoint, so the obarray may be read while the heap view is live.
    pub unsafe fn obarray_and_tagged_heap_mut(
        context: &mut Context,
    ) -> (
        &neovm_value::symbol::Obarray,
        &mut neovm_value::tagged::gc::TaggedHeap,
    ) {
        // SAFETY: the caller upholds the split-accessor contract above.
        unsafe { context.obarray_and_tagged_heap_mut() }
    }




    /// P1 CCONV family N2: set the memo policy for one test context. The
    /// memo state stays private; the fence is the only cross-crate write.
    pub fn set_cconv_memo_mode_for_test(context: &mut Context, mode: CconvMemoMode) {
        context.cconv_memo.set_mode(mode);
    }

    /// P1 CCONV family N2: enable or disable the fast untrimmed path.
    pub fn set_cconv_memo_fast_for_test(context: &mut Context, fast: bool) {
        context.cconv_memo.set_fast(fast);
    }

    /// P1 CCONV family N2: set the verify-mode strictness flag.
    pub fn set_cconv_memo_strict_for_test(context: &mut Context, strict: bool) {
        context.cconv_memo.set_strict(strict);
    }

    /// P1 CCONV family N2 reset: forget the trusted set so the next use
    /// rebuilds it.
    pub fn reset_cconv_trusted_for_test(context: &mut Context) {
        context.cconv_memo.reset_trusted_for_test();
    }

    /// P1 CCONV family N2: request one complete collection at the start of
    /// the next observed run.
    pub fn collect_cconv_in_next_observed_run_for_test(context: &mut Context) {
        context.cconv_memo.collect_in_next_observed_run_for_test();
    }

    /// P1 CCONV family N2: corrupt one recorded analysis so `verify` has
    /// something to catch.
    pub fn inject_wrong_cconv_analysis_for_test(context: &mut Context) -> bool {
        context.cconv_memo.inject_wrong_analysis_for_test()
    }

    /// P1 CCONV family C4 read: one counter, copied out of the private memo.
    pub fn cconv_memo_count_for_test(context: &Context, event: CconvMemoEvent) -> u64 {
        context.cconv_memo.stats().count(event)
    }

    /// P1 CCONV family C4 read: the trusted-set refusal, copied. The caller
    /// inspects the copy immediately; it is never stored across a GC.
    pub fn cconv_trusted_refusal_for_test(context: &Context) -> Option<TrustRefusal> {
        context.cconv_memo.trusted().refusal().cloned()
    }

    /// P1 CCONV family C4 read: the trusted cells copied as plain
    /// `(symbol, value)` words. Callers must inspect the copies immediately
    /// and never keep them across a GC (peer condition b).
    pub fn cconv_trusted_cells_for_test(
        context: &Context,
    ) -> Vec<(neovm_value::intern::SymId, Value)> {
        context.cconv_memo.trusted().trusted_cells().to_vec()
    }



    /// Retained entry-code identity, copied without exposing an executable pointer.
    #[cfg(all(feature = "jit", any(test, feature = "test-support")))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct NativeEntryIdentityForTest(usize);






    /// Copy the armed identity at the caller's observed epoch.
    #[cfg(all(feature = "jit", any(test, feature = "test-support")))]
    pub fn armed_leaf_identity_for_test(
        runtime: &neovm_value::value::jit_runtime::Runtime,
        epoch: u64,
    ) -> Option<LeafIdentity> {
        runtime
            .armed_leaf_word(epoch)
            .map(|word| LeafIdentity::from_address(word.get() as usize))
    }





    /// P1 CCONV family C4 read: the `(t)` empty-environment value, copied.
    /// The caller inspects the copy immediately; it is never stored across a
    /// GC (peer condition b).
    pub fn cconv_trusted_empty_env_for_test(context: &Context) -> Value {
        context.cconv_memo.trusted().empty_env()
    }
    /// P1 RESUMED-CHAIN family N2 FENCE: arm the per-op probe on this
    /// thread before a run. The probe thread-locals stay private.
    pub fn arm_resumed_chain_probe_for_test(context: &Context, fire: Option<FireRequest>) {
        crate::emacs_core::bytecode::vm::resumed_chain_probe::arm(context, fire);
    }

    /// P1 RESUMED-CHAIN family N2 FENCE: disarm the probe, copying the
    /// context's exit cleanup state, and return the copied observation
    /// (trace, levels, fire outcome, entry/exit cleanup state).
    pub fn disarm_resumed_chain_probe_for_test(context: &Context) -> ChainObservation {
        crate::emacs_core::bytecode::vm::resumed_chain_probe::disarm(context).observation()
    }

    /// Copied observations of the producer's actual deferred native-depth reset.
    #[cfg(all(feature = "test-support", feature = "jit"))]
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct DepthResetProbe {
        panicked: bool,
        retained_depth: u32,
        normal_reset_depth: u32,
    }

    #[cfg(all(feature = "test-support", feature = "jit"))]
    impl DepthResetProbe {
        /// Read the producer-captured value from this owned observation.
        pub fn panicked(&self) -> bool {
            self.panicked
        }

        /// Read the producer-captured value from this owned observation.
        pub fn retained_depth(&self) -> u32 {
            self.retained_depth
        }

        /// Read the producer-captured value from this owned observation.
        pub fn normal_reset_depth(&self) -> u32 {
            self.normal_reset_depth
        }
    }

    /// C1 copied observations of the real variable-cache carrier boundaries.
    #[cfg(all(feature = "test-support", feature = "vm-profile"))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct VarCacheCarrierResetObservation {
        seeded_count: u64,
        parked_count: u64,
        reset_counts: [u64; 16],
    }

    #[cfg(all(feature = "test-support", feature = "vm-profile"))]
    impl VarCacheCarrierResetObservation {
        /// Read the producer-captured value from this owned observation.
        pub fn seeded_count(&self) -> u64 {
            self.seeded_count
        }

        /// Read the producer-captured value from this owned observation.
        pub fn parked_count(&self) -> u64 {
            self.parked_count
        }

        /// Read the producer-captured value from this owned observation.
        pub fn reset_counts(&self) -> [u64; 16] {
            self.reset_counts
        }
    }

    /// C1 regression executed from core because the eval unit target is red
    /// at the base. The producer joins its fresh OS thread before returning.
    #[cfg(all(feature = "test-support", feature = "vm-profile"))]
    pub fn var_cache_carrier_reset_probe_for_test() -> VarCacheCarrierResetObservation {
        let observation = crate::emacs_core::eval::var_cache_carrier_reset_probe_for_test();
        VarCacheCarrierResetObservation {
            seeded_count: observation.seeded_count,
            parked_count: observation.parked_count,
            reset_counts: observation.reset_counts,
        }
    }

    /// Opaque compiled-leaf identity. Copy + Eq. The field is the address and
    /// stays private, so a raw `*const` never crosses this module.
    #[cfg(any(test, feature = "test-support"))]
    #[derive(Clone, Copy, Eq, PartialEq, Hash, Debug)]
    pub struct LeafIdentity(usize);

    #[cfg(any(test, feature = "test-support"))]
    impl LeafIdentity {
        pub(crate) fn from_address(address: usize) -> Self {
            Self(address)
        }
    }



























    /// Copied background-compile counters. `BgStats` and `JobClass` stay
    /// crate-private. Discriminants match `JobClass`.
    #[cfg(all(feature = "jit", any(test, feature = "test-support")))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub enum BgJobClassCopy {
        Osr = 0,
        FirstSight = 1,
        Entry = 2,
        Upgrade = 3,
    }

    /// Copied per-class enqueue and install counts, plus pending probes.
    #[cfg(all(feature = "jit", any(test, feature = "test-support")))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct BgJobStatsCopy {
        pub(crate) enqueued: [u64; 4],
        pub(crate) installed: [u64; 4],
        pub(crate) pending_probes: u64,
    }

    #[cfg(all(feature = "jit", any(test, feature = "test-support")))]
    impl BgJobStatsCopy {
        /// Field stays pub(crate). Cross-crate reads use this Copy getter.
        pub fn enqueued(self) -> [u64; 4] {
            self.enqueued
        }

        /// Field stays pub(crate). Cross-crate reads use this Copy getter.
        pub fn installed(self) -> [u64; 4] {
            self.installed
        }

        /// Field stays pub(crate). Cross-crate reads use this Copy getter.
        pub fn pending_probes(self) -> u64 {
            self.pending_probes
        }
    }











    /// Runtime-field write: fix a fresh Context to Green threading.
    ///
    /// Delegates to `Context::set_green_threading_mode_at_construction_for_test`.
    /// `Context::new` is already Green since S3, and no named test asks for a
    /// Green fence, so this fence does not add one; it exists so re-homed tests
    /// can name Green without the crate-private `ThreadingMode` enum.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_threading_mode_at_construction(ctx: &mut Context) {
        ctx.set_green_threading_mode_at_construction_for_test();
    }

    /// Runtime-field write: fix a fresh Context to SIMULATED threading.
    ///
    /// S3 made the Green runtime the default dispatch, so a test whose
    /// subject is the simulated engine (deferred sim thread entry, the sim
    /// fallback, Tier-I's thread refusal) names it through this seam.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_sim_threading_mode_at_construction(ctx: &mut Context) {
        ctx.set_sim_threading_mode_at_construction_for_test();
    }

    /// Thread admission. Delegates to `Context::admit_threads` and returns
    /// that function's `Result`, including every refusal. No error path is
    /// skipped.
    #[cfg(any(test, feature = "test-support"))]
    #[allow(private_interfaces)]
    pub fn admit_threads(ctx: &mut Context) -> Result<(), crate::emacs_core::eval::AdmissionError> {
        ctx.admit_threads()
    }

    /// Plain copy of an admission refusal. `AdmissionError` stays crate-private.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum AdmissionRefusal {
        NotGreen,
        AlreadyAdmitted,
        SimulatedThreadsLive,
        InhibitDepthOverflow,
        Collector,
        MarkExclusion,
        Capacity,
    }

    fn admission_refusal(error: &crate::emacs_core::eval::AdmissionError) -> AdmissionRefusal {
        use crate::emacs_core::eval::AdmissionError;
        match error {
            AdmissionError::NotGreen => AdmissionRefusal::NotGreen,
            AdmissionError::AlreadyAdmitted => AdmissionRefusal::AlreadyAdmitted,
            AdmissionError::SimulatedThreadsLive => AdmissionRefusal::SimulatedThreadsLive,
            AdmissionError::InhibitDepthOverflow => AdmissionRefusal::InhibitDepthOverflow,
            AdmissionError::Collector(_) => AdmissionRefusal::Collector,
            AdmissionError::MarkExclusion(_) => AdmissionRefusal::MarkExclusion,
            AdmissionError::Capacity => AdmissionRefusal::Capacity,
        }
    }

    /// Thread admission, with the refusal as a plain copy.
    #[cfg(any(test, feature = "test-support"))]
    pub fn admit_threads_refusal_for_test(ctx: &mut Context) -> Result<(), AdmissionRefusal> {
        ctx.admit_threads()
            .map_err(|error| admission_refusal(&error))
    }

    /// Capacity refusal after a full reservation. The private reservation
    /// stays crate-private; the refusal is a plain copy.
    #[cfg(any(test, feature = "test-support"))]
    pub fn admit_threads_refusing_capacity_for_test(
        ctx: &mut Context,
    ) -> Result<(), AdmissionRefusal> {
        ctx.admit_threads_refusing_capacity_for_test()
            .map_err(|error| admission_refusal(&error))
    }

    /// Plain copy of one specpdl entry's binding kind. The entry itself stays
    /// on the stack. `KeyboardLet` is a let subkind, matching
    /// `SpecBinding::let_bound_symbol`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ObservedSpecBinding {
        Let,
        LetLocal,
        LetDefault,
        KeyboardLet,
        OwnerBinding,
        Other,
    }

    fn observed_spec_binding(
        binding: &crate::emacs_core::eval::SpecBinding,
    ) -> ObservedSpecBinding {
        use crate::emacs_core::eval::{NativeUnwindAction, SpecBinding};
        match binding {
            SpecBinding::Let { .. } => ObservedSpecBinding::Let,
            SpecBinding::LetLocal { .. } => ObservedSpecBinding::LetLocal,
            SpecBinding::LetDefault { .. } => ObservedSpecBinding::LetDefault,
            SpecBinding::NativeUnwind {
                action: NativeUnwindAction::KeyboardBinding(_),
            } => ObservedSpecBinding::KeyboardLet,
            SpecBinding::NativeUnwind {
                action: NativeUnwindAction::OwnerBinding(_),
            } => ObservedSpecBinding::OwnerBinding,
            SpecBinding::LexicalEnv { .. }
            | SpecBinding::GcRoot { .. }
            | SpecBinding::Backtrace { .. }
            | SpecBinding::Backtrace1 { .. }
            | SpecBinding::Backtrace2 { .. }
            | SpecBinding::BacktraceNative { .. }
            | SpecBinding::UnwindProtect { .. }
            | SpecBinding::SaveExcursion { .. }
            | SpecBinding::SaveCurrentBuffer { .. }
            | SpecBinding::SaveRestriction { .. }
            | SpecBinding::LoadsInProgress { .. }
            | SpecBinding::RequireStack { .. }
            | SpecBinding::NativeUnwind { .. }
            | SpecBinding::Nop => ObservedSpecBinding::Other,
        }
    }

    /// One plain kind per specpdl entry, outermost first. Callers do not
    /// borrow the stack.
    pub fn spec_binding_kinds_for_test(context: &Context) -> Vec<ObservedSpecBinding> {
        context
            .specpdl()
            .iter()
            .map(observed_spec_binding)
            .collect()
    }

    /// Plain copy of the echo-geometry window. The ownership field stays private.
    pub fn echo_geometry_window_for_test(
        context: &Context,
    ) -> Option<neovm_edit::emacs_core::display_metrics::WindowId> {
        context.echo_geometry_window_for_test()
    }

    /// Which owner storage a binding shadows. `Channel` stays crate-private.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ObservedOwnerChannel {
        Default,
        BufferLocal(neovm_edit::buffer::BufferId),
    }

    /// What popping an owner binding restores, as copied values. `UndoTarget`
    /// and `SlotValue` stay crate-private.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ObservedOwnerUndo {
        InheritedNone,
        InheritedSuspended(neovm_value::value::Value),
        Previous(neovm_value::value::Value),
        Captured(neovm_value::value::Value),
        Retired,
    }

    /// Live owner records for `id`, outermost first. `None` when this owner
    /// has no slab. The slab and its records stay crate-private.
    pub fn owner_records_for_test(
        context: &Context,
        id: neovm_value::intern::SymId,
    ) -> Option<Vec<(ObservedOwnerChannel, ObservedOwnerUndo)>> {
        use crate::emacs_core::eval::{Channel, UndoTarget};
        let slab = context.owner().slab()?;
        Some(
            slab.records_of(id)
                .map(|record| {
                    let channel = match record.channel {
                        Channel::Default => ObservedOwnerChannel::Default,
                        Channel::BufferLocal(buffer) => ObservedOwnerChannel::BufferLocal(buffer),
                    };
                    let undo = match record.undo {
                        UndoTarget::Inherited { suspended: None } => {
                            ObservedOwnerUndo::InheritedNone
                        }
                        UndoTarget::Inherited {
                            suspended: Some(value),
                        } => ObservedOwnerUndo::InheritedSuspended(value.get()),
                        UndoTarget::Previous(value) => ObservedOwnerUndo::Previous(value.get()),
                        UndoTarget::Captured(value) => ObservedOwnerUndo::Captured(value.get()),
                        UndoTarget::Retired => ObservedOwnerUndo::Retired,
                    };
                    (channel, undo)
                })
                .collect(),
        )
    }

    /// Canonical value on the default channel. `Channel` stays crate-private.
    pub fn owner_canonical_default_for_test(
        context: &mut Context,
        id: neovm_value::intern::SymId,
    ) -> neovm_value::value::Value {
        use crate::emacs_core::eval::Channel;
        context.owner_canonical_value(id, Channel::Default)
    }

    /// Canonical value on one buffer-local channel. `Channel` stays crate-private.
    pub fn owner_canonical_buffer_local_for_test(
        context: &mut Context,
        id: neovm_value::intern::SymId,
        buffer: neovm_edit::buffer::BufferId,
    ) -> neovm_value::value::Value {
        use crate::emacs_core::eval::Channel;
        context.owner_canonical_value(id, Channel::BufferLocal(buffer))
    }

    /// Park this owner. The parked token is opaque; only
    /// [`resume_owner_for_test`] consumes it. `ParkedOwner` stays crate-private.
    #[allow(private_interfaces)]
    pub fn park_owner_for_test(context: &mut Context) -> crate::emacs_core::eval::ParkedOwner {
        context.park_owner()
    }

    /// Resume an owner parked by [`park_owner_for_test`].
    #[allow(private_interfaces)]
    pub fn resume_owner_for_test(
        context: &mut Context,
        parked: crate::emacs_core::eval::ParkedOwner,
    ) {
        context.resume_owner(parked);
    }

    /// FENCE: drop a Green World's thread state. `green_teardown` stays
    /// pub(crate).
    pub fn green_teardown_for_test(ctx: &mut Context) {
        ctx.green_teardown();
    }

    /// Plain copy of one main-native wait event. The scheduler log stays
    /// crate-private.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ObservedMainNativeWait {
        Released,
        PhysicalBlockEntered,
        PhysicalBlockReturned,
        Reacquired,
    }

    /// FENCE: copied owner-park count. The registry stays inside Green.
    pub fn parked_owner_len_for_test(ctx: &Context) -> usize {
        ctx.parked_owner_len_for_test()
    }

    /// FENCE: whether every parked owner and host record is gone.
    pub fn parked_owners_empty_for_test(ctx: &Context) -> bool {
        ctx.parked_owners_empty_for_test()
    }

    /// FENCE: whether main's owner batch is parked.
    pub fn parked_contains_main_for_test(ctx: &Context) -> bool {
        ctx.parked_contains_main_for_test()
    }

    /// FENCE: park this owner as runnable. `Wait` stays crate-private.
    pub fn green_park_runnable_for_test(ctx: &mut Context) -> Result<(), neovm_value::error::Flow> {
        ctx.green_park_runnable_for_test()
    }

    /// FENCE: start Green threads. The start-error enum stays crate-private.
    pub fn start_green_threads_for_test(ctx: &mut Context) -> Result<(), String> {
        ctx.start_green_threads_for_test()
    }

    /// FENCE: copied main-native wait log.
    pub fn main_native_wait_events_for_test(ctx: &Context) -> Vec<ObservedMainNativeWait> {
        ctx.main_native_wait_events_for_test()
            .into_iter()
            .map(|event| match event {
                crate::emacs_core::eval::MainNativeWaitObservation::Released => {
                    ObservedMainNativeWait::Released
                }
                crate::emacs_core::eval::MainNativeWaitObservation::PhysicalBlockEntered => {
                    ObservedMainNativeWait::PhysicalBlockEntered
                }
                crate::emacs_core::eval::MainNativeWaitObservation::PhysicalBlockReturned => {
                    ObservedMainNativeWait::PhysicalBlockReturned
                }
                crate::emacs_core::eval::MainNativeWaitObservation::Reacquired => {
                    ObservedMainNativeWait::Reacquired
                }
            })
            .collect()
    }

    /// Which terminal the next routed host request settles with.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum HostInterruptionForTest {
        /// The scheduler delivers a quit to the waiting owner.
        Quit,
        /// The session closes under the request.
        HostClosed,
    }

    /// FENCE: the next host request a Green worker routes to main settles
    /// with INTERRUPTION instead of running its host half (a quit or a
    /// closing session delivered during a live hop). Test-support only.
    /// S3b.1 hop-roots: start FORM on a new Green worker bound to the Lisp
    /// variable VAR, and return once main has SERVED that worker's next host
    /// call while the worker is still parked at the call's return, before it
    /// reads anything it kept across the hop. The caller then changes shared
    /// state and collects (`gc_collect_exact`, a cons churn) on main, and
    /// joins VAR. Main's own Context is parked while it serves, so this
    /// window, not the serve itself, is where a row can run Lisp and GC.
    /// Panics (fails the row) if the worker never hops or finishes first.
    pub fn park_worker_at_next_host_call_return_for_test(ctx: &mut Context, var: &str, form: &str) {
        let before = ctx.served_host_calls_for_test();
        ctx.hold_next_served_requester_for_test();
        ctx.eval_str(&format!("(setq {var} (make-thread (lambda () {form})))"))
            .expect("spawn the worker");
        for _ in 0..64 {
            if ctx.served_host_calls_for_test() > before {
                break;
            }
            ctx.eval_str("(thread-yield)").expect("yield to the worker");
        }
        assert!(
            ctx.served_host_calls_for_test() > before,
            "the worker made no host call"
        );
        assert_eq!(
            ctx.eval_str(&format!("(thread-live-p {var})"))
                .expect("thread-live-p"),
            neovm_value::value::Value::T,
            "the worker finished before main regained its turn: no parked window"
        );
    }

    /// Let the worker VAR parked by
    /// [`park_worker_at_next_host_call_return_for_test`] run on to its next
    /// host call, and return once main has served that one, the worker
    /// parked again at its return (for a Value that only exists after an
    /// earlier hop). Panics as the parking helper does.
    pub fn advance_parked_worker_to_next_host_call_return_for_test(ctx: &mut Context, var: &str) {
        let before = ctx.served_host_calls_for_test();
        ctx.hold_next_served_requester_for_test();
        for _ in 0..64 {
            if ctx.served_host_calls_for_test() > before {
                break;
            }
            ctx.eval_str("(thread-yield)").expect("yield to the worker");
        }
        assert!(
            ctx.served_host_calls_for_test() > before,
            "the worker made no further host call"
        );
        assert_eq!(
            ctx.eval_str(&format!("(thread-live-p {var})"))
                .expect("thread-live-p"),
            neovm_value::value::Value::T,
            "the worker finished before main regained its turn: no parked window"
        );
    }

    /// Host requests main has started to serve in CTX's World (test-only):
    /// a row's proof that a worker's host call crossed the hop.
    pub fn served_host_calls_for_test(ctx: &Context) -> u64 {
        ctx.served_host_calls_for_test()
    }

    pub fn interrupt_next_host_call_for_test(ctx: &Context, interruption: HostInterruptionForTest) {
        ctx.interrupt_next_host_call_for_test(matches!(
            interruption,
            HostInterruptionForTest::Quit
        ));
    }

    /// Test-only helper (S3b.3 N-c): return the numeric `ThreadKey` id of the
    /// thread stored in Lisp variable `var`.
    pub fn thread_id_of_for_test(ctx: &Context, var: &str) -> u64 {
        let value = ctx
            .eval_symbol(var)
            .unwrap_or_else(|_| panic!("expected thread variable {var}"));
        crate::emacs_core::threads::expect_thread_id(&ctx.threads, &value)
            .unwrap_or_else(|_| panic!("expected thread value in {var}"))
    }

    /// Test-only helper (S3b.3 S1 / N-c): fail the next `retire_parked_roots`
    /// call for `thread_id` (`None` disables). Key-scoped so other threads'
    /// retirements (main, sibling workers) are unaffected.
    pub fn fail_next_parked_root_retirement_for_thread_for_test(thread_id: Option<u64>) {
        Context::fail_next_parked_root_retirement_for_thread_for_test(thread_id);
    }

    /// Test-only helper (S3b.3 R1): defer `MainJob` dispatch until at least
    /// `min_queued` `MainJob` requests are concurrently queued in `Reserved`
    /// (`0` disables), so a multi-worker test can deterministically prove two
    /// workers entered their pre-hop path before main drained either job.
    pub fn defer_main_job_until_queued_for_test(ctx: &Context, min_queued: usize) {
        ctx.defer_main_job_until_queued_for_test(min_queued);
    }

    /// FENCE: install the fixture GC handshake. The private completion
    /// record stays in the host service; only the worker thread id is forwarded.
    pub fn install_host_fixture_completion_for_test(
        ctx: &Context,
        sender: std::sync::mpsc::Sender<std::thread::ThreadId>,
        count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) {
        ctx.install_host_fixture_completion_for_test(sender, count);
    }

    /// FENCE: finish the fixture GC. A stage error is the same `error` signal
    /// the eval test built. `HostRootError` stays crate-private.
    pub fn finish_host_fixture_gc_for_test(ctx: &Context) -> Result<(), neovm_value::error::Flow> {
        ctx.finish_host_fixture_gc_for_test()
    }

    /// FENCE: unlock the mutex Value. The `MutexHandle` newtype stays
    /// pub(crate); the lookup and the unlock happen here.
    pub fn green_mutex_unlock_value_for_test(
        ctx: &mut Context,
        mutex: &neovm_value::value::Value,
    ) -> neovm_value::error::EvalResult {
        let handle = ctx
            .threads()
            .mutex_id_from_handle(mutex)
            .expect("same-World mutex argument");
        ctx.green_mutex_unlock(handle)
    }

    /// FENCE: the decoder's acceptance verdict. `validate_gnu_bytecode` stays
    /// pub(crate).
    pub fn validate_gnu_bytecode_for_test(
        bytecodes: &[u8],
    ) -> Result<(), crate::emacs_core::bytecode::decode::DecodeError> {
        crate::emacs_core::bytecode::decode::validate_gnu_bytecode(bytecodes)
    }

    /// FENCE: full-decode counter. The counter stays pub(crate).
    #[cfg(any(test, feature = "test-support"))]
    pub fn full_decode_count_for_test() -> usize {
        crate::emacs_core::bytecode::decode::full_decode_count_for_test()
    }

    /// FENCE: whether this build decodes GNU bytecode eagerly.
    pub fn eager_gnu_bytecode_for_test() -> bool {
        crate::emacs_core::bytecode::chunk::eager_gnu_bytecode()
    }

    /// FENCE: lazy GNU decode counter. The counter stays pub(crate).
    #[cfg(any(test, feature = "test-support"))]
    pub fn lazy_gnu_decode_count_for_test() -> usize {
        crate::emacs_core::bytecode::chunk::lazy_gnu_decode_count_for_test()
    }

    /// FENCE: the make-byte-code validate-only override. The setter stays
    /// pub(crate).
    #[cfg(any(test, feature = "test-support"))]
    pub fn force_make_byte_code_validate_only_for_test(on: bool) {
        crate::emacs_core::builtins::symbols::force_make_byte_code_validate_only_for_test(on);
    }

    // Signed knob tokens for re-homed compiler tests. Each converts to the
    // pub(crate) original inside this module. Eval's own tests keep calling
    // the originals. No `TestOptAdmit::ALL`: callers use `TestOptAdmit::parts`. Fields stay pub(crate).

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum TestDirectSitesMode {
        All,
        Unbounded,
        SelfOnly,
    }

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    pub struct TestDirectShapes {
        pub(crate) optional: bool,
        pub(crate) rest: bool,
        pub(crate) constant: bool,
        pub(crate) framed: bool,
    }

    #[cfg(feature = "jit")]
    impl TestDirectShapes {
        pub const OFF: Self = Self {
            optional: false,
            rest: false,
            constant: false,
            framed: false,
        };
        pub const ALL: Self = Self {
            optional: true,
            rest: true,
            constant: true,
            framed: true,
        };
    }

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum TestDirectSelfHeat {
        #[default]
        Off,
        Seen,
        Hot,
    }

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum TestInline2Mode {
        #[default]
        Off,
        Named,
        Closure,
        Hof,
        All,
    }

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    pub struct TestInlineVars {
        pub(crate) read: bool,
        pub(crate) set: bool,
        pub(crate) bind: bool,
    }

    #[cfg(feature = "jit")]
    impl TestInlineVars {
        pub const OFF: Self = Self {
            read: false,
            set: false,
            bind: false,
        };
        pub const ALL: Self = Self {
            read: true,
            set: true,
            bind: true,
        };
        pub const DEFAULT: Self = Self {
            read: true,
            set: false,
            bind: false,
        };

        /// Fields stay pub(crate). Cross-crate construction uses this Copy constructor.
        pub fn parts(read: bool, set: bool, bind: bool) -> Self {
            Self { read, set, bind }
        }
    }

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    pub struct TestMirReach {
        pub(crate) dead: bool,
    }

    #[cfg(feature = "jit")]
    impl TestMirReach {
        pub const OFF: Self = Self { dead: false };
        pub const ALL: Self = Self { dead: true };
    }

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum TestOptMode {
        #[default]
        Legacy,
        Off,
        Opt,
    }

    /// Full literal only. There is no `ALL` constant.
    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct TestOptAdmit {
        pub(crate) args: bool,
        pub(crate) env: bool,
        pub(crate) vars: bool,
        pub(crate) binds: bool,
        pub(crate) switch: bool,
        pub(crate) handlers: bool,
    }

    #[cfg(feature = "jit")]
    impl TestOptAdmit {
        /// Fields stay pub(crate). Cross-crate construction uses this Copy constructor.
        pub fn parts(
            args: bool,
            env: bool,
            vars: bool,
            binds: bool,
            switch: bool,
            handlers: bool,
        ) -> Self {
            Self {
                args,
                env,
                vars,
                binds,
                switch,
                handlers,
            }
        }
    }

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum TestOptPasses {
        All,
        FoldBoolRepsReads,
        AllWithPrimitiveOverride { sink: bool },
    }

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum TestRegallocPolicy {
        Auto,
        Full,
    }

    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum TestLeafAbi {
        Memory,
        Register { arity: u8 },
    }




































    /// FENCE: bytecode-frame count. `bc_frames` stays pub(crate).
    pub fn bc_frames_len_for_test(ctx: &Context) -> usize {
        ctx.bc_frames.len()
    }

    /// FENCE: JIT bind-stack depth. `jit_bind_stack` stays pub(crate).
    pub fn jit_bind_stack_len_for_test(ctx: &Context) -> usize {
        ctx.jit_bind_stack.len()
    }



    /// FENCE: run `body` on a fresh stack segment and restore the caller's
    /// limit. `grow_tracking_jit_limit` stays pub(crate).
    pub fn grow_tracking_jit_limit_for_test<R>(
        ctx: &mut Context,
        segment: usize,
        body: impl FnOnce(&mut Context) -> R,
    ) -> R {
        crate::emacs_core::eval::native_stack::grow_tracking_jit_limit(
            ctx,
            Context::jit_stack_limit_mut,
            segment,
            body,
        )
    }

    /// FENCE: the red-zone constant, as a number. The const stays pub(crate).
    pub fn jit_stack_red_zone_for_test() -> usize {
        crate::emacs_core::eval::native_stack::JIT_STACK_RED_ZONE
    }

    /// FENCE: this thread's stack-limit address. The helper stays pub(crate).
    pub fn jit_stack_limit_here_for_test() -> usize {
        crate::emacs_core::eval::native_stack::jit_stack_limit_here()
    }



    /// FENCE: the identity of a null entry or leaf pointer.
    #[cfg(feature = "jit")]
    pub fn null_identity_for_test() -> LeafIdentity {
        LeafIdentity::from_address(0)
    }








    /// FENCE: whether this mutex Value is owned by the current thread.
    /// `MutexHandle` stays pub(crate).
    pub fn mutex_owned_by_current_for_test(
        ctx: &Context,
        mutex: &neovm_value::value::Value,
    ) -> bool {
        let handle = ctx
            .threads()
            .mutex_id_from_handle(mutex)
            .expect("same-World mutex argument");
        ctx.threads().mutex_owned_by_current_thread(handle)
    }







    /// FENCE: optional count of a stack parameter shape.
    /// `StackParamShapeExt` stays pub(crate).
    #[cfg(any(test, feature = "test-support"))]
    pub fn stack_param_optional_for_test(
        shape: crate::emacs_core::bytecode::StackParamShape,
    ) -> Option<usize> {
        use crate::emacs_core::bytecode::function_slots::StackParamShapeExt as _;
        shape.optional()
    }

    /// FENCE: the formal bindings of a dynamic arglist, in GNU walk order.
    /// `FormalCursor` stays pub(crate). The walk finishes each binding and
    /// stops at the cursor's end, so the returned list is the whole arglist.
    #[cfg(any(test, feature = "test-support"))]
    pub fn dynamic_formal_bindings_for_test(
        arglist: crate::emacs_core::bytecode::DynamicArglist,
    ) -> Vec<neovm_value::tagged::bytecode::function_slots::FormalBinding> {
        use crate::emacs_core::bytecode::function_slots::DynamicArglistExt as _;
        let mut cursor = arglist.invocation();
        let mut out = Vec::new();
        loop {
            match cursor.next_binding().expect("formal walk") {
                Some(binding) => {
                    cursor.finish_binding().expect("finish binding");
                    out.push(binding);
                }
                None => return out,
            }
        }
    }

    /// FENCE: JIT bind-stack reserve. The vec stays pub(crate).
    pub fn jit_bind_stack_reserve_for_test(ctx: &mut Context, additional: usize) {
        ctx.jit_bind_stack.reserve(additional);
    }

    /// FENCE: clear the JIT bind stack. The vec stays pub(crate).
    pub fn clear_jit_bind_stack_for_test(ctx: &mut Context) {
        ctx.jit_bind_stack.clear();
    }

    /// FENCE: whether the JIT bind stack is empty.
    pub fn jit_bind_stack_is_empty_for_test(ctx: &Context) -> bool {
        ctx.jit_bind_stack.is_empty()
    }

    /// FENCE: JIT root-stack top. The field stays pub(crate).
    pub fn jit_root_stack_top_for_test(ctx: &Context) -> usize {
        ctx.jit_root_stack_top
    }



    /// Widening-hub token (#1871/#1877(1)): the flonum compile mode.
    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum TestFlonumMode {
        #[default]
        Off,
        OpLocal,
        Resident,
    }



    /// Widening-hub token (#1871/#1877(1)): the profit-gate test policy.
    #[cfg(feature = "jit")]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum TestProfitPolicy {
        #[default]
        Runtime,
        Enforce,
        Bypass,
    }






    /// FENCE: force the interpreter-only tier policy on a borrowed VM. The
    /// VM is exclusively borrowed for the call; the policy field never
    /// crosses the fence.
    #[cfg(feature = "jit")]
    pub fn force_interpreter_only_for_test(vm: &mut crate::emacs_core::bytecode::Vm) {
        vm.force_interpreter_only_for_test();
    }



































    /// FENCE: write the JIT stack-limit word. The field stays pub(crate).
    pub fn set_jit_stack_limit_for_test(ctx: &mut Context, limit: usize) {
        ctx.jit_stack_limit = limit;
    }




    /// FENCE: owned GNU byte-offset map. The trait that reads it stays
    /// pub(crate). `GnuByteOffsetMapEntry` is the existing public entry.
    #[cfg(any(test, feature = "test-support"))]
    pub fn executable_gnu_byte_offset_map_for_test(
        function: &crate::emacs_core::bytecode::ByteCodeFunction,
    ) -> Option<Vec<crate::emacs_core::bytecode::chunk::GnuByteOffsetMapEntry>> {
        use crate::emacs_core::bytecode::ByteCodeFunctionExt as _;
        function
            .executable_gnu_byte_offset_map()
            .map(|map| map.to_vec())
    }


    /// FENCE: shipped alias rows as `(name, source, authority is World)`.
    /// `InventoryEntry` and `AliasTarget` stay pub(crate).
    #[cfg(any(test, feature = "test-support"))]
    pub fn shipped_alias_rows_for_test(
        ctx: &crate::emacs_core::eval::Context,
    ) -> Vec<(&'static str, &'static str, bool)> {
        crate::emacs_core::subr::effect_catalog::shipped_alias_rows_for_test(ctx)
    }

    /// FENCE: the live function cell of `name` resolves to World authority.
    /// `AliasTarget` stays pub(crate).
    #[cfg(any(test, feature = "test-support"))]
    pub fn alias_authority_is_world_for_test(
        ctx: &crate::emacs_core::eval::Context,
        name: &str,
    ) -> bool {
        crate::emacs_core::subr::effect_catalog::alias_authority_is_world_for_test(ctx, name)
    }

    /// FENCE: primitive inventory names. `InventoryEntry` stays pub(crate).
    #[cfg(any(test, feature = "test-support"))]
    pub fn primitive_inventory_names_for_test() -> Vec<&'static str> {
        crate::emacs_core::subr::effect_catalog::primitive_inventory_names_for_test()
    }























}


/// Re-homed jit switch_dispatch BOOT-FULL batch: copied MIR-build verdict.
#[cfg(feature = "jit")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirBuildVerdictCopy {
    Ok,
    BadOperand,
    StackUnderflow,
    Unsupported(&'static str),
    Other(String),
}

/// Re-homed jit switch_dispatch BOOT-FULL batch: the independent MIR rebuild
/// of one body, with and without its GNU byte-offset map.
#[cfg(feature = "jit")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirBuildCopy {
    pub has_offset_map: bool,
    pub with_map: MirBuildVerdictCopy,
    pub without_map: MirBuildVerdictCopy,
}


/// Re-homed jit switch_dispatch BOOT-FULL batch: copied leaf observations.
#[cfg(feature = "jit")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledLeafCopy {
    pub tier_name: &'static str,
    pub mir_verdict: Option<String>,
}






/// Re-homed jit fixture body (V1 one-home; nine eval test files plus the
/// moved spec pair use it). Crate-private: the only cross-crate route is the
/// authority delegates above.
#[cfg(all(feature = "jit", any(test, feature = "test-support")))]
pub(crate) mod jit_fixture {
    use crate::emacs_core::bytecode::value_api::TaggedValueBytecodeExt;
    use crate::emacs_core::eval::Context;
    use neovm_value::intern::intern;
    use neovm_value::value::Value;

    /// Root parsed fixture forms and preparation operands on their owning
    /// evaluator, including when a public error or assertion unwinds this
    /// loader.
    struct FixtureRoots<'a> {
        ev: &'a mut Context,
        scope: crate::emacs_core::eval::SpecpdlRootScopeState,
    }

    impl<'a> FixtureRoots<'a> {
        fn new(ev: &'a mut Context) -> Self {
            let scope = ev.save_specpdl_roots();
            Self { ev, scope }
        }
    }

    impl Drop for FixtureRoots<'_> {
        fn drop(&mut self) {
            self.ev.restore_specpdl_roots(self.scope);
        }
    }



}

/// Test-support `aset` over a caller-owned Bare argument slice (K1 fence-ask
/// item 11). This never widens `builtin_aset`/`builtin_aset_args`: the Bare
/// policy is exactly the one the cfg(test) Vec form uses.
pub fn builtin_aset_args_bare(
    args: &[neovm_value::value::Value],
) -> neovm_value::error::EvalResult {
    crate::emacs_core::builtins::collections::builtin_aset_args(
        crate::emacs_core::builtins::collections::ArraySymbolSource::Bare,
        args,
    )
}

/// Owned plain-data summary of what a file pdump's raw mmap sections carry.
///
/// The section-coverage oracle asserts only these flags/counts; no loader,
/// decoder or image handle escapes the reader below.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawSectionInventory {
    pub symbol_table_present: bool,
    pub object_starts_present: bool,
    pub object_extra_objects: usize,
    pub obarray_symbols: usize,
    pub charset_payload_bytes: usize,
    pub coding_systems_payload_bytes: usize,
    pub face_table_payload_bytes: usize,
    pub buffers_payload_bytes: usize,
    pub roots_payload_bytes: usize,
    pub autoloads_payload_bytes: usize,
    pub runtime_state_present: bool,
}

/// The ONE copied inspection route for the re-homed section-coverage oracle:
/// run every production section loader over a loaded file image and return
/// the owned summary above. The loaders, their decoded types and the image
/// handle all stay inside this crate; failures keep the production loader's
/// own panic messages.
pub fn raw_section_inventory_for_test(
    image: &crate::emacs_core::pdump::mmap_image::LoadedMmapImage,
) -> RawSectionInventory {
    use crate::emacs_core::pdump::mmap_image::DumpSectionKind;
    let section = |kind: DumpSectionKind| image.section(kind);

    let symbol_table_present = section(DumpSectionKind::SymbolTable).is_some();
    let object_starts_present = section(DumpSectionKind::ObjectStarts).is_some();
    let object_extra_objects = {
        let payload = section(DumpSectionKind::ObjectExtra).expect("object-extra section");
        crate::emacs_core::pdump::object_extra::load_object_extra(payload)
            .expect("object extra")
            .len()
    };
    let obarray_symbols = {
        let payload = section(DumpSectionKind::Obarray).expect("obarray section");
        crate::emacs_core::pdump::obarray_image::load_obarray_section(payload)
            .expect("obarray")
            .symbols
            .len()
    };
    let charset_payload_bytes = {
        let payload = section(DumpSectionKind::CharsetRegistry).expect("charset-registry section");
        let _charset = crate::emacs_core::pdump::charset_image::load_charset_section(payload)
            .expect("charset registry");
        payload.len()
    };
    let coding_systems_payload_bytes = {
        let payload = section(DumpSectionKind::CodingSystems).expect("coding-systems section");
        let _coding_systems =
            crate::emacs_core::pdump::coding_system_image::load_coding_system_section(payload)
                .expect("coding systems");
        payload.len()
    };
    let face_table_payload_bytes = {
        let payload = section(DumpSectionKind::FaceTable).expect("face-table section");
        let _faces = crate::emacs_core::pdump::face_image::load_face_table_section(payload)
            .expect("face table");
        payload.len()
    };
    let buffers_payload_bytes = {
        let payload = section(DumpSectionKind::Buffers).expect("buffers section");
        let _buffers = crate::emacs_core::pdump::buffer_image::load_buffer_manager_section(payload)
            .expect("buffers");
        payload.len()
    };
    let roots_payload_bytes = {
        let payload = section(DumpSectionKind::Roots).expect("roots section");
        let _roots =
            crate::emacs_core::pdump::roots_image::load_roots_section(payload).expect("roots");
        payload.len()
    };
    let autoloads_payload_bytes = {
        let payload = section(DumpSectionKind::Autoloads).expect("autoloads section");
        let _autoloads = crate::emacs_core::pdump::autoloads_image::load_autoloads_section(payload)
            .expect("autoloads");
        payload.len()
    };
    {
        let payload = section(DumpSectionKind::RuntimeManagers).expect("runtime-managers section");
        let _runtime_managers =
            crate::emacs_core::pdump::runtime_managers_image::load_runtime_managers_section(
                payload,
            )
            .expect("runtime managers");
    }
    let runtime_state_present = section(DumpSectionKind::RuntimeState).is_some();

    RawSectionInventory {
        symbol_table_present,
        object_starts_present,
        object_extra_objects,
        obarray_symbols,
        charset_payload_bytes,
        coding_systems_payload_bytes,
        face_table_payload_bytes,
        buffers_payload_bytes,
        roots_payload_bytes,
        autoloads_payload_bytes,
        runtime_state_present,
    }
}

