//! Heap writes and allocation inline in JIT code (levers P0.7 and P0.8):
//! the stores `setcar`, `setcdr` and `aset` (of a plain vector or record)
//! make, done in place instead of in `neovm_jit_setcar`/`_setcdr`/`_aset`;
//! and conses and float boxes bumped out of the heap's open allocation
//! regions instead of `neovm_jit_cons`/`neovm_jit_make_float`.
//!
//! The write barrier starts with one owner-address window
//! (`tagged::gc::BarrierWindow`), which the heap publishes into its
//! `JitHeapState` at every change of collector state. Compiled code reads it
//! through `vmctx -> Context.tagged_heap -> jit` and stores inline only when
//! the owner lies outside it and its remaining gate accepts the store.
//! Concurrent marking or owner tracking makes the window ALL; a dump
//! partition uses the image span. Non-conses test their logged header.
//! An old generational cons additionally marks its card, with no slow
//! path. A refusal takes the unchanged shim, which signals, records and
//! stores.
//!
//! Why a plain store is sound outside the window: the window is ALL for the
//! whole life of a concurrent mark (`launch_concurrent_mark` publishes it
//! before the GC thread can read anything and `join_concurrent_mark` only
//! clears it after the thread has exited), so an inline store never races a
//! collector read; the next mark's start handshake (a channel send) orders
//! it before any. With generations enabled, an old owned cons outside the
//! window additionally dirties its card, which the next minor scans.
//!
//! Allocation: `JitHeapState` also holds each class's region cursor and
//! limit (`tagged::gc::alloc_region`), which the Rust allocator bumps too.
//! A site loads both, bumps the cursor when the region has room and writes
//! the new object's fields; an exhausted (or closed: both 0) region takes
//! the unchanged shim, which refills through the Rust allocator. The region
//! was charged to the consing counters and, for conses allocated while the
//! heap allocates black, pre-marked when it was granted, so the site
//! neither counts nor marks. The cursor is reloaded at every site, never
//! cached across a call: a shim or safe point in between may have closed
//! the region. No site reaches a safe point (the shim contract).
//!
//! A body containing an inline site dereferences its vmctx: see
//! [`inline_heap_sites`] and `CompiledLeaf::needs_vmctx`.

use super::jit_layout::CONTEXT_TAGGED_HEAP_OFFSET;
use super::jit_layout::heap::{
    CONS_INTERVAL_HEADER_OFFSET, FLOAT_SLOT_BYTES, GC_HEADER_COLLECTION_OBSERVED_OFFSET,
    GC_HEADER_RIPTIDE_STATE_OFFSET, HEAP_JIT_BARRIER_LEN, HEAP_JIT_BARRIER_LO, HEAP_JIT_CONS_CUR,
    HEAP_JIT_CONS_LIM, HEAP_JIT_CONS_NEXT_INTERVAL, HEAP_JIT_FLOAT_CUR, HEAP_JIT_FLOAT_LIM,
    HEAP_JIT_NEWBORN_CONS_HEADER, POSSIBLY_BLACK,
};
use super::*;

/// Branch preference owned by one compilation. It counts decoded explicit
/// Cons store sites, never observes Lisp state, and adds no runtime metadata.
/// A single site favours its range proof; multiple sites favour the retained
/// exact old-cell proof before admitting their independent fresh-cell range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ConsStoreProbeOrder {
    #[default]
    RangeFirst,
    ExactFirst,
}

impl ConsStoreProbeOrder {
    #[doc(hidden)]
    pub fn for_ops(ops: &[Op]) -> Self {
        if ops
            .iter()
            .filter(|op| matches!(op, Op::Setcar | Op::Setcdr))
            .take(2)
            .count()
            > 1
        {
            Self::ExactFirst
        } else {
            Self::RangeFirst
        }
    }

    #[doc(hidden)]
    pub fn probes(self) -> [ConsStoreProbe; 2] {
        match self {
            Self::RangeFirst => [ConsStoreProbe::Range, ConsStoreProbe::Exact],
            Self::ExactFirst => [ConsStoreProbe::Exact, ConsStoreProbe::Range],
        }
    }
}

#[derive(Clone, Copy)]
enum ConsStoreProbe {
    Exact,
    Range,
}

/// Compiler-owned store domain. Cons exemptions never admit vector/record
/// slots, whose native gate uses its own observation hull. No runtime state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativeStoreOwner {
    Cons,
    Slots,
}

thread_local! {
    /// Inline heap sites emitted in the function being lowered.
    static INLINE_HEAP_SITES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Start the inline-heap-site count for a new function.
pub(crate) fn inline_heap_sites_reset() {
    INLINE_HEAP_SITES.with(|c| c.set(0));
}

/// Inline heap sites emitted since the last [`inline_heap_sites_reset`]: a
/// function with any reads the heap through its vmctx, so it must never be
/// entered with a null one.
pub(crate) fn inline_heap_sites() -> u32 {
    INLINE_HEAP_SITES.with(|c| c.get())
}

/// Inline stores emitted, process-wide, so a test can tell "the inline path
/// answered" from "the emitter declined and the shim answered".
#[cfg(debug_assertions)]
pub(crate) static INLINE_HEAP_STORES_EMITTED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn note_inline_site() {
    INLINE_HEAP_SITES.with(|c| c.set(c.get() + 1));
}

/// Load the `*const TaggedHeap` off a `*mut Context`. The box is assigned
/// only by the context's constructors, so the pointer never changes.
pub(crate) fn load_heap_ptr(fb: &mut FunctionBuilder, vmctx: ClifValue) -> ClifValue {
    fb.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        vmctx,
        CONTEXT_TAGGED_HEAP_OFFSET as i32,
    )
}

/// The running context's heap: the entry block's hoisted load when the body
/// has one, else a load at the site.
pub(crate) fn heap_ptr(fb: &mut FunctionBuilder, rt: &RtCtx) -> ClifValue {
    if let Some(heap) = rt.heap {
        return heap;
    }
    let vmctx = fb.use_var(rt.vmctx_var);
    load_heap_ptr(fb, vmctx)
}

/// Branch to `slow` when the owner at untagged address `owner` lies in the
/// published barrier window; leaves the builder in a fresh sealed block on
/// the outside-the-window path. The window is reloaded at every site: a
/// shim or safe point between two sites may have changed it.
fn emit_barrier_window_check(
    fb: &mut FunctionBuilder,
    _rt: &RtCtx,
    heap: ClifValue,
    owner: ClifValue,
    slow: Block,
    _owner_kind: NativeStoreOwner,
) {
    let outside = fb.create_block();
    let flags = MemFlagsData::trusted();
    let lo = fb
        .ins()
        .load(types::I64, flags, heap, HEAP_JIT_BARRIER_LO as i32);
    let len = fb
        .ins()
        .load(types::I64, flags, heap, HEAP_JIT_BARRIER_LEN as i32);
    let offset = fb.ins().isub(owner, lo);
    let inside = fb.ins().icmp(IntCC::UnsignedLessThan, offset, len);
    fb.ins().brif(inside, slow, &[], outside, &[]);
    fb.switch_to_block(outside);
    fb.seal_block(outside);
}

/// Whether GEN1 native stores record collection history for every owner.
/// Off and Eager keep that original GEN1 journal. Observed mode instead uses
/// the GEN0 observed-owner gate: the published barrier window covers every
/// observed owner, whose refusal reaches the shim that journals it, so an
/// accepted inline store needs no history. The remembered-set barrier below
/// is separate and unchanged; history never discharges a GC obligation.
fn gen1_journals_every_store() -> bool {
    !jit_gen0_collection_journal_on() || jit_gen0_collection_journal_eager()
}

/// Record an accepted Cons or VecLike store through the shared store helper.
/// It loads TAGGED_HEAP once and journals in that heap's inline World protocol;
/// no observation-TLS journal or independent generated revision is maintained.
/// This has no Lisp allocation, callback or safe point; it runs the same
/// projected recorder as the interpreter's setter before the actual store.
/// GEN0 calls it only under the collection-journal knob. Knob-off GEN1
/// retains its original tag restoration, indirect call and generated CLIF.
pub(crate) fn emit_collection_write(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    owner: ClifValue,
    tag: usize,
) {
    let tagged = if jit_gen0_collection_journal_on() {
        // Owners are aligned and already untagged. Addition restores the
        // tag and lets Cranelift cancel the cons site's earlier subtraction.
        iadd_imm_p(fb, owner, tag as i64)
    } else {
        bor_imm_p(fb, owner, tag as i64)
    };
    let mut signature = Signature::new(rt.refs.call_conv);
    signature.params.push(AbiParam::new(rt.ptr_ty));
    let signature = fb.import_signature(signature);
    let record = fb.ins().iconst(
        rt.ptr_ty,
        neovm_value::tagged::gc::TaggedHeap::record_compiled_collection_write as *const () as usize
            as i64,
    );
    fb.ins().call_indirect(signature, record, &[tagged]);
}

/// Single-use, owner-bound, slot-bound compile-time admission proving a native
/// Cranelift cons-word store either passed `emit_cons_store_barrier` /
/// `emit_tagged_cons_store_barrier`, passed `emit_explicit_cons_hull_admission`,
/// or initializes a freshly bumped cons cell in `emit_inline_cons`.
///
/// Non-`Copy`, non-`Clone`, `!Send`, `!Sync`; private fields and constructors
/// prevent forging outside this module, and [`emit_cons_word_store`] consumes
/// the token by value so each admission authorizes exactly one store.
#[derive(Debug)]
pub(crate) struct NativeConsStoreAdmission {
    base: ClifValue,
    offset: i32,
    _compiler_thread: std::marker::PhantomData<*const ()>,
}

static_assertions::assert_impl_all!(NativeConsStoreAdmission: std::fmt::Debug);
static_assertions::assert_not_impl_any!(NativeConsStoreAdmission: Copy, Clone, Send, Sync);

impl NativeConsStoreAdmission {
    #[inline]
    fn new_untagged(owner: ClifValue, is_cdr: bool) -> Self {
        let field = if is_cdr {
            ConsCell::CDR_OFFSET
        } else {
            ConsCell::CAR_OFFSET
        };
        Self {
            base: owner,
            offset: field as i32,
            _compiler_thread: std::marker::PhantomData,
        }
    }

    #[inline]
    fn new_tagged(cell: ClifValue, is_cdr: bool) -> Self {
        let field = if is_cdr {
            ConsCell::CDR_OFFSET
        } else {
            ConsCell::CAR_OFFSET
        };
        Self {
            base: cell,
            offset: field as i32 - TAG_CONS as i32,
            _compiler_thread: std::marker::PhantomData,
        }
    }
}

/// The single audited native Cranelift cons-word store emitter.
///
/// Consumes a single-use [`NativeConsStoreAdmission`] bound to the exact cons
/// address and slot that passed the barrier (or fresh-region bump), ensuring no
/// native cons store can bypass the compiled barrier window (`BarrierWindow::ALL`
/// when ITU cons watching is engaged) or redirect to a different owner/slot.
#[inline]
pub(crate) fn emit_cons_word_store(
    fb: &mut FunctionBuilder,
    admission: NativeConsStoreAdmission,
    value: ClifValue,
) {
    fb.ins().store(
        MemFlagsData::trusted(),
        value,
        admission.base,
        admission.offset,
    );
}

/// The single cons-store gate, shared by setcar/setcdr, HOF stores and BLVs.
/// OWNER is an untagged, shape-guarded live cons. Window refusal comes first:
/// mapped cells stay on the shim's persistent mapped set, and marks/tracking
/// (including ITU engaged `BarrierWindow::ALL`) need the shim even when VALUE
/// is a fixnum. Only a proven fixnum skips the GEN1 card mark: a symbol's
/// liveness is tracked in a side table, so a symbol store must dirty the card
/// the minor traces it through.
pub(crate) fn emit_cons_store_barrier(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    owner: ClifValue,
    value: ClifValue,
    value_proof: StoredValueProof,
    is_cdr: bool,
    slow: Block,
) -> NativeConsStoreAdmission {
    emit_cons_store_barrier_core(fb, rt, owner, value, value_proof, slow);
    NativeConsStoreAdmission::new_untagged(owner, is_cdr)
}

/// Tagged-cons variant of [`emit_cons_store_barrier`]: untags `cell` to run the
/// identical barrier check, then binds the single-use [`NativeConsStoreAdmission`]
/// to the tagged `cell` with constant-folded `- TAG_CONS` displacement.
pub(crate) fn emit_tagged_cons_store_barrier(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    cell: ClifValue,
    value: ClifValue,
    value_proof: StoredValueProof,
    is_cdr: bool,
    slow: Block,
) -> NativeConsStoreAdmission {
    let owner = iadd_imm_p(fb, cell, -(TAG_CONS as i64));
    emit_cons_store_barrier_core(fb, rt, owner, value, value_proof, slow);
    NativeConsStoreAdmission::new_tagged(cell, is_cdr)
}

/// 统一 16-bit Riptide + Watch 内联写屏障（24B 有头 Cons 与 VecLike 共享偏移 0 的 4B `GcHeader`）：
/// 小端布局下 `[owner + 0..2]` 为 `(watch_mask << 8) | riptide_state`：
/// - `class == Fixnum`：不引入堆引用，只需单字节检查 `watch_mask (offset 1) != 0`；
/// - `class == NonFixnum`：单次 `uload16(owner, 0) >= POSSIBLY_BLACK (2)` 同时覆盖老/黑态与全部 Watch 位；
/// - `class == None`（动态值）：热路径先做 `uload16(owner, 0) >= 2`，年轻未监听对象直接放行（零 fixnum 标签测试），
///   冷分支再区分 `watch_mask != 0`（必进 slow）与老年代写入动态 fixnum（跳过 slow）。
fn emit_unified_header_store_barrier(
    fb: &mut FunctionBuilder,
    owner: ClifValue,
    value: ClifValue,
    class: Option<StoredValueClass>,
    slow: Block,
) {
    const _: () = assert!(cfg!(target_endian = "little"));
    const _: () = assert!(GC_HEADER_RIPTIDE_STATE_OFFSET == 0);
    const _: () = assert!(GC_HEADER_COLLECTION_OBSERVED_OFFSET == 1);

    let store = fb.create_block();
    match class {
        Some(StoredValueClass::Fixnum) => {
            // 已知 Fixnum 不产生 GC 引用边，仅检查 Byte 1 (`watch_mask`) 是否非零。
            let watch = fb.ins().uload8(
                types::I64,
                MemFlagsData::trusted(),
                owner,
                GC_HEADER_COLLECTION_OBSERVED_OFFSET as i32,
            );
            let is_watched = icmp_imm_p(fb, IntCC::NotEqual, watch, 0);
            fb.ins().brif(is_watched, slow, &[], store, &[]);
        }
        Some(StoredValueClass::NonFixnum) => {
            // 已知非 Fixnum：1 次 16-bit 加载同时覆盖 `riptide_state >= 2` 与 `watch_mask != 0`。
            let combined = fb.ins().uload16(
                types::I64,
                MemFlagsData::trusted(),
                owner,
                GC_HEADER_RIPTIDE_STATE_OFFSET as i32,
            );
            let needs_slow = icmp_imm_p(
                fb,
                IntCC::UnsignedGreaterThanOrEqual,
                combined,
                i64::from(POSSIBLY_BLACK),
            );
            fb.ins().brif(needs_slow, slow, &[], store, &[]);
        }
        None => {
            // 动态值热路径：年轻且未监听对象仅需 1 次 16-bit 加载与比较即直接进入 store。
            let combined = fb.ins().uload16(
                types::I64,
                MemFlagsData::trusted(),
                owner,
                GC_HEADER_RIPTIDE_STATE_OFFSET as i32,
            );
            let needs_check = icmp_imm_p(
                fb,
                IntCC::UnsignedGreaterThanOrEqual,
                combined,
                i64::from(POSSIBLY_BLACK),
            );
            let cold_check = fb.create_block();
            fb.set_cold_block(cold_check);
            fb.ins().brif(needs_check, cold_check, &[], store, &[]);

            fb.switch_to_block(cold_check);
            fb.seal_block(cold_check);
            // `combined >= 256` 等价于 `watch_mask != 0`，立即值写入也必须走 slow 触发 Watch。
            let is_watched = icmp_imm_p(fb, IntCC::UnsignedGreaterThanOrEqual, combined, 256);
            let check_fixnum = fb.create_block();
            fb.set_cold_block(check_fixnum);
            fb.ins().brif(is_watched, slow, &[], check_fixnum, &[]);

            fb.switch_to_block(check_fixnum);
            fb.seal_block(check_fixnum);
            let immediate = super::lowering::fixnum_tag_test(fb, value);
            fb.ins().brif(immediate, store, &[], slow, &[]);
        }
    }
    fb.switch_to_block(store);
    fb.seal_block(store);
}

fn emit_cons_store_barrier_core(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    owner: ClifValue,
    value: ClifValue,
    value_proof: StoredValueProof,
    slow: Block,
) {
    // BLV stores also dereference vmctx here; give them the same heap-identity
    // entry check as ordinary inline cons stores. This is compiler metadata.
    note_inline_site();
    let heap = heap_ptr(fb, rt);
    emit_barrier_window_check(fb, rt, heap, owner, slow, NativeStoreOwner::Cons);
    let journal = gen1_journals_every_store();
    let class = value_proof.class_of(fb, value);
    emit_unified_header_store_barrier(fb, owner, value, class, slow);
    if journal {
        emit_collection_write(fb, rt, owner, TAG_CONS);
    }
}

/// 统一 16-bit Riptide + Watch 软件写屏障（非 Cons 容器槽位版本：Vector / Record 等）。
fn emit_slot_store_barrier(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    heap: ClifValue,
    owner: ClifValue,
    value: ClifValue,
    value_proof: StoredValueProof,
    slow: Block,
) {
    emit_barrier_window_check(fb, rt, heap, owner, slow, NativeStoreOwner::Slots);
    let journal = gen1_journals_every_store();
    let class = value_proof.class_of(fb, value);
    emit_unified_header_store_barrier(fb, owner, value, class, slow);
    if journal {
        emit_collection_write(fb, rt, owner, neovm_value::tagged::value::TAG_VECLIKE);
    }
}

/// Compile-owned proof that the immediately preceding explicit cons guard
/// checked this exact tagged CLIF operand with the store's deopt frame. The
/// guard, including forced deopt, remains the Opt caller's responsibility.
/// Threading: one compilation owns this value; it contains no runtime state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ConsStoreProof {
    #[default]
    Dynamic,
    GuardedCons(ClifValue),
}

/// Whether a stored word can be a fixnum, the one immediate the GEN1
/// remembered-set barrier filters dynamically. Symbols are not filtered: an
/// uninterned symbol's liveness is tracked in a side table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StoredValueClass {
    /// Always a fixnum: the store creates no old-to-young edge.
    Fixnum,
    /// Never a fixnum: the dynamic fixnum-tag test could never skip.
    NonFixnum,
}

/// Compile-owned optimizer fact about the exact tagged CLIF word a store
/// writes. A fact bound to another word (an operand rewritten after the
/// analysis) is ignored. Threading: compiler-owned, with no runtime state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum StoredValueProof {
    #[default]
    Dynamic,
    Proven(ClifValue, StoredValueClass),
}

impl StoredValueProof {
    /// The class of VALUE from this proof or from VALUE's own CLIF shape.
    #[doc(hidden)]
    pub fn class_of(self, fb: &FunctionBuilder, value: ClifValue) -> Option<StoredValueClass> {
        if super::lowering::is_known_fixnum(fb, value) {
            return Some(StoredValueClass::Fixnum);
        }
        if super::lowering::iconst_bits(fb, value).is_some() {
            return Some(StoredValueClass::NonFixnum);
        }
        match self {
            Self::Proven(word, class) if word == value => Some(class),
            Self::Proven(..) | Self::Dynamic => None,
        }
    }
}

/// Immutable compile-time receipt from the actual store-emitter branch.
/// Threading: test compilation owns these scalars; no generated code accesses them.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TestStoreReceipt {
    pub(crate) source_op_pc: u32,
    pub(crate) is_cdr: bool,
    pub(crate) guarded_owner_exact_word: bool,
    pub(crate) stored_fixnum_exact_word: bool,
}

#[cfg(test)]
pub(crate) type TestStoreReceipts = std::rc::Rc<std::cell::RefCell<Vec<TestStoreReceipt>>>;

/// The invocation-owned observer travels with the very proof consumed below.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TestStoreObservation {
    pub(crate) source_op_pc: u32,
    pub(crate) receipts: TestStoreReceipts,
}

/// Every compile-owned fact about one explicit store's operands.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(test), derive(Copy))]
pub(crate) struct StoreProof {
    pub(crate) owner: ConsStoreProof,
    pub(crate) value: StoredValueProof,
    #[cfg(test)]
    pub(crate) test_observation: Option<TestStoreObservation>,
}

#[cfg(test)]
impl StoreProof {
    fn record_test_emission(&self, value: ClifValue, is_cdr: bool, guarded_owner_exact_word: bool) {
        if let Some(observation) = &self.test_observation {
            observation.receipts.borrow_mut().push(TestStoreReceipt {
                source_op_pc: observation.source_op_pc,
                is_cdr,
                guarded_owner_exact_word,
                stored_fixnum_exact_word: matches!(
                    self.value,
                    StoredValueProof::Proven(word, StoredValueClass::Fixnum) if word == value
                ),
            });
        }
    }
}

/// `setcar` (`is_cdr == false`) or `setcdr` of `cell` to `value`, inline —
/// GNU `Bsetcar`/`Bsetcdr`'s `XSETCAR`/`XSETCDR`: a cons outside the barrier
/// window is stored in place, `res` is defined as `value` and control jumps
/// to `merge`; anything else branches to `slow`, where the caller emits the
/// unchanged shim call (the non-cons signal included). Neither op consults
/// the function cell, in GNU or here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_cons_store(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    cell: ClifValue,
    value: ClifValue,
    value_proof: StoredValueProof,
    is_cdr: bool,
    slow: Block,
    res: Variable,
    merge: Block,
) {
    let tag = band_imm_p(fb, cell, TAG_MASK as i64);
    let is_cons = icmp_imm_p(fb, IntCC::Equal, tag, TAG_CONS as i64);
    let typed = fb.create_block();
    fb.ins().brif(is_cons, typed, &[], slow, &[]);
    fb.switch_to_block(typed);
    fb.seal_block(typed);
    emit_inline_cons_store_known_cons(fb, rt, cell, value, value_proof, is_cdr, slow, res, merge);
}

/// Store through an SSA value whose cons identity was already guarded.
/// The caller must keep that identity rooted and immutable until this site;
/// the mutable write-barrier window is still reloaded here. This introduces
/// no runtime state or cross-mutator cache, and shares the ordinary store's
/// barrier, effect, output and instrumentation exactly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_cons_store_known_cons(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    cell: ClifValue,
    value: ClifValue,
    value_proof: StoredValueProof,
    is_cdr: bool,
    slow: Block,
    res: Variable,
    merge: Block,
) {
    // The tag is known, so untagging is a subtract (folds into the store's
    // addressing).
    let ptr = iadd_imm_p(fb, cell, -(TAG_CONS as i64));
    let admission = emit_cons_store_barrier(fb, rt, ptr, value, value_proof, is_cdr, slow);
    emit_cons_word_store(fb, admission, value);
    fb.def_var(res, value);
    fb.ins().jump(merge, &[]);
    #[cfg(debug_assertions)]
    INLINE_HEAP_STORES_EMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Opt-only proof seam. Dynamic or mismatched proofs emit the original main
/// helper; an exact guarded cons emits main's existing known-cons helper.
/// Both routes preserve its window reload, collection revision mutation,
/// output, slow shim and instrumentation unchanged. The value proof reaches
/// only the GEN1 remembered-set filter; GEN0 never reads it.
/// Threading: the proof is compiler-owned, with no shared mutator state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_cons_store_with_proof(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    cell: ClifValue,
    value: ClifValue,
    is_cdr: bool,
    slow: Block,
    res: Variable,
    merge: Block,
    proof: StoreProof,
) {
    if matches!(proof.owner, ConsStoreProof::GuardedCons(checked) if checked == cell) {
        #[cfg(test)]
        proof.record_test_emission(value, is_cdr, true);
        emit_inline_cons_store_known_cons(
            fb,
            rt,
            cell,
            value,
            proof.value,
            is_cdr,
            slow,
            res,
            merge,
        );
    } else {
        #[cfg(test)]
        proof.record_test_emission(value, is_cdr, false);
        emit_inline_cons_store(fb, rt, cell, value, proof.value, is_cdr, slow, res, merge);
    }
}

/// Explicit setcar/setcdr only: keep negative-proof admissions separate from
/// the general barrier's shared outside block. BLV/HOF callers retain their
/// existing helper. This uses the heap's published observation protocol.
/// Off, Eager and GEN1 delegate before making new blocks, and so does a leaf
/// compiled before any collection observation: its stores keep main's hull
/// gate and refuse to the collection shim, which completes any later
/// observation-dependent store. Cold proof blocks there would only perturb
/// the hot loop's register allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_explicit_cons_store_with_proof(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    cell: ClifValue,
    value: ClifValue,
    is_cdr: bool,
    slow: Block,
    res: Variable,
    merge: Block,
    proof: StoreProof,
) {
    emit_inline_cons_store_with_proof(fb, rt, cell, value, is_cdr, slow, res, merge, proof);
}

/// Keep each hull-outside admission adjacent to its store too. The rejected
/// edge is the caller's existing collection shim.
#[allow(clippy::too_many_arguments)]
fn emit_explicit_cons_hull_admission(
    fb: &mut FunctionBuilder,
    heap: ClifValue,
    owner: ClifValue,
    cell: ClifValue,
    value: ClifValue,
    is_cdr: bool,
    res: Variable,
    merge: Block,
    rejected: Block,
) {
    let lo = fb.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        heap,
        HEAP_JIT_BARRIER_LO as i32,
    );
    let len = fb.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        heap,
        HEAP_JIT_BARRIER_LEN as i32,
    );
    let offset = fb.ins().isub(owner, lo);
    let inside = fb.ins().icmp(IntCC::UnsignedLessThan, offset, len);
    let hull_store = fb.create_block();
    fb.ins().brif(inside, rejected, &[], hull_store, &[]);
    fb.switch_to_block(hull_store);
    fb.seal_block(hull_store);
    let admission = NativeConsStoreAdmission::new_tagged(cell, is_cdr);
    emit_direct_admitted_cons_store(fb, admission, value, res, merge);
}

/// Address through the tagged SSA cell so each admitted edge can fold the
/// constant untagging into its store, without an owner merge/register copy.
fn emit_direct_admitted_cons_store(
    fb: &mut FunctionBuilder,
    admission: NativeConsStoreAdmission,
    value: ClifValue,
    res: Variable,
    merge: Block,
) {
    emit_cons_word_store(fb, admission, value);
    fb.def_var(res, value);
    fb.ins().jump(merge, &[]);
}

/// `aset` of a plain vector or record, inline — GNU `Baset`'s in-bytecode
/// `ASET`: owned storage, an in-range fixnum index, an owner outside the
/// barrier window that is not a tenured owner the remembered set still
/// lacks. On success stores `value`,
/// defines `res` as it and jumps to `cont`; anything else branches to
/// `slow`, where the caller emits the unchanged shim call (strings, signals,
/// mapped storage, the barrier's slow path).
///
/// Like GNU `Baset`, this opcode never consults `aset`'s function cell.
///
/// Returns `false`, emitting nothing, when a layout probe fails
/// (`LispValueVec::jit_slice_offsets` / `jit_owned_probe`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_aset(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    array: ClifValue,
    index: ClifValue,
    value: ClifValue,
    value_proof: StoredValueProof,
    slow: Block,
    res: Variable,
    cont: Block,
) -> bool {
    use super::jit_layout::heap::{value_vec_owned_probe, value_vec_slice_offsets};
    if value_vec_slice_offsets().is_none() {
        return false;
    }
    let Some(owned_probe) = value_vec_owned_probe() else {
        return false;
    };
    let Some(super::lowering::PlainSlot { object, slot }) =
        emit_plain_slot_address(fb, array, index, slow, Some(owned_probe))
    else {
        unreachable!("the slice offsets were probed above");
    };
    let heap = heap_ptr(fb, rt);
    emit_slot_store_barrier(fb, rt, heap, object, value, value_proof, slow);
    fb.ins().store(MemFlagsData::trusted(), value, slot, 0);
    fb.def_var(res, value);
    fb.ins().jump(cont, &[]);
    note_inline_site();
    #[cfg(debug_assertions)]
    INLINE_HEAP_STORES_EMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    true
}

/// Inline allocations emitted, process-wide (see
/// [`INLINE_HEAP_STORES_EMITTED`]).
#[cfg(debug_assertions)]
pub(crate) static INLINE_ALLOCS_EMITTED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Bump one object of `stride` bytes out of the region whose cursor and
/// limit sit at heap offsets `cur_off`/`lim_off`: on room, advances the
/// cursor and leaves the builder in the fast block, returning the object's
/// address; otherwise branches to `slow`.
fn emit_region_bump(
    fb: &mut FunctionBuilder,
    heap: ClifValue,
    cur_off: usize,
    lim_off: usize,
    stride: usize,
    slow: Block,
) -> ClifValue {
    let cur = fb
        .ins()
        .load(types::I64, MemFlagsData::trusted(), heap, cur_off as i32);
    let lim = fb
        .ins()
        .load(types::I64, MemFlagsData::trusted(), heap, lim_off as i32);
    // Regions are whole objects, so `cur < lim` iff one is left; a closed
    // region is (0, 0).
    let room = fb.ins().icmp(IntCC::UnsignedLessThan, cur, lim);
    let fast = fb.create_block();
    fb.ins().brif(room, fast, &[], slow, &[]);
    fb.switch_to_block(fast);
    fb.seal_block(fast);
    let next = iadd_imm_p(fb, cur, stride as i64);
    fb.ins()
        .store(MemFlagsData::trusted(), next, heap, cur_off as i32);
    cur
}

/// `(cons car cdr)` 两级内联分配（WebKit JSC Interval-Based FreeList 风格）：
/// 1. Level 1（热路径）：`cons_cur < cons_lim` 时纯指针 bump 切出 1 格；
/// 2. Level 2（次热路径）：当前连续段耗尽但 `cons_next_interval != 0` 时，直接在 JIT 内联
///    读取区间头 `(len_bytes << 32 | offset_to_next_i32)` 跳入同块下一段空闲区间并切出首格，
///    无需退回 `neovm_jit_cons` C 慢路径；
/// 3. Level 3（冷路径）：整批区间耗尽时才调用 `neovm_jit_cons` 触发 refill。
/// 整个过程不触及安全点，无需保存根或重整栈帧。
pub(crate) fn emit_inline_cons(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    car: ClifValue,
    cdr: ClifValue,
) -> ClifValue {
    let cons_stride = core::mem::size_of::<ConsCell>() as i64;
    let fast_bump = fb.create_block();
    let next_iv = fb.create_block();
    let hop_iv = fb.create_block();
    let init_cell = fb.create_block();
    fb.append_block_param(init_cell, types::I64);
    let slow = fb.create_block();
    let merge = fb.create_block();
    fb.append_block_param(merge, types::I64);

    let heap = heap_ptr(fb, rt);
    let cur = fb.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        heap,
        HEAP_JIT_CONS_CUR as i32,
    );
    let lim = fb.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        heap,
        HEAP_JIT_CONS_LIM as i32,
    );
    let room = fb.ins().icmp(IntCC::UnsignedLessThan, cur, lim);
    fb.ins().brif(room, fast_bump, &[], next_iv, &[]);

    // Level 1：最热路径纯 bump（与旧版完全相同的指令数）。
    fb.switch_to_block(fast_bump);
    fb.seal_block(fast_bump);
    let bumped = iadd_imm_p(fb, cur, cons_stride);
    fb.ins().store(
        MemFlagsData::trusted(),
        bumped,
        heap,
        HEAP_JIT_CONS_CUR as i32,
    );
    fb.ins().jump(init_cell, &[BlockArg::Value(cur)]);

    // Level 2 检查：当前连续段耗尽，检查同 region 是否挂有下一段空闲区间。
    fb.switch_to_block(next_iv);
    fb.seal_block(next_iv);
    let iv_head = fb.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        heap,
        HEAP_JIT_CONS_NEXT_INTERVAL as i32,
    );
    let has_iv = fb.ins().icmp_imm(IntCC::NotEqual, iv_head, 0);
    fb.ins().brif(has_iv, hop_iv, &[], slow, &[]);

    // Level 2 执行：内联解码空闲区间头并切出首格，更新 (cons_cur, cons_lim, cons_next_interval)。
    fb.switch_to_block(hop_iv);
    fb.seal_block(hop_iv);
    let packed = fb.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        iv_head,
        CONS_INTERVAL_HEADER_OFFSET,
    );
    let len_bytes = fb.ins().ushr_imm(packed, 32);
    let new_cur = iadd_imm_p(fb, iv_head, cons_stride);
    let new_lim = fb.ins().iadd(iv_head, len_bytes);
    fb.ins().store(
        MemFlagsData::trusted(),
        new_cur,
        heap,
        HEAP_JIT_CONS_CUR as i32,
    );
    fb.ins().store(
        MemFlagsData::trusted(),
        new_lim,
        heap,
        HEAP_JIT_CONS_LIM as i32,
    );
    let off32 = fb.ins().ireduce(types::I32, packed);
    let off64 = fb.ins().sextend(types::I64, off32);
    let is_end = fb.ins().icmp_imm(IntCC::Equal, off64, 0);
    let cand_next = fb.ins().iadd(iv_head, off64);
    let zero = fb.ins().iconst(types::I64, 0);
    let new_next = fb.ins().select(is_end, zero, cand_next);
    fb.ins().store(
        MemFlagsData::trusted(),
        new_next,
        heap,
        HEAP_JIT_CONS_NEXT_INTERVAL as i32,
    );
    fb.ins().jump(init_cell, &[BlockArg::Value(iv_head)]);

    // 共享初始化块：先以 1 条 64-bit 写入初始化 4B GcHeader + 4B aux，再写 car/cdr 并打上 TAG_CONS。
    fb.switch_to_block(init_cell);
    fb.seal_block(init_cell);
    let cell = fb.block_params(init_cell)[0];
    let hdr_word = fb.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        heap,
        HEAP_JIT_NEWBORN_CONS_HEADER as i32,
    );
    fb.ins().store(MemFlagsData::trusted(), hdr_word, cell, 0);
    let car_admission = NativeConsStoreAdmission::new_untagged(cell, false);
    let cdr_admission = NativeConsStoreAdmission::new_untagged(cell, true);
    emit_cons_word_store(fb, car_admission, car);
    emit_cons_word_store(fb, cdr_admission, cdr);
    let tagged = bor_imm_p(fb, cell, TAG_CONS as i64);
    fb.ins().jump(merge, &[BlockArg::Value(tagged)]);

    // Level 3：冷路径，整批区间耗尽时才调用 `neovm_jit_cons`。
    fb.switch_to_block(slow);
    fb.seal_block(slow);
    fb.set_cold_block(slow);
    let cons = rt.refs.get(fb.func, Shim::Cons);
    let call = fb.ins().call(cons, &[car, cdr]);
    let boxed = fb.inst_results(call)[0];
    fb.ins().jump(merge, &[BlockArg::Value(boxed)]);

    fb.switch_to_block(merge);
    fb.seal_block(merge);
    note_inline_site();
    #[cfg(debug_assertions)]
    INLINE_ALLOCS_EMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    fb.block_params(merge)[0]
}

/// Box the `f64` `value` inline:
/// 1. 热路径优先零堆分配编码为自标记内联浮点（`0b1111 + rotl(6)`，覆盖 `[2^-62, 2^65)` 与 `±0.0`）；
/// 2. 极端值冷路径从打开的 `float_arena` region 分配 16B 对齐 `FloatObj`（`0b0111`），
///    region 耗尽时再回落调用 `neovm_jit_make_float`。
pub(crate) fn emit_inline_box_float(
    fb: &mut FunctionBuilder,
    rt: &RtCtx,
    value: ClifValue,
) -> ClifValue {
    use super::jit_layout::heap::FLOAT_VALUE_OFFSET;
    let slow_region = fb.create_block();
    let merge = fb.create_block();
    fb.append_block_param(merge, types::I64);
    fb.set_cold_block(slow_region);

    super::lowering::emit_try_box_inline_float(fb, value, slow_region, merge);

    fb.switch_to_block(slow_region);
    fb.seal_block(slow_region);
    let slow_shim = fb.create_block();
    fb.set_cold_block(slow_shim);
    let heap = heap_ptr(fb, rt);
    let slot = emit_region_bump(
        fb,
        heap,
        HEAP_JIT_FLOAT_CUR,
        HEAP_JIT_FLOAT_LIM,
        FLOAT_SLOT_BYTES,
        slow_shim,
    );
    fb.ins()
        .store(MemFlagsData::trusted(), value, slot, FLOAT_VALUE_OFFSET);
    let tagged = bor_imm_p(
        fb,
        slot,
        neovm_value::tagged::value::TAG_BOXED_FLOAT as i64,
    );
    fb.ins().jump(merge, &[BlockArg::Value(tagged)]);

    fb.switch_to_block(slow_shim);
    fb.seal_block(slow_shim);
    let make_float = rt.refs.get(fb.func, Shim::MakeFloat);
    let call = fb.ins().call(make_float, &[value]);
    let boxed = fb.inst_results(call)[0];
    fb.ins().jump(merge, &[BlockArg::Value(boxed)]);

    fb.switch_to_block(merge);
    fb.seal_block(merge);
    note_inline_site();
    #[cfg(debug_assertions)]
    INLINE_ALLOCS_EMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    fb.block_params(merge)[0]
}

/// Box `value` at a hot site: inline when the function allows it
/// (`RtCtx::inline_alloc`), else the `neovm_jit_make_float` call.
pub(crate) fn box_f64(fb: &mut FunctionBuilder, rt: &RtCtx, value: ClifValue) -> ClifValue {
    if rt.inline_alloc {
        emit_inline_box_float(fb, rt, value)
    } else {
        let make_float = rt.refs.get(fb.func, Shim::MakeFloat);
        let call = fb.ins().call(make_float, &[value]);
        fb.inst_results(call)[0]
    }
}

/// Whether a baseline body's inline heap sites justify loading the heap
/// pointer once at entry: two sites, or one inside a loop (the root-window
/// hoisting rule). `float_site` says whether the op at a pc is a
/// `Float`-feedback arithmetic site (which boxes its result).
pub(crate) fn hoist_heap_ptr(
    ops: &[Op],
    has_back_edge: bool,
    inline_alloc: bool,
    float_site: impl Fn(usize) -> bool,
) -> bool {
    let sites = ops
        .iter()
        .enumerate()
        .filter(|&(pc, op)| op_is_inline_heap_site(op, inline_alloc, &float_site, pc))
        .count();
    sites >= 2 || (sites == 1 && has_back_edge)
}

/// Whether the baseline lowers the `op` at `pc` with an inline heap site
/// (JIT only).
fn op_is_inline_heap_site(
    op: &Op,
    inline_alloc: bool,
    float_site: &impl Fn(usize) -> bool,
    pc: usize,
) -> bool {
    match op {
        Op::Setcar | Op::Setcdr | Op::Aset => jit_inline_heap_write_on(),
        Op::Cons => inline_alloc,
        Op::Add | Op::Sub | Op::Mul | Op::Div => inline_alloc && float_site(pc),
        _ => super::inline_vars::op_reads_heap_window(op),
    }
}

/// Carrier park: clear the inline-heap-site count.
pub(crate) fn reset_carrier_tls() {
    INLINE_HEAP_SITES.with(|slot| slot.set(0));
}

/// Debug-only carrier TLS fingerprint for this module's classified records.
#[cfg(debug_assertions)]
pub(crate) fn carrier_tls_fingerprint(h: &mut u64) {
    neovm_value::tls_fingerprint::mix(h, INLINE_HEAP_SITES.with(|slot| slot.get() as u64));
}

#[cfg(test)]
mod hull_admission_tests {
    use super::*;
    use cranelift_codegen::ir::UserFuncName;
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_frontend::FunctionBuilderContext;
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::{Linkage, Module};
    use neovm_value::tagged::gc::{
        BarrierWindow, TaggedHeap, clear_tagged_heap_if_installed, set_tagged_heap,
    };
    use neovm_value::tagged::mutate::{
        ConsPrepareDecision, ConsSlot, ConsWriteSink, ConsWriteSinkVtable, ConsWriteTicket,
    };
    use neovm_value::tagged::value::{TAG_MASK, TaggedValue};
    use std::ptr::NonNull;

    unsafe extern "C" fn nop_prepare(_: NonNull<()>, _: usize, _: ConsSlot) -> ConsPrepareDecision {
        ConsPrepareDecision::Unwatched
    }
    unsafe extern "C" fn nop_premark(_: NonNull<()>, _: usize, _: ConsSlot, _: ConsWriteTicket) {}
    unsafe extern "C" fn nop_publish(_: NonNull<()>, _: usize, _: ConsSlot, _: ConsWriteTicket) {}
    unsafe extern "C" fn nop_cancel(_: NonNull<()>, _: ConsWriteTicket) {}
    unsafe extern "C" fn nop_bump(_: NonNull<()>, _: usize, _: ConsSlot) {}
    unsafe extern "C" fn nop_complete(_: NonNull<()>, _: usize, _: ConsSlot) {}

    static NOP_VTABLE: ConsWriteSinkVtable = ConsWriteSinkVtable {
        prepare: nop_prepare,
        premark: nop_premark,
        publish: nop_publish,
        cancel: nop_cancel,
        bump_overflow: nop_bump,
        complete_overflow: nop_complete,
    };

    /// M-3.1 dynamic hull-admission row: compile `emit_explicit_cons_hull_admission`
    /// into real native machine code and verify it admits inline stores when
    /// `HEAP_JIT_BARRIER == NONE` and refuses to `rejected` (never storing
    /// inline) once ITU engages (`HEAP_JIT_BARRIER == ALL`).
    #[test]
    fn m3_hull_admission_native_code_admits_when_disengaged_and_rejects_when_itu_engaged() {
        let mut flag_builder = settings::builder();
        flag_builder.set("opt_level", "speed").expect("opt_level");
        let isa_builder = cranelift_native::builder().expect("host ISA");
        let isa = isa_builder
            .finish(settings::Flags::new(flag_builder))
            .expect("finish ISA");
        let mut module = JITModule::new(JITBuilder::with_isa(
            isa,
            cranelift_module::default_libcall_names(),
        ));

        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64)); // heap
        sig.params.push(AbiParam::new(types::I64)); // owner (untagged)
        sig.params.push(AbiParam::new(types::I64)); // cell (tagged)
        sig.params.push(AbiParam::new(types::I64)); // value
        sig.returns.push(AbiParam::new(types::I64)); // 1 = admitted, 0 = rejected

        let func_id = module
            .declare_function("hull_admission_probe", Linkage::Local, &sig)
            .expect("declare probe");
        let mut ctx = module.make_context();
        ctx.func.signature = sig;
        ctx.func.name = UserFuncName::user(0, func_id.as_u32());

        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = fb.create_block();
            fb.append_block_params_for_function_params(entry);
            fb.switch_to_block(entry);
            fb.seal_block(entry);

            let heap = fb.block_params(entry)[0];
            let owner = fb.block_params(entry)[1];
            let cell = fb.block_params(entry)[2];
            let value = fb.block_params(entry)[3];
            let res = fb.declare_var(types::I64);
            let merge = fb.create_block();
            let rejected = fb.create_block();

            emit_explicit_cons_hull_admission(
                &mut fb, heap, owner, cell, value, false, res, merge, rejected,
            );

            fb.switch_to_block(merge);
            fb.seal_block(merge);
            let one = fb.ins().iconst(types::I64, 1);
            fb.ins().return_(&[one]);

            fb.switch_to_block(rejected);
            fb.seal_block(rejected);
            let zero = fb.ins().iconst(types::I64, 0);
            fb.ins().return_(&[zero]);

            fb.finalize(module.target_config());
        }

        module.define_function(func_id, &mut ctx).expect("define");
        module.clear_context(&mut ctx);
        module.finalize_definitions().expect("finalize");
        let code = module.get_finalized_function(func_id);
        let probe: unsafe extern "C" fn(*const TaggedHeap, usize, usize, usize) -> i64 =
            unsafe { std::mem::transmute(code) };

        let mut heap = TaggedHeap::new();
        let sink = ConsWriteSink::new(heap.heap_identity(), 1, &NOP_VTABLE, NonNull::dangling());
        let _ = unsafe { heap.install_cons_write_sink(sink) };
        set_tagged_heap(&mut heap);
        let cell = heap.alloc_cons(TaggedValue::fixnum(1), TaggedValue::NIL);
        let owner = cell.bits() & !TAG_MASK;
        assert_eq!(heap.jit_barrier_window_for_test(), BarrierWindow::NONE);

        // Disengaged (NONE): hull admission stores inline and returns 1.
        let r_open = unsafe { probe(&heap, owner, cell.bits(), TaggedValue::fixnum(10).bits()) };
        assert_eq!(r_open, 1);
        assert_eq!(cell.cons_car(), TaggedValue::fixnum(10));

        // Engaged (ALL): exact same compiled native hull code rejects to slow path (returns 0)
        // and MUST NOT touch `cell.car`.
        unsafe { heap.set_itu_cons_engaged(true) }.expect("engage ITU");
        assert_eq!(heap.jit_barrier_window_for_test(), BarrierWindow::ALL);
        let r_engaged = unsafe { probe(&heap, owner, cell.bits(), TaggedValue::fixnum(99).bits()) };
        assert_eq!(
            r_engaged, 0,
            "engaged ALL window must reject hull-admitted store"
        );
        assert_eq!(
            cell.cons_car(),
            TaggedValue::fixnum(10),
            "rejected hull store must not mutate cons word inline"
        );

        unsafe { heap.set_itu_cons_engaged(false) }.expect("disengage ITU");
        unsafe { clear_tagged_heap_if_installed(&heap) };
    }
}
