//! Collector state and the per-cycle remembered-set protocol (P3.1 G2).
//! Mutator-owned logs and caches are reached through MutatorGcState.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GenerationCycle {
    Major,
    Minor,
}

pub(super) struct GenState {
    /// Constructor-frozen generational verifier (`NEOVM_GC_VERIFY_GENERATIONAL=1`).
    pub(super) verify: bool,
    pub(super) cycle: GenerationCycle,
    /// Full scope lasts until every deferred sweep cursor completes.
    pub(super) major_in_progress: bool,
    pub(super) old_sweep_pending: *mut BoxedVecLikeHeader,
    /// Newly traced young headers, including weak/finalizer fixpoints.
    pub(super) promo: Vec<*mut GcHeader>,
    /// Collector-owned residual Box old list; links use BoxedVecLikeHeader accessors.
    pub(super) old_objects: *mut BoxedVecLikeHeader,
    pub(super) old_bytes: usize,
    /// Constructor-read limits and exact ordinary-old bytes after a major.
    pub(super) pacing_knobs: knobs::GenerationalPacingKnobs,
    pub(super) old_bytes_after_major: usize,
    pub(super) old_cons_count: usize,
    /// Working R: drained at the stop-all boundary, rooted until termination.
    pub(super) r_seed: Vec<TaggedValue>,
}

impl GenState {
    pub(super) fn new() -> Self {
        Self {
            verify: std::env::var("NEOVM_GC_VERIFY_GENERATIONAL").as_deref() == Ok("1"),
            cycle: GenerationCycle::Major,
            major_in_progress: false,
            old_sweep_pending: std::ptr::null_mut(),
            promo: Vec::new(),
            old_objects: std::ptr::null_mut(),
            old_bytes: 0,
            pacing_knobs: knobs::generational_pacing_knobs(),
            old_bytes_after_major: 0,
            old_cons_count: 0,
            r_seed: Vec::new(),
        }
    }
}

impl TaggedHeap {
    #[inline]
    pub(super) fn old_cons_trailer(
        &self,
        owner: TaggedValue,
    ) -> Option<(&ConsBlockTrailer, usize)> {
        if !owner.is_cons() || self.owner_is_mapped(owner) {
            return None;
        }
        let ptr = owner.gc_cons_ptr();
        if !ConsBlock::ptr_is_cell_aligned(ptr) {
            return None;
        }
        let base = ConsBlock::block_base_for_ptr(ptr);
        let block = match self.chunk_map.as_ref() {
            Some(map) => {
                let entry = map.get(ptr as usize);
                entry
                    .is(ChunkClass::Cons)
                    .then(|| &self.cons_blocks[entry.index()])
            }
            None => self
                .cons_block_index_by_base
                .get(&base)
                .map(|&i| &self.cons_blocks[i]),
        }?;
        Some((block.trailer(), ConsBlock::index_of_ptr(ptr)))
    }

    /// Called with every mutator stopped and every barrier append complete.
    /// Mapped dedup is local to each mutator; this drain deduplicates across
    /// all registered mutators. Today the iterator yields exactly one.
    #[cold]
    #[inline(never)]
    pub(super) fn seed_generational_remembered(&mut self, _stopped: &StoppedWorldProof<'_>) {
        self.publish_persistent_remembered_world_stopped();
        debug_assert!(self.generational.r_seed.is_empty());
        let mut owners = Vec::new();
        let mut seen = FxHashSet::default();
        for mutator in self.mutators_mut() {
            mutator.remembered_cache.fill(0);
            for owner in mutator.remset.drain(..) {
                if seen.insert(owner.bits()) {
                    owners.push(owner);
                }
            }
        }
        self.generational.r_seed = owners;
        for i in 0..self.generational.r_seed.len() {
            let owner = self.generational.r_seed[i];
            self.push_value_children_to_gray(owner, "generational-remembered");
        }
    }

    /// Merge current-mutator persistent additions only under collector
    /// exclusion. A future stop-all handshake must precede this drain.
    #[cold]
    #[inline(never)]
    pub(super) fn publish_persistent_remembered_world_stopped(&mut self) {
        let mut additions = Vec::new();
        for mutator in self.mutators_mut() {
            additions.extend(mutator.r_mapped_seen.drain());
        }
        self.mapped_remembered.extend(additions);
    }

    /// Whether a remembered non-cons owner carries a heap-owned `GcHeader`
    /// whose `remembered` claim must be checked and cleared at a stop.
    ///
    /// Mapped pdump objects have no heap-owned `remembered` claim; they are
    /// tracked via `r_mapped_seen` / `mapped_remembered` instead. For
    /// `HashTableObj`, `header.flags.boxed()` is authoritative (`with_boxed()`
    /// has only two call sites — `TaggedHeap::link_veclike` and parallel owner
    /// linking in `cons_storage.rs` — and `HashTableObj` has no arena page
    /// class). Checking `!self.owner_is_mapped(owner) || header.flags.boxed()`
    /// keeps all stopped clearers symmetric with `TableMut::edit` even if a
    /// heap-boxed object's address falls inside a non-contiguous
    /// `[dump_addr_lo, dump_addr_hi)` span.
    ///
    /// # Safety
    /// `owner` must be a live, initialized non-cons heap or mapped object
    /// retained through the current stopped collection before sweep.
    pub(super) unsafe fn remembered_owner_has_header_claim(
        &self,
        owner: TaggedValue,
    ) -> Option<*const GcHeader> {
        if owner.is_cons() {
            return None;
        }
        let addr = Self::value_heap_addr(owner)?;
        let header = addr as *const GcHeader;
        // SAFETY: caller guarantees `owner` points to a live initialized `GcHeader`.
        if !self.owner_is_mapped(owner) || unsafe { (*header).is_boxed() } {
            Some(header)
        } else {
            None
        }
    }

    /// Clear a remembered non-cons owner's `header.remembered` claim when the
    /// owner carries a heap-owned header claim. Shared by every stopped
    /// clearer (`reset_generational_remembered_world_stopped` and
    /// `trace_collection_work_world_stopped` in `mutator_registration::collection`).
    /// Both hold a `StoppedWorldProof`.
    ///
    /// # Safety
    /// All mutators/appenders are stopped, the collector holds exclusive heap
    /// access before sweep, and `owner` names a live remembered object.
    pub(super) unsafe fn clear_remembered_header_world_stopped(
        &self,
        _stopped: &StoppedWorldProof<'_>,
        owner: TaggedValue,
    ) {
        // SAFETY: caller upholds stop-all exclusion and live-owner contract.
        if let Some(header) = unsafe { self.remembered_owner_has_header_claim(owner) } {
            // SAFETY: all appenders are stopped and no header has been freed yet.
            unsafe { &*header }.clear_remembered();
        }
    }

    /// Reset claims before a major traces old objects, and at termination
    /// after P-all. No owner is freed until this drain is complete. Facts
    /// appended during the later cooperative sweep belong to the next cycle.
    #[cold]
    #[inline(never)]
    pub(super) fn reset_generational_remembered_world_stopped(
        &mut self,
        stopped: &StoppedWorldProof<'_>,
    ) {
        self.publish_persistent_remembered_world_stopped();
        let mut owners = std::mem::take(&mut self.generational.r_seed);
        for mutator in self.mutators_mut() {
            owners.append(&mut mutator.remset);
            mutator.remembered_cache.fill(0);
        }
        for owner in owners {
            // Owned conses are remembered by Riptide state, never logged in remset.
            debug_assert!(
                !owner.is_cons() || self.owner_is_mapped(owner),
                "an owned cons in the remembered set"
            );
            // SAFETY: all appenders are stopped, and no header has been freed.
            unsafe { self.clear_remembered_header_world_stopped(stopped, owner) };
        }
    }

    #[cfg(debug_assertions)]
    pub(super) fn debug_assert_remembered_membership(&self, owner: TaggedValue) {
        debug_assert!(
            self.remembered_membership_is_valid(owner),
            "remembered owner absent from R, R_seed and mapped_remembered: {owner:?}"
        );
    }

    /// Exercise the same invariant in tests even when debug assertions are off.
    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn assert_remembered_membership_for_test(&self, owner: TaggedValue) {
        assert!(
            self.remembered_membership_is_valid(owner),
            "remembered owner absent from R, R_seed and mapped_remembered: {owner:?}"
        );
    }

    #[cfg(any(any(test, feature = "test-support"), debug_assertions))]
    fn remembered_membership_is_valid(&self, owner: TaggedValue) -> bool {
        // SAFETY: `owner` is a live heap or mapped object checked under stop/test.
        let Some(header) = (unsafe { self.remembered_owner_has_header_claim(owner) }) else {
            return true;
        };
        let header = unsafe { &*header };
        !header.is_remembered()
            || self.mapped_remembered.contains(&owner.bits())
            || self
                .generational
                .r_seed
                .iter()
                .any(|value| value.bits() == owner.bits())
            || self
                .mutators()
                .any(|m| m.remset.iter().any(|value| value.bits() == owner.bits()))
            || self
                ._satb_layout_reserve
                .parallel_remembered_contains(owner.bits())
    }
}

/// Minor admission belongs to the serialized, stopped heap owner. Residual
/// major marking must finish before a new cycle may reset any collector state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[doc(hidden)]
pub enum MinorCollectionAdmissionError {
    #[error("the heap has unfinished collector work")]
    CollectorBusy,
}

static_assertions::assert_impl_all!(MinorCollectionAdmissionError: Send, Sync, std::fmt::Debug);

/// Parallel capture failures remain separate from the legacy admission enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(super) enum ParallelMinorAdmissionError {
    #[error(transparent)]
    Admission(#[from] MinorCollectionAdmissionError),
    #[error(transparent)]
    Capture(#[from] super::young_registry::YoungRegistryError),
}

impl TaggedHeap {
    /// Future global stop-all-mutators handshake belongs before this entry:
    /// join the collector, park every mutator and wait for all barrier appends.
    /// Minors and an active major mark are mutually exclusive, including the
    /// residual major after a worker joins or an unpublished capture drops.
    #[cold]
    #[inline(never)]
    /// # Safety
    ///
    /// Starts a minor cycle that later frees unmarked young objects. The
    /// caller supplies a live [`StoppedWorldProof`] bound to this heap and
    /// holds the only live heap borrow.
    #[doc(hidden)]
    pub unsafe fn begin_minor_collection(
        &mut self,
        stopped: &StoppedWorldProof<'_>,
    ) -> Result<(), MinorCollectionAdmissionError> {
        stopped.assert_stopped(self, "begin_minor_collection");
        // Admission precedes EVERY mutation, even for a GEN0 heap. Joining a
        // worker alone does not finish its major's residual mark or sweep.
        self.check_minor_admission()?;
        assert!(
            !self.has_unfinished_concurrent_mark(),
            "minor stop-all excludes unfinished concurrent marking"
        );
        debug_assert!(
            !self.mark_in_progress && !self.generational.major_in_progress,
            "minor stop-all excludes concurrent and unfinished major marking"
        );
        self.close_alloc_regions();
        // SAFETY: the existing collector caller retains stopped ownership;
        // no callbacks, allocation safepoints or mutator resumes occur here.
        unsafe { scan_contract::SingleMutatorWorld::from_heap(self) }
            .with_stopped_heap(|heap, proof| {
                // SAFETY: admission proved collector quiescence before any
                // mutation. Every mutator is stopped and its regions are closed;
                // minor marking/promotion stays in this same stopped extent.
                let mut logs = super::young_registry::StoppedYoungLogs::new(
                    &mut heap._satb_layout_reserve,
                    proof,
                )
                .expect("minor admission returned every young-only loan");
                let mut stopped = unsafe { heap.cons_allocator.stopped_world() };
                if heap.generational.verify {
                    stopped
                        .verify_young_at_begin(&heap.cons_blocks, &mut logs)
                        .expect("minor verifier uses this heap canonical registry");
                }
                // Freeze young logs before mark clearing; promotion hands this set to sweep.
                let _ = stopped
                    .capture_minor(&mut logs)
                    .expect("minor capture uses this heap canonical registry");
            })
            .expect("minor admission returned every young-only loan");
        self.begin_captured_minor_marking(stopped);
        Ok(())
    }

    #[inline(always)]
    pub(super) fn check_minor_admission(&mut self) -> Result<(), MinorCollectionAdmissionError> {
        facade_mark::CollectorQuiescence::check(self)
            .map_err(|_| MinorCollectionAdmissionError::CollectorBusy)?;
        Ok(())
    }

    /// The real parallel job already captured all published young payloads.
    /// Never enter the serial registry again: it cannot resolve peer IDs.
    #[cold]
    pub(super) fn begin_parallel_minor_collection(
        &mut self,
        stopped: &StoppedWorldProof<'_>,
        capture: super::cons_allocator::CapturedParallelYoung,
        _proof: &scan_contract::ParallelStoppedMutatorsProof<'_>,
    ) -> Result<(), ParallelMinorAdmissionError> {
        stopped.assert_stopped(self, "begin_parallel_minor_collection");
        self.check_minor_admission()?;
        capture.check_heap(self.heap_identity())?;
        if self.generational.verify {
            // SAFETY: the matching real parallel proof remains borrowed by
            // this job; all regions are closed, and capture already drained
            // EVERY peer payload into allocator-owned mark work. This bridge
            // only verifies the now-canonical work, never captures peer logs.
            unsafe { scan_contract::SingleMutatorWorld::from_heap(self) }.with_stopped_heap(
                |heap, proof| {
                    let logs = super::young_registry::StoppedYoungLogs::new(
                        &mut heap._satb_layout_reserve,
                        proof,
                    )?;
                    // SAFETY: the same complete stopped extent and unique
                    // heap loan exclude all allocators throughout this check.
                    let allocator = unsafe { heap.cons_allocator.stopped_world() };
                    allocator.verify_young_at_begin(&heap.cons_blocks, &logs)
                },
            )??;
        }
        self.begin_captured_minor_marking(stopped);
        Ok(())
    }

    #[inline(always)]
    fn begin_captured_minor_marking(&mut self, stopped: &StoppedWorldProof<'_>) {
        self.generational.cycle = GenerationCycle::Minor;
        self.generational.promo.clear();
        self.incremental_mark_us = 0;
        self.pace_mark_start = None;
        self.pace_mark_start_bytes = self.bytes_since_gc();
        self.begin_collection_with(stopped, false);
        {
            // STW Minor（Sticky Eden）由 Riptide 本地 Remembered Set 驱动，无后台 Marker，零 membarrier IPI。
            self.riptide_begin_eden_cycle();
            if self.partition_dump && self.dump_blackened {
                self.seed_mapped_remembered();
            }
            let _ = self
                .riptide_drain_dirty_into_gray_queue(riptide_bridge::RiptideDrainSync::StwNoFence);
        }
        self.mark_in_progress = true;
    }

    /// Marking and all fixpoints execute on the stopped mutator, then eager
    /// promotion arms the ordinary cooperative sweep. No mutator runs between
    /// tracing a survivor and setting its generation bit.
    #[cold]
    #[inline(never)]
    /// # Safety
    ///
    /// Promotes survivors and starts the sweep that frees the rest. The
    /// caller supplies a live [`StoppedWorldProof`] bound to this heap and
    /// holds the only live heap borrow from the matching
    /// [`Self::begin_minor_collection`].
    #[doc(hidden)]
    pub unsafe fn complete_minor_collection(&mut self, stopped: &StoppedWorldProof<'_>) {
        stopped.assert_stopped(self, "complete_minor_collection");
        self.assert_no_owner_cons_reserves();
        assert!(self.generational.cycle == GenerationCycle::Minor);
        self.close_alloc_regions();
        let bytes_before = self.live_bytes;
        self.incremental_drain_all();
        // SAFETY: this entry owns the minor cycle's sweep and forwards `stopped`.
        unsafe { self.incremental_finish(stopped, bytes_before, std::time::Instant::now()) };
    }

    #[inline]
    pub(super) fn is_minor_collection(&self) -> bool {
        self.generational.cycle == GenerationCycle::Minor
    }

    /// # Safety
    /// `header` must point to a valid, live [`GcHeader`] owned by this heap.
    #[inline]
    pub(super) unsafe fn note_minor_survivor(&mut self, header: *mut GcHeader) {
        if !unsafe { (*header).is_tenured() } {
            self.generational.promo.push(header);
        }
    }

    #[inline]
    pub(super) fn is_generational_major_marking(&self) -> bool {
        self.generational.major_in_progress && self.mark_in_progress
    }

    /// P-all: traced headers plus every mutator's black births. The marker
    /// has joined; no mutator can publish a store until this finishes.
    #[cold]
    #[inline(never)]
    pub(super) fn promote_survivors_world_stopped(&mut self, stopped: &StoppedWorldProof<'_>) {
        // Refuse before moving promotion buffers or changing any old bits.
        // SAFETY: the caller retains the existing stopped-owner contract.
        unsafe { scan_contract::SingleMutatorWorld::from_heap(self) }
            .ensure_young_logs_stopped()
            .expect("promotion requires every young-only loan returned");
        if self.is_minor_collection() && self.generational.verify {
            // Every mutator is stopped and the weak/finalizer fixpoints are
            // complete. Check before promotion could hide a missing mark and
            // before any sweep can reclaim the missed young child.
            // An unmarked young child first: that is the missed barrier
            // itself. A marked one behind a clean card was reached another
            // way, but the next minor would miss it.
            self.verify_dump_partition();
            self.verify_old_cons_edges_riptide_world_stopped(stopped);
        }
        let partition_first = self.partition_dump && !self.dump_blackened;
        let mut headers = std::mem::take(&mut self.generational.promo);
        for mutator in self.mutators() {
            headers.extend(mutator.black_born.iter().copied());
            for region in &mutator.black_born_regions {
                headers.extend(region.float_headers());
            }
        }
        let mut newly_promoted_header_bytes = 0usize;
        // The first partition's promotion walk owns non-cons classification,
        // including survivors of a late-loaded image.
        if !partition_first {
            for ptr in headers {
                let header = unsafe { &mut *ptr };
                if !header.is_tenured() {
                    debug_assert!(header.is_marked_at(self.mark_parity));
                    header.promote_to_old_generation();
                    let image_resident = header.is_image_resident();
                    // SAFETY: `ptr` is a live surviving object visited during world-stopped promotion.
                    let bytes = unsafe { self.collector_object_bytes(ptr) };
                    // Image provenance excludes this storage even before a
                    // partition cycle makes it permanent. Runtime hash
                    // backing joins the completed census separately.
                    if !image_resident {
                        self.generational.old_bytes =
                            self.generational.old_bytes.saturating_add(bytes);
                    }
                    newly_promoted_header_bytes = newly_promoted_header_bytes.saturating_add(bytes);
                }
            }
        }
        let major = self.generational.major_in_progress;
        let mut promoted = 0;
        // SAFETY: the existing collector caller retains stopped ownership;
        // no callbacks, allocation safepoints or mutator resumes occur here.
        unsafe { scan_contract::SingleMutatorWorld::from_heap(self) }
            .with_stopped_heap(|heap, proof| {
                let old_count;
                // SAFETY: all mutators remain parked, regions closed, and any
                // major worker joined through promotion and flag/work handoff.
                let mut logs = super::young_registry::StoppedYoungLogs::new(
                    &mut heap._satb_layout_reserve,
                    proof,
                )
                .expect("promotion requires every young-only loan returned");
                let mut stopped = unsafe { heap.cons_allocator.stopped_world() };
                if major {
                    let mut total = 0;
                    for block in &heap.cons_blocks {
                        promoted += block.promote_major_world_stopped();
                        let block_old = block.count_old();
                        stopped.record_major_old_count(ConsBlockBase::of(block), block_old);
                        total += block_old;
                    }
                    old_count = total;
                } else {
                    // 真并发 Eden 期间 Mutator 在新块/旧块上新切出的黑 Cons 块一并吸收后统一晋升与清扫。
                    stopped
                        .absorb_concurrent_minor_pending(&mut logs)
                        .expect("concurrent minor pending absorb uses this heap canonical registry");
                    // The cloned frozen bases cost O(young); unlike count_old,
                    // this does no mark/old-bitmap work in untouched old blocks.
                    let work = stopped.capture_work_snapshot();
                    for base in work {
                        let index = heap.cons_block_index_by_base[&base.addr()];
                        let newly_old = heap.cons_blocks[index].promote_marked_world_stopped();
                        stopped.record_minor_promoted(base, newly_old);
                        promoted += newly_old;
                    }
                    old_count = heap.generational.old_cons_count + promoted;
                }
                heap.generational.old_cons_count = old_count;
                stopped
                    .finish_promotion(
                        heap.generational.cycle,
                        &heap.cons_blocks,
                        old_count,
                        &mut logs,
                    )
                    .expect("promotion uses this heap canonical registry");
                if heap.generational.verify {
                    stopped
                        .verify_after_promotion(&heap.cons_blocks, &mut logs)
                        .expect("promotion verifier uses this heap canonical registry");
                }
            })
            .expect("promotion requires every young-only loan returned");
        if self.generational.verify {
            self.verify_age_mirror_world_stopped(stopped);
        }
        let newly_promoted_cons_bytes = promoted.saturating_mul(size_of::<ConsCell>());
        self.generational.old_bytes = self
            .generational
            .old_bytes
            .saturating_add(newly_promoted_cons_bytes);
        self.record_generation_promoted_bytes(
            newly_promoted_header_bytes.saturating_add(newly_promoted_cons_bytes),
        );
        #[cfg(feature = "gc-memory-telemetry")]
        memory_telemetry::note_promotion(
            self,
            newly_promoted_header_bytes.saturating_add(newly_promoted_cons_bytes),
        );
        if !partition_first {
            self.clear_black_births_world_stopped(stopped);
            self.riptide.young_vectors.clear();
        }
    }

    /// Clear only after ordinary P-all or the first permanent splice. GEN-4
    /// prevents a new collection until deferred first-partition promotion ends.
    #[cold]
    #[inline(never)]
    pub(super) fn clear_black_births_world_stopped(&mut self, _stopped: &StoppedWorldProof<'_>) {
        for mutator in self.mutators_mut() {
            debug_assert!(mutator.black_cons_region_start.is_none());
            debug_assert!(mutator.black_float_region_start.is_none());
            mutator.black_born.clear();
            mutator.black_born_regions.clear();
        }
    }

    #[inline]
    pub(super) fn cons_block_live_count(&self, block: &ConsBlock) -> usize {
        block.count_live_generational()
    }

    #[inline]
    pub(super) fn old_noncons_bytes(&self) -> usize {
        self.generational
            .old_bytes
            .saturating_sub(self.generational.old_cons_count * size_of::<ConsCell>())
    }

    /// Add a promoted Box survivor to the old list under collector exclusion.
    #[inline]
    pub(super) unsafe fn link_old_object_world_stopped(
        &mut self,
        _stopped: &StoppedWorldProof<'_>,
        ptr: *mut BoxedVecLikeHeader,
    ) {
        let header = unsafe { &mut *ptr };
        debug_assert!(header.gc.is_tenured() && !header.gc.is_permanent());
        header.gc.marked.store(UNMARKED_AT_REST, Ordering::Relaxed);
        header.set_gc_link_world_stopped(self.generational.old_objects);
        self.generational.old_objects = ptr;
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn value_is_old_for_test(&self, value: TaggedValue) -> bool {
        if let Some((trailer, index)) = self.old_cons_trailer(value) {
            trailer.is_old(index)
        } else {
            self.value_is_tenured(value)
        }
    }

    /// Whether VALUE, an owned cons, reads old in its inline `GcHeader.riptide_state`
    /// that the write barrier tests.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn cons_age_is_old_for_test(&self, value: TaggedValue) -> bool {
        let _ = self.old_cons_trailer(value).expect("owned cons");
        let cell = value.gc_cons_ptr();
        // SAFETY: `old_cons_trailer` proved `value` belongs to a live owned `ConsBlock`.
        unsafe {
            (*cell).header.riptide_state.load(Ordering::Relaxed)
                != crate::tagged::riptide::DEFINITELY_WHITE
        }
    }

    /// 检查 `owner` 是否已被 Riptide 写屏障标记为脏（兼容原有测试命名）。
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn owner_card_is_dirty_for_test(&self, owner: TaggedValue) -> bool {
        self.riptide_owner_is_dirty(owner)
    }

    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn remembered_log_len_for_test(&self) -> usize {
        self.mutators().map(|m| m.remset.len()).sum()
    }
}

impl TaggedHeap {
    /// 校验老年代自有 Cons 指向年轻代子对象的每条边都曾被 Riptide 写屏障捕获。
    /// 运行在 `NEOVM_GC_VERIFY_GENERATIONAL=1` 校验模式下、晋升之前、所有 Mutator 已停止时。
    #[cold]
    #[inline(never)]
    pub(super) fn verify_old_cons_edges_riptide_world_stopped(
        &self,
        _stopped: &StoppedWorldProof<'_>,
    ) {
        for block in &self.cons_blocks {
            for word in 0..cons_mark_words(block.next_index()) {
                let mut old = block.trailer().old_word(word);
                while old != 0 {
                    let index = word * CONS_MARK_BITS_PER_WORD + old.trailing_zeros() as usize;
                    old &= old - 1;
                    // SAFETY: 本堆老年代 Cons 槽位必然存活。
                    let cell = unsafe { block.cells_ptr().add(index) };
                    // SAFETY: `cell` 为本堆存活 ConsCell 指针。
                    let cons_val = unsafe { TaggedValue::from_cons_ptr(cell) };
                    let children = unsafe { [(*cell).load_car(), (*cell).load_cdr()] };
                    for child in children {
                        assert!(
                            !self.value_is_young_owned(child)
                                || self.riptide_owner_is_dirty(cons_val)
                                || self.riptide.verify_drained_dirty.contains(&cons_val.bits()),
                            "GC verify: old cons {cell:p} has a young child {child:?} without Riptide barrier capture"
                        );
                    }
                }
            }
        }
    }

    /// Every cons block's age bytes equal its old bits, the mirror compiled
    /// stores test. Runs in GEN1 verify mode right after every minor and
    /// major promotion, the only writers of either copy.
    #[cold]
    #[inline(never)]
    fn verify_age_mirror_world_stopped(&self, _stopped: &StoppedWorldProof<'_>) {
        for block in &self.cons_blocks {
            assert!(
                block.ages_match_old_bits(),
                "GC verify: cons block {:#x} inline header states differ from its old bits",
                block.base_addr()
            );
        }
    }

    /// Whether VALUE is an owned heap object of the young generation.
    fn value_is_young_owned(&self, value: TaggedValue) -> bool {
        if let Some((trailer, index)) = self.old_cons_trailer(value) {
            return !trailer.is_old(index);
        }
        if value.is_cons() || self.owner_is_mapped(value) {
            return false;
        }
        Self::value_heap_addr(value).is_some_and(|addr| {
            // SAFETY: a non-cons heap value points at a GcHeader-prefixed
            // object; ownership is checked before the header decides.
            self.owns_heap_value_object(value, addr)
                && !unsafe { &*(addr as *const GcHeader) }.is_tenured()
        })
    }
}

#[cfg(test)]
#[path = "tests/minor_admission_test.rs"]
mod minor_admission_tests;
