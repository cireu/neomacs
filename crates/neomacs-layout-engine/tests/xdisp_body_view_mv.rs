//! Phase 5 端到端验收测试：`BodyView` 虚拟化 + Rayon 多核并行 + `ABCD -> AFBCDE` 块复用 +
//! `AsyncLayoutPool::sync_body_view` + `LineLayoutCache` / `RunCache` 两级缓存。

use neomacs_layout_engine::xdisp::{
    AsyncLayoutPool, BodyLayoutContext, BodyView, BodyViewExt, BodyViewSlot, CachedGlyphAdvance,
    CachedLineMetrics, GeometryMailbox, GlyphWidthKind, LineCacheKey, LineLayoutCache, RunCache,
};
use neovm_core::Context;
use neovm_core::Value;
use neovm_core::buffer::{BufferId, EmacsBytePos, EmacsByteRange, OwnedWalSlice, RingWal};
use neovm_core::mv::{
    HostEffectReq, MaterializedView, MvStep, SyncStatus, TreeDemand, WalApplyOutcome,
};
use neovm_core::mv_pool::{CancelToken, MvComputePool};
use std::time::{Duration, Instant};

fn make_ctx_buffer(content: &str) -> (Context, BufferId) {
    let mut eval = Context::new(
        neovm_core::emacs_core::eval_hook_installers::install_eval_hooks(),
    );
    let id = eval.edit.buffers.create_buffer("*phase5-body-view*");
    eval.edit.buffers.get_mut(id).unwrap().insert(content);
    (eval, id)
}

#[test]
fn phase5_body_view_virtualization_rayon_parallel_and_abcd_afbcde_reuse() {
    // 构造 ~450 KiB（10,000 行）真实代码缓冲区
    let line = "fn example_line(x: usize) -> usize { x + 1 }\n"; // 45B
    let text = line.repeat(10_000); // 450,000B
    let (mut eval, buf_id) = make_ctx_buffer(&text);
    let snap1 = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();
    assert_eq!(snap1.total_bytes(), 450_000);
    assert!(snap1.is_all_ascii());
    assert_eq!(snap1.max_line_bytes(), 44);

    let pool = MvComputePool::with_threads(4);
    let ctx = BodyLayoutContext::default();
    let cancel = CancelToken::never();

    // 1. O(1) 虚拟化冷建：10,000 行折叠成 1 个 Unmeasured 占位叶（微秒级）
    let t0 = Instant::now();
    let mut view = BodyView::rebuild(&snap1, &ctx, &pool, &cancel).unwrap();
    let cold_us = t0.elapsed().as_micros();
    assert_eq!(view.measured_block_count(), 0);
    assert_eq!(view.unmeasured_block_count(), 1);

    // 2. 视口 + DisplayPort 按需填实（前 32 KiB = 16 块，触发 Rayon 4 核并行爆算！）
    let vp = TreeDemand::ByteRange(EmacsByteRange::new(
        EmacsBytePos::new(0),
        EmacsBytePos::new(32 * 1024),
    ));
    let t1 = Instant::now();
    assert_eq!(view.materialize(&snap1, &ctx, &vp, &pool, &cancel), MvStep::Ready(()));
    let vp_us = t1.elapsed().as_micros();
    assert_eq!(view.measured_block_count(), 16);
    assert_eq!(view.unmeasured_block_count(), 1); // 剩余 ~418 KiB 保持冷占位！

    let untouched_ids_before: Vec<u64> = (2..16)
        .map(|i| view.tree.get(i).unwrap().measured_block().unwrap().block_id)
        .collect();

    // 3. 在开头第 0 块（字节 10）插入 12 字节（ABCD -> AFBCDE），通过 WAL 增量更新并重新物化视口
    let t2 = Instant::now();
    let (snap2, entries) = {
        let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
        let l0 = buf.wal_lsn();
        buf.goto_emacs_byte_pos(EmacsBytePos::new(10));
        buf.insert("INSERTED_12!");
        let snap2 = buf.capture_snapshot();
        let entries = match buf.wal_slice_since(l0) {
            OwnedWalSlice::Incremental(v) => v,
            other => panic!("expected incremental WAL, got {other:?}"),
        };
        (snap2, entries)
    };
    assert_eq!(view.apply_wal(&snap2, &ctx, &entries), WalApplyOutcome::Applied);
    assert_eq!(view.materialize(&snap2, &ctx, &vp, &pool, &cancel), MvStep::Ready(()));
    let edit_us = t2.elapsed().as_micros();

    // 断言第 2..16 块（14 个未触碰块）100% 沿用旧 Arc<SceneBlock>（零重排）！
    let untouched_ids_after: Vec<u64> = view
        .tree
        .iter()
        .filter_map(|s| s.measured_block().map(|b| b.block_id))
        .filter(|id| untouched_ids_before.contains(id))
        .collect();
    assert_eq!(
        untouched_ids_after, untouched_ids_before,
        "14 untouched blocks must be 100% reused without recomputation"
    );

    // 4. O(log N) 像素滚动条定位
    let target_y = view.total_height_px() * 0.1;
    let (idx, byte_off, y_off) = view.seek_y_px(target_y).expect("seek_y_px hit");
    assert!(idx > 0 && byte_off > 0 && y_off <= target_y);

    eprintln!(
        "[Phase 5 Bench] 10K lines (450 KiB): cold_virtualize={cold_us}us, rayon_32KiB_vp={vp_us}us, local_edit_reuse_14_of_16_blocks={edit_us}us"
    );
}

#[test]
fn phase5_async_layout_pool_drives_body_view_slot_and_need_fontify() {
    let (mut eval, buf_id) = make_ctx_buffer(&"hello neomacs layout\n".repeat(120));
    let snap1 = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();

    let mailbox = GeometryMailbox::new();
    let async_pool = AsyncLayoutPool::spawn(mailbox);
    let ctx = BodyLayoutContext {
        require_fontified: true,
        ..BodyLayoutContext::default()
    };
    let initial = BodyView::unmeasured_full(&snap1, &ctx);
    let mut slot = BodyViewSlot::new(snap1.lsn, ctx.clone(), initial);
    let vp_range = EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(snap1.total_bytes()));

    // 1. 未着色阶段：通过 AsyncLayoutPool::sync_body_view 应精准回报 NeedFontify 并计数
    let st1 = async_pool.sync_body_view(
        &mut slot,
        &snap1,
        &RingWal::new(),
        &ctx,
        vp_range,
        Duration::ZERO,
    );
    assert!(matches!(
        st1,
        SyncStatus::NeedHostEffect(HostEffectReq::NeedFontify(_))
    ));
    assert_eq!(async_pool.stats().fontify_requests_emitted, 1);

    // 2. 主线程完成着色后重新拍快照并同步：一次性 UpToDate
    let fontified = Value::symbol("fontified");
    let snap2 = {
        let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
        buf.text_props_put_property_in_emacs_byte_range(vp_range, fontified, Value::T);
        buf.capture_snapshot()
    };
    let st2 = async_pool.sync_body_view(
        &mut slot,
        &snap2,
        &RingWal::new(),
        &ctx,
        vp_range,
        Duration::from_millis(50),
    );
    assert_eq!(st2, SyncStatus::UpToDate);
    assert_eq!(slot.committed().unmeasured_block_count(), 0);
    assert!(slot.committed().measured_block_count() >= 1);
}

#[test]
fn phase5_line_layout_cache_and_safe_to_break_run_cache() {
    let make_metrics = |seg: &[u8]| CachedLineMetrics {
        total_width_px: (seg.len() as f32) * 8.0,
        height_px: 16.0,
        ascent_px: 12.0,
        descent_px: 4.0,
        visual_row_count: 1,
        advances: seg
            .iter()
            .map(|&b| CachedGlyphAdvance {
                ch: b as char,
                byte_len: 1,
                width_px: 8.0,
                width_kind: GlyphWidthKind::OrdinaryChar,
            })
            .collect(),
    };

    // 1. 两帧乒乓 LineLayoutCache
    let mut line_cache = LineLayoutCache::new();
    let k1 = LineCacheKey::compute(1, 640.0, 0, 8, 99, b"ordinary short line");
    let k2 = LineCacheKey::compute(1, 640.0, 0, 8, 99, b"ephemeral cold line");
    let _ = line_cache.get_or_insert_with(k1.clone(), b"ordinary short line", || {
        make_metrics(b"ordinary short line")
    });
    let _ = line_cache.get_or_insert_with(k2.clone(), b"ephemeral cold line", || {
        make_metrics(b"ephemeral cold line")
    });
    line_cache.begin_frame();
    let hit = line_cache.get_or_insert_with(k1.clone(), b"ordinary short line", || {
        panic!("hot line must hit in prev_frame")
    });
    assert_eq!(hit.advances[0].width_kind, GlyphWidthKind::OrdinaryChar);
    line_cache.begin_frame();
    let _ = line_cache.get_or_insert_with(k1, b"ordinary short line", || {
        panic!("promoted hot line must survive 2nd flip")
    });
    let misses_before = line_cache.stats().misses;
    let _ = line_cache.get_or_insert_with(k2, b"ephemeral cold line", || {
        make_metrics(b"ephemeral cold line")
    });
    assert_eq!(line_cache.stats().misses, misses_before + 1);

    // 2. 超长行 Safe-to-Break RunCache
    let mut run_cache = RunCache::new();
    let mut huge = String::new();
    for i in 0..50 {
        huge.push_str(&format!("\"field_{i:02}\": \"payload_{i:02}\", "));
    }
    let segs1 = RunCache::split_safe_to_break(huge.as_bytes());
    assert!(segs1.len() >= 5);
    for seg in &segs1 {
        let _ = run_cache.get_or_insert_segment(1, 3, seg, || make_metrics(seg));
    }
    let m0 = run_cache.stats().misses;
    let mut edited = huge.into_bytes();
    edited[3] = b'Q';
    let segs2 = RunCache::split_safe_to_break(&edited);
    for seg in &segs2 {
        let _ = run_cache.get_or_insert_segment(1, 3, seg, || make_metrics(seg));
    }
    assert_eq!(run_cache.stats().misses, m0 + 1);
}
