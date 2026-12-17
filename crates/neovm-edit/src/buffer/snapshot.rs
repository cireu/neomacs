//! 多表强一致跨线程只读快照 [`BufferSnapshot`]。
//!
//! 拍取时仅对三棵独立持久化树做 $O(1)$ `Arc` 引用计数递增（`SharedRopeSnapshot`、
//! `TextPropsSnapshot`、`OverlayRenderSnapshot`），并盖上统一 [`Lsn`] 逻辑时钟戳：
//! - 100% `Send + Sync`，零裸 GC `Value`，零 `RwLock`，零 `Stale`；
//! - 主线程任意续写文本 / 属性 / Overlay 均走路径复制 CoW，绝不撕裂已拍出的后台快照；
//! - 内置 [`BufferSnapshot::span_scan`] 直接驱动三路归并扫描器，服务 Phase 5 `BodyView` 与正则/语法 MV。

use neovm_value::value::prop_tree::TextPropsSnapshot;

use super::buffer::BufferId;
use super::overlay_snapshot::OverlayRenderSnapshot;
use super::position::EmacsByteRange;
use super::span_scan::SpanScan;
use super::text::SharedRopeSnapshot;
use super::wal::{Lsn, OvlDomainMask, PropDomainMask};

/// 多表强一致跨线程 Buffer 快照（所有下游 `MaterializedView` 的统一输入源）。
#[derive(Clone, Debug)]
pub struct BufferSnapshot {
    pub buffer_id: BufferId,
    pub lsn: Lsn,
    pub text: SharedRopeSnapshot,
    pub props: TextPropsSnapshot,
    pub overlays: OverlayRenderSnapshot,
    pub accessible: EmacsByteRange,
    pub display_vars_hash: u64,
}

static_assertions::assert_impl_all!(BufferSnapshot: Send, Sync, Clone);

impl BufferSnapshot {
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.text.len_bytes()
    }

    #[inline]
    pub fn total_chars(&self) -> usize {
        self.text.len_chars()
    }

    #[inline]
    pub fn is_multibyte(&self) -> bool {
        self.text.is_multibyte()
    }

    #[inline]
    pub fn is_all_ascii(&self) -> bool {
        self.text.is_all_ascii()
    }

    #[inline]
    pub fn max_line_bytes(&self) -> usize {
        self.text.max_line_bytes()
    }

    /// $O(\log N)$ 查找 `[from_char, to_char)` 内首个未着色字符位置（供后台 Layout 发出 `NeedFontify`）。
    #[inline]
    pub fn first_unfontified_char_pos(&self, from_char: usize, to_char: usize) -> Option<usize> {
        let clamped_to = to_char.min(self.total_chars());
        self.props.first_unfontified_char_pos(from_char, clamped_to)
    }

    /// 构造流式三路归并扫描器，按字节单调扫描 `[range.start, range.end)`。
    #[inline]
    pub fn span_scan(
        &self,
        range: EmacsByteRange,
        window_bits: Option<u64>,
        prop_mask: PropDomainMask,
        ovl_mask: OvlDomainMask,
    ) -> SpanScan<'_> {
        SpanScan::new(
            &self.text,
            &self.props,
            &self.overlays,
            range,
            window_bits,
            prop_mask,
            ovl_mask,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::buffer::Buffer;
    use crate::buffer::position::EmacsBytePos;
    use neovm_value::heap_types::{OverlayDataInit, OverlaySerialSource};
    use neovm_value::value::Value;

    #[test]
    fn buffer_snapshot_3way_span_scan_and_concurrent_mutation_isolation() {
        crate::test_utils::init_test_tracing();
        let mut buf = Buffer::new_with_text_backend_kind(
            BufferId(1),
            Value::string("*snap-test*"),
            crate::buffer::text::BufferTextBackendKind::Rope
                .implemented()
                .expect("rope backend"),
            crate::buffer::shared::SavedPointBeforeCommand::new_editor_global(),
        );
        let initial = "alpha beta gamma delta epsilon\n".repeat(40);
        buf.insert(&initial);

        // 写入 TextProps（face + fontified）
        let face_sym = Value::symbol("face");
        let fontified_sym = Value::symbol("fontified");
        let bold_sym = Value::symbol("bold");
        buf.text.text_props_put_property_in_emacs_byte_range(
            EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(initial.len())),
            fontified_sym,
            Value::T,
        );
        buf.text.text_props_put_property_in_emacs_byte_range(
            EmacsByteRange::new(EmacsBytePos::new(10), EmacsBytePos::new(30)),
            face_sym,
            bold_sym,
        );

        // 挂载一个高优先级 face Overlay（字节 [20, 45)）
        let ov_plist = Value::list_from_slice(&[
            face_sym,
            Value::symbol("italic"),
            Value::symbol("priority"),
            Value::fixnum(5),
        ]);
        let ov = Value::make_overlay(OverlayDataInit {
            serial: OverlaySerialSource::Mint,
            plist: ov_plist,
            buffer: Some(BufferId(1)),
            start: 20,
            end: 45,
            front_advance: false,
            rear_advance: false,
        });
        buf.overlays.insert_overlay(ov);

        // 1. O(1) 拍出多表一致快照
        let snap = buf.capture_snapshot();
        let snap_lsn = snap.lsn;
        assert_eq!(snap.total_bytes(), initial.len());
        assert!(snap.is_all_ascii());
        assert_eq!(snap.first_unfontified_char_pos(0, snap.total_chars()), None);

        // 2. 将快照送往后台线程并发扫描，同时主线程疯狂篡改原 Buffer 的文本/属性/Overlay
        let expected_bytes = initial.clone().into_bytes();
        let bg = std::thread::spawn(move || {
            let mut reconstructed = Vec::with_capacity(snap.total_bytes());
            let mut saw_bold_only = false;
            let mut saw_bold_and_ov = false;
            let mut saw_ov_only = false;
            let full = EmacsByteRange::new(
                EmacsBytePos::new(0),
                EmacsBytePos::new(snap.total_bytes()),
            );
            for span in snap.span_scan(full, None, PropDomainMask::ALL, OvlDomainMask::ALL) {
                assert_eq!(
                    span.byte_range.end().get() - span.byte_range.start().get(),
                    span.bytes.len()
                );
                assert_eq!(span.char_start, span.byte_range.start().get());
                assert_eq!(span.char_end, span.byte_range.end().get());
                assert!(span.prop_style.fontified);
                reconstructed.extend_from_slice(span.bytes);

                let s = span.byte_range.start().get();
                let e = span.byte_range.end().get();
                if s >= 10 && e <= 20 {
                    assert_ne!(span.prop_style.face_bits, 0);
                    assert!(span.active_overlays.is_empty());
                    saw_bold_only = true;
                } else if s >= 20 && e <= 30 {
                    assert_ne!(span.prop_style.face_bits, 0);
                    assert_eq!(span.active_overlays.len(), 1);
                    assert_eq!(span.active_overlays[0].priority.primary, 5);
                    saw_bold_and_ov = true;
                } else if s >= 30 && e <= 45 {
                    assert_eq!(span.prop_style.face_bits, 0);
                    assert_eq!(span.active_overlays.len(), 1);
                    saw_ov_only = true;
                }
            }
            assert_eq!(reconstructed, expected_bytes);
            assert!(saw_bold_only && saw_bold_and_ov && saw_ov_only);
        });

        // 主线程立刻对原 Buffer 执行大规模插入、属性清除与 Overlay 删除
        buf.goto_emacs_byte_pos(EmacsBytePos::new(0));
        buf.insert("MUTATED-BY-MAIN-THREAD-CONCURRENTLY!\n");
        buf.text.text_props_remove_properties_in_emacs_byte_range(
            EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(50)),
            &[fontified_sym, face_sym],
        );
        buf.overlays.delete_all_overlays();

        bg.join().unwrap();
        // 验证主线程新快照反映最新状态，且未着色查询精准返回 0
        let snap2 = buf.capture_snapshot();
        assert!(snap2.lsn > snap_lsn);
        assert!(snap2.overlays.is_empty());
        assert_eq!(snap2.first_unfontified_char_pos(0, snap2.total_chars()), Some(0));
    }
}
