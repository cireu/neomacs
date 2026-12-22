//! `ConsBlockTrailer` 的 `old` 位图与 24B 有头 `ConsCell` 内联 `header.riptide_state` 镜像一致性测试。

use super::*;
use crate::tagged::value::TaggedValue;
use std::sync::{Arc, Barrier};

struct TrailerFixture {
    trailer: ConsBlockTrailer,
    cells: Box<[ConsCell]>,
}

// 仅测试夹具：每个线程操作互不相交的 `index` 位与 cell 槽位。
unsafe impl Sync for TrailerFixture {}
unsafe impl Send for TrailerFixture {}

fn fixture() -> Arc<TrailerFixture> {
    let mut cells = Vec::with_capacity(CONS_BLOCK_SIZE);
    for _ in 0..CONS_BLOCK_SIZE {
        cells.push(ConsCell::new_unattached_for_test(
            TaggedValue::NIL,
            TaggedValue::NIL,
        ));
    }
    Arc::new(TrailerFixture {
        trailer: ConsBlockTrailer {
            mark: std::array::from_fn(|_| AtomicUsize::new(0)),
            old: std::array::from_fn(|_| AtomicU64::new(0)),
        },
        cells: cells.into_boxed_slice(),
    })
}

#[test]
fn concurrent_disjoint_owner_updates_preserve_every_age_of_a_shared_word() {
    crate::test_utils::init_test_tracing();
    let fx = fixture();
    let start = Arc::new(Barrier::new(8));
    let workers: Vec<_> = (0..8)
        .map(|worker| {
            let fx = fx.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                for _ in 0..128 {
                    for index in worker * 8..(worker + 1) * 8 {
                        let cell = &fx.cells[index] as *const ConsCell;
                        unsafe {
                            fx.trailer.set_old_with_cell(index, Some(cell));
                            assert!(fx.trailer.is_old(index));
                            fx.trailer.clear_old_with_cell(index, Some(cell));
                            assert!(!fx.trailer.is_old(index));
                            fx.trailer.set_old_with_cell(index, Some(cell));
                        }
                    }
                }
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(fx.trailer.old_word(0), u64::MAX);
    assert_eq!(fx.trailer.old_word(1), 0);
    assert!(unsafe {
        fx.trailer
            .ages_match_old_bits(CONS_BLOCK_SIZE, fx.cells.as_ptr())
    });
}

#[test]
fn age_bytes_mirror_every_old_bit() {
    crate::test_utils::init_test_tracing();
    let fx = fixture();
    let old = |index: usize| index.wrapping_mul(0x9e37_79b9) >> 7 & 1 != 0 || index % 61 == 0;
    for index in (0..CONS_BLOCK_SIZE).filter(|&index| old(index)) {
        unsafe {
            fx.trailer
                .set_old_with_cell(index, Some(&fx.cells[index] as *const ConsCell));
        }
    }
    unsafe {
        fx.trailer.set_old_with_cell(
            CONS_BLOCK_SIZE - 1,
            Some(&fx.cells[CONS_BLOCK_SIZE - 1] as *const ConsCell),
        );
    }
    assert!(unsafe {
        fx.trailer
            .ages_match_old_bits(CONS_BLOCK_SIZE, fx.cells.as_ptr())
    });
    for word in 0..CONS_MARK_WORDS {
        let gathered = fx.trailer.old_word(word);
        for bit in 0..64 {
            let index = word * 64 + bit;
            let expected = index < CONS_BLOCK_SIZE && fx.trailer.is_old(index);
            assert_eq!(gathered >> bit & 1 != 0, expected, "cell {index}");
        }
    }
    assert_eq!(
        fx.trailer.count_old(CONS_BLOCK_SIZE),
        (0..CONS_BLOCK_SIZE)
            .filter(|&index| fx.trailer.is_old(index))
            .count()
    );
}

#[test]
fn stopped_world_promotion_preserves_old_and_marked_populations() {
    crate::test_utils::init_test_tracing();
    let fx = fixture();
    unsafe {
        fx.trailer
            .set_old_with_cell(5, Some(&fx.cells[5] as *const ConsCell));
        fx.trailer.set_old_with_cell(
            CONS_BLOCK_SIZE - 1,
            Some(&fx.cells[CONS_BLOCK_SIZE - 1] as *const ConsCell),
        );
    }
    assert!(fx.trailer.mark_cell(6));
    assert!(fx.trailer.mark_cell(5));
    assert!(unsafe {
        fx.trailer
            .try_mark_with_cell(65, &fx.cells[65] as *const ConsCell)
    });
    assert!(!unsafe {
        fx.trailer
            .try_mark_with_cell(65, &fx.cells[65] as *const ConsCell)
    });
    assert_eq!(fx.trailer.count_marked(CONS_BLOCK_SIZE), 3);
    assert_eq!(
        unsafe {
            fx.trailer
                .promote_marked_world_stopped(CONS_BLOCK_SIZE, fx.cells.as_ptr())
        },
        2
    );
    for index in [5, 6, 65, CONS_BLOCK_SIZE - 1] {
        assert!(fx.trailer.is_old(index));
    }
    assert!(!fx.trailer.is_old(7));
    assert!(unsafe {
        fx.trailer
            .ages_match_old_bits(CONS_BLOCK_SIZE, fx.cells.as_ptr())
    });
    assert_eq!(
        unsafe {
            fx.trailer
                .promote_marked_world_stopped(CONS_BLOCK_SIZE, fx.cells.as_ptr())
        },
        0
    );
    fx.trailer.clear_marks_world_stopped(CONS_BLOCK_SIZE);
    assert_eq!(fx.trailer.count_marked(CONS_BLOCK_SIZE), 0);
    for index in [5, 6, 65, CONS_BLOCK_SIZE - 1] {
        assert!(fx.trailer.is_old(index));
    }
}

#[test]
fn major_promotion_replaces_age_with_liveness() {
    crate::test_utils::init_test_tracing();
    let fx = fixture();
    unsafe {
        fx.trailer
            .set_old_with_cell(5, Some(&fx.cells[5] as *const ConsCell));
        fx.trailer
            .set_old_with_cell(70, Some(&fx.cells[70] as *const ConsCell));
    }
    assert!(fx.trailer.mark_cell(70));
    assert!(fx.trailer.mark_cell(71));
    assert_eq!(
        unsafe {
            fx.trailer
                .promote_major_world_stopped(CONS_BLOCK_SIZE, fx.cells.as_ptr())
        },
        1
    );
    assert!(
        !fx.trailer.is_old(5),
        "an unmarked old cell is dead after a major"
    );
    assert!(fx.trailer.is_old(70));
    assert!(fx.trailer.is_old(71));
    assert_eq!(fx.trailer.count_old(CONS_BLOCK_SIZE), 2);
    assert!(unsafe {
        fx.trailer
            .ages_match_old_bits(CONS_BLOCK_SIZE, fx.cells.as_ptr())
    });
}

#[test]
fn promotions_spread_mark_words_into_inline_headers() {
    crate::test_utils::init_test_tracing();
    let fx = fixture();
    let marked = |index: usize| index.wrapping_mul(0x85eb_ca6b) >> 9 & 1 != 0;
    for index in (0..CONS_BLOCK_SIZE).filter(|&index| marked(index)) {
        assert!(fx.trailer.mark_cell(index));
    }
    let expected = (0..CONS_BLOCK_SIZE).filter(|&index| marked(index)).count();
    assert_eq!(
        unsafe {
            fx.trailer
                .promote_marked_world_stopped(CONS_BLOCK_SIZE, fx.cells.as_ptr())
        },
        expected
    );
    assert!(unsafe {
        fx.trailer
            .ages_match_old_bits(CONS_BLOCK_SIZE, fx.cells.as_ptr())
    });
    for index in 0..CONS_BLOCK_SIZE {
        assert_eq!(fx.trailer.is_old(index), marked(index), "cell {index}");
    }
    fx.trailer.clear_marks_world_stopped(CONS_BLOCK_SIZE);
    let survives = |index: usize| marked(index) && index % 3 == 0;
    for index in (0..CONS_BLOCK_SIZE).filter(|&index| survives(index)) {
        assert!(fx.trailer.mark_cell(index));
    }
    assert_eq!(
        unsafe {
            fx.trailer
                .promote_major_world_stopped(CONS_BLOCK_SIZE, fx.cells.as_ptr())
        },
        0
    );
    assert!(unsafe {
        fx.trailer
            .ages_match_old_bits(CONS_BLOCK_SIZE, fx.cells.as_ptr())
    });
    for index in 0..CONS_BLOCK_SIZE {
        assert_eq!(fx.trailer.is_old(index), survives(index), "cell {index}");
    }
}

#[test]
fn trailer_rejects_out_of_bounds_cell_and_word_indices() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    crate::test_utils::init_test_tracing();
    let fx = fixture();
    let trailer = &fx.trailer;

    assert!(
        catch_unwind(AssertUnwindSafe(|| trailer.is_marked(CONS_BLOCK_SIZE))).is_err(),
        "is_marked(CONS_BLOCK_SIZE) must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| trailer.mark_cell(CONS_BLOCK_SIZE))).is_err(),
        "mark_cell(CONS_BLOCK_SIZE) must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| unsafe {
            trailer.try_mark_with_cell(CONS_BLOCK_SIZE, fx.cells.as_ptr())
        }))
        .is_err(),
        "try_mark_with_cell(CONS_BLOCK_SIZE) must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            trailer.is_live_generational(CONS_BLOCK_SIZE)
        }))
        .is_err(),
        "is_live_generational(CONS_BLOCK_SIZE) must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| trailer.is_old(CONS_BLOCK_SIZE))).is_err(),
        "is_old(CONS_BLOCK_SIZE) must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| unsafe {
            trailer.set_old_with_cell(CONS_BLOCK_SIZE, None)
        }))
        .is_err(),
        "set_old_with_cell(CONS_BLOCK_SIZE) must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| unsafe {
            trailer.clear_old_with_cell(CONS_BLOCK_SIZE, None)
        }))
        .is_err(),
        "clear_old_with_cell(CONS_BLOCK_SIZE) must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            trailer.mark_run(CONS_BLOCK_SIZE, 1, true)
        }))
        .is_err(),
        "mark_run past CONS_BLOCK_SIZE must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| trailer.mark_run(usize::MAX, 1, true))).is_err(),
        "mark_run overflow must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            trailer.clear_marks_world_stopped(CONS_BLOCK_SIZE + 1)
        }))
        .is_err(),
        "clear_marks_world_stopped past CONS_BLOCK_SIZE must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            trailer.count_marked(CONS_BLOCK_SIZE + 1)
        }))
        .is_err(),
        "count_marked past CONS_BLOCK_SIZE must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            trailer.count_live_generational(CONS_BLOCK_SIZE + 1)
        }))
        .is_err(),
        "count_live_generational past CONS_BLOCK_SIZE must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| unsafe {
            trailer.promote_marked_world_stopped(CONS_BLOCK_SIZE + 1, fx.cells.as_ptr())
        }))
        .is_err(),
        "promote_marked_world_stopped past CONS_BLOCK_SIZE must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| trailer.count_old(CONS_BLOCK_SIZE + 1))).is_err(),
        "count_old past CONS_BLOCK_SIZE must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = trailer.mark_word(CONS_MARK_WORDS);
        }))
        .is_err(),
        "mark_word(CONS_MARK_WORDS) must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| trailer.old_word(CONS_MARK_WORDS))).is_err(),
        "old_word(CONS_MARK_WORDS) must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            trailer.live_word(CONS_MARK_WORDS, false)
        }))
        .is_err(),
        "live_word(CONS_MARK_WORDS, false) must panic"
    );
}
