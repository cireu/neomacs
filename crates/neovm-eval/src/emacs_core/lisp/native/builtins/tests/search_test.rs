use super::*;

/// GNU `string_match_1` reads predeclared C variables such as
/// `Vcase_fold_search` and `Vinhibit_changing_match_data`; it does not resolve
/// their names for each match. Completion filtering calls `string-match`
/// repeatedly, so the steady-state path must likewise use canonical IDs.
#[test]
fn string_match_uses_predeclared_search_state_symbols() {
    crate::test_utils::init_test_tracing();
    let mut eval = crate::emacs_core::eval::Context::new(crate::test_utils::unit_runtime());
    let args = [Value::string("a"), Value::string("a")];

    eval.obarray_mut()
        .set_symbol_value("case-fold-search", Value::T);
    eval.obarray_mut()
        .set_symbol_value("inhibit-changing-match-data", Value::NIL);
    eval.obarray_mut()
        .set_symbol_value("char-script-table", Value::NIL);
    eval.obarray_mut()
        .set_symbol_value("word-combining-categories", Value::NIL);
    eval.obarray_mut()
        .set_symbol_value("word-separating-categories", Value::NIL);

    builtin_string_match_slice(&mut eval, &args).expect("warm string-match state");

    neovm_value::intern::reset_intern_calls();
    let result = builtin_string_match_slice(&mut eval, &args).expect("string-match");

    assert_eq!(result, Value::fixnum(0));
    assert_eq!(
        neovm_value::intern::intern_calls(),
        0,
        "steady-state string-match must use predeclared search-state symbols",
    );
}

/// 端到端 Elisp 回归测试（Issue #1298）：
/// 原地修改当前 buffer 的 `case-canon-table` / `case-eqv-table` 后，已预热的
/// `search-forward`（`LITERAL_TRT_CACHE` + `FOLD_LITERAL_PLAN_CACHE`）、
/// `re-search-forward`（ASCII & 非 ASCII，`LISP_REGEX_PATTERN_CACHE`）与 `string-match`
/// 必须全部立即观测到新折叠映射，不再受冻结的 `CaseTranslation::byte[256]` 或陈旧 fastmap 影响。
#[test]
fn issue_1298_inplace_case_canon_edit_invalidates_literal_regexp_and_string_match_caches() {
    crate::test_utils::init_test_tracing();
    let mut eval = crate::emacs_core::eval::Context::new(crate::test_utils::unit_runtime());
    let result = eval
        .eval_str(
            r#"(progn
                 (fset 'neovm-1298-fresh-case-table
                       (lambda ()
                         (let ((tbl (copy-sequence (standard-case-table))))
                           (set-char-table-extra-slot tbl 0 nil)
                           (set-char-table-extra-slot tbl 1 nil)
                           (set-char-table-extra-slot tbl 2 nil)
                           tbl)))
                 (fset 'neovm-1298-link-eqv
                       (lambda (eqv c1 c2)
                         (let ((next1 (or (aref eqv c1) c1)))
                           (aset eqv c1 c2)
                           (aset eqv c2 next1))))
                 (list
                  ;; Case 1: literal search-forward (ASCII < 256)
                  (progn
                    (set-buffer (get-buffer-create "*neovm-1298-c1*"))
                    (erase-buffer)
                    (let* ((tbl (neovm-1298-fresh-case-table))
                           (case-fold-search t))
                      (set-case-table tbl)
                      (let ((canon (char-table-extra-slot (current-case-table) 1))
                            (eqv   (char-table-extra-slot (current-case-table) 2)))
                        (insert "zb")
                        (goto-char (point-min))
                        (let ((before (search-forward "ab" nil t)))
                          (aset canon ?z ?a)
                          (neovm-1298-link-eqv eqv ?a ?z)
                          (goto-char (point-min))
                          (list before (search-forward "ab" nil t))))))
                  ;; Case 2: regexp re-search-forward (ASCII < 256)
                  (progn
                    (set-buffer (get-buffer-create "*neovm-1298-c2*"))
                    (erase-buffer)
                    (let* ((tbl (neovm-1298-fresh-case-table))
                           (case-fold-search t))
                      (set-case-table tbl)
                      (let ((canon (char-table-extra-slot (current-case-table) 1))
                            (eqv   (char-table-extra-slot (current-case-table) 2)))
                        (insert "z")
                        (goto-char (point-min))
                        (let ((before (re-search-forward "a\\|q" nil t)))
                          (aset canon ?z ?a)
                          (neovm-1298-link-eqv eqv ?a ?z)
                          (goto-char (point-min))
                          (list before (re-search-forward "a\\|q" nil t))))))
                  ;; Case 3: regexp re-search-forward (wide >= 256)
                  (progn
                    (set-buffer (get-buffer-create "*neovm-1298-c3*"))
                    (erase-buffer)
                    (let* ((tbl (neovm-1298-fresh-case-table))
                           (case-fold-search t)
                           (alpha #x03b1)
                           (beta  #x03b2)
                           (gamma #x03b3)
                           (pat (concat (char-to-string alpha) "\\|" (char-to-string gamma))))
                      (set-case-table tbl)
                      (let ((canon (char-table-extra-slot (current-case-table) 1))
                            (eqv   (char-table-extra-slot (current-case-table) 2)))
                        (insert (char-to-string beta))
                        (goto-char (point-min))
                        (let ((before (re-search-forward pat nil t)))
                          (aset canon beta alpha)
                          (neovm-1298-link-eqv eqv alpha beta)
                          (goto-char (point-min))
                          (list before (re-search-forward pat nil t))))))
                  ;; Case 4: string-match (ASCII < 256)
                  (progn
                    (set-buffer (get-buffer-create "*neovm-1298-c4*"))
                    (erase-buffer)
                    (let* ((tbl (neovm-1298-fresh-case-table))
                           (case-fold-search t))
                      (set-case-table tbl)
                      (let ((canon (char-table-extra-slot (current-case-table) 1))
                            (eqv   (char-table-extra-slot (current-case-table) 2)))
                        (let ((before (string-match "a\\|q" "z")))
                          (aset canon ?z ?a)
                          (neovm-1298-link-eqv eqv ?a ?z)
                          (list before (string-match "a\\|q" "z"))))))))"#,
        )
        .expect("issue 1298 elisp repro must evaluate");

    let expected = Value::list(vec![
        Value::list(vec![Value::NIL, Value::fixnum(3)]),
        Value::list(vec![Value::NIL, Value::fixnum(2)]),
        Value::list(vec![Value::NIL, Value::fixnum(2)]),
        Value::list(vec![Value::NIL, Value::fixnum(0)]),
    ]);
    assert_eq!(result, expected);
}

/// Phase S3 端到端 Elisp 验证：`puthash` / `remhash` / `clrhash`（含空删与多键隔离）
/// 精确通过 64-bit Bloom `WatchSignal` 按 Key 唤醒监听者。
#[test]
fn elisp_hash_table_builtins_wake_per_key_watch_signals_precisely() {
    use neovm_value::tagged::gc::{HeapWatchTarget, WatchResult, WatchSignal};

    crate::test_utils::init_test_tracing();
    let mut eval = crate::emacs_core::eval::Context::new(crate::test_utils::unit_runtime());
    let ht = eval
        .eval_str("(let ((h (make-hash-table :test 'eq))) (puthash 'k1 1 h) (puthash 'k2 2 h) (setq neovm--watch-ht h) h)")
        .expect("make hash table");

    // 找出两个不同 64-bit Bloom 位槽的符号键，避免测试本身碰巧哈希同桶位。
    let k1 = Value::symbol("neovm-watch-ht-k1");
    let k1_hash = ht.as_hash_table().unwrap().watch_key_hash(k1, false);
    let k1_bit = k1_hash & 63;
    let candidates = [
        "neovm-watch-ht-k2",
        "neovm-watch-ht-k3",
        "neovm-watch-ht-k4",
        "neovm-watch-ht-k5",
        "neovm-watch-ht-k6",
        "neovm-watch-ht-k7",
        "neovm-watch-ht-k8",
        "neovm-watch-ht-k9",
    ];
    let (k2_name, k2_hash) = candidates
        .into_iter()
        .find_map(|name| {
            let h = ht
                .as_hash_table()
                .unwrap()
                .watch_key_hash(Value::symbol(name), false);
            ((h & 63) != k1_bit).then_some((name, h))
        })
        .expect("must find a second key on a distinct 64-bit bloom slot");

    let sig_k1 = WatchSignal::new();
    let sig_k2 = WatchSignal::new();
    assert_eq!(
        sig_k1.watch(HeapWatchTarget::HashKey {
            table: ht,
            key_hash: k1_hash,
        }),
        WatchResult::Armed
    );
    assert_eq!(
        sig_k2.watch(HeapWatchTarget::HashKey {
            table: ht,
            key_hash: k2_hash,
        }),
        WatchResult::Armed
    );

    // 1. 删除不存在的键（空 remhash）：两者均不得唤醒
    eval.eval_str("(remhash 'neovm-watch-ht-absent neovm--watch-ht)")
        .expect("absent remhash");
    assert!(!sig_k1.is_dirty());
    assert!(!sig_k2.is_dirty());

    // 2. puthash 写 k1：仅 sig_k1 脏，sig_k2 保持干净
    eval.eval_str("(puthash 'neovm-watch-ht-k1 100 neovm--watch-ht)")
        .expect("puthash k1");
    assert!(sig_k1.is_dirty());
    assert!(!sig_k2.is_dirty());

    // 3. 重新挂接 k1，puthash 写 k2：仅 sig_k2 脏，sig_k1 保持干净
    let sig_k1_again = WatchSignal::new();
    assert_eq!(
        sig_k1_again.watch(HeapWatchTarget::HashKey {
            table: ht,
            key_hash: k1_hash,
        }),
        WatchResult::Armed
    );
    eval.eval_str(&format!("(puthash '{k2_name} 200 neovm--watch-ht)"))
        .expect("puthash k2");
    assert!(sig_k2.is_dirty());
    assert!(!sig_k1_again.is_dirty());

    // 4. clrhash 整表清空：sig_k1_again 必须被唤醒
    eval.eval_str("(clrhash neovm--watch-ht)").expect("clrhash");
    assert!(sig_k1_again.is_dirty());
}
