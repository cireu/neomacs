use super::*;

#[test]
fn repeated_ascii_lookups_decode_the_table_once_per_write_tick() {
    crate::test_utils::init_test_tracing();
    // The persistent flat ASCII cache must survive across `SyntaxPropByteRun`
    // instances (one is built per `re-search-forward`), so font-lock's
    // thousands of searches do not re-decode every ASCII char through
    // `ct_lookup`. Before: N searches x distinct chars decodes; after: 128.
    let table = SyntaxTable::new_standard();
    // Warm the persistent cache once (fills 0..128).
    let _ = flat_ascii_syntax_entry(&table, b'a');
    reset_syntax_table_decodes_for_test();

    // A fresh per-scan memo per "search", each looking up several chars.
    for _ in 0..50 {
        let run = SyntaxPropByteRun::new(SyntaxProperties::Ignore);
        for &c in b"abc(); \t\ndefun-let" {
            let _ = run.ascii_entry(&table, c as char);
        }
    }
    assert_eq!(
        syntax_table_decodes_for_test(),
        0,
        "a warm persistent cache serves ASCII entries without re-decoding"
    );

    // The entries returned still match a direct table decode.
    for &c in b"a(); \tX9_-" {
        assert_eq!(
            flat_ascii_syntax_entry(&table, c),
            syntax_entry_from_table(&table, c as char),
            "flat ASCII cache must agree with a direct decode for {}",
            c as char
        );
    }
}

#[test]
fn alternating_tables_stay_resident_in_the_flat_ascii_cache() {
    crate::test_utils::init_test_tracing();
    // elb-smie alternates between the buffer's syntax table and a
    // `with-syntax-table` CPP table. A one-slot cache refilled all 128
    // entries on every switch; the LRU must keep both resident.
    let table_a = SyntaxTable::new_standard().copy_syntax_table();
    let mut table_b = table_a.copy_syntax_table();
    table_b.modify_syntax_entry('a', SyntaxEntry::simple(SyntaxClass::Punctuation));
    assert_eq!(
        flat_ascii_syntax_entry(&table_a, b'a').class,
        SyntaxClass::Word
    );
    assert_eq!(
        flat_ascii_syntax_entry(&table_b, b'a').class,
        SyntaxClass::Punctuation
    );
    reset_syntax_table_decodes_for_test();
    for _ in 0..200 {
        assert_eq!(
            flat_ascii_syntax_entry(&table_a, b'a').class,
            SyntaxClass::Word
        );
        assert_eq!(
            flat_ascii_syntax_entry(&table_b, b'a').class,
            SyntaxClass::Punctuation
        );
    }
    assert_eq!(
        syntax_table_decodes_for_test(),
        0,
        "both alternating tables must stay resident instead of refilling"
    );
}

#[test]
fn parser_flat_ascii_keeps_alternating_tables_resident() {
    crate::test_utils::init_test_tracing();
    let table_a = SyntaxTable::new_standard().copy_syntax_table();
    let mut table_b = table_a.copy_syntax_table();
    table_b.modify_syntax_entry('a', SyntaxEntry::simple(SyntaxClass::Punctuation));
    assert_eq!(
        flat_ascii_entries_for_table(&table_a)[b'a' as usize].class,
        SyntaxClass::Word
    );
    assert_eq!(
        flat_ascii_entries_for_table(&table_b)[b'a' as usize].class,
        SyntaxClass::Punctuation
    );
    reset_syntax_table_decodes_for_test();
    for _ in 0..200 {
        assert_eq!(
            flat_ascii_entries_for_table(&table_a)[b'a' as usize].class,
            SyntaxClass::Word
        );
        assert_eq!(
            flat_ascii_entries_for_table(&table_b)[b'a' as usize].class,
            SyntaxClass::Punctuation
        );
    }
    assert_eq!(
        syntax_table_decodes_for_test(),
        0,
        "the parser's flat ASCII classifier must keep both alternating tables resident"
    );
}

#[test]
fn unrelated_char_table_and_non_ascii_writes_do_not_invalidate_resident_table() {
    crate::test_utils::init_test_tracing();
    let mut table_a = SyntaxTable::new_standard().copy_syntax_table();
    let mut table_b = table_a.copy_syntax_table();
    let _ = flat_ascii_syntax_entry(&table_a, b'a');
    let _ = flat_ascii_syntax_entry(&table_b, b'a');
    reset_syntax_table_decodes_for_test();

    // 1. 修改无关语法表 B：A 的单表 ASCII WatchSignal 必须保持干净（0 次重解码），
    //    仅 B 本身重解码 128 项。
    table_b.modify_syntax_entry('b', SyntaxEntry::simple(SyntaxClass::Punctuation));
    assert_eq!(
        flat_ascii_syntax_entry(&table_a, b'a').class,
        SyntaxClass::Word
    );
    assert_eq!(
        syntax_table_decodes_for_test(),
        0,
        "writing to unrelated syntax table B must not invalidate resident table A"
    );
    assert_eq!(
        flat_ascii_syntax_entry(&table_b, b'b').class,
        SyntaxClass::Punctuation
    );
    assert_eq!(
        syntax_table_decodes_for_test(),
        128,
        "writing to table B must invalidate and refill table B"
    );

    // 2. 修改 A 本身的非 ASCII 字符：A 的纯 ASCII 扁平缓存仍保持 0 次重解码。
    reset_syntax_table_decodes_for_test();
    table_a.modify_syntax_entry('\u{03B1}', SyntaxEntry::simple(SyntaxClass::Punctuation));
    assert_eq!(
        flat_ascii_syntax_entry(&table_a, b'a').class,
        SyntaxClass::Word
    );
    assert_eq!(
        syntax_table_decodes_for_test(),
        0,
        "non-ASCII write on table A must not falsely invalidate its ASCII flat cache"
    );

    // 3. 直接原地 `(setcar (aref table_a ?a) 1)` 修改 ASCII 槽 cons：必须立刻失效并读到新类别！
    let raw_a = crate::emacs_core::chartable::ct_lookup(&table_a.chartable, b'a' as i64)
        .expect("lookup ?a");
    assert!(raw_a.is_cons(), "syntax entry for ?a must be a cons cell");
    raw_a.set_car(Value::fixnum(1)); // Punctuation = 1
    assert_eq!(
        flat_ascii_syntax_entry(&table_a, b'a').class,
        SyntaxClass::Punctuation,
        "in-place setcar on ASCII syntax cons must invalidate flat ASCII cache"
    );
    assert_eq!(
        flat_ascii_entries_for_table(&table_a)[b'a' as usize].class,
        SyntaxClass::Punctuation,
        "in-place setcar on ASCII syntax cons must invalidate parser flat ASCII cache"
    );
}

#[test]
fn rewriting_a_resident_table_is_visible() {
    crate::test_utils::init_test_tracing();
    let mut table = SyntaxTable::new_standard().copy_syntax_table();
    assert_eq!(
        flat_ascii_syntax_entry(&table, b'a').class,
        SyntaxClass::Word
    );
    table.modify_syntax_entry('a', SyntaxEntry::simple(SyntaxClass::Punctuation));
    assert_eq!(
        flat_ascii_syntax_entry(&table, b'a').class,
        SyntaxClass::Punctuation
    );
    assert_eq!(
        flat_ascii_entries_for_table(&table)[b'a' as usize].class,
        SyntaxClass::Punctuation
    );
}

#[test]
fn more_tables_than_cache_slots_never_cross_contaminate() {
    crate::test_utils::init_test_tracing();
    let classes = [
        SyntaxClass::Word,
        SyntaxClass::Punctuation,
        SyntaxClass::Symbol,
        SyntaxClass::Open,
        SyntaxClass::Close,
        SyntaxClass::StringDelim,
    ];
    let mut tables = Vec::new();
    for &class in &classes {
        let mut table = SyntaxTable::new_standard().copy_syntax_table();
        table.modify_syntax_entry('a', SyntaxEntry::simple(class));
        tables.push(table);
    }
    // Six tables against four slots forces evictions; every revisit must
    // refill that table's own entries rather than answer from a stale slot.
    for _ in 0..2 {
        for (table, &class) in tables.iter().zip(&classes) {
            assert_eq!(flat_ascii_syntax_entry(table, b'a').class, class);
            for c in 0..128u8 {
                assert_eq!(
                    flat_ascii_syntax_entry(table, c),
                    syntax_entry_from_table(table, c as char),
                    "evicted/refilled slot must match a direct decode for {}",
                    c as char
                );
            }
        }
    }
}
