use super::LispString;

#[test]
fn lisp_string_layout_keeps_24b_compact_non_sso_fields() {
    assert_eq!(LispString::JIT_DATA_OFFSET, 0);
    assert_eq!(LispString::JIT_BYTE_LEN_OFFSET, 8);
    assert_eq!(LispString::JIT_CHAR_LEN_OFFSET, 12);
    assert_eq!(LispString::JIT_SLICE_START_OFFSET, 16);
    assert_eq!(LispString::JIT_META_FLAGS_OFFSET, 20);
    assert_eq!(LispString::JIT_SSO_CHAR_LEN_OFFSET, 22);
    assert_eq!(LispString::JIT_SSO_TAG_OFFSET, 23);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(std::mem::size_of::<LispString>(), 24);
}

#[test]
fn mapped_lisp_string_borrows_until_mutation() {
    let bytes = b"abc".to_vec();
    let mut string = unsafe { LispString::from_mapped_bytes(bytes.as_ptr(), 3, 3, 3) }
        .expect("consistent mapped string");

    assert_eq!(string.as_bytes(), b"abc");
    string.mutate_bytes(|bytes| bytes.push(b'd'));

    drop(bytes);
    assert_eq!(string.as_bytes(), b"abcd");
    assert_eq!(string.schars(), 4);
    assert_eq!(string.sbytes(), 4);
}

#[test]
fn mapped_lisp_string_clone_is_owned() {
    let bytes = b"abc".to_vec();
    let string = unsafe { LispString::from_mapped_bytes(bytes.as_ptr(), 3, 3, 3) }
        .expect("consistent mapped string");
    let cloned = string.clone();

    drop(bytes);
    assert_eq!(cloned.as_bytes(), b"abc");
}

#[test]
fn gnu_unibyte_size_byte_states_are_distinct() {
    let normal = LispString::from_unibyte(b"abc".to_vec());
    assert_eq!(normal.size_byte(), -1);
    assert!(!normal.is_multibyte());
    assert!(!normal.is_rodata());
    assert!(!normal.is_immovable());

    let rodata = LispString::from_rodata_unibyte(b"abc");
    assert_eq!(rodata.size_byte(), -2);
    assert!(!rodata.is_multibyte());
    assert!(rodata.is_rodata());
    assert!(!rodata.is_immovable());
    assert_eq!(rodata.as_bytes(), b"abc");

    let mut immovable = LispString::from_unibyte(b"abc".to_vec());
    immovable.pin_immovable();
    assert_eq!(immovable.size_byte(), -3);
    assert!(!immovable.is_multibyte());
    assert!(!immovable.is_rodata());
    assert!(immovable.is_immovable());
}

#[test]
fn rodata_unibyte_demotes_to_normal_on_mutation() {
    let mut string = LispString::from_rodata_unibyte(b"abc");
    string.mutate_bytes(|bytes| bytes[0] = b'X');

    assert_eq!(string.as_bytes(), b"Xbc");
    assert_eq!(string.size_byte(), -1);
    assert!(!string.is_rodata());
}

#[test]
fn replacing_string_contents_updates_cached_lengths() {
    let mut multibyte = LispString::from_utf8("é");
    multibyte.set_from_str("longer");
    assert_eq!(multibyte.as_bytes(), b"longer");
    assert_eq!(multibyte.schars(), 6);
    assert_eq!(multibyte.sbytes(), 6);

    let mut rodata = LispString::from_rodata_unibyte(b"abc");
    rodata.set_from_str("longer");
    assert_eq!(rodata.as_bytes(), b"longer");
    assert_eq!(rodata.size_byte(), -1);
    assert!(neovm_value::test_support::heap_types__LispString__has_owned_storage(&rodata));
}

#[test]
fn set_byte_same_char_count_copies_rodata_before_writing() {
    static DATA: &[u8] = b"abc";
    let mut string = LispString::from_rodata_unibyte(DATA);
    string.set_byte_same_char_count(1, b'z');
    assert_eq!(string.as_bytes(), b"azc");
    assert!(
        !string.is_rodata(),
        "a written string no longer points at rodata"
    );
    assert_eq!(string.schars(), 3);
    assert_eq!(DATA, b"abc", "the rodata itself is untouched");
    let mut multibyte = LispString::from_utf8("aéc");
    multibyte.set_byte_same_char_count(3, b'x');
    assert_eq!(multibyte.as_bytes(), "aéx".as_bytes());
    assert_eq!((multibyte.schars(), multibyte.sbytes()), (3, 4));
}

#[test]
fn mutate_bytes_recomputes_multibyte_size() {
    let mut string = LispString::from_utf8("é");
    assert_eq!(string.schars(), 1);
    assert_eq!(string.sbytes(), 2);

    string.mutate_bytes(|bytes| bytes.extend_from_slice("x".as_bytes()));

    assert_eq!(string.as_bytes(), "éx".as_bytes());
    assert_eq!(string.schars(), 2);
    assert_eq!(string.sbytes(), 3);
    assert_eq!(string.size_byte(), 3);
}

#[test]
fn owned_and_dump_strings_preserve_exact_sbytes() {
    let strings = [
        LispString::from_utf8("abc"),
        LispString::from_unibyte(b"abc".to_vec()),
        LispString::from_dump(b"abc".to_vec(), 3, 3),
    ];

    for string in strings {
        assert_eq!(string.as_bytes(), b"abc");
        assert_eq!(string.sbytes(), 3);
    }
}

#[test]
fn owned_dump_data_cannot_claim_rodata_size_byte() {
    let string = LispString::from_dump(b"abc".to_vec(), 3, -2);

    assert_eq!(string.as_bytes(), b"abc");
    assert_eq!(string.size_byte(), -1);
    assert!(!string.is_rodata());
}

#[test]
fn equal_unibyte_storage_classes_hash_identically() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let normal = LispString::from_unibyte(b"abc".to_vec());
    let mut immovable = LispString::from_unibyte(b"abc".to_vec());
    immovable.pin_immovable();

    assert_eq!(normal, immovable);

    let mut normal_hash = DefaultHasher::new();
    normal.hash(&mut normal_hash);
    let mut immovable_hash = DefaultHasher::new();
    immovable.hash(&mut immovable_hash);
    assert_eq!(normal_hash.finish(), immovable_hash.finish());
}
