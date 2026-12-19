use super::*;

#[test]
fn character_count_kind_baked_image_regenerates_masked_size_without_schema_change() {
    for (bytes, count, supplied) in [
        (&b"abcde"[..], 0, true),
        (&b"abcde"[..], 2, true),
        (&b"abcde"[..], 5, false),
        ("é".as_bytes(), 1, false),
        // Equal counts mean one byte per character to compiled code, so a
        // non-ASCII payload keeps its count supplied even when its lead
        // bytes happen to add up to it.
        (&[0xe9, 0xe9, 0xe9][..], 3, true),
    ] {
        let mut builder = MappedHeapBuilder {
            bytes: vec![0; std::mem::size_of::<RawStringObj>()],
            relocations: Vec::new(),
            value_fixups: Vec::new(),
        };
        let span = builder.push_bytes(bytes);
        let data = DumpByteData::mapped(span.offset, span.len);
        builder.write_raw_string_obj(0, count, bytes.len() as i64, &data);
        let char_off = std::mem::offset_of!(RawStringObj, char_len);
        let baked_chars =
            u32::from_ne_bytes(builder.bytes[char_off..char_off + 4].try_into().unwrap()) as usize;
        assert_eq!(baked_chars, count);
        let flags_off = std::mem::offset_of!(RawStringObj, meta_flags);
        let baked_flags =
            u32::from_ne_bytes(builder.bytes[flags_off..flags_off + 4].try_into().unwrap());
        // bit 4 == META_SUPPLIED_COUNT, bit 6 == META_ALL_ASCII
        assert_eq!((baked_flags & (1 << 4)) != 0, supplied);
        assert_eq!((baked_flags & (1 << 6)) != 0, !supplied && count == bytes.len());
        let hash_off = std::mem::offset_of!(RawStringObj, cached_hash);
        let baked_hash =
            u32::from_ne_bytes(builder.bytes[hash_off..hash_off + 4].try_into().unwrap());
        assert_eq!(
            baked_hash,
            neovm_value::value::compute_string_equal_hash32(bytes, count)
        );
        let DumpByteData::Mapped(saved) = data else {
            unreachable!()
        };
        assert_eq!(saved.len as usize, bytes.len());
        assert_eq!(
            &builder.bytes[saved.offset as usize..saved.offset as usize + bytes.len()],
            bytes
        );
    }
}
