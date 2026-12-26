use std::fs::File;
use std::io::Write;
use std::sync::Arc;

use flate2::write::{DeflateEncoder, ZlibEncoder};
use larp_formats::bcpack::Tables;
use larp_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
use tempfile::tempdir;

use larp_baker::oracle::{run_full_oracle_matrix, verify_entry_against_tiled};
use larp_baker::shader_audit::{
    fssm_code_key_u64, parse_dxbc_container, scan_sgd5_records,
};
use larp_baker::store::{
    Compression, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    NvTexStoreReader, NvTexStoreWriter, TextureKey, hex_encode,
};
use larp_baker::texture_bake::{
    InputEncoding, RequestLogEntry, SyntheticProfile, bake_from_tiled, bcpack_test_encoder,
    compute_d3d12_mip_footprints, crawl_request_log, detile_all_mips_to_d3d12_linear,
    generate_tiled_and_linear_fixture,
};

#[test]
fn builtin_bcpack_tables_load_cleanly() {
    let tables = Tables::builtin().expect("builtin BCPack tables must parse cleanly");
    let _ = tables;
}

#[test]
fn d3d12_alignment_invariants_non_pow2_and_non_square() {
    for &(dxgi, w, h, swz) in &[
        (71u32, 1920u32, 1080u32, Swizzle::SW_64KB_S),
        (98, 1024, 512, Swizzle::SW_4KB_S),
        (80, 333, 177, Swizzle::SW_64KB_S),
        (28, 1920, 1080, Swizzle::SW_4KB_D),
    ] {
        let desc = TextureDesc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth_or_array: 1,
            mips: 0,
            format: dxgi,
            samples: 1,
            swizzle: swz,
        };
        let fix =
            generate_tiled_and_linear_fixture(&desc, 42, SyntheticProfile::StructuredGame)
                .unwrap();
        let (tiled, layout) = (fix.tiled, fix.layout);
        let (detiled, footprints, _) = detile_all_mips_to_d3d12_linear(&tiled, &desc).unwrap();
        let (expected_fps, expected_total) = compute_d3d12_mip_footprints(&layout);
        assert_eq!(detiled.len() as u64, expected_total);
        assert_eq!(footprints.len(), expected_fps.len());

        let elem = layout.desc.element_bytes as usize;
        for fp in &footprints {
            assert_eq!(
                fp.row_pitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
                0,
                "row_pitch must be 256B-aligned"
            );
            assert_eq!(
                fp.subresource_offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
                0,
                "subresource_offset must be 512B-aligned"
            );
            // Verify zeroed row padding tails for deterministic hashing.
            let mip_slice = &detiled[fp.subresource_offset as usize
                ..(fp.subresource_offset + fp.subresource_size) as usize];
            let active_row_bytes = (fp.width_blocks as usize) * elem;
            let rp = fp.row_pitch as usize;
            for row in 0..fp.height_blocks as usize {
                let tail = &mip_slice[row * rp + active_row_bytes..(row + 1) * rp];
                assert!(tail.iter().all(|&b| b == 0), "row padding tail must be zero");
            }
        }
    }
}

#[test]
fn nvtex1_roundtrip_all_three_codecs_and_dedup() {
    let dir = tempdir().unwrap();
    let desc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 256,
        depth_or_array: 1,
        mips: 0,
        format: 98, // BC7_UNORM
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    };
    let fix =
        generate_tiled_and_linear_fixture(&desc, 0xABCD, SyntheticProfile::StructuredGame).unwrap();
    let (tiled, expected_linear, expected_fps, layout) = (fix.tiled, fix.linear, fix.footprints, fix.layout);
    let key = TextureKey {
        file_identity_hash: [0x11; 32],
        offset: 4096,
        raw_size: tiled.len() as u64,
        format: 98,
        width: 512,
        height: 256,
        mips: layout.mips.len() as u32,
        swizzle_mode: Swizzle::SW_64KB_S.0,
    };

    for codec in [Compression::None, Compression::Zlib, Compression::Zstd] {
        let store_path = dir.path().join(format!("rt_{}.nvtex", codec.as_str()));
        let baked = bake_from_tiled(key, &tiled, codec, 3).unwrap();
        let mut writer = NvTexStoreWriter::create(&store_path, codec).unwrap();
        assert!(writer.write_entry(&baked).unwrap());
        // Duplicate key must be deduplicated cleanly.
        assert!(!writer.write_entry(&baked).unwrap());
        let stats = writer.finish().unwrap();
        assert_eq!(stats.unique_entries, 1);
        assert_eq!(stats.duplicate_entries, 1);

        let reader = NvTexStoreReader::open(&store_path).unwrap();
        assert_eq!(reader.len(), 1);
        let (entry, linear) = reader.read_linear_chain(&baked.key_hash).unwrap();
        assert_eq!(entry.codec, codec);
        assert_eq!(entry.footprints, expected_fps);
        assert_eq!(linear, expected_linear);
    }
}

#[test]
fn nvtex1_detects_corrupted_index_and_payload() {
    let dir = tempdir().unwrap();
    let store_path = dir.path().join("corrupt.nvtex");
    let desc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 128,
        height: 128,
        depth_or_array: 1,
        mips: 0,
        format: 71,
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    };
    let fix =
        generate_tiled_and_linear_fixture(&desc, 7, SyntheticProfile::StructuredGame).unwrap();
    let (tiled, layout) = (fix.tiled, fix.layout);
    let key = TextureKey {
        file_identity_hash: [0x22; 32],
        offset: 0,
        raw_size: tiled.len() as u64,
        format: 71,
        width: 128,
        height: 128,
        mips: layout.mips.len() as u32,
        swizzle_mode: Swizzle::SW_4KB_S.0,
    };
    let baked = bake_from_tiled(key, &tiled, Compression::None, 3).unwrap();
    let mut writer = NvTexStoreWriter::create(&store_path, Compression::None).unwrap();
    writer.write_entry(&baked).unwrap();
    writer.finish().unwrap();

    // 1) Corrupt a payload byte -> read_linear_chain must fail BLAKE3 check.
    let mut bytes = std::fs::read(&store_path).unwrap();
    let reader = NvTexStoreReader::open(&store_path).unwrap();
    let payload_off = reader.entries[0].payload_offset as usize;
    drop(reader);
    bytes[payload_off + 17] ^= 0x80;
    let corrupt_payload_path = dir.path().join("corrupt_payload.nvtex");
    std::fs::write(&corrupt_payload_path, &bytes).unwrap();
    let reader = NvTexStoreReader::open(&corrupt_payload_path).unwrap();
    assert!(reader.read_linear_chain(&baked.key_hash).is_err());

    // 2) Corrupt index byte -> NvTexStoreReader::open must fail header index checksum.
    let mut bytes2 = std::fs::read(&store_path).unwrap();
    let last = bytes2.len() - 5;
    bytes2[last] ^= 0xFF;
    let corrupt_idx_path = dir.path().join("corrupt_index.nvtex");
    std::fs::write(&corrupt_idx_path, &bytes2).unwrap();
    assert!(NvTexStoreReader::open(&corrupt_idx_path).is_err());
}

#[test]
fn oracle_matrix_full_48_textures_544_mips_bit_exact_and_mutant() {
    let dir = tempdir().unwrap();
    let report = run_full_oracle_matrix(dir.path(), Compression::Zstd, 3).unwrap();
    assert!(report.all_passed, "full oracle matrix must pass 100%");
    assert_eq!(report.textures_tested, 48);
    assert_eq!(report.total_mips_tested, 544);
    assert_eq!(report.mips_bit_exact, 544);
    assert!(report.total_offset_oracle_elements_checked > 50_000);
    assert!(report.mutant_check.caught);
    assert!(report.mutant_check.exact_location_match);
    assert_eq!(report.mutant_check.false_positives_on_other_mips, 0);
}

#[test]
fn oracle_verify_none_and_zlib_codecs_bit_exact() {
    let dir = tempdir().unwrap();
    for codec in [Compression::None, Compression::Zlib] {
        let desc = TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1024,
            height: 512,
            depth_or_array: 1,
            mips: 0,
            format: 95, // BC6H_UF16
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        };
        let fix =
            generate_tiled_and_linear_fixture(&desc, 999, SyntheticProfile::StructuredGame)
                .unwrap();
        let (tiled, layout) = (fix.tiled, fix.layout);
        let key = TextureKey {
            file_identity_hash: [0x55; 32],
            offset: 0,
            raw_size: tiled.len() as u64,
            format: 95,
            width: 1024,
            height: 512,
            mips: layout.mips.len() as u32,
            swizzle_mode: Swizzle::SW_4KB_S.0,
        };
        let baked = bake_from_tiled(key, &tiled, codec, 3).unwrap();
        let store_path = dir.path().join(format!("codec_{}.nvtex", codec.as_str()));
        let mut writer = NvTexStoreWriter::create(&store_path, codec).unwrap();
        writer.write_entry(&baked).unwrap();
        writer.finish().unwrap();

        let reader = NvTexStoreReader::open(&store_path).unwrap();
        let (entry, linear) = reader.read_linear_chain(&baked.key_hash).unwrap();
        let (mismatches, checked) = verify_entry_against_tiled(&entry, &linear, &tiled, true).unwrap();
        assert!(mismatches.is_empty());
        assert!(checked > 1000);
    }
}

#[test]
fn request_log_crawler_raw_zlib_and_dedup() {
    let dir = tempdir().unwrap();
    let desc1 = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth_or_array: 1,
        mips: 0,
        format: 77, // BC3_UNORM
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    };
    let desc2 = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 640,
        height: 360,
        depth_or_array: 1,
        mips: 0,
        format: 83, // BC5_UNORM
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    };
    let tiled1 =
        generate_tiled_and_linear_fixture(&desc1, 101, SyntheticProfile::StructuredGame).unwrap().tiled;
    let tiled2 =
        generate_tiled_and_linear_fixture(&desc2, 202, SyntheticProfile::StructuredGame).unwrap().tiled;

    // Compress tiled2 with zlib to test zlib_tiled ingestion.
    let mut zenc = ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    zenc.write_all(&tiled2).unwrap();
    let zlib2 = zenc.finish().unwrap();

    // Write both into a single archive blob at distinct offsets.
    let blob_path = dir.path().join("archive_pack.bin");
    let mut f = File::create(&blob_path).unwrap();
    f.write_all(&[0u8; 512]).unwrap(); // leading padding
    let off1 = 512u64;
    f.write_all(&tiled1).unwrap();
    let off2 = off1 + tiled1.len() as u64;
    f.write_all(&zlib2).unwrap();
    f.flush().unwrap();

    let log_path = dir.path().join("requests.jsonl");
    let reqs = vec![
        RequestLogEntry {
            file_path: "archive_pack.bin".to_string(),
            file_identity_hash: None,
            offset: off1,
            raw_size: tiled1.len() as u64,
            format: "BC3_UNORM".to_string(),
            width: 512,
            height: 512,
            mips: 0,
            swizzle_mode: "SW_64KB_S".to_string(),
            encoding: InputEncoding::RawTiled,
            bcpack_format: None,
            intermediate_size: None,
        },
        RequestLogEntry {
            file_path: "archive_pack.bin".to_string(),
            file_identity_hash: None,
            offset: off2,
            raw_size: zlib2.len() as u64,
            format: "BC5_UNORM".to_string(),
            width: 640,
            height: 360,
            mips: 0,
            swizzle_mode: "SW_4KB_S".to_string(),
            encoding: InputEncoding::ZlibTiled,
            bcpack_format: None,
            intermediate_size: None,
        },
        // Intentional duplicate of request 0 to verify deduplication.
        RequestLogEntry {
            file_path: "archive_pack.bin".to_string(),
            file_identity_hash: None,
            offset: off1,
            raw_size: tiled1.len() as u64,
            format: "BC3_UNORM".to_string(),
            width: 512,
            height: 512,
            mips: 0,
            swizzle_mode: "SW_64KB_S".to_string(),
            encoding: InputEncoding::RawTiled,
            bcpack_format: None,
            intermediate_size: None,
        },
    ];
    let mut lf = File::create(&log_path).unwrap();
    for r in &reqs {
        writeln!(lf, "{}", serde_json::to_string(r).unwrap()).unwrap();
    }

    let store_path = dir.path().join("crawled.nvtex");
    let summary = crawl_request_log(&log_path, &store_path, Compression::Zstd, 3, None).unwrap();
    assert_eq!(summary.requests_read, 3);
    assert_eq!(summary.unique_baked, 2);
    assert_eq!(summary.duplicates_skipped, 1);

    // Verify both entries bit-exact against tiled1 and tiled2!
    let reader = NvTexStoreReader::open(&store_path).unwrap();
    assert_eq!(reader.len(), 2);
    for (idx, raw_tiled) in reader.entries.iter().zip([&tiled1, &tiled2]) {
        let (entry, linear) = reader.read_linear_chain(&idx.key_hash).unwrap();
        let (mismatches, _) = verify_entry_against_tiled(&entry, &linear, raw_tiled, true).unwrap();
        assert!(mismatches.is_empty());
    }
}

#[test]
fn request_log_crawler_full_zlib_bcpack_decode_pipeline() {
    let dir = tempdir().unwrap();
    // 256x256 BC4_UNORM SW_4KB_S full mip chain -> layout.size bytes = multiple of 8 bytes (BC4 blocks).
    let desc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 256,
        height: 256,
        depth_or_array: 1,
        mips: 0,
        format: 80, // BC4_UNORM
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    };
    let tex = Texture::new(&desc).unwrap();
    let tiled_size = tex.planes[0].layout.size as usize;
    assert_eq!(tiled_size % 8, 0);
    let block_count = tiled_size / 8;

    let tables = Arc::new(bcpack_test_encoder::uniform_tables());
    let (bcpack_stream, expected_tiled) = bcpack_test_encoder::encode_bc4_blocks(block_count, 0xCAFE);
    assert_eq!(expected_tiled.len(), tiled_size);

    // Wrap the BCPack stream in zlib to exercise the full `zlib -> BCPack -> detile -> NVTEX1` pipeline.
    let mut zenc = ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    zenc.write_all(&bcpack_stream).unwrap();
    let zlib_bcpack = zenc.finish().unwrap();

    let raw_bc_path = dir.path().join("tex_bc4.bcpack");
    let zlib_bc_path = dir.path().join("tex_bc4.zbcpack");
    std::fs::write(&raw_bc_path, &bcpack_stream).unwrap();
    std::fs::write(&zlib_bc_path, &zlib_bcpack).unwrap();

    let log_path = dir.path().join("bcpack_requests.jsonl");
    let reqs = [
        RequestLogEntry {
            file_path: "tex_bc4.bcpack".to_string(),
            file_identity_hash: None,
            offset: 0,
            raw_size: bcpack_stream.len() as u64,
            format: "BC4_UNORM".to_string(),
            width: 256,
            height: 256,
            mips: 0,
            swizzle_mode: "SW_4KB_S".to_string(),
            encoding: InputEncoding::Bcpack,
            bcpack_format: Some(4),
            intermediate_size: None,
        },
        RequestLogEntry {
            file_path: "tex_bc4.zbcpack".to_string(),
            file_identity_hash: None,
            offset: 0,
            raw_size: zlib_bcpack.len() as u64,
            format: "BC4_UNORM".to_string(),
            width: 256,
            height: 256,
            mips: 0,
            swizzle_mode: "SW_4KB_S".to_string(),
            encoding: InputEncoding::ZlibBcpack,
            bcpack_format: Some(4),
            intermediate_size: Some(bcpack_stream.len()),
        },
    ];
    let mut lf = File::create(&log_path).unwrap();
    for r in &reqs {
        writeln!(lf, "{}", serde_json::to_string(r).unwrap()).unwrap();
    }

    let store_path = dir.path().join("bcpack_store.nvtex");
    let summary =
        crawl_request_log(&log_path, &store_path, Compression::Zstd, 3, Some(tables)).unwrap();
    assert_eq!(summary.unique_baked, 2);

    // Both `bcpack` and `zlib_bcpack` must decode to identical bit-exact linear BC4 mip chains!
    let reader = NvTexStoreReader::open(&store_path).unwrap();
    let (e0, lin0) = reader.read_linear_chain(&reader.entries[0].key_hash).unwrap();
    let (e1, lin1) = reader.read_linear_chain(&reader.entries[1].key_hash).unwrap();
    assert_eq!(lin0, lin1);
    assert_eq!(e0.full_chain_blake3, e1.full_chain_blake3);

    let (m0, checked) = verify_entry_against_tiled(&e0, &lin0, &expected_tiled, true).unwrap();
    assert!(m0.is_empty());
    assert!(checked > 1000);
}

#[test]
fn positive_control_mutant_pinpoints_exact_mip_and_offset() {
    let dir = tempdir().unwrap();
    let desc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth_or_array: 1,
        mips: 0,
        format: 98, // BC7_UNORM
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    };
    let fix =
        generate_tiled_and_linear_fixture(&desc, 0xBEEF, SyntheticProfile::StructuredGame).unwrap();
    let (tiled, layout) = (fix.tiled, fix.layout);
    let key = TextureKey {
        file_identity_hash: [0x77; 32],
        offset: 0,
        raw_size: tiled.len() as u64,
        format: 98,
        width: 512,
        height: 512,
        mips: layout.mips.len() as u32,
        swizzle_mode: Swizzle::SW_64KB_S.0,
    };
    let baked = bake_from_tiled(key, &tiled, Compression::None, 3).unwrap();
    let store_path = dir.path().join("mutant_unit.nvtex");
    let mut writer = NvTexStoreWriter::create(&store_path, Compression::None).unwrap();
    writer.write_entry(&baked).unwrap();
    writer.finish().unwrap();

    let reader = NvTexStoreReader::open(&store_path).unwrap();
    let (entry, mut linear) = reader.read_linear_chain(&baked.key_hash).unwrap();

    // Flip 1 byte in mip 2 at byte offset 777.
    let target_mip = 2usize;
    let target_off = 777usize;
    let abs_off = entry.footprints[target_mip].subresource_offset as usize + target_off;
    let orig = linear[abs_off];
    linear[abs_off] ^= 0x04;

    let (mismatches, _) = verify_entry_against_tiled(&entry, &linear, &tiled, false).unwrap();
    assert_eq!(mismatches.len(), 1);
    let m = &mismatches[0];
    assert_eq!(m.tex_key, hex_encode(&baked.key_hash[..8]));
    assert_eq!(m.mip_level, target_mip as u32);
    assert_eq!(m.byte_offset, target_off);
    assert_eq!(m.expected_byte, orig);
    assert_eq!(m.actual_byte, orig ^ 0x04);
}

#[test]
fn synthetic_sgd5_dxbc_xdat_xbch_fssm_roundtrip() {
    // Construct a realistic minimal FSSM compute shader (wave32, 48 VGPRs, 36 SGPRs, 8192B LDS).
    let code = vec![0x01u8, 0x02, 0x03, 0x04, 0xBF, 0x81, 0x00, 0x00];
    let mut fssm_payload = vec![0u8; 0x200];
    fssm_payload[0..8].copy_from_slice(&6u64.to_le_bytes()); // graphics slot count
    for off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        fssm_payload[off..off + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
    }
    let rec_off = 0x80u64;
    let code_off = 0x180u64;
    fssm_payload[0x60..0x68].copy_from_slice(&rec_off.to_le_bytes()); // CS slot
    let r = rec_off as usize;
    fssm_payload[r..r + 8].copy_from_slice(&code_off.to_le_bytes());
    fssm_payload[r + 8..r + 16].copy_from_slice(&(code.len() as u64).to_le_bytes());
    fssm_payload[r + 0x14..r + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes()); // wave32
    fssm_payload[r + 0x4c..r + 0x50].copy_from_slice(&8192u32.to_le_bytes()); // LDS bytes
    let regs = 48u32 | (36u32 << 20);
    fssm_payload[r + 0x50..r + 0x54].copy_from_slice(&regs.to_le_bytes());
    // Stage data CS_RSRC2 at rec_off + 0x54 + 0x24: 16 * 512 = 8192 LDS bytes.
    let cs_rsrc2 = 16u32 << 15;
    let stage_rsrc2_off = r + 0x54 + 0x24;
    fssm_payload[stage_rsrc2_off..stage_rsrc2_off + 4].copy_from_slice(&cs_rsrc2.to_le_bytes());
    fssm_payload[code_off as usize..code_off as usize + code.len()].copy_from_slice(&code);

    let mut fssm = Vec::new();
    fssm.extend_from_slice(b"FSSM");
    fssm.extend_from_slice(&0x101u32.to_le_bytes());
    fssm.extend_from_slice(&(fssm_payload.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&fssm_payload);

    let mut zenc = ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    zenc.write_all(&fssm).unwrap();
    let fssm_zlib = zenc.finish().unwrap();

    let mut xbch = Vec::new();
    xbch.extend_from_slice(b"XBCH");
    xbch.extend_from_slice(&3u32.to_le_bytes());
    xbch.extend_from_slice(&(fssm_zlib.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&fssm_zlib);

    // Build DXIL part with NOBC bitcode + XDAT pointing to XBCH.
    let mut dxil_part = Vec::new();
    let version = (5u32 << 16) | (6u32 << 4) | 6u32; // CS SM 6.6
    dxil_part.extend_from_slice(&version.to_le_bytes());
    dxil_part.extend_from_slice(&0u32.to_le_bytes()); // size in dwords patched later
    dxil_part.extend_from_slice(b"DXIL");
    dxil_part.extend_from_slice(&0x106u32.to_le_bytes());
    let xdat_bytes = 24usize;
    let xbch_off_in_part = 0x18 + xdat_bytes;
    let nobc_off_in_part = xbch_off_in_part + xbch.len();
    dxil_part.extend_from_slice(&((nobc_off_in_part - 8) as u32).to_le_bytes());
    dxil_part.extend_from_slice(&4u32.to_le_bytes());
    // XDAT at +0x18 (24 bytes: magic, count=1, 0x24, kind=0x0d, off, size)
    dxil_part.extend_from_slice(b"XDAT");
    dxil_part.extend_from_slice(&1u32.to_le_bytes());
    dxil_part.extend_from_slice(&0x24u32.to_le_bytes());
    dxil_part.extend_from_slice(&0x0du32.to_le_bytes());
    dxil_part.extend_from_slice(&(xbch_off_in_part as u32).to_le_bytes());
    dxil_part.extend_from_slice(&(xbch.len() as u32).to_le_bytes());
    dxil_part.extend_from_slice(&xbch);
    dxil_part.extend_from_slice(b"NOBC");
    while dxil_part.len() % 4 != 0 {
        dxil_part.push(0);
    }
    let dwords = (dxil_part.len() / 4) as u32;
    dxil_part[4..8].copy_from_slice(&dwords.to_le_bytes());

    // Wrap in DXBC container.
    let mut container = Vec::new();
    container.extend_from_slice(b"DXBC");
    container.extend_from_slice(&[0u8; 16]); // hash
    container.extend_from_slice(&1u32.to_le_bytes()); // version
    container.extend_from_slice(&0u32.to_le_bytes()); // total size patched below
    container.extend_from_slice(&1u32.to_le_bytes()); // part count
    container.extend_from_slice(&36u32.to_le_bytes()); // part 0 offset
    container.extend_from_slice(b"DXIL");
    container.extend_from_slice(&(dxil_part.len() as u32).to_le_bytes());
    container.extend_from_slice(&dxil_part);
    let total_len = container.len() as u32;
    container[24..28].copy_from_slice(&total_len.to_le_bytes());

    // Wrap DXBC in SGD5 record (raw deflate).
    let mut def = DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    def.write_all(&container).unwrap();
    let packed = def.finish().unwrap();

    let name = b"CS_SyntheticTest_deadbeef_Wrapped";
    let mut sgd5 = Vec::new();
    sgd5.extend_from_slice(b"SGD5\0\0\0\0");
    sgd5.push((name.len() + 1) as u8);
    sgd5.extend_from_slice(name);
    sgd5.push(0); // NUL
    sgd5.push(0x3c); // compute kind
    let n = (packed.len() + 12) as u32;
    sgd5.extend_from_slice(&n.to_le_bytes());
    sgd5.extend_from_slice(&0x000D_DCE7_u32.to_le_bytes());
    sgd5.extend_from_slice(&n.to_le_bytes());
    sgd5.extend_from_slice(&(container.len() as u32).to_le_bytes());
    sgd5.extend_from_slice(&packed);

    let recs = scan_sgd5_records(&sgd5);
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].name, Some("CS_SyntheticTest_deadbeef_Wrapped"));
    assert_eq!(recs[0].kind, 0x3c);
    assert_eq!(recs[0].unpacked_size, container.len());

    let parsed = parse_dxbc_container(&container).unwrap();
    assert!(parsed.nobc_verified);
    assert!(!parsed.has_llvm_bitcode);
    assert_eq!(parsed.programs.len(), 1);
    let p = &parsed.programs[0];
    assert_eq!(p.stage, "cs");
    assert_eq!(p.wave_size, 32);
    assert_eq!(p.vgprs, 48);
    assert_eq!(p.sgprs, 36);
    assert_eq!(p.lds_bytes, 8192);
    assert_eq!(p.fssm_code_key, format!("{:016x}", fssm_code_key_u64(&code)));
}

type Ran = (Option<i32>, String, String);

fn ran(command: &mut std::process::Command, dir: &std::path::Path) -> Ran {
    let out = command.current_dir(dir).output().unwrap();
    (
        out.status.code(),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

fn baker(args: &[&str], dir: &std::path::Path) -> Ran {
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_larp-baker"));
    ran(command.args(args), dir)
}

fn baker_on(args: &[&str], dir: &std::path::Path, threads: &str) -> Ran {
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_larp-baker"));
    ran(command.args(args).env("RAYON_NUM_THREADS", threads), dir)
}

#[cfg(unix)]
fn limited(limit: &str, args: &[&str], dir: &std::path::Path) -> Ran {
    let mut command = std::process::Command::new("sh");
    command
        .arg("-c")
        .arg(format!("{limit} && exec \"$0\" \"$@\""))
        .arg(env!("CARGO_BIN_EXE_larp-baker"))
        .args(args)
        .env("RAYON_NUM_THREADS", "2");
    ran(&mut command, dir)
}

fn nvds_row(file: &std::path::Path, offset: usize, src: usize, dst: usize, flags: u32) -> String {
    let meta = std::fs::metadata(file).unwrap();
    #[cfg(windows)]
    let time = std::os::windows::fs::MetadataExt::last_write_time(&meta);
    #[cfg(not(windows))]
    let time = 0u64;
    let mut key = vec![];
    for n in [0x51u64, meta.len(), time, offset as u64] {
        key.extend(n.to_le_bytes());
    }
    for n in [src as u32, 0, dst as u32, flags] {
        key.extend(n.to_le_bytes());
    }
    format!("{}\tarchive.bin\n", hex_encode(&key))
}

#[test]
fn pc_bake_and_verify_pack_cli_levels_filter_and_exit_codes() {
    let dir = tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let text: Vec<u8> = (0..150_000u32)
        .flat_map(|i| format!("request {} of archive {}\n", i % 977, i % 13).into_bytes())
        .take(150_000)
        .collect();
    let mut zenc = ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    zenc.write_all(&text).unwrap();
    let zlib = zenc.finish().unwrap();
    let mut seed = 0x2545_F491u32;
    let noise: Vec<u8> = (0..80_104)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect();
    let archive = at("archive.bin");
    std::fs::write(&archive, [&text[..], &zlib[..], &noise[..]].concat()).unwrap();
    let rows = [
        nvds_row(&archive, 0, text.len(), text.len(), 0),
        nvds_row(&archive, text.len(), zlib.len(), text.len(), 1),
        nvds_row(&archive, text.len() + zlib.len(), noise.len(), noise.len(), 0),
    ];
    std::fs::write(at("reads.tsv"), rows.concat()).unwrap();
    let bake = |out: &str, extra: &[&str]| {
        let mut args = vec!["pc-bake", "--memory", "--request-log", "reads.tsv", "--out", out];
        args.extend_from_slice(extra);
        baker(&args, dir.path())
    };
    let files = |out: &str| {
        (
            std::fs::read(at(out)).unwrap(),
            std::fs::read(at(out).with_extension("index")).unwrap(),
        )
    };

    let (code, stdout, stderr) = bake("six.pack", &["--level", "6"]);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stdout.contains("GDeflate level=6 threads="), "{stdout}");
    assert!(
        stdout.contains("NVDS1 skipped_decode=0 raw_fallback=1 encode_errors=0"),
        "{stdout}"
    );
    assert!(stdout.contains("3 unique requests, "), "{stdout}");
    assert!(!stdout.contains("bcpack_only"), "{stdout}");
    assert_eq!(bake("six-again.pack", &["--level", "6"]).0, Some(0));
    assert!(files("six.pack") == files("six-again.pack"));

    let (code, stdout, _) = bake("default.pack", &[]);
    assert_eq!(code, Some(0));
    assert!(stdout.contains("GDeflate level=9 threads="), "{stdout}");
    assert_eq!(bake("nine.pack", &["--level", "9"]).0, Some(0));
    assert!(files("default.pack") == files("nine.pack"));
    assert!(files("nine.pack").0.len() < files("six.pack").0.len());
    assert_eq!(bake("twelve.pack", &["--level", "12"]).0, Some(0));
    assert_eq!(bake("one.pack", &["--level", "1"]).0, Some(0));
    assert!(files("twelve.pack").0.len() < files("one.pack").0.len());

    for bad in ["0", "13", "nine"] {
        let (code, _, stderr) = bake("refused.pack", &["--level", bad]);
        assert_eq!(code, Some(2), "{stderr}");
        assert!(!at("refused.pack").exists());
    }
    let (code, _, stderr) = baker(
        &["pc-bake", "--bcpack-only", "--request-log", "reads.tsv", "--out", "refused.pack"],
        dir.path(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(!at("refused.pack").exists());

    let (code, stdout, stderr) = bake("bcpack.pack", &["--bcpack-only"]);
    assert_eq!(code, Some(1));
    assert!(
        stdout.contains(
            "NVDS1 bcpack_only total_rows=3 bcpack_kept=0 raw_skipped=2 zlib_skipped=1 raw_fallback=0 encode_errors=0"
        ),
        "{stdout}"
    );
    assert!(stderr.contains("no bakeable requests"), "{stderr}");

    for pack in ["six.pack", "nine.pack", "one.pack", "twelve.pack"] {
        let (code, stdout, stderr) = baker(&["verify-pack", "--pack", pack], dir.path());
        assert_eq!(code, Some(0), "{stderr}");
        assert!(
            stdout.starts_with("verify-pack PASS NVDS1 entries=3 gdeflate=2 raw=1 payload_bytes="),
            "{stdout}"
        );
        assert!(stdout.contains("decoded_bytes=380104 "), "{stdout}");
        assert!(stdout.trim_end().ends_with("decode_check=structure"), "{stdout}");
        let (code, stdout, _) = baker(&["verify-pack", "--pack", pack, "--decode-check"], dir.path());
        assert_eq!(code, Some(0));
        assert!(stdout.trim_end().ends_with("decode_check=full"), "{stdout}");
    }
    std::fs::rename(at("six.index"), at("moved.index")).unwrap();
    assert_eq!(baker(&["verify-pack", "--pack", "six.pack"], dir.path()).0, Some(1));
    let moved = ["verify-pack", "--pack", "six.pack", "--index", "moved.index"];
    assert_eq!(baker(&moved, dir.path()).0, Some(0));

    let pack_len = std::fs::metadata(at("six.pack")).unwrap().len() as usize;
    for (file, byte) in [
        ("six.pack", 0),
        ("six.pack", 9),
        ("six.pack", 40),
        ("six.pack", 64 + 5),
        ("six.pack", pack_len - 1),
        ("moved.index", 9),
        ("moved.index", 64 + 3),
        ("moved.index", 64 + 50),
        ("moved.index", 64 + 3 * 64 - 1),
    ] {
        let good = std::fs::read(at(file)).unwrap();
        let mut bad = good.clone();
        bad[byte] ^= 0x10;
        std::fs::write(at(file), &bad).unwrap();
        for extra in [&[][..], &["--decode-check"][..]] {
            let (code, stdout, stderr) = baker(&[&moved[..], extra].concat(), dir.path());
            assert_eq!(code, Some(1), "{file} byte {byte}: {stdout}");
            assert!(!stdout.contains("PASS"), "{file} byte {byte}: {stdout}");
            assert!(stderr.starts_with("Error: "), "{file} byte {byte}: {stderr}");
        }
        std::fs::write(at(file), &good).unwrap();
        assert_eq!(baker(&moved, dir.path()).0, Some(0));
    }
}

fn prose(n: usize, salt: usize) -> Vec<u8> {
    (0..)
        .flat_map(|i: usize| format!("row {} of archive {salt} lane {}\n", i % 811, i % 7).into_bytes())
        .take(n)
        .collect()
}

#[test]
fn a_fresh_process_bakes_and_decode_checks_on_many_threads() {
    let dir = tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let text = prose(96 * 4000 + 70_000, 0);
    let archive = at("archive.bin");
    std::fs::write(&archive, &text).unwrap();
    let rows: String = (0..96)
        .map(|i| nvds_row(&archive, i * 4000, 3000 + 700 * i, 3000 + 700 * i, 0))
        .collect();
    std::fs::write(at("reads.tsv"), rows).unwrap();
    let files = |out: &str| {
        (
            std::fs::read(at(out)).unwrap(),
            std::fs::read(at(out).with_extension("index")).unwrap(),
        )
    };
    for (out, threads) in [("eight.pack", "8"), ("one.pack", "1")] {
        let bake = ["pc-bake", "--memory", "--level", "6", "--request-log", "reads.tsv", "--out", out];
        let (code, stdout, stderr) = baker_on(&bake, dir.path(), threads);
        assert_eq!(code, Some(0), "{stderr}");
        assert!(stdout.contains(&format!("GDeflate level=6 threads={threads}\n")), "{stdout}");
        assert!(stdout.contains("96 unique requests, "), "{stdout}");
        assert!(
            stdout.contains("NVDS1 skipped_decode=0 raw_fallback=0 encode_errors=0"),
            "{stdout}"
        );
        let check = ["verify-pack", "--pack", out, "--decode-check"];
        let (code, stdout, stderr) = baker_on(&check, dir.path(), "8");
        assert_eq!(code, Some(0), "{stderr}");
        assert!(
            stdout.starts_with("verify-pack PASS NVDS1 entries=96 gdeflate=96 raw=0 "),
            "{stdout}"
        );
    }
    assert!(files("eight.pack") == files("one.pack"));
}

#[cfg(unix)]
#[test]
fn pc_bake_stays_inside_a_low_open_file_limit() {
    let dir = tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let mut rows = String::new();
    for i in 0..300 {
        let name = format!("archive{i}.bin");
        let body = prose(2000 + i, i);
        std::fs::write(at(&name), &body).unwrap();
        rows += &nvds_row(&at(&name), 0, body.len(), body.len(), 0).replace("archive.bin", &name);
    }
    std::fs::write(at("reads.tsv"), rows).unwrap();
    let low = "ulimit -n 96";
    let (code, stdout, _) = ran(std::process::Command::new("sh").args(["-c", "ulimit -n 96 && ulimit -n"]), dir.path());
    assert_eq!((code, stdout.trim()), (Some(0), "96"));
    let bake = |out: &'static str| ["pc-bake", "--memory", "--level", "6", "--request-log", "reads.tsv", "--out", out];
    let (code, stdout, stderr) = limited(low, &bake("low.pack"), dir.path());
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stdout.contains("300 unique requests, "), "{stdout}");
    let (code, stdout, stderr) = limited(low, &["verify-pack", "--pack", "low.pack", "--decode-check"], dir.path());
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stdout.starts_with("verify-pack PASS NVDS1 entries=300 "), "{stdout}");
    assert_eq!(baker(&bake("free.pack"), dir.path()).0, Some(0));
    for ext in ["pack", "index"] {
        let read = |name: &str| std::fs::read(at(name).with_extension(ext)).unwrap();
        assert!(read("low") == read("free"));
    }
}

#[cfg(unix)]
#[test]
fn verify_pack_rejects_a_huge_sidecar_inside_an_address_space_limit() {
    let dir = tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let text = prose(90_000, 3);
    let archive = at("archive.bin");
    std::fs::write(&archive, &text).unwrap();
    let rows = [
        nvds_row(&archive, 0, 70_000, 70_000, 0),
        nvds_row(&archive, 70_000, 20_000, 20_000, 0),
    ];
    std::fs::write(at("reads.tsv"), rows.concat()).unwrap();
    let bake = ["pc-bake", "--memory", "--request-log", "reads.tsv", "--out", "nvds.pack"];
    assert_eq!(baker(&bake, dir.path()).0, Some(0));
    let tight = "ulimit -v 1048576";
    let huge = 1u64 << 40;
    let resize = |name: &str, len: u64| {
        let file = std::fs::OpenOptions::new().write(true).open(at(name)).unwrap();
        file.set_len(len).unwrap();
    };
    for extra in [&[][..], &["--decode-check"][..]] {
        let verify = [&["verify-pack", "--pack", "nvds.pack"][..], extra].concat();
        let (code, stdout, stderr) = limited(tight, &verify, dir.path());
        assert_eq!(code, Some(0), "{stderr}");
        assert!(stdout.starts_with("verify-pack PASS NVDS1 entries=2 "), "{stdout}");

        let good = std::fs::metadata(at("nvds.index")).unwrap().len();
        resize("nvds.index", huge);
        let (code, stdout, stderr) = limited(tight, &verify, dir.path());
        assert_eq!(code, Some(1), "{stdout}{stderr}");
        assert_eq!(stderr.trim(), "Error: index size does not match the pack header");
        resize("nvds.index", good);

        std::fs::copy(at("nvds.pack"), at("huge.pack")).unwrap();
        std::fs::copy(at("nvds.index"), at("huge.index")).unwrap();
        resize("huge.pack", huge);
        let control = [&["verify-pack", "--pack", "huge.pack"][..], extra].concat();
        let (code, _, stderr) = limited(tight, &control, dir.path());
        assert_eq!(code, Some(1), "{stderr}");
        assert!(stderr.contains("os error 12"), "{stderr}");
        std::fs::remove_file(at("huge.pack")).unwrap();
        assert_eq!(limited(tight, &verify, dir.path()).0, Some(0));
    }
}

fn txp_game(dir: &std::path::Path) -> usize {
    use larp_baker::ttpf_bake::synthetic::{
        Enc, RETAIL, Texture, build_at, placed, retail_archive, tiled,
    };
    let one = retail_archive(1, &[Enc::Raw, Enc::Zlib, Enc::ZlibShort]);
    let two = build_at(
        0x1000,
        RETAIL
            .into_iter()
            .enumerate()
            .map(|(i, words)| Texture {
                words,
                tiled: tiled(words, 2 + i),
                encodings: vec![Enc::Zlib, Enc::RawShort],
                block_bytes: 64 << 10,
            })
            .collect(),
    );
    std::fs::create_dir_all(dir.join("game/ttdb_ui")).unwrap();
    std::fs::write(dir.join("game/ttdb_maps.ttpf"), &one.file).unwrap();
    std::fs::write(dir.join("game/ttdb_ui/Platform.ttpf"), &two.file).unwrap();
    std::fs::write(dir.join("game/readme.txt"), b"not an archive").unwrap();
    RETAIL.iter().map(|&w| placed(w).parts.len()).sum()
}

#[test]
fn verify_ttpf_cli_counts_every_texture_and_fails_on_a_broken_record() {
    let dir = tempdir().unwrap();
    let parts = txp_game(dir.path());
    let (code, out, err) = baker(&["verify-ttpf", "--game-dir", "game"], dir.path());
    assert_eq!(code, Some(0), "{err}");
    assert!(
        out.contains(&format!("archives=2 textures=8 parts={} errors=0 ", 2 * parts)),
        "{out}"
    );
    let (code, out, _) = baker(
        &["verify-ttpf", "--game-dir", "game", "--only", "ttdb_ui/*"],
        dir.path(),
    );
    assert_eq!(code, Some(0));
    assert!(out.contains(&format!("archives=1 textures=4 parts={parts} errors=0 ")), "{out}");
    let (code, _, _) = baker(&["verify-ttpf", "--game-dir", "game", "--only", "none"], dir.path());
    assert_ne!(code, Some(0));
    let path = dir.path().join("game/ttdb_maps.ttpf");
    let mut file = std::fs::read(&path).unwrap();
    let count = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize - 1;
    let records = (24 + 8 * count).next_multiple_of(256);
    assert_eq!(file[records + 16 + 4..][..2], [0x1B, 0x03]);
    file[records + 16 + 4..][..2].copy_from_slice(&[0x3B, 0x02]);
    std::fs::write(&path, &file).unwrap();
    let (code, out, err) = baker(&["verify-ttpf", "--game-dir", "game"], dir.path());
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("archives=2 textures=8 ") && out.contains(" errors=1 "), "{out}");
    assert!(err.contains("ttdb_maps.ttpf: record 0 "), "{err}");
    std::fs::write(&path, b"RDS5").unwrap();
    let (code, _, err) = baker(&["verify-ttpf", "--game-dir", "game"], dir.path());
    assert_eq!(code, Some(1));
    assert!(err.contains("ttdb_maps.ttpf"), "{err}");
}

#[test]
fn ttpf_bake_cli_is_thread_independent_skips_current_packs_and_verifies() {
    let dir = tempdir().unwrap();
    txp_game(dir.path());
    let mut packs = vec![];
    for threads in ["1", "8", "24"] {
        let out = format!("out{threads}");
        let mut args = vec!["ttpf-bake", "--game-dir", "game", "--out-dir", &out, "--threads", threads];
        if threads == "8" {
            args.extend(["--decode-verify", "--verify-after-write"]);
        }
        let (code, stdout, err) = baker(&args, dir.path());
        assert_eq!(code, Some(0), "{err}");
        assert!(stdout.contains("ttpf-bake PASS archives=2 baked=2 kept=0 textures=8 "), "{stdout}");
        let level = larp_baker::ttpf_bake::DEFAULT_LEVEL;
        assert!(stdout.contains(&format!(" level={level} threads={threads}")), "{stdout}");
        let receipts: Vec<serde_json::Value> = stdout.lines()
            .filter_map(|line| line.strip_prefix("TXP_COMPLETE "))
            .map(|record| serde_json::from_str(record).unwrap())
            .collect();
        assert_eq!(receipts.len(), 2);
        for receipt in receipts {
            let relative = receipt["archive"].as_str().unwrap();
            let pack = format!("{out}/{}", relative.replace(".ttpf", ".txp"));
            let size = std::fs::metadata(dir.path().join(&pack)).unwrap().len();
            assert_eq!(receipt["size"], size);
            assert_eq!(receipt["units"], 29);
            assert_eq!(receipt["kept"], false);
            let (code, verify, err) =
                baker(&["verify-pack", "--pack", &pack, "--decode-check"], dir.path());
            assert_eq!(code, Some(0), "{err}");
            assert!(verify.contains(receipt["blake3"].as_str().unwrap()), "{verify}");
        }
        packs.push([
            std::fs::read(dir.path().join(&out).join("ttdb_maps.txp")).unwrap(),
            std::fs::read(dir.path().join(&out).join("ttdb_ui/Platform.txp")).unwrap(),
        ]);
    }
    assert!(packs.iter().all(|p| *p == packs[0]));
    assert_ne!(packs[0][0], packs[0][1]);
    let again = ["ttpf-bake", "--game-dir", "game", "--out-dir", "out1"];
    let (code, stdout, _) = baker(&again, dir.path());
    assert_eq!(code, Some(0));
    assert!(stdout.contains("archives=2 baked=0 kept=2 "), "{stdout}");
    assert!(stdout.contains("kept ttdb_ui/Platform.ttpf"), "{stdout}");
    let (code, stdout, _) = baker(&[&again[..], &["--force"]].concat(), dir.path());
    assert_eq!(code, Some(0));
    assert!(stdout.contains("archives=2 baked=2 kept=0 "), "{stdout}");
    assert_eq!(std::fs::read(dir.path().join("out1/ttdb_maps.txp")).unwrap(), packs[0][0]);
    let (code, stdout, _) = baker(&[&again[..], &["--only", "PLATFORM", "--level", "9"]].concat(), dir.path());
    assert_eq!(code, Some(0));
    assert!(stdout.contains("archives=1 baked=1 kept=0 ") && stdout.contains(" level=9 "), "{stdout}");
    assert_ne!(std::fs::read(dir.path().join("out1/ttdb_ui/Platform.txp")).unwrap(), packs[0][1]);
    let (code, _, err) = baker(
        &["verify-pack", "--pack", "out1/ttdb_ui/Platform.txp", "--decode-check"],
        dir.path(),
    );
    assert_eq!(code, Some(0), "{err}");
    for bad in [&["--level", "13"][..], &["--threads", "0"][..], &["--only", "nothing"][..]] {
        let (code, _, _) = baker(&[&again[..], bad].concat(), dir.path());
        assert_ne!(code, Some(0), "{bad:?}");
    }
    let pack = "out8/ttdb_maps.txp";
    let (code, stdout, err) = baker(&["verify-pack", "--pack", pack, "--decode-check"], dir.path());
    assert_eq!(code, Some(0), "{err}");
    assert!(stdout.starts_with("verify-pack PASS NVTXP001 textures=4 "), "{stdout}");
    assert!(stdout.contains("decode_check=full"), "{stdout}");
    let good = &packs[0][0];
    let header = 128;
    let payload_end = u64::from_le_bytes(good[72..80].try_into().unwrap()) as usize;
    for at in [0, 20, 40, 72, 100, header, (header + payload_end) / 2, payload_end - 1, payload_end, good.len() - 1] {
        let mut m = good.clone();
        m[at] ^= 0x01;
        std::fs::write(dir.path().join(pack), &m).unwrap();
        let (code, stdout, _) = baker(&["verify-pack", "--pack", pack, "--decode-check"], dir.path());
        assert_eq!(code, Some(1), "byte {at}: {stdout}");
    }
    std::fs::write(dir.path().join(pack), good).unwrap();
    let (code, _, _) = baker(&["verify-pack", "--pack", pack], dir.path());
    assert_eq!(code, Some(0));
    let leftovers: Vec<_> = std::fs::read_dir(dir.path().join("out1"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .filter(|n| n.to_string_lossy().ends_with(".part"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
#[ignore = "writes the .ttpf smoke fixture into NVTXP_SMOKE_DIR"]
fn write_ttpf_smoke_fixture() {
    let dir = std::path::PathBuf::from(std::env::var_os("NVTXP_SMOKE_DIR").unwrap());
    txp_game(&dir);
}
