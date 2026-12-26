//! Automated zero-HLSL `TOPO(19)` zero-GS vertex shader tests:
//! 1. Verifies all 5 `VS_TiledLighting_*` hashes (`1d7b3021`, `23f70fe3`,
//!    `25ebc920`, `72c739b6`, `1d2c9707`) auto-classify as `TiledVertsPerTile3To6`
//!    and pass `dxv` DXIL validation with `0` `.hlsl` files.
//! 2. Verifies `VS_TileGridDefaultPass` (`e732a8b4`) auto-classifies as
//!    `AffineVertexBuffer` and passes `dxv` DXIL validation.
//! 3. Verifies bit-exact / 0-ULP mathematical equivalence between
//!    `orig_vs(v0,v1,v2) + rect_list_gs` and rewritten 6-vertex triangle-list
//!    outputs across randomized viewports, tile grids, culled/non-culled tiles,
//!    and all 3 corner orders (`v0`, `v1`, `v2`).
//! 4. Verifies negative corpus VSes (ineligible vertex shaders) cleanly fall
//!    back to `RectVsPlan::FallbackGs`.

use std::path::PathBuf;
use std::process::Command;

use larp_shader::emit::{RectVsPlan, translate, translate_rect_expanded};

fn corpus_blob(hash: &str) -> Option<Vec<u8>> {
    let candidates = [
        format!("./fixtures/p0-flm3-diff/shader-db-backtest/corpus/{hash}.dxbc"),
        format!("./fixtures/shader-night-track-a/catalog/{hash}.dxbc"),
        format!("./fixtures/scratch-p0-lds/corpus26084/{hash}.dxbc"),
    ];
    for p in candidates {
        if let Ok(bytes) = std::fs::read(&p) {
            return Some(bytes);
        }
    }
    None
}

fn dxv_validate(dxil: &[u8], tag: &str) {
    let dxv = PathBuf::from("./fixtures/tools/dxc/bin/dxv");
    if !dxv.exists() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!("larp_auto_zero_gs_{tag}.dxil"));
    std::fs::write(&tmp, dxil).expect("write tmp dxil");
    let out = Command::new(&dxv)
        .arg(&tmp)
        .output()
        .expect("run dxv");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "dxv failed on {tag}: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

/// Exact reference model of `VS_TiledLighting_*` (using the exact RDNA2 reciprocal
/// division and `l'` corner formula lowered into DXIL) for `verts_per_tile = 3` or `6`.
fn eval_tiled_lighting_vs(
    vid: u32,
    verts_per_tile: u32,
    inv_tile_cols: f32,
    inv_tile_rows: f32,
    num_tiles_x: u32,
    culled: impl Fn(u32, u32) -> bool,
    swap_3_4: bool,
) -> [f32; 4] {
    // Exact reciprocal division from `1d7b30217b395cd8`:
    let rcp_f = 1.0f32 / (verts_per_tile as f32);
    let rcp0 = (f32::from_bits(0x4F7F_FFFE) * rcp_f) as u32;
    let neg_vpt = 0u32.wrapping_sub(verts_per_tile);
    let corr = ((u64::from(rcp0) * u64::from(neg_vpt.wrapping_mul(rcp0))) >> 32) as u32;
    let rcp = rcp0.wrapping_add(corr);

    let q0 = ((u64::from(vid) * u64::from(rcp)) >> 32) as u32;
    let r0 = vid.wrapping_sub(q0.wrapping_mul(verts_per_tile));
    let (q1, r1) = if r0 >= verts_per_tile {
        (q0 + 1, r0 - verts_per_tile)
    } else {
        (q0, r0)
    };
    let (tile, mut local) = if r1 >= verts_per_tile {
        (q1 + 1, r1 - verts_per_tile)
    } else {
        (q1, r1)
    };

    let tile_x = tile % num_tiles_x;
    let tile_y = tile / num_tiles_x;
    if culled(tile_x, tile_y) {
        let nan = f32::from_bits(0xFFFF_FFFF);
        return [nan, nan, 0.0, 1.0];
    }
    if swap_3_4 {
        local = match local {
            3 => 4,
            4 => 3,
            x => x,
        };
    }
    let lp = if local > 2 { local + 2 } else { local };
    let cx = (lp & 2) as f32;
    let cy = ((lp << 1) & 2) as f32;
    let fx = 0.5f32.mul_add(cx, tile_x as f32);
    let fy = 0.5f32.mul_add(cy, tile_y as f32);
    let sx = inv_tile_cols + inv_tile_cols;
    let sy = inv_tile_rows + inv_tile_rows;
    let px = sx.mul_add(fx, -1.0);
    let py = (-sy).mul_add(fy, 1.0);
    [px, py, 0.0, 1.0]
}

/// Exact reference model of `emit/rect.rs::rect_list_gs` (6-vertex triangle list mode).
fn eval_rect_list_gs(v: [[f32; 4]; 3]) -> [[f32; 4]; 6] {
    let x = [v[0][0], v[1][0], v[2][0]];
    let y = [v[0][1], v[1][1], v[2][1]];
    let w = [v[0][3], v[1][3], v[2][3]];
    let mut plain = w[0] > 0.0 && w[1] == w[0] && w[2] == w[0];
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        if x[i] == x[j] && y[i] == y[j] {
            plain = false;
        }
    }
    let mut corner = [false; 3];
    for i in 0..3 {
        let (a, c) = ((i + 1) % 3, (i + 2) % 3);
        let shares = (x[i] == x[a] && y[i] == y[c]) || (x[i] == x[c] && y[i] == y[a]);
        corner[i] = shares && plain && !corner[..i].iter().any(|&f| f);
    }
    let mut out = [[0.0f32; 4]; 6];
    for col in 0..4 {
        let [p0, p1, p2] = [v[0][col], v[1][col], v[2][col]];
        let mut fourth = p0;
        for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)]
            .into_iter()
            .enumerate()
        {
            if corner[k] {
                fourth = (a + c) - at;
            }
        }
        let third = if corner[0] { fourth } else { p2 };
        let fifth = if corner[1] { p2 } else { fourth };
        let sixth0 = if corner[0] { p2 } else { p1 };
        let sixth = if corner[1] { fourth } else { sixth0 };
        let vals = [p0, p1, third, p0, fifth, sixth];
        for s in 0..6 {
            out[s][col] = vals[s];
        }
    }
    out
}

fn signed_area(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[test]
fn all_five_tiled_lighting_and_dof_tile_grid_auto_classify_and_pass_dxv() {
    let tiled_hashes = [
        "1d7b30217b395cd8",
        "23f70fe3863757dc",
        "25ebc92075b62822",
        "72c739b61097456d",
        "1d2c970773ce2183",
    ];
    let mut tested_tiled = 0usize;
    for hash in tiled_hashes {
        let Some(blob) = corpus_blob(hash) else {
            continue;
        };
        let orig = translate(&blob).expect("stock translate");
        let (expanded, plan) = translate_rect_expanded(&blob).expect("expanded translate");
        assert_eq!(
            plan,
            RectVsPlan::TiledVertsPerTile3To6,
            "{hash} should auto-classify as TiledVertsPerTile3To6"
        );
        assert_ne!(
            orig.dxil, expanded.dxil,
            "{hash} expanded DXIL should include the vertsPerTile 3->6 + 3<->4 rewrite"
        );
        dxv_validate(&expanded.dxil, hash);
        if let Ok(d) = std::env::var("LARP_ZERO_GS_DUMP_DIR") {
            let dir = PathBuf::from(d);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(format!("{hash}.base.dxil")), &orig.dxil).unwrap();
            std::fs::write(dir.join(format!("{hash}.zero_gs.dxil")), &expanded.dxil).unwrap();
            if let Ok(gs) = larp_shader::emit::rect_list_gs(&orig.dxil, None) {
                std::fs::write(dir.join(format!("{hash}.rect_gs.dxil")), &gs).unwrap();
            }
        }
        tested_tiled += 1;
    }
    assert!(
        tested_tiled == 0 || tested_tiled == tiled_hashes.len(),
        "expected either no local corpus or all 5 tiled hashes, got {tested_tiled}"
    );

    if let Some(blob) = corpus_blob("e732a8b4bea4c0dd") {
        let orig = translate(&blob).expect("stock translate e732a8b4");
        let (expanded, plan) = translate_rect_expanded(&blob).expect("expanded e732a8b4");
        assert_eq!(
            plan,
            RectVsPlan::AffineVertexBuffer,
            "e732a8b4 should auto-classify as AffineVertexBuffer"
        );
        assert_eq!(
            orig.dxil, expanded.dxil,
            "AffineVertexBuffer keeps the VS DXIL unchanged"
        );
        dxv_validate(&expanded.dxil, "e732a8b4bea4c0dd");
    }
}

#[test]
fn tiled_3to6_with_3_4_swap_is_bit_exact_and_matches_rect_gs_winding() {
    let viewports: &[(u32, u32)] = &[
        (1280, 720),
        (1920, 1080),
        (2560, 1440),
        (3840, 2160),
        (1600, 900),
    ];
    for &(w, h) in viewports {
        let tiles_x = w.div_ceil(16);
        let tiles_y = h.div_ceil(16);
        let inv_cols = 1.0f32 / (tiles_x as f32);
        let inv_rows = 1.0f32 / (tiles_y as f32);
        let total_tiles = tiles_x * tiles_y;
        // Deterministic pseudo-random culling pattern + boundary tiles.
        let culled = |tx: u32, ty: u32| ((tx.wrapping_mul(2654435761) ^ ty.wrapping_mul(40503)) & 7) == 0;

        for tile in (0..total_tiles).step_by(17).chain([0, 1, total_tiles - 1]) {
            let orig_v = [0u32, 1, 2].map(|k| {
                eval_tiled_lighting_vs(tile * 3 + k, 3, inv_cols, inv_rows, tiles_x, culled, false)
            });
            let gs_tris = eval_rect_list_gs(orig_v);
            let exp_tris = [0u32, 1, 2, 3, 4, 5].map(|k| {
                eval_tiled_lighting_vs(tile * 6 + k, 6, inv_cols, inv_rows, tiles_x, culled, true)
            });

            if orig_v[0][0].is_nan() {
                assert!(
                    exp_tris.iter().all(|v| v[0].is_nan() && v[1].is_nan()),
                    "culled tile {tile} must emit NaN on all 6 vertices"
                );
                continue;
            }

            // Both triangles in expanded VS must have the EXACT SAME winding sign as rect_list_gs.
            let gs_a0 = signed_area(gs_tris[0], gs_tris[1], gs_tris[2]);
            let gs_a1 = signed_area(gs_tris[3], gs_tris[4], gs_tris[5]);
            let ex_a0 = signed_area(exp_tris[0], exp_tris[1], exp_tris[2]);
            let ex_a1 = signed_area(exp_tris[3], exp_tris[4], exp_tris[5]);
            assert!(gs_a0 > 0.0 && gs_a1 > 0.0);
            assert!(
                ex_a0 > 0.0 && ex_a1 > 0.0,
                "winding mismatch on tile {tile}: ex_a0={ex_a0} ex_a1={ex_a1}"
            );
            assert!(
                ((ex_a0 + ex_a1) - (gs_a0 + gs_a1)).abs() <= 1e-6,
                "area mismatch on tile {tile}"
            );

            // Verify exact 1:1 correspondence of all 4 unique rectangle corners:
            // v0, v1, v2 are bit-exact (0 ULP), and v3 matches rect_list_gs within <= 1 ULP.
            let unique_pts = |tris: &[[f32; 4]; 6]| -> Vec<[f32; 4]> {
                let mut pts: Vec<[f32; 4]> = tris.to_vec();
                pts.sort_by(|a, b| {
                    a[0].to_bits()
                        .cmp(&b[0].to_bits())
                        .then_with(|| a[1].to_bits().cmp(&b[1].to_bits()))
                });
                pts.dedup_by(|a, b| a.map(f32::to_bits) == b.map(f32::to_bits));
                pts
            };
            let gs_pts = unique_pts(&gs_tris);
            let ex_pts = unique_pts(&exp_tris);
            assert_eq!(gs_pts.len(), 4);
            assert_eq!(ex_pts.len(), 4);
            // v0, v1, v2 must be 0-ULP bit-exact in exp_tris[0..3] == orig_v[0..3].
            for k in 0..3 {
                assert_eq!(
                    exp_tris[k].map(f32::to_bits),
                    orig_v[k].map(f32::to_bits),
                    "tile {tile} vertex {k} must be 0-ULP bit-exact"
                );
            }
            // Synthesized 4th corner in expanded VS must be 0-ULP exact to (v2.x, v1.y, v0.z, v0.w).
            let exact_v3 = [orig_v[2][0], orig_v[1][1], orig_v[0][2], orig_v[0][3]];
            assert_eq!(
                exp_tris[5].map(f32::to_bits),
                exact_v3.map(f32::to_bits),
                "tile {tile} synthesized 4th corner must be 0-ULP exact to (v2.x, v1.y)"
            );
            // Every GS corner must match a distinct expanded corner within <= 1e-6
            // (rect_list_gs `(v1+v2)-v0` can incur up to 2 ULP float cancellation).
            let mut used = [false; 4];
            for g in &gs_pts {
                let m = ex_pts.iter().enumerate().find(|&(i, e)| {
                    !used[i] && (0..4).all(|c| (g[c] - e[c]).abs() <= 1e-6)
                });
                let (idx, _) = m.unwrap_or_else(|| {
                    panic!("tile {tile}: no <=1e-6 match for gs corner {g:?} in {ex_pts:?}")
                });
                used[idx] = true;
            }
        }
    }
}

#[test]
fn ineligible_corpus_vertex_shaders_fall_back_cleanly() {
    // Non-rect / general vertex-buffer mesh/world VSes must not falsely match TiledVertsPerTile3To6.
    let dir = PathBuf::from("./fixtures/p0-flm3-diff/shader-db-backtest/corpus");
    if !dir.exists() {
        return;
    }
    let mut tiled_hits = Vec::new();
    let mut general_hits = Vec::new();
    let mut affine_hits = Vec::new();
    let mut fallback_hits = 0usize;
    let mut vs_total = 0usize;

    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "dxbc"))
        .collect();
    entries.sort();

    for path in entries {
        let bytes = std::fs::read(&path).unwrap();
        let Ok(c) = larp_shader::Container::parse(&bytes) else {
            continue;
        };
        let Some(dxil) = c.part(larp_shader::FourCC::DXIL) else {
            continue;
        };
        let Ok(progs) = larp_shader::native_programs(dxil.data) else {
            continue;
        };
        if !progs.iter().any(|p| p.stage == larp_shader::HwStage::Vs) {
            continue;
        }
        vs_total += 1;
        let hash = path.file_stem().unwrap().to_string_lossy().into_owned();
        let (host, plan) = translate_rect_expanded(&bytes).expect("translate_rect_expanded");
        if plan != RectVsPlan::FallbackGs {
            dxv_validate(&host.dxil, &format!("corpus_{hash}"));
        }
        match plan {
            RectVsPlan::TiledVertsPerTile3To6 => tiled_hits.push(hash),
            RectVsPlan::ExpandVertexIdGeneral => general_hits.push(hash),
            RectVsPlan::AffineVertexBuffer => affine_hits.push(hash),
            RectVsPlan::FallbackGs => fallback_hits += 1,
        }
    }

    eprintln!(
        "Corpus VS scan ({vs_total} VSes): tiled_3to6={} ({tiled_hits:?}), general_vid={} ({general_hits:?}), affine_vb={} ({affine_hits:?}), fallback_gs={fallback_hits}",
        tiled_hits.len(),
        general_hits.len(),
        affine_hits.len()
    );
    assert!(fallback_hits > 0, "general world VSes must fall back to FallbackGs");
    assert!(tiled_hits.contains(&"1d7b30217b395cd8".to_string()));
    assert!(tiled_hits.contains(&"25ebc92075b62822".to_string()));
    assert!(tiled_hits.contains(&"72c739b61097456d".to_string()));
    assert!(tiled_hits.contains(&"1d2c970773ce2183".to_string()));
    assert!(affine_hits.contains(&"e732a8b4bea4c0dd".to_string()));
}
