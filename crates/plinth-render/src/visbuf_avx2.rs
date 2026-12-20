//! Spec 07 & Spec 08: R32Uint Visibility Buffer + Single-Pass Deferred Resolve
//! + AVX2 8x8 Tile-Binned Rasterizer + Intel MSOC Masked Hi-Z.
//!
//! Pure Rust (edition 2021), `std` only, zero external crates.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Coarse bin dimension in pixels (64x64).
pub const COARSE_TILE_SIZE: usize = 64;
/// L1D-resident micro-tile dimension in pixels (8x8).
pub const MICRO_TILE_SIZE: usize = 8;
/// Masked Hi-Z tile width in pixels (32x8).
pub const HIZ_TILE_W: usize = 32;
/// Masked Hi-Z tile height in pixels (32x8).
pub const HIZ_TILE_H: usize = 8;
/// Subpixel fixed-point precision bits (1/16 px). Keeps 4K coordinates well inside i64.
const SUBPIXEL_BITS: i32 = 4;
const SUBPIXEL_SCALE: f32 = (1 << SUBPIXEL_BITS) as f32;

/// 256-byte (2,048-bit) coarse-tile occlusion mask for 64x64 screen tiles.
/// Bit layout: `bit_idx = ty * tiles_x + tx` (`word = bit_idx >> 6`, `bit = bit_idx & 63`).
/// At 4K (`3840x2160`), `tiles_x = 60, tiles_y = 34` (`2040 <= 2048` tiles).
pub type OpaqueTileMask = [u64; 32];

/// Returns `true` if the coarse tile at linear index `bit_idx` is completely occluded
/// by an opaque 2D overlay. Indices `>= 2048` always return `false` (never skipped).
#[inline(always)]
pub fn is_tile_occluded(mask: &OpaqueTileMask, bit_idx: usize) -> bool {
    if bit_idx >= 2048 {
        return false;
    }
    ((mask[bit_idx >> 6] >> (bit_idx & 63)) & 1) != 0
}

/// Counts how many coarse tiles inside the `[bins_x x bins_y]` grid are marked occluded.
#[inline]
pub fn count_occluded_tiles(mask: &OpaqueTileMask, bins_x: usize, bins_y: usize) -> usize {
    let max_bits = (bins_x.saturating_mul(bins_y)).min(2048);
    let full_words = max_bits >> 6;
    let rem_bits = max_bits & 63;
    let mut count = 0usize;
    for &w in &mask[..full_words] {
        count += w.count_ones() as usize;
    }
    if rem_bits != 0 {
        let tail_mask = (1u64 << rem_bits) - 1;
        count += (mask[full_words] & tail_mask).count_ones() as usize;
    }
    count
}

/// Packs a 14-bit `draw_id` and 18-bit `tri_id` into a non-zero `R32Uint` visibility ID.
/// `0` is reserved for background sky.
#[inline]
pub fn pack_vis_id(draw_id: u32, tri_id: u32) -> u32 {
    debug_assert!(draw_id < (1 << 14), "draw_id exceeds 14 bits");
    debug_assert!(tri_id < (1 << 18), "tri_id exceeds 18 bits");
    let packed = ((draw_id & 0x3FFF) << 18) | (tri_id & 0x3FFFF);
    packed.wrapping_add(1)
}

/// Unpacks an `R32Uint` visibility ID into `Some((draw_id, tri_id))`, or `None` for sky (`0`).
#[inline]
pub fn unpack_vis_id(vis: u32) -> Option<(u32, u32)> {
    if vis == 0 {
        None
    } else {
        let v = vis - 1;
        Some((v >> 18, v & 0x3FFFF))
    }
}

/// Plinth's four single-pass deferred resolve render modes.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RenderMode {
    LitPbr,
    ClayDirector,
    CadWireframe,
    FreestyleInk,
}

/// A screen-space triangle ready for visibility buffer rasterization and deferred resolve.
/// Uses Reversed-Z depth convention (`1.0` = near plane, `0.0` = far plane).
#[derive(Debug, Copy, Clone)]
pub struct VisTri {
    /// Draw call ID (14-bit).
    pub draw_id: u32,
    /// Triangle ID within the draw/scene (18-bit).
    pub tri_id: u32,
    /// Screen-space vertex positions `[sx, sy, z_rev, inv_w]`.
    pub pos: [[f32; 4]; 3],
    /// Vertex world-space normals (need not be unit length).
    pub normals: [[f32; 3]; 3],
    /// Vertex linear RGB albedo `[0.0, 1.0]`.
    pub albedo: [[f32; 3]; 3],
    /// PBR metallic factor `[0.0, 1.0]`.
    pub metallic: f32,
    /// PBR roughness factor `[0.0, 1.0]`.
    pub roughness: f32,
}

impl VisTri {
    /// Convenience constructor for screen-space triangles with uniform material properties.
    #[inline]
    pub fn from_screen(
        draw_id: u32,
        tri_id: u32,
        pos: [[f32; 4]; 3],
        normals: [[f32; 3]; 3],
        albedo: [[f32; 3]; 3],
        metallic: f32,
        roughness: f32,
    ) -> Self {
        Self {
            draw_id,
            tri_id,
            pos,
            normals,
            albedo,
            metallic,
            roughness,
        }
    }
}

/// Clips a clip-space triangle against the near plane (`w >= near_w`) using Sutherland-Hodgman.
/// Returns 0, 1, or 2 screen-space `VisTri` instances with valid finite Reversed-Z depths.
pub fn clip_and_project_tri(
    draw_id: u32,
    base_tri_id: u32,
    clip_pos: [[f32; 4]; 3],
    normals: [[f32; 3]; 3],
    albedo: [[f32; 3]; 3],
    metallic: f32,
    roughness: f32,
    width: usize,
    height: usize,
    near_w: f32,
) -> Vec<VisTri> {
    #[derive(Copy, Clone)]
    struct ClipVert {
        p: [f32; 4],
        n: [f32; 3],
        c: [f32; 3],
    }

    let input = [
        ClipVert {
            p: clip_pos[0],
            n: normals[0],
            c: albedo[0],
        },
        ClipVert {
            p: clip_pos[1],
            n: normals[1],
            c: albedo[1],
        },
        ClipVert {
            p: clip_pos[2],
            n: normals[2],
            c: albedo[2],
        },
    ];

    let eps = near_w.max(1e-5);
    let mut poly = [input[0]; 4];
    let mut out_len = 0usize;

    for i in 0..3 {
        let a = input[i];
        let b = input[(i + 1) % 3];
        let da = a.p[3] - eps;
        let db = b.p[3] - eps;
        let a_in = da >= 0.0;
        let b_in = db >= 0.0;

        if a_in {
            poly[out_len] = a;
            out_len += 1;
        }
        if a_in != b_in {
            let denom = da - db;
            let t = if denom.abs() > 1e-12 {
                (da / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let lerp = |u: f32, v: f32| u + (v - u) * t;
            poly[out_len] = ClipVert {
                p: [
                    lerp(a.p[0], b.p[0]),
                    lerp(a.p[1], b.p[1]),
                    lerp(a.p[2], b.p[2]),
                    lerp(a.p[3], b.p[3]).max(eps),
                ],
                n: [
                    lerp(a.n[0], b.n[0]),
                    lerp(a.n[1], b.n[1]),
                    lerp(a.n[2], b.n[2]),
                ],
                c: [
                    lerp(a.c[0], b.c[0]),
                    lerp(a.c[1], b.c[1]),
                    lerp(a.c[2], b.c[2]),
                ],
            };
            out_len += 1;
        }
    }

    if out_len < 3 {
        return Vec::new();
    }

    let fw = width as f32;
    let fh = height as f32;
    let project = |v: ClipVert| -> [f32; 4] {
        let inv_w = 1.0 / v.p[3].max(eps);
        let ndc_x = v.p[0] * inv_w;
        let ndc_y = v.p[1] * inv_w;
        let ndc_z = (v.p[2] * inv_w).clamp(0.0, 1.0);
        let sx = (ndc_x * 0.5 + 0.5) * fw;
        let sy = (0.5 - ndc_y * 0.5) * fh;
        [sx, sy, ndc_z, inv_w]
    };

    let mut tris = Vec::with_capacity(out_len - 2);
    for i in 1..(out_len - 1) {
        let v0 = poly[0];
        let v1 = poly[i];
        let v2 = poly[i + 1];
        tris.push(VisTri {
            draw_id,
            tri_id: base_tri_id + (i as u32 - 1),
            pos: [project(v0), project(v1), project(v2)],
            normals: [v0.n, v1.n, v2.n],
            albedo: [v0.c, v1.c, v2.c],
            metallic,
            roughness,
        });
    }
    tris
}

/// R32Uint Visibility Framebuffer using Reversed-Z (`0.0` clear, `GREATER` test).
///
/// Uses an L1D-resident coarse-tile generation counter (`tile_gen` / `frame_gen`) so
/// `clear_vis_depth()` runs in O(1) without zeroing the full 4K `vis_id` + `depth` buffers.
/// Untouched tiles are never faulted, cleared, or read during resolve.
pub struct VisFramebuffer {
    pub width: usize,
    pub height: usize,
    pub vis_id: Vec<u32>,
    pub depth: Vec<f32>,
    pub rgb: Vec<u8>,
    pub bins_x: usize,
    pub bins_y: usize,
    pub tile_gen: Vec<u32>,
    pub frame_gen: u32,
}

impl VisFramebuffer {
    pub fn new(width: usize, height: usize) -> Self {
        let count = width.checked_mul(height).expect("framebuffer size overflow");
        let bins_x = (width + COARSE_TILE_SIZE - 1) / COARSE_TILE_SIZE;
        let bins_y = (height + COARSE_TILE_SIZE - 1) / COARSE_TILE_SIZE;
        Self {
            width,
            height,
            vis_id: vec![0u32; count],
            depth: vec![0.0f32; count],
            rgb: vec![0u8; count.checked_mul(3).expect("rgb size overflow")],
            bins_x,
            bins_y,
            tile_gen: vec![0u32; bins_x * bins_y],
            frame_gen: 1,
        }
    }

    /// Allocates only `vis_id` and `depth` (no `rgb` buffer) for direct RGBA8 resolve.
    pub fn new_vis_only(width: usize, height: usize) -> Self {
        let count = width.checked_mul(height).expect("framebuffer size overflow");
        let bins_x = (width + COARSE_TILE_SIZE - 1) / COARSE_TILE_SIZE;
        let bins_y = (height + COARSE_TILE_SIZE - 1) / COARSE_TILE_SIZE;
        Self {
            width,
            height,
            vis_id: vec![0u32; count],
            depth: vec![0.0f32; count],
            rgb: Vec::new(),
            bins_x,
            bins_y,
            tile_gen: vec![0u32; bins_x * bins_y],
            frame_gen: 1,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.clear_vis_depth();
        if !self.rgb.is_empty() {
            self.rgb.fill(0);
        }
    }

    /// O(1) visibility + depth clear via coarse-tile generation counter bump.
    #[inline]
    pub fn clear_vis_depth(&mut self) {
        let next = self.frame_gen.wrapping_add(1);
        if next == 0 {
            self.tile_gen.fill(0);
            self.frame_gen = 1;
        } else {
            self.frame_gen = next;
        }
    }

    /// Rasterizes `scene_tris` into the visibility buffer using runtime AVX2 dispatch
    /// with 64x64 coarse tile binning and `std::thread::scope` parallelism across tile rows.
    /// Falls back to `rasterize_visbuffer_scalar` when AVX2 is unavailable.
    pub fn rasterize_visbuffer(&mut self, scene_tris: &[VisTri]) {
        self.rasterize_visbuffer_masked(scene_tris, None);
    }

    /// Rasterizes `scene_tris` into the visibility buffer, skipping any 64x64 coarse tile
    /// whose bit is set in `opaque_tile_mask` (zero binning, clearing, or pixel writes).
    pub fn rasterize_visbuffer_masked(
        &mut self,
        scene_tris: &[VisTri],
        opaque_tile_mask: Option<&OpaqueTileMask>,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: runtime check confirms AVX2 support.
                unsafe {
                    self.rasterize_visbuffer_avx2_tiled_masked(scene_tris, opaque_tile_mask);
                }
                return;
            }
        }
        self.rasterize_visbuffer_scalar_masked(scene_tris, opaque_tile_mask);
    }

    /// Bit-exact scalar reference rasterizer with top-left fill rule and `i64` edge setup.
    pub fn rasterize_visbuffer_scalar(&mut self, scene_tris: &[VisTri]) {
        self.rasterize_visbuffer_scalar_masked(scene_tris, None);
    }

    /// Bit-exact scalar reference rasterizer with optional 64x64 `opaque_tile_mask` skipping.
    pub fn rasterize_visbuffer_scalar_masked(
        &mut self,
        scene_tris: &[VisTri],
        opaque_tile_mask: Option<&OpaqueTileMask>,
    ) {
        let width = self.width;
        let height = self.height;
        if width == 0 || height == 0 || scene_tris.is_empty() {
            return;
        }

        let setups: Vec<Option<TriSetup>> = scene_tris
            .iter()
            .map(|t| TriSetup::from_tri(t, width, height))
            .collect();

        let bins_x = self.bins_x;
        let bins_y = self.bins_y;
        let frame_gen = self.frame_gen;

        for setup in setups.iter().flatten() {
            let bx0 = (setup.min_x as usize) / COARSE_TILE_SIZE;
            let by0 = (setup.min_y as usize) / COARSE_TILE_SIZE;
            let bx1 = ((setup.max_x as usize) / COARSE_TILE_SIZE).min(bins_x - 1);
            let by1 = ((setup.max_y as usize) / COARSE_TILE_SIZE).min(bins_y - 1);
            for by in by0..=by1 {
                let tile_py0 = by * COARSE_TILE_SIZE;
                let tile_py1 = (tile_py0 + COARSE_TILE_SIZE).min(height);
                let ry0 = tile_py0.max(setup.min_y as usize);
                let ry1 = tile_py1.min(setup.max_y as usize + 1);
                for bx in bx0..=bx1 {
                    let t_idx = by * bins_x + bx;
                    if let Some(mask) = opaque_tile_mask {
                        if is_tile_occluded(mask, t_idx) {
                            continue;
                        }
                    }
                    let tile_px0 = bx * COARSE_TILE_SIZE;
                    let tile_px1 = (tile_px0 + COARSE_TILE_SIZE).min(width);
                    if self.tile_gen[t_idx] != frame_gen {
                        self.tile_gen[t_idx] = frame_gen;
                        for ty in tile_py0..tile_py1 {
                            let off = ty * width;
                            self.vis_id[off + tile_px0..off + tile_px1].fill(0);
                            self.depth[off + tile_px0..off + tile_px1].fill(0.0);
                        }
                    }

                    let rx0 = tile_px0.max(setup.min_x as usize);
                    let rx1 = tile_px1.min(setup.max_x as usize + 1);
                    for y in ry0..ry1 {
                        let py = y as i64;
                        let row_off = y * width;
                        let mut e0 = setup.edge0_at(rx0 as i64, py);
                        let mut e1 = setup.edge1_at(rx0 as i64, py);
                        let mut e2 = setup.edge2_at(rx0 as i64, py);

                        for x in rx0..rx1 {
                            let inside0 = e0 > 0 || (e0 == 0 && setup.tl0);
                            let inside1 = e1 > 0 || (e1 == 0 && setup.tl1);
                            let inside2 = e2 > 0 || (e2 == 0 && setup.tl2);
                            if inside0 && inside1 && inside2 {
                                let z = setup.eval_depth_scalar(x as f32 + 0.5, y as f32 + 0.5);
                                let idx = row_off + x;
                                if z > self.depth[idx] {
                                    self.depth[idx] = z;
                                    self.vis_id[idx] = setup.vis_id;
                                }
                            }
                            e0 += setup.a0;
                            e1 += setup.a1;
                            e2 += setup.a2;
                        }
                    }
                }
            }
        }
    }

    /// AVX2 tiled rasterizer: 64x64 coarse tile bins (flat CSR storage, 2 allocs total),
    /// lazy per-tile generation clear (only touches tiles hit by geometry),
    /// `std::thread::scope` parallel tile rows, 8x8 L1D-resident micro-tiles,
    /// and optional Late Materialization `opaque_tile_mask` skipping.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn rasterize_visbuffer_avx2_tiled_masked(
        &mut self,
        scene_tris: &[VisTri],
        opaque_tile_mask: Option<&OpaqueTileMask>,
    ) {
        let width = self.width;
        let height = self.height;
        if width == 0 || height == 0 || scene_tris.is_empty() {
            return;
        }

        let setups: Vec<Option<TriSetup>> = scene_tris
            .iter()
            .map(|t| TriSetup::from_tri(t, width, height))
            .collect();

        let bins_x = self.bins_x;
        let bins_y = self.bins_y;
        let num_bins = bins_x * bins_y;
        let frame_gen = self.frame_gen;

        // Flat CSR binning: 2 small allocations instead of `bins_x * bins_y` Vecs.
        let mut bin_counts = vec![0u32; num_bins];
        for opt in &setups {
            if let Some(s) = opt {
                let bx0 = (s.min_x as usize) / COARSE_TILE_SIZE;
                let by0 = (s.min_y as usize) / COARSE_TILE_SIZE;
                let bx1 = ((s.max_x as usize) / COARSE_TILE_SIZE).min(bins_x - 1);
                let by1 = ((s.max_y as usize) / COARSE_TILE_SIZE).min(bins_y - 1);
                for by in by0..=by1 {
                    let row = by * bins_x;
                    for bx in bx0..=bx1 {
                        let idx = row + bx;
                        if let Some(mask) = opaque_tile_mask {
                            if is_tile_occluded(mask, idx) {
                                continue;
                            }
                        }
                        bin_counts[idx] += 1;
                    }
                }
            }
        }

        let mut bin_offsets = vec![0usize; num_bins + 1];
        let mut total_refs = 0usize;
        for i in 0..num_bins {
            bin_offsets[i] = total_refs;
            total_refs += bin_counts[i] as usize;
        }
        bin_offsets[num_bins] = total_refs;
        if total_refs == 0 {
            return;
        }

        let mut bin_cursor = bin_offsets[..num_bins].to_vec();
        let mut bin_tris = vec![0u32; total_refs];
        for (i, opt) in setups.iter().enumerate() {
            if let Some(s) = opt {
                let bx0 = (s.min_x as usize) / COARSE_TILE_SIZE;
                let by0 = (s.min_y as usize) / COARSE_TILE_SIZE;
                let bx1 = ((s.max_x as usize) / COARSE_TILE_SIZE).min(bins_x - 1);
                let by1 = ((s.max_y as usize) / COARSE_TILE_SIZE).min(bins_y - 1);
                for by in by0..=by1 {
                    let row = by * bins_x;
                    for bx in bx0..=bx1 {
                        let idx = row + bx;
                        if let Some(mask) = opaque_tile_mask {
                            if is_tile_occluded(mask, idx) {
                                continue;
                            }
                        }
                        let pos = bin_cursor[idx];
                        bin_tris[pos] = i as u32;
                        bin_cursor[idx] = pos + 1;
                    }
                }
            }
        }

        let row_pixels = width * COARSE_TILE_SIZE;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(bins_y.max(1));

        let next_row = AtomicUsize::new(0);
        let vis_chunks: Vec<&mut [u32]> = self.vis_id.chunks_mut(row_pixels).collect();
        let depth_chunks: Vec<&mut [f32]> = self.depth.chunks_mut(row_pixels).collect();
        let gen_chunks: Vec<&mut [u32]> = self.tile_gen.chunks_mut(bins_x).collect();

        // Split into per-row Mutex-free slices via scoped threads using disjoint row ownership.
        struct RowPtr {
            vis: *mut u32,
            vis_len: usize,
            depth: *mut f32,
            depth_len: usize,
            tile_gen: *mut u32,
            tile_gen_len: usize,
        }
        // SAFETY: Each tile row index `by` is claimed at most once via AtomicUsize::fetch_add,
        // and chunks are strictly non-overlapping.
        unsafe impl Send for RowPtr {}
        unsafe impl Sync for RowPtr {}

        let row_ptrs: Vec<RowPtr> = vis_chunks
            .into_iter()
            .zip(depth_chunks.into_iter())
            .zip(gen_chunks.into_iter())
            .map(|((v, d), g)| RowPtr {
                vis: v.as_mut_ptr(),
                vis_len: v.len(),
                depth: d.as_mut_ptr(),
                depth_len: d.len(),
                tile_gen: g.as_mut_ptr(),
                tile_gen_len: g.len(),
            })
            .collect();

        let setups_ref = &setups;
        let bin_offsets_ref = &bin_offsets;
        let bin_tris_ref = &bin_tris;
        let row_ptrs_ref = &row_ptrs;

        std::thread::scope(|scope| {
            for _ in 0..n_threads {
                scope.spawn(|| loop {
                    let by = next_row.fetch_add(1, Ordering::Relaxed);
                    if by >= bins_y {
                        break;
                    }
                    let y0 = by * COARSE_TILE_SIZE;
                    let y1 = (y0 + COARSE_TILE_SIZE).min(height);
                    let rp = &row_ptrs_ref[by];
                    // SAFETY: Exclusive access to tile row `by` guaranteed by atomic counter.
                    let vis_row = std::slice::from_raw_parts_mut(rp.vis, rp.vis_len);
                    let depth_row = std::slice::from_raw_parts_mut(rp.depth, rp.depth_len);
                    let gen_row = std::slice::from_raw_parts_mut(rp.tile_gen, rp.tile_gen_len);
                    let bin_row = by * bins_x;

                    // Pre-clear contiguous runs of stale active unoccluded tiles in one linear pass per row
                    // so `vis_row` + `depth_row` (1.875 MiB at 4K) stay hot in L2 cache without
                    // strided per-tile 256 B clears thrashing DRAM pages and hardware prefetchers.
                    let mut run_start_bx: Option<usize> = None;
                    let mut any_active = false;
                    for bx in 0..bins_x {
                        let b_idx = bin_row + bx;
                        let occluded = opaque_tile_mask.map_or(false, |m| is_tile_occluded(m, b_idx));
                        let active = !occluded && bin_offsets_ref[b_idx] != bin_offsets_ref[b_idx + 1];
                        if active {
                            any_active = true;
                        }
                        if active && gen_row[bx] != frame_gen {
                            gen_row[bx] = frame_gen;
                            if run_start_bx.is_none() {
                                run_start_bx = Some(bx);
                            }
                        } else if let Some(rs) = run_start_bx.take() {
                            let rx0 = rs * COARSE_TILE_SIZE;
                            let rx1 = (bx * COARSE_TILE_SIZE).min(width);
                            if rx0 == 0 && rx1 == width {
                                vis_row[..(y1 - y0) * width].fill(0);
                                depth_row[..(y1 - y0) * width].fill(0.0);
                            } else {
                                for y in y0..y1 {
                                    let row_off = (y - y0) * width;
                                    vis_row[row_off + rx0..row_off + rx1].fill(0);
                                    depth_row[row_off + rx0..row_off + rx1].fill(0.0);
                                }
                            }
                        }
                    }
                    if let Some(rs) = run_start_bx.take() {
                        let rx0 = rs * COARSE_TILE_SIZE;
                        let rx1 = width;
                        if rx0 == 0 && rx1 == width {
                            vis_row[..(y1 - y0) * width].fill(0);
                            depth_row[..(y1 - y0) * width].fill(0.0);
                        } else {
                            for y in y0..y1 {
                                let row_off = (y - y0) * width;
                                vis_row[row_off + rx0..row_off + rx1].fill(0);
                                depth_row[row_off + rx0..row_off + rx1].fill(0.0);
                            }
                        }
                    }
                    if !any_active {
                        continue;
                    }

                    for bx in 0..bins_x {
                        let b_idx = bin_row + bx;
                        if let Some(mask) = opaque_tile_mask {
                            if is_tile_occluded(mask, b_idx) {
                                continue;
                            }
                        }
                        let start = bin_offsets_ref[b_idx];
                        let end = bin_offsets_ref[b_idx + 1];
                        if start == end {
                            continue;
                        }
                        let x0 = bx * COARSE_TILE_SIZE;
                        let x1 = (x0 + COARSE_TILE_SIZE).min(width);

                        for &tri_idx in &bin_tris_ref[start..end] {
                            if let Some(setup) = &setups_ref[tri_idx as usize] {
                                let tx0 = x0.max(setup.min_x as usize);
                                let ty0 = y0.max(setup.min_y as usize);
                                let tx1 = x1.min(setup.max_x as usize + 1);
                                let ty1 = y1.min(setup.max_y as usize + 1);
                                if tx0 >= tx1 || ty0 >= ty1 {
                                    continue;
                                }

                                // Coarse trivial-accept fast path over [tx0..tx1-1, ty0..ty1-1].
                                if tri_trivially_accepts_rect(setup, tx0, ty0, tx1, ty1) {
                                    rasterize_rect_depthtest_avx2(
                                        setup, tx0, ty0, tx1, ty1, y0, width, vis_row, depth_row,
                                    );
                                    continue;
                                }

                                let mut my = (ty0 / MICRO_TILE_SIZE) * MICRO_TILE_SIZE;
                                while my < ty1 {
                                    let my0 = my.max(ty0);
                                    let my1 = (my + MICRO_TILE_SIZE).min(ty1);
                                    let mut mx = (tx0 / MICRO_TILE_SIZE) * MICRO_TILE_SIZE;
                                    while mx < tx1 {
                                        let mx0 = mx.max(tx0);
                                        let mx1 = (mx + MICRO_TILE_SIZE).min(tx1);
                                        rasterize_microtile_avx2(
                                            setup,
                                            mx0,
                                            my0,
                                            mx1,
                                            my1,
                                            y0,
                                            width,
                                            vis_row,
                                            depth_row,
                                        );
                                        mx += MICRO_TILE_SIZE;
                                    }
                                    my += MICRO_TILE_SIZE;
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    /// Single-pass deferred resolve supporting all 4 Plinth render modes.
    pub fn resolve_visbuffer(
        &mut self,
        scene_tris: &[VisTri],
        mode: RenderMode,
        sun_dir: [f32; 3],
        sky_top: [f32; 3],
        sky_horizon: [f32; 3],
    ) {
        self.resolve_visbuffer_masked(scene_tris, mode, sun_dir, sky_top, sky_horizon, None);
    }

    /// Single-pass deferred resolve supporting all 4 Plinth render modes, skipping
    /// any 64x64 coarse tile marked occluded in `opaque_tile_mask`.
    pub fn resolve_visbuffer_masked(
        &mut self,
        scene_tris: &[VisTri],
        mode: RenderMode,
        sun_dir: [f32; 3],
        sky_top: [f32; 3],
        sky_horizon: [f32; 3],
        opaque_tile_mask: Option<&OpaqueTileMask>,
    ) {
        let w = self.width;
        let h = self.height;
        if w == 0 || h == 0 {
            return;
        }
        resolve_visbuffer_bands(
            w,
            h,
            &self.vis_id,
            &self.tile_gen,
            self.frame_gen,
            self.bins_x,
            scene_tris,
            mode,
            sun_dir,
            sky_top,
            sky_horizon,
            &mut self.rgb,
            3,
            opaque_tile_mask,
        );
    }

    /// Single-pass deferred resolve writing directly to an RGBA8 output slice (`alpha = 255`),
    /// eliminating the intermediate 24-bit RGB buffer and RGB->RGBA8 conversion pass.
    pub fn resolve_visbuffer_rgba8(
        &self,
        scene_tris: &[VisTri],
        mode: RenderMode,
        sun_dir: [f32; 3],
        sky_top: [f32; 3],
        sky_horizon: [f32; 3],
        out_rgba: &mut [u8],
    ) {
        self.resolve_visbuffer_rgba8_masked(
            scene_tris,
            mode,
            sun_dir,
            sky_top,
            sky_horizon,
            out_rgba,
            None,
        );
    }

    /// Single-pass deferred resolve writing directly to RGBA8 (`alpha = 255`), skipping
    /// any 64x64 coarse tile marked occluded in `opaque_tile_mask`.
    pub fn resolve_visbuffer_rgba8_masked(
        &self,
        scene_tris: &[VisTri],
        mode: RenderMode,
        sun_dir: [f32; 3],
        sky_top: [f32; 3],
        sky_horizon: [f32; 3],
        out_rgba: &mut [u8],
        opaque_tile_mask: Option<&OpaqueTileMask>,
    ) {
        let w = self.width;
        let h = self.height;
        if w == 0 || h == 0 {
            return;
        }
        assert!(out_rgba.len() >= w * h * 4);
        resolve_visbuffer_bands(
            w,
            h,
            &self.vis_id,
            &self.tile_gen,
            self.frame_gen,
            self.bins_x,
            scene_tris,
            mode,
            sun_dir,
            sky_top,
            sky_horizon,
            out_rgba,
            4,
            opaque_tile_mask,
        );
    }

    /// Full frame visibility-buffer render (clear -> rasterize -> deferred resolve to `self.rgb`).
    pub fn render_scene(
        &mut self,
        scene_tris: &[VisTri],
        mode: RenderMode,
        sun_dir: [f32; 3],
        sky_top: [f32; 3],
        sky_horizon: [f32; 3],
    ) {
        self.render_scene_masked(scene_tris, mode, sun_dir, sky_top, sky_horizon, None);
    }

    /// Full frame visibility-buffer render with optional 256-byte `opaque_tile_mask`
    /// Late Materialization tile-occlusion skipping (clear -> rasterize -> resolve to `self.rgb`).
    pub fn render_scene_masked(
        &mut self,
        scene_tris: &[VisTri],
        mode: RenderMode,
        sun_dir: [f32; 3],
        sky_top: [f32; 3],
        sky_horizon: [f32; 3],
        opaque_tile_mask: Option<&OpaqueTileMask>,
    ) {
        self.clear_vis_depth();
        self.rasterize_visbuffer_masked(scene_tris, opaque_tile_mask);
        self.resolve_visbuffer_masked(
            scene_tris,
            mode,
            sun_dir,
            sky_top,
            sky_horizon,
            opaque_tile_mask,
        );
    }

    /// Full frame visibility-buffer render writing directly to RGBA8 (`alpha = 255`)
    /// with optional 256-byte `opaque_tile_mask` Late Materialization tile-occlusion skipping.
    pub fn render_scene_rgba8_masked(
        &mut self,
        scene_tris: &[VisTri],
        mode: RenderMode,
        sun_dir: [f32; 3],
        sky_top: [f32; 3],
        sky_horizon: [f32; 3],
        out_rgba: &mut [u8],
        opaque_tile_mask: Option<&OpaqueTileMask>,
    ) {
        self.clear_vis_depth();
        self.rasterize_visbuffer_masked(scene_tris, opaque_tile_mask);
        self.resolve_visbuffer_rgba8_masked(
            scene_tris,
            mode,
            sun_dir,
            sky_top,
            sky_horizon,
            out_rgba,
            opaque_tile_mask,
        );
    }
}

struct TriResolveMeta<'a> {
    tri: &'a VisTri,
    inv_denom: f32,
    dy12: f32,
    dx21: f32,
    dy20: f32,
    dx02: f32,
    x2: f32,
    y2: f32,
    w0: f32,
    w1: f32,
    w2: f32,
    spec_pow: f32,
    /// Precomputed constant shading when all 3 vertex normals and albedos match.
    uniform: bool,
    u_diff_term: [f32; 3],
    u_amb_mul: [f32; 3],
    u_amb_add_spec: [f32; 3],
    u_flat_rgb: [u8; 3],
}

impl<'a> TriResolveMeta<'a> {
    fn from_tri(tri: &'a VisTri, sun: [f32; 3], half_v: [f32; 3], mode: RenderMode) -> Self {
        let (x0, y0) = (tri.pos[0][0], tri.pos[0][1]);
        let (x1, y1) = (tri.pos[1][0], tri.pos[1][1]);
        let (x2, y2) = (tri.pos[2][0], tri.pos[2][1]);
        let dy12 = y1 - y2;
        let dx21 = x2 - x1;
        let dy20 = y2 - y0;
        let dx02 = x0 - x2;
        let denom = dy12 * dx02 + dx21 * (y0 - y2);
        let inv_denom = if denom.abs() < 1e-12 || !denom.is_finite() {
            0.0
        } else {
            1.0 / denom
        };
        let w0 = tri.pos[0][3].max(1e-6);
        let w1 = tri.pos[1][3].max(1e-6);
        let w2 = tri.pos[2][3].max(1e-6);
        let r = tri.roughness.clamp(0.05, 1.0);
        let spec_pow = (2.0 / (r * r) - 2.0).clamp(1.0, 256.0);

        let same_n = tri.normals[0] == tri.normals[1] && tri.normals[1] == tri.normals[2];
        let same_c = tri.albedo[0] == tri.albedo[1] && tri.albedo[1] == tri.albedo[2];
        let uniform = same_n && same_c;

        let (u_diff_term, u_amb_mul, u_amb_add_spec, u_flat_rgb) = if uniform {
            let n = normalize3(tri.normals[0]);
            let alb = tri.albedo[0];
            let ndotl = dot3(n, sun).max(0.0);
            match mode {
                RenderMode::LitPbr => {
                    let ndoth = dot3(n, half_v).max(0.0);
                    let spec = ndoth.powf(spec_pow) * (0.04 + 0.96 * tri.metallic);
                    let diff = (1.0 - tri.metallic) * ndotl;
                    let amb_mul = [alb[0] * 0.22, alb[1] * 0.22, alb[2] * 0.22];
                    let add_spec = [
                        alb[0] * (0.05 + diff) + spec,
                        alb[1] * (0.05 + diff) + spec,
                        alb[2] * (0.05 + diff) + spec,
                    ];
                    ([alb[0] * diff, alb[1] * diff, alb[2] * diff], amb_mul, add_spec, [0, 0, 0])
                }
                RenderMode::ClayDirector => {
                    let clay = [0.78f32, 0.74, 0.69];
                    let wrap = ((dot3(n, sun) + 0.35) / 1.35).clamp(0.0, 1.0);
                    let rim = (1.0 - n[2].abs()).powf(2.5) * 0.18;
                    let shade = 0.20 + wrap * 0.72 + rim;
                    let rgb = [
                        to_srgb_u8(clay[0] * shade),
                        to_srgb_u8(clay[1] * shade),
                        to_srgb_u8(clay[2] * shade),
                    ];
                    ([0.0; 3], [0.0; 3], [0.0; 3], rgb)
                }
                RenderMode::FreestyleInk => {
                    let toon = if ndotl > 0.65 {
                        0.95
                    } else if ndotl > 0.25 {
                        0.72
                    } else {
                        0.48
                    };
                    let rgb = [
                        to_srgb_u8(toon * 0.98),
                        to_srgb_u8(toon * 0.96),
                        to_srgb_u8(toon * 0.92),
                    ];
                    ([0.0; 3], [0.0; 3], [0.0; 3], rgb)
                }
                RenderMode::CadWireframe => ([0.0; 3], [0.0; 3], [0.0; 3], [0, 0, 0]),
            }
        } else {
            ([0.0; 3], [0.0; 3], [0.0; 3], [0, 0, 0])
        };

        Self {
            tri,
            inv_denom,
            dy12,
            dx21,
            dy20,
            dx02,
            x2,
            y2,
            w0,
            w1,
            w2,
            spec_pow,
            uniform,
            u_diff_term,
            u_amb_mul,
            u_amb_add_spec,
            u_flat_rgb,
        }
    }

    #[inline(always)]
    fn barycentrics(&self, px: f32, py: f32) -> (f32, f32, f32) {
        if self.inv_denom == 0.0 {
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
        }
        let dpx = px - self.x2;
        let dpy = py - self.y2;
        let b0 = (self.dy12 * dpx + self.dx21 * dpy) * self.inv_denom;
        let b1 = (self.dy20 * dpx + self.dx02 * dpy) * self.inv_denom;
        let b2 = 1.0 - b0 - b1;
        let p0 = b0 * self.w0;
        let p1 = b1 * self.w1;
        let p2 = b2 * self.w2;
        let sum = p0 + p1 + p2;
        if sum.abs() < 1e-12 || !sum.is_finite() {
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
        }
        let inv_s = 1.0 / sum;
        (
            (p0 * inv_s).clamp(0.0, 1.0),
            (p1 * inv_s).clamp(0.0, 1.0),
            (p2 * inv_s).clamp(0.0, 1.0),
        )
    }
}

#[inline(always)]
fn srgb_lut() -> &'static [u8; 4096] {
    static LUT: OnceLock<[u8; 4096]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0u8; 4096];
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = to_srgb_u8(i as f32 / 4095.0);
        }
        t
    })
}

#[inline(always)]
fn to_srgb_u8_lut(linear: f32, lut: &[u8; 4096]) -> u8 {
    if !linear.is_finite() || linear <= 0.0 {
        return 0;
    }
    if linear >= 1.0 {
        return 255;
    }
    lut[(linear * 4095.0 + 0.5) as usize]
}

#[inline(always)]
fn fill_rgba8_span(out: &mut [u8], rgba: [u8; 4]) {
    let px = u32::from_ne_bytes(rgba);
    let len = out.len() / 4;
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 8 && is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check confirms AVX2, and `len >= 8` bounds check ensures valid writes.
            unsafe {
                fill_rgba8_avx2(out.as_mut_ptr(), len, px);
            }
            return;
        }
    }
    // SAFETY: `out.len()` is a multiple of 4 (sliced as `start*4..end*4`).
    let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u32, len) };
    dst.fill(px);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_rgba8_avx2(ptr: *mut u8, count_px: usize, px: u32) {
    use std::arch::x86_64::*;
    let v = _mm256_set1_epi32(px as i32);
    let mut i = 0usize;
    let p = ptr as *mut __m256i;
    while i + 32 <= count_px {
        let base = p.add(i / 8);
        _mm256_storeu_si256(base, v);
        _mm256_storeu_si256(base.add(1), v);
        _mm256_storeu_si256(base.add(2), v);
        _mm256_storeu_si256(base.add(3), v);
        i += 32;
    }
    while i + 8 <= count_px {
        _mm256_storeu_si256(p.add(i / 8), v);
        i += 8;
    }
    let tail = (ptr as *mut u32).add(i);
    for k in 0..(count_px - i) {
        tail.add(k).write_unaligned(px);
    }
}

#[inline(always)]
fn fill_rgb3_span(out: &mut [u8], rgb: [u8; 3]) {
    for px in out.chunks_exact_mut(3) {
        px.copy_from_slice(&rgb);
    }
}

#[inline(always)]
fn find_run_end_u32(row: &[u32], start: usize, end: usize, val: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if end - start >= 8 && is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check confirms AVX2, and slice bounds are checked inside.
            return unsafe { find_run_end_u32_avx2(row, start, end, val) };
        }
    }
    let mut x = start;
    while x < end && row[x] == val {
        x += 1;
    }
    x
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_run_end_u32_avx2(row: &[u32], mut x: usize, end: usize, val: u32) -> usize {
    use std::arch::x86_64::*;
    let v = _mm256_set1_epi32(val as i32);
    let ptr = row.as_ptr();
    while x + 8 <= end {
        let data = _mm256_loadu_si256(ptr.add(x) as *const __m256i);
        let cmp = _mm256_cmpeq_epi32(data, v);
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0xFFFF_FFFF {
            return x + ((!mask).trailing_zeros() as usize) / 4;
        }
        x += 8;
    }
    while x < end && *ptr.add(x) == val {
        x += 1;
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn resolve_visbuffer_bands(
    w: usize,
    h: usize,
    vis_id: &[u32],
    tile_gen: &[u32],
    frame_gen: u32,
    bins_x: usize,
    scene_tris: &[VisTri],
    mode: RenderMode,
    sun_dir: [f32; 3],
    sky_top: [f32; 3],
    sky_horizon: [f32; 3],
    out_buf: &mut [u8],
    bpp: usize,
    opaque_tile_mask: Option<&OpaqueTileMask>,
) {
    let sun = normalize3(sun_dir);
    let view = [0.0f32, 0.0, 1.0];
    let half_v = normalize3([sun[0] + view[0], sun[1] + view[1], sun[2] + view[2]]);
    let fh = h.max(1) as f32;
    let lut = srgb_lut();
    let bins_y = tile_gen.len() / bins_x.max(1);

    let metas: Vec<TriResolveMeta<'_>> = scene_tris
        .iter()
        .map(|t| TriResolveMeta::from_tri(t, sun, half_v, mode))
        .collect();

    // Fast direct lookup when tri_id matches index in scene_tris (typical case).
    let find_meta = |draw_id: u32, tri_id: u32| -> Option<&TriResolveMeta<'_>> {
        if let Some(m) = metas.get(tri_id as usize) {
            if m.tri.draw_id == draw_id && m.tri.tri_id == tri_id {
                return Some(m);
            }
        }
        metas
            .iter()
            .find(|m| m.tri.draw_id == draw_id && m.tri.tri_id == tri_id)
    };

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(h.max(1));
    let rows_per_band = (h + n_threads - 1) / n_threads;
    let row_bytes = w * bpp;

    let band_task = |y_start: usize, band_out: &mut [u8]| {
        let band_rows = band_out.len() / row_bytes;
        // Precompute per-scanline uniform triangle RGB cache to eliminate per-pixel shading math.
        let mut tri_row_cache: Vec<(u32, [u8; 3])> = Vec::with_capacity(metas.len().min(64));

        for ry in 0..band_rows {
            let y = y_start + ry;
            let by = y / COARSE_TILE_SIZE;
            let gen_row = &tile_gen[by * bins_x..(by + 1) * bins_x];

            let sky_t = (1.0 - (y as f32 + 0.5) / fh).clamp(0.0, 1.0);
            let sky_rgb = [
                lerp(sky_horizon[0], sky_top[0], sky_t),
                lerp(sky_horizon[1], sky_top[1], sky_t),
                lerp(sky_horizon[2], sky_top[2], sky_t),
            ];
            let sky_u8 = match mode {
                RenderMode::CadWireframe => [
                    to_srgb_u8_lut(0.95, lut),
                    to_srgb_u8_lut(0.96, lut),
                    to_srgb_u8_lut(0.98, lut),
                ],
                RenderMode::FreestyleInk => [
                    to_srgb_u8_lut(0.96, lut),
                    to_srgb_u8_lut(0.95, lut),
                    to_srgb_u8_lut(0.92, lut),
                ],
                RenderMode::LitPbr | RenderMode::ClayDirector => [
                    to_srgb_u8_lut(sky_rgb[0], lut),
                    to_srgb_u8_lut(sky_rgb[1], lut),
                    to_srgb_u8_lut(sky_rgb[2], lut),
                ],
            };
            let sky_rgba = [sky_u8[0], sky_u8[1], sky_u8[2], 255];

            let row_out = &mut band_out[ry * row_bytes..(ry + 1) * row_bytes];
            tri_row_cache.clear();

            let mut last_vis = 0u32;
            let mut last_uniform_rgb = sky_u8;
            let mut last_is_uniform = true;
            let mut last_meta: Option<&TriResolveMeta<'_>> = None;

            if mode != RenderMode::FreestyleInk {
                let row_vis = &vis_id[y * w..(y + 1) * w];
                for bx in 0..bins_x {
                    if let Some(mask) = opaque_tile_mask {
                        if is_tile_occluded(mask, by * bins_x + bx) {
                            continue;
                        }
                    }
                    let tx0 = bx * COARSE_TILE_SIZE;
                    let tx1 = (tx0 + COARSE_TILE_SIZE).min(w);

                    // Fast sky tile fill: never touch `vis_id` or `depth` for stale tiles!
                    if gen_row[bx] != frame_gen {
                        let out_span = &mut row_out[tx0 * bpp..tx1 * bpp];
                        if bpp == 4 {
                            fill_rgba8_span(out_span, sky_rgba);
                        } else {
                            fill_rgb3_span(out_span, sky_u8);
                        }
                        continue;
                    }

                    let mut x = tx0;
                    while x < tx1 {
                        let vis = row_vis[x];
                        let run_start = x;
                        let run_end = find_run_end_u32(row_vis, x + 1, tx1, vis);
                        x = run_end;

                        if vis == 0 {
                            let out_span = &mut row_out[run_start * bpp..run_end * bpp];
                            if bpp == 4 {
                                fill_rgba8_span(out_span, sky_rgba);
                            } else {
                                fill_rgb3_span(out_span, sky_u8);
                            }
                            continue;
                        }

                        if vis != last_vis {
                            last_vis = vis;
                            if let Some(&(_, cached)) =
                                tri_row_cache.iter().find(|&&(k, _)| k == vis)
                            {
                                last_is_uniform = true;
                                last_uniform_rgb = cached;
                                last_meta = None;
                            } else {
                                last_meta = unpack_vis_id(vis).and_then(|(d, t)| find_meta(d, t));
                                if let Some(m) = last_meta {
                                    if m.uniform && mode != RenderMode::CadWireframe {
                                        let c = match mode {
                                            RenderMode::LitPbr => [
                                                to_srgb_u8_lut(
                                                    sky_rgb[0] * m.u_amb_mul[0]
                                                        + m.u_amb_add_spec[0],
                                                    lut,
                                                ),
                                                to_srgb_u8_lut(
                                                    sky_rgb[1] * m.u_amb_mul[1]
                                                        + m.u_amb_add_spec[1],
                                                    lut,
                                                ),
                                                to_srgb_u8_lut(
                                                    sky_rgb[2] * m.u_amb_mul[2]
                                                        + m.u_amb_add_spec[2],
                                                    lut,
                                                ),
                                            ],
                                            RenderMode::ClayDirector => m.u_flat_rgb,
                                            _ => unreachable!(),
                                        };
                                        last_is_uniform = true;
                                        last_uniform_rgb = c;
                                        if tri_row_cache.len() < 64 {
                                            tri_row_cache.push((vis, c));
                                        }
                                    } else {
                                        last_is_uniform = false;
                                    }
                                } else {
                                    last_is_uniform = true;
                                    last_uniform_rgb = sky_u8;
                                }
                            }
                        }

                        if last_is_uniform {
                            let out_span = &mut row_out[run_start * bpp..run_end * bpp];
                            if bpp == 4 {
                                fill_rgba8_span(
                                    out_span,
                                    [
                                        last_uniform_rgb[0],
                                        last_uniform_rgb[1],
                                        last_uniform_rgb[2],
                                        255,
                                    ],
                                );
                            } else {
                                fill_rgb3_span(out_span, last_uniform_rgb);
                            }
                        } else if let Some(m) = last_meta {
                            let _ = m.u_diff_term;
                            for sx in run_start..run_end {
                                let (l0, l1, l2) =
                                    m.barycentrics(sx as f32 + 0.5, y as f32 + 0.5);
                                let n = normalize3(interp3(m.tri.normals, l0, l1, l2));
                                let base_albedo = interp3(m.tri.albedo, l0, l1, l2);
                                let color = match mode {
                                    RenderMode::LitPbr => {
                                        let ndotl = dot3(n, sun).max(0.0);
                                        let ndoth = dot3(n, half_v).max(0.0);
                                        let spec = ndoth.powf(m.spec_pow)
                                            * (0.04 + 0.96 * m.tri.metallic);
                                        let ambient = [
                                            sky_rgb[0] * 0.22 + 0.05,
                                            sky_rgb[1] * 0.22 + 0.05,
                                            sky_rgb[2] * 0.22 + 0.05,
                                        ];
                                        let diff = (1.0 - m.tri.metallic) * ndotl;
                                        [
                                            base_albedo[0] * (ambient[0] + diff) + spec,
                                            base_albedo[1] * (ambient[1] + diff) + spec,
                                            base_albedo[2] * (ambient[2] + diff) + spec,
                                        ]
                                    }
                                    RenderMode::ClayDirector => {
                                        let clay = [0.78f32, 0.74, 0.69];
                                        let wrap =
                                            ((dot3(n, sun) + 0.35) / 1.35).clamp(0.0, 1.0);
                                        let rim = (1.0 - n[2].abs()).powf(2.5) * 0.18;
                                        let shade = 0.20 + wrap * 0.72 + rim;
                                        [clay[0] * shade, clay[1] * shade, clay[2] * shade]
                                    }
                                    RenderMode::CadWireframe => {
                                        let edge_dist = l0.min(l1).min(l2);
                                        let wire_t = (1.0 - (edge_dist / 0.045).clamp(0.0, 1.0))
                                            .clamp(0.0, 1.0);
                                        let ndotl = dot3(n, sun).max(0.0);
                                        let fill = 0.72 + 0.20 * ndotl;
                                        let wire = [0.08f32, 0.11, 0.16];
                                        [
                                            lerp(fill, wire[0], wire_t),
                                            lerp(fill * 1.01, wire[1], wire_t),
                                            lerp(fill * 1.03, wire[2], wire_t),
                                        ]
                                    }
                                    RenderMode::FreestyleInk => unreachable!(),
                                };
                                let o = sx * bpp;
                                row_out[o] = to_srgb_u8_lut(color[0], lut);
                                row_out[o + 1] = to_srgb_u8_lut(color[1], lut);
                                row_out[o + 2] = to_srgb_u8_lut(color[2], lut);
                                if bpp == 4 {
                                    row_out[o + 3] = 255;
                                }
                            }
                        }
                    }
                }
                continue;
            }

            // FreestyleInk mode with tile-gen-aware neighbor checks
            let row_vis = &vis_id[y * w..(y + 1) * w];
            let has_down = y + 1 < h;
            let down_by = (y + 1) / COARSE_TILE_SIZE;
            let gen_down = if has_down && down_by < bins_y {
                Some(&tile_gen[down_by * bins_x..(down_by + 1) * bins_x])
            } else {
                None
            };
            let row_down = if has_down {
                Some(&vis_id[(y + 1) * w..(y + 2) * w])
            } else {
                None
            };

            for bx in 0..bins_x {
                if let Some(mask) = opaque_tile_mask {
                    if is_tile_occluded(mask, by * bins_x + bx) {
                        continue;
                    }
                }
                let tx0 = bx * COARSE_TILE_SIZE;
                let tx1 = (tx0 + COARSE_TILE_SIZE).min(w);

                if gen_row[bx] != frame_gen {
                    let out_span = &mut row_out[tx0 * bpp..tx1 * bpp];
                    if bpp == 4 {
                        fill_rgba8_span(out_span, sky_rgba);
                    } else {
                        fill_rgb3_span(out_span, sky_u8);
                    }
                    continue;
                }

                let down_valid = gen_down.map_or(false, |gd| gd[bx] == frame_gen);

                for x in tx0..tx1 {
                    let vis = row_vis[x];
                    let rgb = if vis == 0 {
                        sky_u8
                    } else {
                        let right = if x + 1 < w {
                            let rbx = (x + 1) / COARSE_TILE_SIZE;
                            if rbx == bx || gen_row[rbx] == frame_gen {
                                row_vis[x + 1]
                            } else {
                                0
                            }
                        } else {
                            vis
                        };
                        let down = if let Some(rd) = row_down {
                            if down_valid {
                                rd[x]
                            } else {
                                0
                            }
                        } else {
                            vis
                        };
                        if vis != right || vis != down {
                            [13, 13, 15]
                        } else {
                            if vis != last_vis {
                                last_vis = vis;
                                last_meta =
                                    unpack_vis_id(vis).and_then(|(d, t)| find_meta(d, t));
                                if let Some(m) = last_meta {
                                    last_is_uniform = m.uniform;
                                    if m.uniform {
                                        last_uniform_rgb = m.u_flat_rgb;
                                    }
                                } else {
                                    last_is_uniform = true;
                                    last_uniform_rgb = [238, 238, 238];
                                }
                            }
                            if last_is_uniform {
                                last_uniform_rgb
                            } else if let Some(m) = last_meta {
                                let (l0, l1, l2) =
                                    m.barycentrics(x as f32 + 0.5, y as f32 + 0.5);
                                let n = normalize3(interp3(m.tri.normals, l0, l1, l2));
                                let ndotl = dot3(n, sun).max(0.0);
                                let toon = if ndotl > 0.65 {
                                    0.95
                                } else if ndotl > 0.25 {
                                    0.72
                                } else {
                                    0.48
                                };
                                [
                                    to_srgb_u8_lut(toon * 0.98, lut),
                                    to_srgb_u8_lut(toon * 0.96, lut),
                                    to_srgb_u8_lut(toon * 0.92, lut),
                                ]
                            } else {
                                [238, 238, 238]
                            }
                        }
                    };

                    let o = x * bpp;
                    row_out[o] = rgb[0];
                    row_out[o + 1] = rgb[1];
                    row_out[o + 2] = rgb[2];
                    if bpp == 4 {
                        row_out[o + 3] = 255;
                    }
                }
            }
        }
    };

    if n_threads <= 1 {
        band_task(0, &mut out_buf[..h * row_bytes]);
    } else {
        let band_bytes = rows_per_band * row_bytes;
        std::thread::scope(|scope| {
            for (bi, band) in out_buf[..h * row_bytes].chunks_mut(band_bytes).enumerate() {
                let y_start = bi * rows_per_band;
                scope.spawn(move || band_task(y_start, band));
            }
        });
    }
}

/// Coarse 64x64 screen tile bin holding triangle indices.
pub struct TileBin {
    pub tri_indices: Vec<u32>,
}

/// Precomputed integer edge setup for a triangle (4-bit subpixel precision, `i64` math).
struct TriSetup {
    vis_id: u32,
    min_x: i32,
    min_y: i32,
    max_x: i32,
    max_y: i32,
    // Pixel-stepped edge coefficients (delta per +1 px in X / Y)
    a0: i64,
    b0: i64,
    c0: i64,
    a1: i64,
    b1: i64,
    c1: i64,
    a2: i64,
    b2: i64,
    c2: i64,
    tl0: bool,
    tl1: bool,
    tl2: bool,
    // Plane equation for Reversed-Z depth evaluation: z(x, y) = z0 + dz_dx * (x - p0x) + dz_dy * (y - p0y)
    p0x: f32,
    p0y: f32,
    z0: f32,
    dz_dx: f32,
    dz_dy: f32,
}

impl TriSetup {
    fn from_tri(tri: &VisTri, width: usize, height: usize) -> Option<Self> {
        let sx = |i: usize| tri.pos[i][0];
        let sy = |i: usize| tri.pos[i][1];
        let sz = |i: usize| tri.pos[i][2];

        for i in 0..3 {
            if !sx(i).is_finite() || !sy(i).is_finite() || !sz(i).is_finite() {
                return None;
            }
        }

        let x0 = (sx(0) * SUBPIXEL_SCALE).round() as i64;
        let y0 = (sy(0) * SUBPIXEL_SCALE).round() as i64;
        let mut x1 = (sx(1) * SUBPIXEL_SCALE).round() as i64;
        let mut y1 = (sy(1) * SUBPIXEL_SCALE).round() as i64;
        let mut x2 = (sx(2) * SUBPIXEL_SCALE).round() as i64;
        let mut y2 = (sy(2) * SUBPIXEL_SCALE).round() as i64;

        let f0 = (sx(0), sy(0), sz(0));
        let mut f1 = (sx(1), sy(1), sz(1));
        let mut f2 = (sx(2), sy(2), sz(2));

        let mut area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if area2 == 0 {
            return None;
        }
        // Normalize winding so front-facing triangles always have positive signed area.
        if area2 < 0 {
            std::mem::swap(&mut x1, &mut x2);
            std::mem::swap(&mut y1, &mut y2);
            std::mem::swap(&mut f1, &mut f2);
            area2 = -area2;
        }
        let _ = area2;

        let bb_min_x = (x0.min(x1).min(x2) + (1 << SUBPIXEL_BITS) - 1) >> SUBPIXEL_BITS;
        let bb_max_x = (x0.max(x1).max(x2) - 1) >> SUBPIXEL_BITS;
        let bb_min_y = (y0.min(y1).min(y2) + (1 << SUBPIXEL_BITS) - 1) >> SUBPIXEL_BITS;
        let bb_max_y = (y0.max(y1).max(y2) - 1) >> SUBPIXEL_BITS;

        let min_x = bb_min_x.max(0) as i32;
        let min_y = bb_min_y.max(0) as i32;
        let max_x = bb_max_x.min(width as i64 - 1) as i32;
        let max_y = bb_max_y.min(height as i64 - 1) as i32;
        if min_x > max_x || min_y > max_y {
            return None;
        }

        // Edge (v1 -> v2), (v2 -> v0), (v0 -> v1) evaluated at pixel center (x + 0.5, y + 0.5)
        let half = (1i64 << (SUBPIXEL_BITS - 1)) as i64;
        let scale = 1i64 << SUBPIXEL_BITS;

        let make_edge = |ax: i64, ay: i64, bx: i64, by: i64| -> (i64, i64, i64, bool) {
            let dx = bx - ax;
            let dy = by - ay;
            let a = -dy * scale;
            let b = dx * scale;
            // e(px, py) = (px * scale + half - ax) * dy - (py * scale + half - ay) * dx
            //           = (-dy * scale) * px ... wait, keep sign consistent with positive area2:
            // Positive inside for CCW (in screen-down Y, area2 = (x1-x0)*(y2-y0)-(y1-y0)*(x2-x0) > 0):
            // edge(v0->v1, p) = (x1-x0)*(py-y0) - (y1-y0)*(px-x0)
            let c = dx * (half - ay) - dy * (half - ax);
            let is_top_left = (dy < 0) || (dy == 0 && dx > 0);
            (a, b, c, is_top_left)
        };

        let (a0, b0, c0, tl0) = make_edge(x1, y1, x2, y2);
        let (a1, b1, c1, tl1) = make_edge(x2, y2, x0, y0);
        let (a2, b2, c2, tl2) = make_edge(x0, y0, x1, y1);

        let fdx1 = f1.0 - f0.0;
        let fdy1 = f1.1 - f0.1;
        let fdz1 = f1.2 - f0.2;
        let fdx2 = f2.0 - f0.0;
        let fdy2 = f2.1 - f0.1;
        let fdz2 = f2.2 - f0.2;
        let farea = fdx1 * fdy2 - fdy1 * fdx2;
        let (dz_dx, dz_dy) = if farea.abs() > 1e-12 {
            let inv = 1.0 / farea;
            (
                (fdz1 * fdy2 - fdy1 * fdz2) * inv,
                (fdx1 * fdz2 - fdz1 * fdx2) * inv,
            )
        } else {
            (0.0, 0.0)
        };

        Some(Self {
            vis_id: pack_vis_id(tri.draw_id, tri.tri_id),
            min_x,
            min_y,
            max_x,
            max_y,
            a0,
            b0,
            c0,
            a1,
            b1,
            c1,
            a2,
            b2,
            c2,
            tl0,
            tl1,
            tl2,
            p0x: f0.0,
            p0y: f0.1,
            z0: f0.2,
            dz_dx,
            dz_dy,
        })
    }

    #[inline]
    fn edge0_at(&self, px: i64, py: i64) -> i64 {
        self.a0 * px + self.b0 * py + self.c0
    }
    #[inline]
    fn edge1_at(&self, px: i64, py: i64) -> i64 {
        self.a1 * px + self.b1 * py + self.c1
    }
    #[inline]
    fn edge2_at(&self, px: i64, py: i64) -> i64 {
        self.a2 * px + self.b2 * py + self.c2
    }
    #[inline]
    fn eval_depth_scalar(&self, px: f32, py: f32) -> f32 {
        let z = (self.z0 + self.dz_dx * (px - self.p0x)) + self.dz_dy * (py - self.p0y);
        if z.is_finite() {
            z.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Evaluates an 8x8 micro-tile using AVX2 64-bit integer edge tests (2 x 4-lane passes per row)
/// for guaranteed overflow-free 4K accuracy and bit-exact parity with scalar.
#[inline]
fn tri_trivially_accepts_rect(
    setup: &TriSetup,
    tx0: usize,
    ty0: usize,
    tx1: usize,
    ty1: usize,
) -> bool {
    let x_lo = tx0 as i64;
    let x_hi = (tx1 - 1) as i64;
    let y_lo = ty0 as i64;
    let y_hi = (ty1 - 1) as i64;

    let thr0 = if setup.tl0 { -1i64 } else { 0i64 };
    let e0_00 = setup.edge0_at(x_lo, y_lo);
    let e0_dx = setup.a0 * (x_hi - x_lo);
    let e0_dy = setup.b0 * (y_hi - y_lo);
    let e0_min = e0_00.min(e0_00 + e0_dx).min(e0_00 + e0_dy).min(e0_00 + e0_dx + e0_dy);
    if e0_min <= thr0 {
        return false;
    }

    let thr1 = if setup.tl1 { -1i64 } else { 0i64 };
    let e1_00 = setup.edge1_at(x_lo, y_lo);
    let e1_dx = setup.a1 * (x_hi - x_lo);
    let e1_dy = setup.b1 * (y_hi - y_lo);
    let e1_min = e1_00.min(e1_00 + e1_dx).min(e1_00 + e1_dy).min(e1_00 + e1_dx + e1_dy);
    if e1_min <= thr1 {
        return false;
    }

    let thr2 = if setup.tl2 { -1i64 } else { 0i64 };
    let e2_00 = setup.edge2_at(x_lo, y_lo);
    let e2_dx = setup.a2 * (x_hi - x_lo);
    let e2_dy = setup.b2 * (y_hi - y_lo);
    let e2_min = e2_00.min(e2_00 + e2_dx).min(e2_00 + e2_dy).min(e2_00 + e2_dx + e2_dy);
    e2_min > thr2
}

/// Tight AVX2 depth-test loop for a trivially-accepted rectangle inside a coarse tile.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rasterize_rect_depthtest_avx2(
    setup: &TriSetup,
    tx0: usize,
    ty0: usize,
    tx1: usize,
    ty1: usize,
    tile_row_y0: usize,
    width: usize,
    vis_row: &mut [u32],
    depth_row: &mut [f32],
) {
    use std::arch::x86_64::*;

    let dz_dx_v = _mm256_set1_ps(setup.dz_dx);
    let dz_dy_v = _mm256_set1_ps(setup.dz_dy);
    let z0_v = _mm256_set1_ps(setup.z0);
    let p0x_v = _mm256_set1_ps(setup.p0x);
    let p0y_v = _mm256_set1_ps(setup.p0y);
    let zero_f = _mm256_set1_ps(0.0);
    let one_f = _mm256_set1_ps(1.0);
    let vis_v = _mm256_set1_epi32(setup.vis_id as i32);
    let x_offs_f = _mm256_setr_ps(0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5);
    let step8_dx = _mm256_mul_ps(dz_dx_v, _mm256_set1_ps(8.0));

    let dx0_v = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(tx0 as f32), x_offs_f), p0x_v);
    let z_base_x = _mm256_add_ps(z0_v, _mm256_mul_ps(dz_dx_v, dx0_v));

    for y in ty0..ty1 {
        let row_off = (y - tile_row_y0) * width;
        let dy_v = _mm256_sub_ps(_mm256_set1_ps(y as f32 + 0.5), p0y_v);
        let mut z_v = _mm256_add_ps(z_base_x, _mm256_mul_ps(dz_dy_v, dy_v));
        let mut x = tx0;
        while x + 8 <= tx1 {
            let z_clamped = _mm256_min_ps(_mm256_max_ps(z_v, zero_f), one_f);
            let idx = row_off + x;
            let cur_d = _mm256_loadu_ps(depth_row.as_ptr().add(idx));
            let gt_mask = _mm256_cmp_ps(z_clamped, cur_d, _CMP_GT_OQ);
            if _mm256_movemask_ps(gt_mask) != 0 {
                let new_d = _mm256_blendv_ps(cur_d, z_clamped, gt_mask);
                _mm256_storeu_ps(depth_row.as_mut_ptr().add(idx), new_d);
                let cur_v = _mm256_loadu_si256(vis_row.as_ptr().add(idx) as *const __m256i);
                let new_v = _mm256_blendv_epi8(cur_v, vis_v, _mm256_castps_si256(gt_mask));
                _mm256_storeu_si256(vis_row.as_mut_ptr().add(idx) as *mut __m256i, new_v);
            }
            z_v = _mm256_add_ps(z_v, step8_dx);
            x += 8;
        }
        while x < tx1 {
            let z = setup.eval_depth_scalar(x as f32 + 0.5, y as f32 + 0.5);
            let idx = row_off + x;
            if z > depth_row[idx] {
                depth_row[idx] = z;
                vis_row[idx] = setup.vis_id;
            }
            x += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rasterize_microtile_avx2(
    setup: &TriSetup,
    mx0: usize,
    my0: usize,
    mx1: usize,
    my1: usize,
    tile_row_y0: usize,
    width: usize,
    vis_row: &mut [u32],
    depth_row: &mut [f32],
) {
    use std::arch::x86_64::*;

    let x_lo = mx0 as i64;
    let x_hi = (mx1 - 1) as i64;
    let y_lo = my0 as i64;
    let y_hi = (my1 - 1) as i64;

    let thr0_s = if setup.tl0 { -1i64 } else { 0i64 };
    let thr1_s = if setup.tl1 { -1i64 } else { 0i64 };
    let thr2_s = if setup.tl2 { -1i64 } else { 0i64 };

    // Linear edge functions achieve their extrema at the 4 corners of the axis-aligned micro-tile.
    let e0_00 = setup.edge0_at(x_lo, y_lo);
    let e0_dx = setup.a0 * (x_hi - x_lo);
    let e0_dy = setup.b0 * (y_hi - y_lo);
    let e0_max = e0_00.max(e0_00 + e0_dx).max(e0_00 + e0_dy).max(e0_00 + e0_dx + e0_dy);
    if e0_max <= thr0_s {
        return;
    }
    let e0_min = e0_00.min(e0_00 + e0_dx).min(e0_00 + e0_dy).min(e0_00 + e0_dx + e0_dy);

    let e1_00 = setup.edge1_at(x_lo, y_lo);
    let e1_dx = setup.a1 * (x_hi - x_lo);
    let e1_dy = setup.b1 * (y_hi - y_lo);
    let e1_max = e1_00.max(e1_00 + e1_dx).max(e1_00 + e1_dy).max(e1_00 + e1_dx + e1_dy);
    if e1_max <= thr1_s {
        return;
    }
    let e1_min = e1_00.min(e1_00 + e1_dx).min(e1_00 + e1_dy).min(e1_00 + e1_dx + e1_dy);

    let e2_00 = setup.edge2_at(x_lo, y_lo);
    let e2_dx = setup.a2 * (x_hi - x_lo);
    let e2_dy = setup.b2 * (y_hi - y_lo);
    let e2_max = e2_00.max(e2_00 + e2_dx).max(e2_00 + e2_dy).max(e2_00 + e2_dx + e2_dy);
    if e2_max <= thr2_s {
        return;
    }
    let e2_min = e2_00.min(e2_00 + e2_dx).min(e2_00 + e2_dy).min(e2_00 + e2_dx + e2_dy);

    let dz_dx_v = _mm256_set1_ps(setup.dz_dx);
    let dz_dy_v = _mm256_set1_ps(setup.dz_dy);
    let z0_v = _mm256_set1_ps(setup.z0);
    let p0x_v = _mm256_set1_ps(setup.p0x);
    let p0y_v = _mm256_set1_ps(setup.p0y);
    let zero_f = _mm256_set1_ps(0.0);
    let one_f = _mm256_set1_ps(1.0);
    let x_offs_f = _mm256_setr_ps(0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5);
    let base_xf = mx0 as f32;
    let dx_v = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(base_xf), x_offs_f), p0x_v);
    let zx_v = _mm256_add_ps(z0_v, _mm256_mul_ps(dz_dx_v, dx_v));

    let valid_count = (mx1 - mx0).min(8);

    // Trivial-accept fast path: every pixel in this micro-tile is strictly inside all 3 edges.
    if e0_min > thr0_s && e1_min > thr1_s && e2_min > thr2_s {
        let vis_v = _mm256_set1_epi32(setup.vis_id as i32);
        if valid_count == 8 {
            for y in my0..my1 {
                let row_off = (y - tile_row_y0) * width + mx0;
                let dy_v = _mm256_sub_ps(_mm256_set1_ps(y as f32 + 0.5), p0y_v);
                let z_v = _mm256_add_ps(zx_v, _mm256_mul_ps(dz_dy_v, dy_v));
                let z_clamped = _mm256_min_ps(_mm256_max_ps(z_v, zero_f), one_f);
                let cur_d = _mm256_loadu_ps(depth_row.as_ptr().add(row_off));
                let gt_mask = _mm256_cmp_ps(z_clamped, cur_d, _CMP_GT_OQ);
                if _mm256_movemask_ps(gt_mask) != 0 {
                    let new_d = _mm256_blendv_ps(cur_d, z_clamped, gt_mask);
                    _mm256_storeu_ps(depth_row.as_mut_ptr().add(row_off), new_d);
                    let cur_v = _mm256_loadu_si256(vis_row.as_ptr().add(row_off) as *const __m256i);
                    let new_v = _mm256_blendv_epi8(cur_v, vis_v, _mm256_castps_si256(gt_mask));
                    _mm256_storeu_si256(vis_row.as_mut_ptr().add(row_off) as *mut __m256i, new_v);
                }
            }
        } else {
            let full_mask = (1u32 << valid_count) - 1;
            for y in my0..my1 {
                let row_off = (y - tile_row_y0) * width + mx0;
                let dy_v = _mm256_sub_ps(_mm256_set1_ps(y as f32 + 0.5), p0y_v);
                let z_v = _mm256_add_ps(zx_v, _mm256_mul_ps(dz_dy_v, dy_v));
                let z_clamped = _mm256_min_ps(_mm256_max_ps(z_v, zero_f), one_f);
                let mut z_arr = [0.0f32; 8];
                _mm256_storeu_ps(z_arr.as_mut_ptr(), z_clamped);
                let mut cov_mask = full_mask;
                while cov_mask != 0 {
                    let bit = cov_mask.trailing_zeros() as usize;
                    cov_mask &= cov_mask - 1;
                    let z = z_arr[bit];
                    let idx = row_off + bit;
                    if z > depth_row[idx] {
                        depth_row[idx] = z;
                        vis_row[idx] = setup.vis_id;
                    }
                }
            }
        }
        return;
    }

    // Partial/edge micro-tile: step 64-bit integer edges incrementally across rows.
    let a0_v = _mm256_set1_epi64x(setup.a0);
    let a1_v = _mm256_set1_epi64x(setup.a1);
    let a2_v = _mm256_set1_epi64x(setup.a2);
    let thr0 = _mm256_set1_epi64x(thr0_s);
    let thr1 = _mm256_set1_epi64x(thr1_s);
    let thr2 = _mm256_set1_epi64x(thr2_s);
    let step4_0 = _mm256_set1_epi64x(setup.a0 * 4);
    let step4_1 = _mm256_set1_epi64x(setup.a1 * 4);
    let step4_2 = _mm256_set1_epi64x(setup.a2 * 4);
    let b0_v = _mm256_set1_epi64x(setup.b0);
    let b1_v = _mm256_set1_epi64x(setup.b1);
    let b2_v = _mm256_set1_epi64x(setup.b2);
    let lane_offs = _mm256_setr_epi64x(0, 1, 2, 3);

    let mut e0_start = _mm256_add_epi64(
        _mm256_set1_epi64x(e0_00),
        _mm256_mullo_epi64_avx2_compat(a0_v, lane_offs),
    );
    let mut e1_start = _mm256_add_epi64(
        _mm256_set1_epi64x(e1_00),
        _mm256_mullo_epi64_avx2_compat(a1_v, lane_offs),
    );
    let mut e2_start = _mm256_add_epi64(
        _mm256_set1_epi64x(e2_00),
        _mm256_mullo_epi64_avx2_compat(a2_v, lane_offs),
    );
    let valid_mask = if valid_count < 8 {
        (1u32 << valid_count) - 1
    } else {
        0xFF
    };

    for y in my0..my1 {
        let m_lo = _mm256_and_si256(
            _mm256_and_si256(
                _mm256_cmpgt_epi64(e0_start, thr0),
                _mm256_cmpgt_epi64(e1_start, thr1),
            ),
            _mm256_cmpgt_epi64(e2_start, thr2),
        );
        let lo_bits = _mm256_movemask_pd(_mm256_castsi256_pd(m_lo)) as u32;

        let e0_hi = _mm256_add_epi64(e0_start, step4_0);
        let e1_hi = _mm256_add_epi64(e1_start, step4_1);
        let e2_hi = _mm256_add_epi64(e2_start, step4_2);
        let m_hi = _mm256_and_si256(
            _mm256_and_si256(
                _mm256_cmpgt_epi64(e0_hi, thr0),
                _mm256_cmpgt_epi64(e1_hi, thr1),
            ),
            _mm256_cmpgt_epi64(e2_hi, thr2),
        );
        let hi_bits = _mm256_movemask_pd(_mm256_castsi256_pd(m_hi)) as u32;

        let mut cov_mask = (lo_bits | (hi_bits << 4)) & valid_mask;
        if cov_mask != 0 {
            let row_off = (y - tile_row_y0) * width + mx0;
            let dy_v = _mm256_sub_ps(_mm256_set1_ps(y as f32 + 0.5), p0y_v);
            let z_v = _mm256_add_ps(zx_v, _mm256_mul_ps(dz_dy_v, dy_v));
            let z_clamped = _mm256_min_ps(_mm256_max_ps(z_v, zero_f), one_f);
            let mut z_arr = [0.0f32; 8];
            _mm256_storeu_ps(z_arr.as_mut_ptr(), z_clamped);
            while cov_mask != 0 {
                let bit = cov_mask.trailing_zeros() as usize;
                cov_mask &= cov_mask - 1;
                let z = z_arr[bit];
                let idx = row_off + bit;
                if z > depth_row[idx] {
                    depth_row[idx] = z;
                    vis_row[idx] = setup.vis_id;
                }
            }
        }

        e0_start = _mm256_add_epi64(e0_start, b0_v);
        e1_start = _mm256_add_epi64(e1_start, b1_v);
        e2_start = _mm256_add_epi64(e2_start, b2_v);
    }
}

/// AVX2 lacks a single `mullo_epi64` instruction (AVX-512DQ only).
/// Multiplies `a` by lane offsets `[0, 1, 2, 3]` using exact shifts/adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn _mm256_mullo_epi64_avx2_compat(
    a: std::arch::x86_64::__m256i,
    _offs: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let v = _mm256_extract_epi64(a, 0);
    _mm256_setr_epi64x(0, v, v.wrapping_mul(2), v.wrapping_mul(3))
}

/// Intel MSOC-style Masked Hierarchical-Z tile representing 32x8 screen pixels (96 bytes, 32 B aligned).
#[repr(C, align(32))]
#[derive(Debug, Copy, Clone)]
pub struct MaskedHiZTile {
    pub z_max0: [f32; 8],
    pub z_max1: [f32; 8],
    pub mask: [u32; 8],
}

const _: () = assert!(std::mem::size_of::<MaskedHiZTile>() == 96);
const _: () = assert!(std::mem::align_of::<MaskedHiZTile>() == 32);

impl Default for MaskedHiZTile {
    fn default() -> Self {
        Self {
            z_max0: [0.0; 8],
            z_max1: [0.0; 8],
            mask: [0u32; 8],
        }
    }
}

/// Screen-space conservative Masked Hi-Z occlusion buffer (Reversed-Z: `1.0` near, `0.0` far).
pub struct MaskedHiZBuffer {
    pub width: usize,
    pub height: usize,
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub tiles: Vec<MaskedHiZTile>,
}

impl MaskedHiZBuffer {
    pub fn new(width: usize, height: usize) -> Self {
        let tiles_x = (width + HIZ_TILE_W - 1) / HIZ_TILE_W;
        let tiles_y = (height + HIZ_TILE_H - 1) / HIZ_TILE_H;
        Self {
            width,
            height,
            tiles_x,
            tiles_y,
            tiles: vec![MaskedHiZTile::default(); tiles_x * tiles_y],
        }
    }

    pub fn clear(&mut self) {
        self.tiles.fill(MaskedHiZTile::default());
    }

    /// Conservatively rasterizes an occluder screen-space AABB with farthest depth `z_occluder`
    /// (in Reversed-Z, smaller depth is farther; pass the minimum depth of the occluder face).
    pub fn rasterize_occluder_aabb(
        &mut self,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
        z_occluder: f32,
    ) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let x0 = min_x.max(0) as usize;
        let y0 = min_y.max(0) as usize;
        let x1 = max_x.min(self.width as i32 - 1);
        let y1 = max_y.min(self.height as i32 - 1);
        if x1 < x0 as i32 || y1 < y0 as i32 {
            return;
        }
        let x1 = x1 as usize;
        let y1 = y1 as usize;
        let z = z_occluder.clamp(0.0, 1.0);

        let tx0 = x0 / HIZ_TILE_W;
        let tx1 = x1 / HIZ_TILE_W;
        let ty0 = y0 / HIZ_TILE_H;
        let ty1 = y1 / HIZ_TILE_H;

        for ty in ty0..=ty1 {
            let tile_py0 = ty * HIZ_TILE_H;
            let ry0 = y0.max(tile_py0) - tile_py0;
            let ry1 = y1.min(tile_py0 + HIZ_TILE_H - 1) - tile_py0;

            for tx in tx0..=tx1 {
                let tile_px0 = tx * HIZ_TILE_W;
                let rx0 = x0.max(tile_px0) - tile_px0;
                let rx1 = x1.min(tile_px0 + HIZ_TILE_W - 1) - tile_px0;
                let row_mask = range_bitmask_u32(rx0, rx1);
                let tile = &mut self.tiles[ty * self.tiles_x + tx];

                for r in ry0..=ry1 {
                    if row_mask == u32::MAX {
                        if z > tile.z_max0[r] {
                            tile.z_max0[r] = z;
                            tile.z_max1[r] = z;
                            tile.mask[r] = u32::MAX;
                        }
                    } else {
                        let prev_mask = tile.mask[r];
                        let new_mask = prev_mask | row_mask;
                        if prev_mask == 0 {
                            tile.z_max1[r] = z;
                        } else {
                            tile.z_max1[r] = tile.z_max1[r].min(z);
                        }
                        tile.mask[r] = new_mask;
                        if new_mask == u32::MAX {
                            tile.z_max0[r] = tile.z_max0[r].max(tile.z_max1[r]);
                        }
                    }
                }
            }
        }
    }

    /// Returns `true` if the screen-space AABB with closest depth `z_box_max` (largest Z in
    /// Reversed-Z) is conservatively occluded by previously rasterized occluders.
    pub fn is_aabb_occluded(
        &self,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
        z_box_max: f32,
    ) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        let x0 = min_x.max(0) as usize;
        let y0 = min_y.max(0) as usize;
        let x1 = max_x.min(self.width as i32 - 1);
        let y1 = max_y.min(self.height as i32 - 1);
        if x1 < x0 as i32 || y1 < y0 as i32 {
            return false;
        }
        let x1 = x1 as usize;
        let y1 = y1 as usize;

        let tx0 = x0 / HIZ_TILE_W;
        let tx1 = x1 / HIZ_TILE_W;
        let ty0 = y0 / HIZ_TILE_H;
        let ty1 = y1 / HIZ_TILE_H;

        for ty in ty0..=ty1 {
            let tile_py0 = ty * HIZ_TILE_H;
            let ry0 = y0.max(tile_py0) - tile_py0;
            let ry1 = y1.min(tile_py0 + HIZ_TILE_H - 1) - tile_py0;

            for tx in tx0..=tx1 {
                let tile_px0 = tx * HIZ_TILE_W;
                let rx0 = x0.max(tile_px0) - tile_px0;
                let rx1 = x1.min(tile_px0 + HIZ_TILE_W - 1) - tile_px0;
                let query_mask = range_bitmask_u32(rx0, rx1);
                let tile = &self.tiles[ty * self.tiles_x + tx];

                for r in ry0..=ry1 {
                    if (tile.mask[r] & query_mask) != query_mask {
                        return false;
                    }
                    let eff_z = if tile.mask[r] == u32::MAX {
                        tile.z_max0[r]
                    } else {
                        tile.z_max1[r]
                    };
                    if z_box_max > eff_z {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[inline]
fn range_bitmask_u32(x0: usize, x1: usize) -> u32 {
    let width = x1 - x0 + 1;
    if width >= 32 {
        u32::MAX
    } else {
        ((1u32 << width) - 1) << x0
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len2 = dot3(v, v);
    if len2 > 1e-12 && len2.is_finite() {
        let inv = 1.0 / len2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn interp3(v: [[f32; 3]; 3], l0: f32, l1: f32, l2: f32) -> [f32; 3] {
    [
        v[0][0] * l0 + v[1][0] * l1 + v[2][0] * l2,
        v[0][1] * l0 + v[1][1] * l1 + v[2][1] * l2,
        v[0][2] * l0 + v[1][2] * l1 + v[2][2] * l2,
    ]
}

#[inline]
fn to_srgb_u8(linear: f32) -> u8 {
    let x = if linear.is_finite() {
        linear.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let srgb = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_scene() -> Vec<VisTri> {
        vec![
            // Large background quad (draw 0, tri 0 & 1)
            VisTri::from_screen(
                0,
                0,
                [
                    [10.0, 10.0, 0.35, 0.5],
                    [150.0, 10.0, 0.35, 0.5],
                    [150.0, 110.0, 0.35, 0.5],
                ],
                [[0.0, 0.0, 1.0]; 3],
                [[0.75, 0.25, 0.20]; 3],
                0.1,
                0.5,
            ),
            VisTri::from_screen(
                0,
                1,
                [
                    [10.0, 10.0, 0.35, 0.5],
                    [150.0, 110.0, 0.35, 0.5],
                    [10.0, 110.0, 0.35, 0.5],
                ],
                [[0.0, 0.0, 1.0]; 3],
                [[0.70, 0.30, 0.22]; 3],
                0.1,
                0.5,
            ),
            // Overlapping closer triangle (draw 1, tri 2) spanning 64x64 bin borders
            VisTri::from_screen(
                1,
                2,
                [
                    [45.0, 20.0, 0.72, 0.9],
                    [120.0, 85.0, 0.65, 0.8],
                    [30.0, 95.0, 0.78, 1.0],
                ],
                [
                    [0.0, 0.4, 0.92],
                    [0.5, 0.2, 0.84],
                    [-0.4, 0.1, 0.91],
                ],
                [
                    [0.15, 0.55, 0.88],
                    [0.20, 0.80, 0.40],
                    [0.95, 0.75, 0.20],
                ],
                0.6,
                0.25,
            ),
            // Shared-edge neighbor to test top-left fill rule (no double-write or cracks)
            VisTri::from_screen(
                2,
                3,
                [
                    [120.0, 20.0, 0.55, 0.7],
                    [180.0, 20.0, 0.55, 0.7],
                    [180.0, 80.0, 0.55, 0.7],
                ],
                [[0.0, 0.3, 0.95]; 3],
                [[0.6, 0.6, 0.8]; 3],
                0.0,
                0.7,
            ),
            // Negative-winding (clockwise) triangle to test winding normalization
            VisTri::from_screen(
                3,
                4,
                [
                    [100.0, 15.0, 0.50, 0.7],
                    [100.0, 60.0, 0.50, 0.7],
                    [145.0, 15.0, 0.50, 0.7],
                ],
                [[0.2, 0.2, 0.95]; 3],
                [[0.9, 0.4, 0.1]; 3],
                0.2,
                0.4,
            ),
        ]
    }

    #[test]
    fn test_pack_unpack_vis_id() {
        assert_eq!(unpack_vis_id(0), None);
        for &(d, t) in &[(0, 0), (1, 42), (16383, 0), (0, 262143), (1234, 98765)] {
            let p = pack_vis_id(d, t);
            assert_ne!(p, 0);
            assert_eq!(unpack_vis_id(p), Some((d, t)));
        }
    }

    #[test]
    fn test_avx2_scalar_bit_exact_parity() {
        let scene = make_scene();
        let w = 200;
        let h = 130;

        let mut fb_scalar = VisFramebuffer::new(w, h);
        fb_scalar.rasterize_visbuffer_scalar(&scene);

        let mut fb_avx2 = VisFramebuffer::new(w, h);
        fb_avx2.rasterize_visbuffer(&scene);

        let covered = fb_scalar.vis_id.iter().filter(|&&v| v != 0).count();
        assert!(covered > 5000, "expected substantial coverage, got {covered}");
        assert_eq!(
            fb_scalar.vis_id, fb_avx2.vis_id,
            "vis_id mismatch between scalar and AVX2 rasterizer"
        );
        assert_eq!(
            fb_scalar.depth, fb_avx2.depth,
            "depth mismatch between scalar and AVX2 rasterizer"
        );
    }

    #[test]
    fn test_all_four_render_modes_and_near_plane_clip() {
        let mut scene = make_scene();
        // Add a triangle straddling the near plane (w < 0 on one vertex)
        let clipped = clip_and_project_tri(
            4,
            10,
            [
                [-0.5, -0.5, 0.9, 1.0],
                [0.8, 0.2, 1.2, -0.4],
                [0.0, 0.7, 0.5, 1.5],
            ],
            [[0.0, 0.0, 1.0]; 3],
            [[0.3, 0.9, 0.5]; 3],
            0.3,
            0.35,
            200,
            130,
            0.05,
        );
        assert!(!clipped.is_empty(), "near-plane clip must produce geometry");
        scene.extend(clipped);

        let sun = [0.4, 0.7, 0.55];
        let sky_top = [0.12, 0.28, 0.65];
        let sky_horizon = [0.75, 0.82, 0.92];

        for mode in [
            RenderMode::LitPbr,
            RenderMode::ClayDirector,
            RenderMode::CadWireframe,
            RenderMode::FreestyleInk,
        ] {
            let mut fb = VisFramebuffer::new(200, 130);
            fb.rasterize_visbuffer(&scene);
            fb.resolve_visbuffer(&scene, mode, sun, sky_top, sky_horizon);

            let nonzero = fb.rgb.iter().filter(|&&b| b > 0).count();
            assert!(nonzero > 1000, "mode {:?} produced empty image", mode);

            let unique_vals: std::collections::HashSet<u8> = fb.rgb.iter().copied().collect();
            assert!(
                unique_vals.len() > 2,
                "mode {:?} lacked shading/edge contrast",
                mode
            );
        }

        // Verify FreestyleInk explicitly writes dark ink pixels on object discontinuities
        let mut fb_ink = VisFramebuffer::new(200, 130);
        fb_ink.rasterize_visbuffer(&scene);
        fb_ink.resolve_visbuffer(&scene, RenderMode::FreestyleInk, sun, sky_top, sky_horizon);
        let dark_ink_pixels = fb_ink
            .rgb
            .chunks_exact(3)
            .filter(|c| c[0] < 30 && c[1] < 30 && c[2] < 30)
            .count();
        assert!(
            dark_ink_pixels > 50,
            "expected FreestyleInk edges, got {dark_ink_pixels}"
        );
    }

    #[test]
    fn test_masked_hiz_conservative_occlusion() {
        let mut hiz = MaskedHiZBuffer::new(320, 160);
        // Large occluder covering [0..=191, 0..=95] at Reversed-Z depth 0.70
        hiz.rasterize_occluder_aabb(0, 0, 191, 95, 0.70);

        // Box strictly behind (z = 0.50 < 0.70) and inside occluder -> occluded
        assert!(hiz.is_aabb_occluded(16, 16, 120, 64, 0.50));
        // Box in front of occluder (z = 0.85 > 0.70) -> visible
        assert!(!hiz.is_aabb_occluded(16, 16, 120, 64, 0.85));
        // Box partially sticking out past occluder -> visible (conservative)
        assert!(!hiz.is_aabb_occluded(16, 16, 220, 64, 0.50));
        // Box completely outside occluder -> visible
        assert!(!hiz.is_aabb_occluded(224, 100, 300, 140, 0.20));

        // Partial tile occluder: must NOT claim full-tile occlusion when uncovered bits exist
        let mut hiz2 = MaskedHiZBuffer::new(64, 16);
        hiz2.rasterize_occluder_aabb(4, 0, 20, 7, 0.80);
        assert!(hiz2.is_aabb_occluded(8, 2, 16, 6, 0.50));
        assert!(!hiz2.is_aabb_occluded(0, 2, 16, 6, 0.50));
    }

    fn set_tile_bit(mask: &mut OpaqueTileMask, tx: usize, ty: usize, bins_x: usize) {
        let idx = ty * bins_x + tx;
        assert!(idx < 2048, "tile index {idx} exceeds 2048-bit mask");
        mask[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[test]
    fn test_opaque_tile_mask_unoccluded_bit_exact_parity() {
        let scene = make_scene();
        let w = 200;
        let h = 130;
        let bins_x = (w + COARSE_TILE_SIZE - 1) / COARSE_TILE_SIZE; // 4
        let bins_y = (h + COARSE_TILE_SIZE - 1) / COARSE_TILE_SIZE; // 3

        let mut mask = [0u64; 32];
        // Occlude tiles (0, 0), (1, 1), and (3, 2)
        set_tile_bit(&mut mask, 0, 0, bins_x);
        set_tile_bit(&mut mask, 1, 1, bins_x);
        set_tile_bit(&mut mask, 3, 2, bins_x);
        assert_eq!(count_occluded_tiles(&mask, bins_x, bins_y), 3);

        let sun = [0.4, 0.7, 0.55];
        let sky_top = [0.12, 0.28, 0.65];
        let sky_horizon = [0.75, 0.82, 0.92];

        for mode in [
            RenderMode::LitPbr,
            RenderMode::ClayDirector,
            RenderMode::CadWireframe,
        ] {
            let mut fb_ref = VisFramebuffer::new(w, h);
            fb_ref.render_scene(&scene, mode, sun, sky_top, sky_horizon);

            let mut fb_masked = VisFramebuffer::new(w, h);
            // Fill buffers with sentinels to prove occluded tiles are never touched.
            fb_masked.vis_id.fill(0xDEAD_BEEF);
            fb_masked.depth.fill(-1.0);
            fb_masked.rgb.fill(0xAA);
            fb_masked.render_scene_masked(&scene, mode, sun, sky_top, sky_horizon, Some(&mask));

            let mut fb_scalar = VisFramebuffer::new(w, h);
            fb_scalar.vis_id.fill(0xDEAD_BEEF);
            fb_scalar.depth.fill(-1.0);
            fb_scalar.rasterize_visbuffer_scalar_masked(&scene, Some(&mask));

            for y in 0..h {
                for x in 0..w {
                    let b_idx = (y / COARSE_TILE_SIZE) * bins_x + (x / COARSE_TILE_SIZE);
                    let px = y * w + x;
                    let rgb_off = px * 3;
                    if is_tile_occluded(&mask, b_idx) {
                        assert_eq!(fb_masked.vis_id[px], 0xDEAD_BEEF, "occluded vis_id touched at ({x},{y})");
                        assert_eq!(fb_masked.depth[px], -1.0, "occluded depth touched at ({x},{y})");
                        assert_eq!(
                            &fb_masked.rgb[rgb_off..rgb_off + 3],
                            &[0xAA, 0xAA, 0xAA],
                            "occluded rgb touched at ({x},{y})"
                        );
                        assert_eq!(fb_scalar.vis_id[px], 0xDEAD_BEEF, "scalar occluded vis_id touched");
                        assert_eq!(fb_scalar.depth[px], -1.0, "scalar occluded depth touched");
                    } else {
                        assert_eq!(
                            &fb_masked.rgb[rgb_off..rgb_off + 3],
                            &fb_ref.rgb[rgb_off..rgb_off + 3],
                            "mode {:?} rgb mismatch on unoccluded pixel ({x},{y})",
                            mode
                        );
                        assert_eq!(
                            fb_masked.vis_id[px], fb_scalar.vis_id[px],
                            "AVX2/scalar masked vis_id mismatch at ({x},{y})"
                        );
                        assert_eq!(
                            fb_masked.depth[px], fb_scalar.depth[px],
                            "AVX2/scalar masked depth mismatch at ({x},{y})"
                        );
                        if fb_ref.tile_gen[b_idx] == fb_ref.frame_gen {
                            assert_eq!(fb_masked.vis_id[px], fb_ref.vis_id[px]);
                            assert_eq!(fb_masked.depth[px], fb_ref.depth[px]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_opaque_tile_mask_no_stale_pixel_ghosting_across_frames() {
        let w = 128;
        let h = 128;
        let bins_x = w / COARSE_TILE_SIZE; // 2
        let sun = [0.4, 0.7, 0.55];
        let sky_top = [0.10, 0.25, 0.60];
        let sky_horizon = [0.70, 0.80, 0.90];

        // Scene A covers tile (0, 0) in bright red.
        let scene_a = vec![VisTri::from_screen(
            0,
            0,
            [
                [0.0, 0.0, 0.5, 1.0],
                [64.0, 0.0, 0.5, 1.0],
                [64.0, 64.0, 0.5, 1.0],
            ],
            [[0.0, 0.0, 1.0]; 3],
            [[0.95, 0.05, 0.05]; 3],
            0.0,
            0.5,
        )];
        // Scene B covers tile (0, 0) with a smaller green triangle (leaving rest of tile as sky).
        let scene_b = vec![VisTri::from_screen(
            1,
            0,
            [
                [10.0, 10.0, 0.3, 1.0],
                [50.0, 10.0, 0.3, 1.0],
                [30.0, 50.0, 0.3, 1.0],
            ],
            [[0.0, 0.0, 1.0]; 3],
            [[0.05, 0.90, 0.15]; 3],
            0.0,
            0.5,
        )];

        let mut fb = VisFramebuffer::new(w, h);
        // Frame 1: unoccluded scene A populates tile (0, 0).
        fb.render_scene_masked(&scene_a, RenderMode::LitPbr, sun, sky_top, sky_horizon, None);
        let gen_after_f1 = fb.tile_gen[0];
        assert_eq!(gen_after_f1, fb.frame_gen);

        // Frame 2: tile (0, 0) becomes occluded during scene B.
        let mut mask = [0u64; 32];
        set_tile_bit(&mut mask, 0, 0, bins_x);
        // Paint sentinel in rgb of tile (0, 0) to confirm resolve skips writing it.
        for y in 0..64 {
            for x in 0..64 {
                let off = (y * w + x) * 3;
                fb.rgb[off..off + 3].copy_from_slice(&[0x55, 0x66, 0x77]);
            }
        }
        fb.render_scene_masked(&scene_b, RenderMode::LitPbr, sun, sky_top, sky_horizon, Some(&mask));
        assert_eq!(fb.tile_gen[0], gen_after_f1, "occluded tile_gen must not advance");
        assert_eq!(&fb.rgb[0..3], &[0x55, 0x66, 0x77], "occluded tile rgb must not be overwritten");

        // Frame 3: tile (0, 0) becomes unoccluded again with scene B -> must match fresh frame!
        fb.render_scene_masked(&scene_b, RenderMode::LitPbr, sun, sky_top, sky_horizon, None);
        let mut fb_fresh_b = VisFramebuffer::new(w, h);
        fb_fresh_b.render_scene(&scene_b, RenderMode::LitPbr, sun, sky_top, sky_horizon);
        assert_eq!(fb.rgb, fb_fresh_b.rgb, "stale pixel ghosting detected after unmasking scene B");

        // Frame 4: toggle occluded for one more frame, then unoccluded with empty scene (sky only).
        fb.render_scene_masked(&scene_a, RenderMode::LitPbr, sun, sky_top, sky_horizon, Some(&mask));
        fb.render_scene_masked(&[], RenderMode::LitPbr, sun, sky_top, sky_horizon, None);
        let mut fb_fresh_sky = VisFramebuffer::new(w, h);
        fb_fresh_sky.render_scene(&[], RenderMode::LitPbr, sun, sky_top, sky_horizon);
        assert_eq!(fb.rgb, fb_fresh_sky.rgb, "stale pixel ghosting detected on sky-only unmask");
    }

    #[test]
    fn bench_4k_opaque_tile_mask_40pct_occlusion() {
        let w = 3840usize;
        let h = 2160usize;
        let bins_x = (w + COARSE_TILE_SIZE - 1) / COARSE_TILE_SIZE; // 60
        let bins_y = (h + COARSE_TILE_SIZE - 1) / COARSE_TILE_SIZE; // 34
        let total_tiles = bins_x * bins_y;
        assert_eq!(bins_x, 60);
        assert_eq!(bins_y, 34);
        assert_eq!(total_tiles, 2040);
        assert!(total_tiles <= 2048);

        // Build a dense 4K scene covering the screen with overlapping triangles using
        // varying vertex normals/albedos so per-pixel deferred shading does real work.
        let mut scene = Vec::with_capacity(2400);
        let cols = 30usize;
        let rows = 18usize;
        let cw = w as f32 / cols as f32;
        let ch = h as f32 / rows as f32;
        let mut tri_id = 0u32;
        for layer in 0..2 {
            let z_base = 0.25 + layer as f32 * 0.35;
            for r in 0..rows {
                for c in 0..cols {
                    let x0 = c as f32 * cw - 4.0;
                    let y0 = r as f32 * ch - 4.0;
                    let x1 = x0 + cw + 8.0;
                    let y1 = y0 + ch + 8.0;
                    let cr = ((c * 17 + layer * 91) % 255) as f32 / 255.0;
                    let cg = ((r * 29 + layer * 53) % 255) as f32 / 255.0;
                    let cb = (((c + r) * 19 + layer * 37) % 255) as f32 / 255.0;
                    let n0 = [0.2, 0.3, 0.9];
                    let n1 = [-0.2, 0.4, 0.88];
                    let n2 = [0.1, -0.3, 0.94];
                    scene.push(VisTri::from_screen(
                        layer as u32,
                        tri_id,
                        [
                            [x0, y0, z_base, 0.8],
                            [x1, y0, z_base + 0.04, 0.9],
                            [x1, y1, z_base + 0.08, 1.0],
                        ],
                        [n0, n1, n2],
                        [[cr, cg, cb], [cb, cr, cg], [cg, cb, cr]],
                        0.35,
                        0.4,
                    ));
                    tri_id += 1;
                    scene.push(VisTri::from_screen(
                        layer as u32,
                        tri_id,
                        [
                            [x0, y0, z_base, 0.8],
                            [x1, y1, z_base + 0.08, 1.0],
                            [x0, y1, z_base + 0.02, 0.85],
                        ],
                        [n0, n2, n1],
                        [[cr, cg, cb], [cg, cb, cr], [cb, cr, cg]],
                        0.35,
                        0.4,
                    ));
                    tri_id += 1;
                }
            }
        }

        // Mark ~40% of 4K tiles (816 / 2040 = 40.0%) as occluded by opaque 2D overlays
        // (left sidebar + bottom panel + right card).
        let mut mask = [0u64; 32];
        let mut occluded = 0usize;
        let target_occluded = (total_tiles * 40) / 100; // 816
        for ty in 0..bins_y {
            for tx in 0..bins_x {
                if occluded < target_occluded {
                    set_tile_bit(&mut mask, tx, ty, bins_x);
                    occluded += 1;
                }
            }
        }
        let skipped = count_occluded_tiles(&mask, bins_x, bins_y);
        assert_eq!(skipped, target_occluded);

        let sun = [0.4, 0.7, 0.55];
        let sky_top = [0.12, 0.28, 0.65];
        let sky_horizon = [0.75, 0.82, 0.92];

        let mut fb = VisFramebuffer::new_vis_only(w, h);
        let mut out_rgba = vec![0u8; w * h * 4];

        // Warmup
        fb.render_scene_rgba8_masked(
            &scene,
            RenderMode::LitPbr,
            sun,
            sky_top,
            sky_horizon,
            &mut out_rgba,
            None,
        );
        fb.render_scene_rgba8_masked(
            &scene,
            RenderMode::LitPbr,
            sun,
            sky_top,
            sky_horizon,
            &mut out_rgba,
            Some(&mask),
        );

        let iters = 10usize;
        let mut unmasked_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            fb.render_scene_rgba8_masked(
                &scene,
                RenderMode::LitPbr,
                sun,
                sky_top,
                sky_horizon,
                &mut out_rgba,
                None,
            );
            unmasked_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let mut masked_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            fb.render_scene_rgba8_masked(
                &scene,
                RenderMode::LitPbr,
                sun,
                sky_top,
                sky_horizon,
                &mut out_rgba,
                Some(&mask),
            );
            masked_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        unmasked_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        masked_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_unmasked = unmasked_ms[iters / 2];
        let med_masked = masked_ms[iters / 2];
        let avg_unmasked: f64 = unmasked_ms.iter().sum::<f64>() / iters as f64;
        let avg_masked: f64 = masked_ms.iter().sum::<f64>() / iters as f64;
        let speedup_med = med_unmasked / med_masked;
        let pct_saved = (1.0 - med_masked / med_unmasked) * 100.0;

        println!(
            "[4K VisBuf Late Materialization Bench] res={}x{} tris={} tiles={}/{} ({:.1}% occluded)",
            w,
            h,
            scene.len(),
            skipped,
            total_tiles,
            (skipped as f64 / total_tiles as f64) * 100.0
        );
        println!(
            "  unmasked (mask=None): median={:.2} ms  avg={:.2} ms  min={:.2} ms",
            med_unmasked, avg_unmasked, unmasked_ms[0]
        );
        println!(
            "  masked   (40% occl.): median={:.2} ms  avg={:.2} ms  min={:.2} ms",
            med_masked, avg_masked, masked_ms[0]
        );
        println!(
            "  speedup={:.2}x  time_saved={:.1}%  skipped_tiles={}",
            speedup_med, pct_saved, skipped
        );

        assert!(
            med_masked < med_unmasked,
            "expected 40% occlusion mask to reduce 4K render time (unmasked={med_unmasked:.2}ms, masked={med_masked:.2}ms)"
        );
    }
}
