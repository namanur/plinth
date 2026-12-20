//! R32Uint Visibility Buffer + Single-Pass Deferred Resolve
//! + AVX2 8x8 Tile-Binned Rasterizer.
//!
//! Pure Rust (edition 2021), `std` only, zero external crates.

use plinth_core::dot3;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Coarse bin dimension in pixels (64x64).
pub const COARSE_TILE_SIZE: usize = 64;
/// L1D-resident micro-tile dimension in pixels (8x8).
pub const MICRO_TILE_SIZE: usize = 8;
/// Subpixel fixed-point precision bits (1/16 px). Keeps 4K coordinates well inside i64.
const SUBPIXEL_BITS: i32 = 4;
const SUBPIXEL_SCALE: f32 = (1 << SUBPIXEL_BITS) as f32;
/// Maximum absolute screen-space coordinate (2^24 px) accepted by integer edge setup.
/// Quantized coordinates fit in [-2^28, 2^28], keeping `|a|, |b| <= 2^33`, `|a*3| <= 3*2^33`,
/// and `|c| <= 2^58` well inside `i64`.
const MAX_GUARD_COORD: f32 = 16_777_216.0;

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
    /// Linear RGB emissive radiance added in lit resolve.
    pub emissive: [f32; 3],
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
            emissive: [0.0; 3],
        }
    }

    /// Sets uniform linear RGB emissive radiance on this triangle.
    #[inline]
    pub fn with_emissive(mut self, e: [f32; 3]) -> Self {
        self.emissive = e;
        self
    }
}

/// Narkowicz ACES filmic tonemapping curve (maps linear HDR `[0, inf)` to `[0, 1]`).
#[inline]
pub fn aces_tonemap(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

/// Two-light studio/lab lighting rig with Fresnel rim and exposure control for lit ACES resolve.
#[derive(Debug, Copy, Clone)]
pub struct SceneLighting {
    pub key_dir: [f32; 3],
    pub key_color: [f32; 3],
    pub fill_dir: [f32; 3],
    pub fill_color: [f32; 3],
    pub ambient_color: [f32; 3],
    pub rim_color: [f32; 3],
    pub rim_power: f32,
    pub rim_strength: f32,
    pub exposure: f32,
}

impl SceneLighting {
    /// Deep navy scientific-lab lighting rig with warm-white key, cyan fill, and cool rim.
    pub const fn deep_navy_lab() -> Self {
        Self {
            key_dir: [0.55, 0.72, 0.42],
            key_color: [1.35, 1.28, 1.18],
            fill_dir: [-0.65, 0.25, 0.72],
            fill_color: [0.32, 0.52, 0.85],
            ambient_color: [0.06, 0.09, 0.16],
            rim_color: [0.38, 0.72, 1.0],
            rim_power: 3.0,
            rim_strength: 0.42,
            exposure: 1.05,
        }
    }
}

/// Depth-tested camera-facing billboard particle rendered in the forward pass.
#[derive(Debug, Copy, Clone)]
pub struct BillboardParticle {
    pub pos: [f32; 3],
    pub radius: f32,
    pub rgba: [f32; 4],
    pub glow: f32,
}

/// Blending mode for translucent or emissive forward triangles.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ForwardBlend {
    Alpha,
    Additive,
}

/// Forward-pass triangle rendered after the opaque visibility buffer pass.
#[derive(Debug, Copy, Clone)]
pub struct ForwardTri {
    pub tri: VisTri,
    pub opacity: f32,
    pub blend: ForwardBlend,
}

/// Result of projecting a world-space point into screen coordinates.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct ScreenPoint {
    pub x: f32,
    pub y: f32,
    pub z_rev: f32,
    pub view_z: f32,
    pub visible: bool,
}

/// Column-major view-projection camera helper for screen-space projection and forward billboards.
#[derive(Debug, Copy, Clone)]
pub struct CameraProj {
    pub vp: [f32; 16],
    pub near_w: f32,
    pub focal_px: f32,
}

impl CameraProj {
    /// Projects a world-space point `[x, y, z]` into screen pixel coordinates with Reversed-Z depth.
    pub fn project_to_screen(&self, world: [f32; 3], width: usize, height: usize) -> ScreenPoint {
        let m = &self.vp;
        let cx = m[0] * world[0] + m[4] * world[1] + m[8] * world[2] + m[12];
        let cy = m[1] * world[0] + m[5] * world[1] + m[9] * world[2] + m[13];
        let cz = m[2] * world[0] + m[6] * world[1] + m[10] * world[2] + m[14];
        let cw = m[3] * world[0] + m[7] * world[1] + m[11] * world[2] + m[15];
        let min_w = self.near_w.max(1e-5);
        if !cw.is_finite() || cw < min_w {
            return ScreenPoint {
                x: 0.0,
                y: 0.0,
                z_rev: 0.0,
                view_z: cw,
                visible: false,
            };
        }
        let inv_w = 1.0 / cw;
        let ndc_x = cx * inv_w;
        let ndc_y = cy * inv_w;
        let ndc_z = cz * inv_w;
        let sx = (ndc_x * 0.5 + 0.5) * (width as f32);
        let sy = (0.5 - ndc_y * 0.5) * (height as f32);
        let visible = ndc_z >= 0.0
            && ndc_z <= 1.0
            && sx >= 0.0
            && sx <= width as f32
            && sy >= 0.0
            && sy <= height as f32;
        ScreenPoint {
            x: sx,
            y: sy,
            z_rev: ndc_z.clamp(0.0, 1.0),
            view_z: cw,
            visible,
        }
    }
}

/// Clips a clip-space triangle against the near plane (`w >= near_w`) using Sutherland-Hodgman.
/// Returns 0, 1, or 2 screen-space `VisTri` instances with valid finite Reversed-Z depths.
#[allow(clippy::too_many_arguments)]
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
    let mut out = Vec::with_capacity(2);
    clip_and_project_tri_into(
        draw_id, base_tri_id, clip_pos, normals, albedo, metallic, roughness, width, height, near_w,
        &mut out,
    );
    out
}

/// Zero-allocation variant of `clip_and_project_tri` that appends clipped/projected `VisTri`s into `out`.
#[allow(clippy::too_many_arguments)]
pub fn clip_and_project_tri_into(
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
    out: &mut Vec<VisTri>,
) {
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
            // Canonicalize edge direction (inside -> outside) so adjacent triangles
            // sharing a clipped edge produce bit-identical intersection vertices.
            let (v_in, d_in, v_out, d_out) = if a_in {
                (a, da, b, db)
            } else {
                (b, db, a, da)
            };
            let denom = d_in - d_out;
            let t = if denom.abs() > 1e-12 {
                (d_in / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let lerp = |u: f32, v: f32| u + (v - u) * t;
            poly[out_len] = ClipVert {
                p: [
                    lerp(v_in.p[0], v_out.p[0]),
                    lerp(v_in.p[1], v_out.p[1]),
                    lerp(v_in.p[2], v_out.p[2]),
                    lerp(v_in.p[3], v_out.p[3]).max(eps),
                ],
                n: [
                    lerp(v_in.n[0], v_out.n[0]),
                    lerp(v_in.n[1], v_out.n[1]),
                    lerp(v_in.n[2], v_out.n[2]),
                ],
                c: [
                    lerp(v_in.c[0], v_out.c[0]),
                    lerp(v_in.c[1], v_out.c[1]),
                    lerp(v_in.c[2], v_out.c[2]),
                ],
            };
            out_len += 1;
        }
    }

    if out_len < 3 {
        return;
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

    for i in 1..(out_len - 1) {
        let v0 = poly[0];
        let v1 = poly[i];
        let v2 = poly[i + 1];
        out.push(VisTri {
            draw_id,
            tri_id: base_tri_id + (i as u32 - 1),
            pos: [project(v0), project(v1), project(v2)],
            normals: [v0.n, v1.n, v2.n],
            albedo: [v0.c, v1.c, v2.c],
            metallic,
            roughness,
            emissive: [0.0; 3],
        });
    }
}

/// R32Uint Visibility Framebuffer using Reversed-Z (`0.0` clear, `GREATER` test).
///
/// Uses an L1D-resident coarse-tile generation counter (`tile_gen` / `frame_gen`) so
/// `clear_vis_depth()` runs in O(1) without zeroing the full 4K `vis_id` + `depth` buffers.
/// Untouched tiles are never faulted, cleared, or read during resolve.
/// Hard 8 GiB memory ceiling for framebuffer and binning allocations (TigerStyle).
pub const MAX_FB_BYTES: usize = 8 * 1024 * 1024 * 1024;

pub struct VisFramebuffer {
    width: usize,
    height: usize,
    vis_id: Vec<u32>,
    depth: Vec<f32>,
    rgb: Vec<u8>,
    bins_x: usize,
    bins_y: usize,
    tile_gen: Vec<u32>,
    frame_gen: u32,
}

impl VisFramebuffer {
    #[inline]
    pub fn width(&self) -> usize { self.width }
    #[inline]
    pub fn height(&self) -> usize { self.height }
    #[inline]
    pub fn vis_id(&self) -> &[u32] { &self.vis_id }
    #[inline]
    pub fn depth(&self) -> &[f32] { &self.depth }
    #[inline]
    pub fn rgb(&self) -> &[u8] { &self.rgb }

    fn checked_dims(width: usize, height: usize, bytes_per_pixel: usize) -> (usize, usize, usize) {
        let count = width.checked_mul(height).expect("framebuffer size overflow");
        let bins_x = width.div_ceil(COARSE_TILE_SIZE);
        let bins_y = height.div_ceil(COARSE_TILE_SIZE);
        let tile_bytes = bins_x
            .checked_mul(bins_y)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u32>()))
            .expect("tile_gen size overflow");
        let total_bytes = count
            .checked_mul(bytes_per_pixel)
            .and_then(|b| b.checked_add(tile_bytes))
            .expect("framebuffer byte size overflow");
        assert!(
            total_bytes <= MAX_FB_BYTES,
            "VisFramebuffer allocation ({total_bytes} B) exceeds 8 GiB ceiling"
        );
        (count, bins_x, bins_y)
    }

    pub fn new(width: usize, height: usize) -> Self {
        let (count, bins_x, bins_y) = Self::checked_dims(width, height, 4 + 4 + 3);
        Self {
            width,
            height,
            vis_id: vec![0u32; count],
            depth: vec![0.0f32; count],
            rgb: vec![0u8; count * 3],
            bins_x,
            bins_y,
            tile_gen: vec![0u32; bins_x * bins_y],
            frame_gen: 1,
        }
    }

    /// Allocates only `vis_id` and `depth` (no `rgb` buffer) for direct RGBA8 resolve.
    pub fn new_vis_only(width: usize, height: usize) -> Self {
        let (count, bins_x, bins_y) = Self::checked_dims(width, height, 4 + 4);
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
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: runtime check confirms both AVX2 and FMA support required by
                // `#[target_feature(enable = "avx2,fma")]`.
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
                            if (e0 | e1 | e2) >= 0 {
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
        for s in setups.iter().flatten() {
            for_each_unoccluded_tile(s, bins_x, bins_y, opaque_tile_mask, |idx| {
                bin_counts[idx] += 1;
            });
        }

        let mut bin_offsets = vec![0usize; num_bins + 1];
        let mut total_refs = 0usize;
        for i in 0..num_bins {
            bin_offsets[i] = total_refs;
            total_refs = total_refs
                .checked_add(bin_counts[i] as usize)
                .expect("bin_tris reference count overflow");
        }
        bin_offsets[num_bins] = total_refs;
        if total_refs == 0 {
            return;
        }
        let bin_bytes = total_refs
            .checked_mul(std::mem::size_of::<u32>())
            .expect("bin_tris byte overflow");
        assert!(
            bin_bytes <= MAX_FB_BYTES,
            "bin_tris allocation ({bin_bytes} B) exceeds 8 GiB ceiling"
        );

        let mut bin_cursor = bin_offsets[..num_bins].to_vec();
        let mut bin_tris = vec![0u32; total_refs];
        for (i, opt) in setups.iter().enumerate() {
            if let Some(s) = opt {
                for_each_unoccluded_tile(s, bins_x, bins_y, opaque_tile_mask, |idx| {
                    let pos = bin_cursor[idx];
                    bin_tris[pos] = i as u32;
                    bin_cursor[idx] = pos + 1;
                });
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
                            clear_tile_run(vis_row, depth_row, width, y0, y1, rs, bx);
                        }
                    }
                    if let Some(rs) = run_start_bx.take() {
                        clear_tile_run(vis_row, depth_row, width, y0, y1, rs, bins_x);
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
            None,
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
            None,
        );
    }

    /// Full frame visibility-buffer render with 2-light Blinn-Phong + Fresnel rim + emissive + ACES tonemap.
    pub fn render_scene_rgba8_lit(
        &mut self,
        scene_tris: &[VisTri],
        mode: RenderMode,
        lighting: &SceneLighting,
        sky_top: [f32; 3],
        sky_horizon: [f32; 3],
        out_rgba: &mut [u8],
    ) {
        self.clear_vis_depth();
        self.rasterize_visbuffer_masked(scene_tris, None);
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
            lighting.key_dir,
            sky_top,
            sky_horizon,
            out_rgba,
            4,
            None,
            Some(lighting),
        );
    }

    /// Projects a world-space point into this framebuffer's pixel coordinates.
    #[inline]
    pub fn project_to_screen(&self, cam: &CameraProj, world: [f32; 3]) -> ScreenPoint {
        cam.project_to_screen(world, self.width, self.height)
    }

    /// Depth-tested forward pass over `self.depth` (Reversed-Z, `tile_gen`-gated) for translucent /
    /// additive triangles and glowing billboard particles.
    pub fn render_forward_rgba8(
        &self,
        forward_tris: &[ForwardTri],
        particles: &[BillboardParticle],
        cam: &CameraProj,
        out_rgba: &mut [u8],
    ) {
        let w = self.width;
        let h = self.height;
        if w == 0 || h == 0 {
            return;
        }
        assert!(out_rgba.len() >= w * h * 4);

        let depth_at = |x: usize, y: usize| -> f32 {
            let b_idx = (y / COARSE_TILE_SIZE) * self.bins_x + (x / COARSE_TILE_SIZE);
            if self.tile_gen[b_idx] == self.frame_gen {
                self.depth[y * w + x]
            } else {
                0.0
            }
        };

        // 1. Forward translucent / additive triangles
        for ft in forward_tris {
            let opacity = ft.opacity.clamp(0.0, 1.0);
            if opacity <= 0.0 {
                continue;
            }
            let Some(setup) = TriSetup::from_tri(&ft.tri, w, h) else {
                continue;
            };
            let rx0 = (setup.min_x as usize).min(w);
            let ry0 = (setup.min_y as usize).min(h);
            let rx1 = ((setup.max_x as usize) + 1).min(w);
            let ry1 = ((setup.max_y as usize) + 1).min(h);
            let avg_c = [
                ((ft.tri.albedo[0][0] + ft.tri.albedo[1][0] + ft.tri.albedo[2][0]) / 3.0
                    + ft.tri.emissive[0])
                    .clamp(0.0, 1.0),
                ((ft.tri.albedo[0][1] + ft.tri.albedo[1][1] + ft.tri.albedo[2][1]) / 3.0
                    + ft.tri.emissive[1])
                    .clamp(0.0, 1.0),
                ((ft.tri.albedo[0][2] + ft.tri.albedo[1][2] + ft.tri.albedo[2][2]) / 3.0
                    + ft.tri.emissive[2])
                    .clamp(0.0, 1.0),
            ];
            for y in ry0..ry1 {
                let mut e0 = setup.edge0_at(rx0 as i64, y as i64);
                let mut e1 = setup.edge1_at(rx0 as i64, y as i64);
                let mut e2 = setup.edge2_at(rx0 as i64, y as i64);
                for x in rx0..rx1 {
                    if (e0 | e1 | e2) >= 0 {
                        let z = setup.eval_depth_scalar(x as f32 + 0.5, y as f32 + 0.5);
                        if z >= depth_at(x, y) {
                            let o = (y * w + x) * 4;
                            match ft.blend {
                                ForwardBlend::Alpha => {
                                    let inv = 1.0 - opacity;
                                    out_rgba[o] = (out_rgba[o] as f32 * inv
                                        + to_srgb_u8(avg_c[0]) as f32 * opacity)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                                    out_rgba[o + 1] = (out_rgba[o + 1] as f32 * inv
                                        + to_srgb_u8(avg_c[1]) as f32 * opacity)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                                    out_rgba[o + 2] = (out_rgba[o + 2] as f32 * inv
                                        + to_srgb_u8(avg_c[2]) as f32 * opacity)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                                }
                                ForwardBlend::Additive => {
                                    out_rgba[o] = (out_rgba[o] as f32
                                        + to_srgb_u8(avg_c[0]) as f32 * opacity)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                                    out_rgba[o + 1] = (out_rgba[o + 1] as f32
                                        + to_srgb_u8(avg_c[1]) as f32 * opacity)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                                    out_rgba[o + 2] = (out_rgba[o + 2] as f32
                                        + to_srgb_u8(avg_c[2]) as f32 * opacity)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                                }
                            }
                            out_rgba[o + 3] = 255;
                        }
                    }
                    e0 += setup.a0;
                    e1 += setup.a1;
                    e2 += setup.a2;
                }
            }
        }

        // 2. Depth-tested billboard particles
        for p in particles {
            let sp = cam.project_to_screen(p.pos, w, h);
            if !sp.visible || p.radius <= 0.0 || sp.view_z <= 1e-5 {
                continue;
            }
            let r_px = (p.radius * cam.focal_px / sp.view_z).clamp(1.0, 256.0);
            let glow_r = r_px * (1.0 + p.glow.max(0.0) * 1.5);
            let x0 = (sp.x - glow_r).floor().max(0.0) as usize;
            let y0 = (sp.y - glow_r).floor().max(0.0) as usize;
            let x1 = ((sp.x + glow_r).ceil() as usize).min(w);
            let y1 = ((sp.y + glow_r).ceil() as usize).min(h);
            let pr = to_srgb_u8(p.rgba[0]) as f32;
            let pg = to_srgb_u8(p.rgba[1]) as f32;
            let pb = to_srgb_u8(p.rgba[2]) as f32;
            let pa = p.rgba[3].clamp(0.0, 1.0);
            let glow = p.glow.max(0.0);

            for y in y0..y1 {
                let dy = (y as f32 + 0.5) - sp.y;
                for x in x0..x1 {
                    let dx = (x as f32 + 0.5) - sp.x;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist > glow_r {
                        continue;
                    }
                    if sp.z_rev < depth_at(x, y) {
                        continue;
                    }
                    let core = if dist <= r_px {
                        (1.0 - (dist / r_px).powi(2)).clamp(0.0, 1.0) * pa
                    } else {
                        0.0
                    };
                    let halo = if glow > 0.0 {
                        (1.0 - dist / glow_r).powi(2) * glow * pa * 0.65
                    } else {
                        0.0
                    };
                    let o = (y * w + x) * 4;
                    let inv = 1.0 - core;
                    out_rgba[o] = (out_rgba[o] as f32 * inv + pr * (core + halo))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    out_rgba[o + 1] = (out_rgba[o + 1] as f32 * inv + pg * (core + halo))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    out_rgba[o + 2] = (out_rgba[o + 2] as f32 * inv + pb * (core + halo))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    out_rgba[o + 3] = 255;
                }
            }
        }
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

        let (u_amb_mul, u_amb_add_spec, u_flat_rgb) = if uniform {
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
                    (amb_mul, add_spec, [0, 0, 0])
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
                    ([0.0; 3], [0.0; 3], rgb)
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
                    ([0.0; 3], [0.0; 3], rgb)
                }
                RenderMode::CadWireframe => ([0.0; 3], [0.0; 3], [0, 0, 0]),
            }
        } else {
            ([0.0; 3], [0.0; 3], [0, 0, 0])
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
fn fill_rgba8_span(out: &mut [u8], rgba: [u8; 4], use_avx2: bool) {
    let len = out.len() / 4;
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 8 && use_avx2 {
            let px = u32::from_ne_bytes(rgba);
            // SAFETY: caller checked `is_x86_feature_detected!("avx2")` once per frame,
            // and `len >= 8` bounds check ensures valid writes.
            unsafe {
                fill_rgba8_avx2(out.as_mut_ptr(), len, px);
            }
            return;
        }
    }
    let _ = use_avx2;
    for dst in out.chunks_exact_mut(4) {
        dst.copy_from_slice(&rgba);
    }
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
fn find_run_end_u32(row: &[u32], start: usize, end: usize, val: u32, use_avx2: bool) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if end - start >= 8 && use_avx2 {
            // SAFETY: caller checked `is_x86_feature_detected!("avx2")` once per frame,
            // and slice bounds are checked inside.
            return unsafe { find_run_end_u32_avx2(row, start, end, val) };
        }
    }
    let _ = use_avx2;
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn shade_lit_pbr_aces(
    n: [f32; 3],
    albedo: [f32; 3],
    metallic: f32,
    spec_pow: f32,
    emissive: [f32; 3],
    l: &SceneLighting,
    kd: [f32; 3],
    fd: [f32; 3],
    kh: [f32; 3],
    fh: [f32; 3],
) -> [f32; 3] {
    let diff_scale = 1.0 - metallic;
    let spec_scale = 0.04 + 0.96 * metallic;
    let k_ndotl = dot3(n, kd).max(0.0);
    let k_ndoth = dot3(n, kh).max(0.0);
    let k_spec = if k_ndoth > 0.0 {
        k_ndoth.powf(spec_pow) * spec_scale
    } else {
        0.0
    };
    let f_ndotl = dot3(n, fd).max(0.0);
    let f_ndoth = dot3(n, fh).max(0.0);
    let f_spec = if f_ndoth > 0.0 {
        f_ndoth.powf(spec_pow) * spec_scale * 0.5
    } else {
        0.0
    };
    let rim = (1.0 - n[2].abs()).clamp(0.0, 1.0).powf(l.rim_power) * l.rim_strength;
    let exp = l.exposure;
    let r = (albedo[0] * (l.ambient_color[0] + l.key_color[0] * k_ndotl * diff_scale + l.fill_color[0] * f_ndotl * diff_scale)
        + l.key_color[0] * k_spec
        + l.fill_color[0] * f_spec
        + l.rim_color[0] * rim
        + emissive[0])
        * exp;
    let g = (albedo[1] * (l.ambient_color[1] + l.key_color[1] * k_ndotl * diff_scale + l.fill_color[1] * f_ndotl * diff_scale)
        + l.key_color[1] * k_spec
        + l.fill_color[1] * f_spec
        + l.rim_color[1] * rim
        + emissive[1])
        * exp;
    let b = (albedo[2] * (l.ambient_color[2] + l.key_color[2] * k_ndotl * diff_scale + l.fill_color[2] * f_ndotl * diff_scale)
        + l.key_color[2] * k_spec
        + l.fill_color[2] * f_spec
        + l.rim_color[2] * rim
        + emissive[2])
        * exp;
    [aces_tonemap(r), aces_tonemap(g), aces_tonemap(b)]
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
    lighting: Option<&SceneLighting>,
) {
    let sun = normalize3(sun_dir);
    let view = [0.0f32, 0.0, 1.0];
    let half_v = normalize3([sun[0] + view[0], sun[1] + view[1], sun[2] + view[2]]);
    let lit_vecs = lighting.map(|l| {
        let kd = normalize3(l.key_dir);
        let fd = normalize3(l.fill_dir);
        let kh = normalize3([kd[0] + view[0], kd[1] + view[1], kd[2] + view[2]]);
        let fh = normalize3([fd[0] + view[0], fd[1] + view[1], fd[2] + view[2]]);
        (l, kd, fd, kh, fh)
    });
    let fh = h.max(1) as f32;
    let lut = srgb_lut();
    let bins_y = tile_gen.len() / bins_x.max(1);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let metas: Vec<TriResolveMeta<'_>> = scene_tris
        .iter()
        .map(|t| TriResolveMeta::from_tri(t, sun, half_v, mode))
        .collect();

    // O(1) lookup by (draw_id, tri_id) via draw_base prefix table (eliminates O(T) linear scan
    // on multi-part scenes where each part resets tri_id = 0).
    let max_draw_id = metas.iter().map(|m| m.tri.draw_id as usize).max().unwrap_or(0);
    let draw_base: Vec<usize> = if max_draw_id < 65_536 {
        let mut base = vec![usize::MAX; max_draw_id + 1];
        for (idx, m) in metas.iter().enumerate() {
            let d = m.tri.draw_id as usize;
            if base[d] == usize::MAX {
                base[d] = idx;
            }
        }
        base
    } else {
        Vec::new()
    };

    let find_meta = |draw_id: u32, tri_id: u32| -> Option<&TriResolveMeta<'_>> {
        if let Some(&base) = draw_base.get(draw_id as usize) {
            if base != usize::MAX {
                if let Some(m) = metas.get(base.wrapping_add(tri_id as usize)) {
                    if m.tri.draw_id == draw_id && m.tri.tri_id == tri_id {
                        return Some(m);
                    }
                }
            }
        }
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
                            fill_rgba8_span(out_span, sky_rgba, use_avx2);
                        } else {
                            fill_rgb3_span(out_span, sky_u8);
                        }
                        continue;
                    }

                    let mut x = tx0;
                    while x < tx1 {
                        let vis = row_vis[x];
                        let run_start = x;
                        let run_end = find_run_end_u32(row_vis, x + 1, tx1, vis, use_avx2);
                        x = run_end;

                        if vis == 0 {
                            let out_span = &mut row_out[run_start * bpp..run_end * bpp];
                            if bpp == 4 {
                                fill_rgba8_span(out_span, sky_rgba, use_avx2);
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
                                            RenderMode::LitPbr => {
                                                if let Some((l, kd, fd, kh, fh)) = lit_vecs {
                                                    let n = normalize3(m.tri.normals[0]);
                                                    let rgb = shade_lit_pbr_aces(
                                                        n,
                                                        m.tri.albedo[0],
                                                        m.tri.metallic,
                                                        m.spec_pow,
                                                        m.tri.emissive,
                                                        l,
                                                        kd,
                                                        fd,
                                                        kh,
                                                        fh,
                                                    );
                                                    [
                                                        to_srgb_u8_lut(rgb[0], lut),
                                                        to_srgb_u8_lut(rgb[1], lut),
                                                        to_srgb_u8_lut(rgb[2], lut),
                                                    ]
                                                } else {
                                                    [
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
                                                    ]
                                                }
                                            }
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
                                    use_avx2,
                                );
                            } else {
                                fill_rgb3_span(out_span, last_uniform_rgb);
                            }
                        } else if let Some(m) = last_meta {
                            let ambient = [
                                sky_rgb[0] * 0.22 + 0.05,
                                sky_rgb[1] * 0.22 + 0.05,
                                sky_rgb[2] * 0.22 + 0.05,
                            ];
                            let spec_scale = 0.04 + 0.96 * m.tri.metallic;
                            let diff_scale = 1.0 - m.tri.metallic;
                            let py = y as f32 + 0.5;
                            for sx in run_start..run_end {
                                let (l0, l1, l2) = m.barycentrics(sx as f32 + 0.5, py);
                                let n = normalize3(interp3(m.tri.normals, l0, l1, l2));
                                let base_albedo = interp3(m.tri.albedo, l0, l1, l2);
                                let color = match mode {
                                    RenderMode::LitPbr => {
                                        if let Some((l, kd, fd, kh, fh)) = lit_vecs {
                                            shade_lit_pbr_aces(
                                                n,
                                                base_albedo,
                                                m.tri.metallic,
                                                m.spec_pow,
                                                m.tri.emissive,
                                                l,
                                                kd,
                                                fd,
                                                kh,
                                                fh,
                                            )
                                        } else {
                                            let ndotl = dot3(n, sun).max(0.0);
                                            let ndoth = dot3(n, half_v).max(0.0);
                                            let spec = if ndoth > 0.0 {
                                                ndoth.powf(m.spec_pow) * spec_scale
                                            } else {
                                                0.0
                                            };
                                            let diff = diff_scale * ndotl;
                                            [
                                                base_albedo[0] * (ambient[0] + diff) + spec,
                                                base_albedo[1] * (ambient[1] + diff) + spec,
                                                base_albedo[2] * (ambient[2] + diff) + spec,
                                            ]
                                        }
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
                        fill_rgba8_span(out_span, sky_rgba, use_avx2);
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

#[inline]
fn for_each_unoccluded_tile(
    s: &TriSetup,
    bins_x: usize,
    bins_y: usize,
    opaque_tile_mask: Option<&OpaqueTileMask>,
    mut f: impl FnMut(usize),
) {
    let bx0 = (s.min_x as usize) / COARSE_TILE_SIZE;
    let by0 = (s.min_y as usize) / COARSE_TILE_SIZE;
    let bx1 = ((s.max_x as usize) / COARSE_TILE_SIZE).min(bins_x - 1);
    let by1 = ((s.max_y as usize) / COARSE_TILE_SIZE).min(bins_y - 1);
    for by in by0..=by1 {
        let row = by * bins_x;
        for bx in bx0..=bx1 {
            let idx = row + bx;
            if opaque_tile_mask.map_or(false, |m| is_tile_occluded(m, idx)) {
                continue;
            }
            f(idx);
        }
    }
}

#[inline]
fn clear_tile_run(
    vis_row: &mut [u32],
    depth_row: &mut [f32],
    width: usize,
    y0: usize,
    y1: usize,
    rs: usize,
    end_bx: usize,
) {
    let rx0 = rs * COARSE_TILE_SIZE;
    let rx1 = (end_bx * COARSE_TILE_SIZE).min(width);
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

/// Precomputed integer edge setup for a triangle (4-bit subpixel precision, `i64` math).
struct TriSetup {
    vis_id: u32,
    min_x: i32,
    min_y: i32,
    max_x: i32,
    max_y: i32,
    // Pixel-stepped edge coefficients with top-left fill bias baked into `c`
    // so every pixel center is inside iff `e0 >= 0 && e1 >= 0 && e2 >= 0` (`(e0 | e1 | e2) >= 0`).
    a0: i64,
    b0: i64,
    c0: i64,
    a1: i64,
    b1: i64,
    c1: i64,
    a2: i64,
    b2: i64,
    c2: i64,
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
            let x = sx(i);
            let y = sy(i);
            let z = sz(i);
            if !x.is_finite()
                || !y.is_finite()
                || !z.is_finite()
                || x.abs() > MAX_GUARD_COORD
                || y.abs() > MAX_GUARD_COORD
            {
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

        let mut area2: i128 = (x1 as i128 - x0 as i128) * (y2 as i128 - y0 as i128)
            - (y1 as i128 - y0 as i128) * (x2 as i128 - x0 as i128);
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
        i64::try_from(area2).ok()?;

        // Exact pixel-center bounding box:
        //   px * 16 + 8 >= min_x  <=>  px >= ceil((min_x - 8) / 16) = (min_x + 7) >> 4
        //   px * 16 + 8 <= max_x  <=>  px <= floor((max_x - 8) / 16) = (max_x - 8) >> 4
        let half = 1i64 << (SUBPIXEL_BITS - 1);
        let bb_min_x = (x0.min(x1).min(x2) + half - 1) >> SUBPIXEL_BITS;
        let bb_max_x = (x0.max(x1).max(x2) - half) >> SUBPIXEL_BITS;
        let bb_min_y = (y0.min(y1).min(y2) + half - 1) >> SUBPIXEL_BITS;
        let bb_max_y = (y0.max(y1).max(y2) - half) >> SUBPIXEL_BITS;

        if width == 0 || height == 0 {
            return None;
        }
        debug_assert!(width <= i32::MAX as usize && height <= i32::MAX as usize);
        let max_w = width as i64 - 1;
        let max_h = height as i64 - 1;
        if bb_min_x > max_w || bb_max_x < 0 || bb_min_y > max_h || bb_max_y < 0 {
            return None;
        }

        let min_x = bb_min_x.clamp(0, max_w) as i32;
        let min_y = bb_min_y.clamp(0, max_h) as i32;
        let max_x = bb_max_x.clamp(0, max_w) as i32;
        let max_y = bb_max_y.clamp(0, max_h) as i32;
        if min_x > max_x || min_y > max_y {
            return None;
        }

        // Edge (v1 -> v2), (v2 -> v0), (v0 -> v1) evaluated at pixel center (px * 16 + 8, py * 16 + 8)
        // with top-left fill-rule bias baked directly into `c` (computed in i128, checked into i64).
        let scale = 1i128 << SUBPIXEL_BITS;
        let half128 = half as i128;

        let make_edge = |ax: i64, ay: i64, bx: i64, by: i64| -> Option<(i64, i64, i64)> {
            let dx = bx as i128 - ax as i128;
            let dy = by as i128 - ay as i128;
            let a = i64::try_from(-dy * scale).ok()?;
            let b = i64::try_from(dx * scale).ok()?;
            let is_tl = (dy < 0) || (dy == 0 && dx > 0);
            let bias: i128 = if is_tl { 0 } else { -1 };
            let c128 = dx * (half128 - ay as i128) - dy * (half128 - ax as i128) + bias;
            let c = i64::try_from(c128).ok()?;
            a.checked_mul(4)?;
            Some((a, b, c))
        };

        let (a0, b0, c0) = make_edge(x1, y1, x2, y2)?;
        let (a1, b1, c1) = make_edge(x2, y2, x0, y0)?;
        let (a2, b2, c2) = make_edge(x0, y0, x1, y1)?;

        let corner_fits = |a: i64, b: i64, c: i64| -> bool {
            for px in [min_x as i64, max_x as i64] {
                for py in [min_y as i64, max_y as i64] {
                    let v = (a as i128) * (px as i128) + (b as i128) * (py as i128) + (c as i128);
                    if i64::try_from(v).is_err() {
                        return false;
                    }
                }
            }
            true
        };
        if !corner_fits(a0, b0, c0) || !corner_fits(a1, b1, c1) || !corner_fits(a2, b2, c2) {
            return None;
        }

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

    let e0_00 = setup.edge0_at(x_lo, y_lo);
    let e0_dx = setup.a0 * (x_hi - x_lo);
    let e0_dy = setup.b0 * (y_hi - y_lo);
    let e0_min = e0_00.min(e0_00 + e0_dx).min(e0_00 + e0_dy).min(e0_00 + e0_dx + e0_dy);
    if e0_min < 0 {
        return false;
    }

    let e1_00 = setup.edge1_at(x_lo, y_lo);
    let e1_dx = setup.a1 * (x_hi - x_lo);
    let e1_dy = setup.b1 * (y_hi - y_lo);
    let e1_min = e1_00.min(e1_00 + e1_dx).min(e1_00 + e1_dy).min(e1_00 + e1_dx + e1_dy);
    if e1_min < 0 {
        return false;
    }

    let e2_00 = setup.edge2_at(x_lo, y_lo);
    let e2_dx = setup.a2 * (x_hi - x_lo);
    let e2_dy = setup.b2 * (y_hi - y_lo);
    let e2_min = e2_00.min(e2_00 + e2_dx).min(e2_00 + e2_dy).min(e2_00 + e2_dx + e2_dy);
    e2_min >= 0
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

    for y in ty0..ty1 {
        let row_off = (y - tile_row_y0) * width;
        let dy_v = _mm256_sub_ps(_mm256_set1_ps(y as f32 + 0.5), p0y_v);
        let z_dy_v = _mm256_mul_ps(dz_dy_v, dy_v);
        let mut x = tx0;
        while x + 8 <= tx1 {
            // Compute dx directly per 8-px block to match scalar depth bit-for-bit.
            let dx_v = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(x as f32), x_offs_f), p0x_v);
            let z_v = _mm256_add_ps(_mm256_add_ps(z0_v, _mm256_mul_ps(dz_dx_v, dx_v)), z_dy_v);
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

    // Linear edge functions achieve their extrema at the 4 corners of the axis-aligned micro-tile.
    let e0_00 = setup.edge0_at(x_lo, y_lo);
    let e0_dx = setup.a0 * (x_hi - x_lo);
    let e0_dy = setup.b0 * (y_hi - y_lo);
    let e0_max = e0_00.max(e0_00 + e0_dx).max(e0_00 + e0_dy).max(e0_00 + e0_dx + e0_dy);
    if e0_max < 0 {
        return;
    }
    let e0_min = e0_00.min(e0_00 + e0_dx).min(e0_00 + e0_dy).min(e0_00 + e0_dx + e0_dy);

    let e1_00 = setup.edge1_at(x_lo, y_lo);
    let e1_dx = setup.a1 * (x_hi - x_lo);
    let e1_dy = setup.b1 * (y_hi - y_lo);
    let e1_max = e1_00.max(e1_00 + e1_dx).max(e1_00 + e1_dy).max(e1_00 + e1_dx + e1_dy);
    if e1_max < 0 {
        return;
    }
    let e1_min = e1_00.min(e1_00 + e1_dx).min(e1_00 + e1_dy).min(e1_00 + e1_dx + e1_dy);

    let e2_00 = setup.edge2_at(x_lo, y_lo);
    let e2_dx = setup.a2 * (x_hi - x_lo);
    let e2_dy = setup.b2 * (y_hi - y_lo);
    let e2_max = e2_00.max(e2_00 + e2_dx).max(e2_00 + e2_dy).max(e2_00 + e2_dx + e2_dy);
    if e2_max < 0 {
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

    // Trivial-accept fast path: every pixel in this micro-tile satisfies all 3 biased edges >= 0.
    if e0_min >= 0 && e1_min >= 0 && e2_min >= 0 {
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

    // Partial/edge micro-tile: step 64-bit biased edges incrementally across rows.
    // Every pixel is inside iff `(e0 | e1 | e2) >= 0` (sign bit 0).
    let step4_0 = _mm256_set1_epi64x(setup.a0 * 4);
    let step4_1 = _mm256_set1_epi64x(setup.a1 * 4);
    let step4_2 = _mm256_set1_epi64x(setup.a2 * 4);
    let b0_v = _mm256_set1_epi64x(setup.b0);
    let b1_v = _mm256_set1_epi64x(setup.b1);
    let b2_v = _mm256_set1_epi64x(setup.b2);

    debug_assert!(setup.a0.checked_mul(3).is_some());
    debug_assert!(setup.a1.checked_mul(3).is_some());
    debug_assert!(setup.a2.checked_mul(3).is_some());
    let mut e0_start = _mm256_add_epi64(
        _mm256_set1_epi64x(e0_00),
        _mm256_setr_epi64x(0, setup.a0, setup.a0 * 2, setup.a0 * 3),
    );
    let mut e1_start = _mm256_add_epi64(
        _mm256_set1_epi64x(e1_00),
        _mm256_setr_epi64x(0, setup.a1, setup.a1 * 2, setup.a1 * 3),
    );
    let mut e2_start = _mm256_add_epi64(
        _mm256_set1_epi64x(e2_00),
        _mm256_setr_epi64x(0, setup.a2, setup.a2 * 2, setup.a2 * 3),
    );
    let valid_mask = if valid_count < 8 {
        (1u32 << valid_count) - 1
    } else {
        0xFF
    };

    for y in my0..my1 {
        let or_lo = _mm256_or_si256(_mm256_or_si256(e0_start, e1_start), e2_start);
        let lo_bits = (!_mm256_movemask_pd(_mm256_castsi256_pd(or_lo))) & 0xF;

        let e0_hi = _mm256_add_epi64(e0_start, step4_0);
        let e1_hi = _mm256_add_epi64(e1_start, step4_1);
        let e2_hi = _mm256_add_epi64(e2_start, step4_2);
        let or_hi = _mm256_or_si256(_mm256_or_si256(e0_hi, e1_hi), e2_hi);
        let hi_bits = (!_mm256_movemask_pd(_mm256_castsi256_pd(or_hi))) & 0xF;

        let mut cov_mask = ((lo_bits | (hi_bits << 4)) as u32) & valid_mask;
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

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// Local fallback uses +Z (camera-facing) rather than `plinth_core::normalize3`'s +Y fallback.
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
    fn test_rotated_quad_360_watertight_no_cracks_or_double_writes() {
        let w = 128usize;
        let h = 128usize;
        let centers: [(f32, f32); 4] = [
            (64.0, 64.0),
            (64.2, 64.2),
            (64.5, 64.5),
            (64.73, 64.19),
        ];
        let half_side = 24.0f32;
        let mut fb0 = VisFramebuffer::new_vis_only(w, h);
        let mut fb1 = VisFramebuffer::new_vis_only(w, h);
        let mut fb_avx2 = VisFramebuffer::new_vis_only(w, h);
        let mut fb_scalar = VisFramebuffer::new_vis_only(w, h);

        let quant = |v: f32| (v * SUBPIXEL_SCALE).round() as i128;
        let edge_val = |a: (i128, i128), b: (i128, i128), px: i128, py: i128| -> i128 {
            (b.0 - a.0) * (py - a.1) - (b.1 - a.1) * (px - a.0)
        };
        let make_tri = |draw_id: u32, tri_id: u32, a: (f32, f32), b: (f32, f32), c: (f32, f32)| {
            VisTri::from_screen(
                draw_id,
                tri_id,
                [
                    [a.0, a.1, 0.5, 1.0],
                    [b.0, b.1, 0.5, 1.0],
                    [c.0, c.1, 0.5, 1.0],
                ],
                [[0.0, 0.0, 1.0]; 3],
                [[0.8, 0.5, 0.3]; 3],
                0.0,
                0.5,
            )
        };

        let mut total_interior_checked = 0usize;
        for &(cx, cy) in &centers {
            for deg in 0..360 {
                let rad = (deg as f32).to_radians();
                let (s, c) = rad.sin_cos();
                let rot = |lx: f32, ly: f32| (cx + lx * c - ly * s, cy + lx * s + ly * c);
                // CW order in Y-down screen space so signed area > 0.
                let p0 = rot(-half_side, -half_side);
                let p1 = rot(half_side, -half_side);
                let p2 = rot(half_side, half_side);
                let p3 = rot(-half_side, half_side);
                let q = [
                    (quant(p0.0), quant(p0.1)),
                    (quant(p1.0), quant(p1.1)),
                    (quant(p2.0), quant(p2.1)),
                    (quant(p3.0), quant(p3.1)),
                ];

                for flip_second in [false, true] {
                    let t0 = make_tri(0, 0, p0, p1, p2);
                    let t1 = if flip_second {
                        make_tri(1, 1, p0, p3, p2)
                    } else {
                        make_tri(1, 1, p0, p2, p3)
                    };

                    fb0.clear_vis_depth();
                    fb1.clear_vis_depth();
                    fb_avx2.clear_vis_depth();
                    fb_scalar.clear_vis_depth();
                    fb0.rasterize_visbuffer(&[t0]);
                    fb1.rasterize_visbuffer(&[t1]);
                    fb_avx2.rasterize_visbuffer(&[t0, t1]);
                    fb_scalar.rasterize_visbuffer_scalar(&[t0, t1]);

                    let bx0 = (q.iter().map(|v| v.0).min().unwrap() >> SUBPIXEL_BITS).max(0) as usize;
                    let bx1 = ((q.iter().map(|v| v.0).max().unwrap() >> SUBPIXEL_BITS) + 1).min(w as i128) as usize;
                    let by0 = (q.iter().map(|v| v.1).min().unwrap() >> SUBPIXEL_BITS).max(0) as usize;
                    let by1 = ((q.iter().map(|v| v.1).max().unwrap() >> SUBPIXEL_BITS) + 1).min(h as i128) as usize;

                    for y in by0..by1 {
                        let py = (y as i128) * 16 + 8;
                        let row = y * w;
                        for x in bx0..bx1 {
                            let idx = row + x;
                            let v0 = if fb0.tile_gen[(y / 64) * fb0.bins_x + (x / 64)] == fb0.frame_gen {
                                fb0.vis_id[idx]
                            } else {
                                0
                            };
                            let v1 = if fb1.tile_gen[(y / 64) * fb1.bins_x + (x / 64)] == fb1.frame_gen {
                                fb1.vis_id[idx]
                            } else {
                                0
                            };
                            let va = if fb_avx2.tile_gen[(y / 64) * fb_avx2.bins_x + (x / 64)] == fb_avx2.frame_gen {
                                fb_avx2.vis_id[idx]
                            } else {
                                0
                            };
                            let vs = if fb_scalar.tile_gen[(y / 64) * fb_scalar.bins_x + (x / 64)] == fb_scalar.frame_gen {
                                fb_scalar.vis_id[idx]
                            } else {
                                0
                            };
                            let da = if fb_avx2.tile_gen[(y / 64) * fb_avx2.bins_x + (x / 64)] == fb_avx2.frame_gen {
                                fb_avx2.depth[idx]
                            } else {
                                0.0
                            };
                            let ds = if fb_scalar.tile_gen[(y / 64) * fb_scalar.bins_x + (x / 64)] == fb_scalar.frame_gen {
                                fb_scalar.depth[idx]
                            } else {
                                0.0
                            };

                            assert_eq!(va, vs, "vis_id parity mismatch at ({x},{y}) c=({cx},{cy}) deg={deg} flip={flip_second}");
                            assert_eq!(da.to_bits(), ds.to_bits(), "depth parity mismatch at ({x},{y}) c=({cx},{cy}) deg={deg} flip={flip_second}");
                            assert!(
                                !(v0 != 0 && v1 != 0),
                                "shared-diagonal double-write at ({x},{y}) c=({cx},{cy}) deg={deg} flip={flip_second}"
                            );

                            let px = (x as i128) * 16 + 8;
                            let inside_strict = edge_val(q[0], q[1], px, py) > 0
                                && edge_val(q[1], q[2], px, py) > 0
                                && edge_val(q[2], q[3], px, py) > 0
                                && edge_val(q[3], q[0], px, py) > 0;
                            if inside_strict {
                                total_interior_checked += 1;
                                assert_ne!(
                                    va, 0,
                                    "interior crack at ({x},{y}) c=({cx},{cy}) deg={deg} flip={flip_second}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(total_interior_checked > 1_000_000);
    }

    #[test]
    fn test_4k_guardband_edge_no_overflow() {
        let w = 3840usize;
        let h = 2160usize;
        let quad = |x0: f32, y0: f32, x1: f32, y1: f32| {
            [
                VisTri::from_screen(
                    0,
                    0,
                    [[x0, y0, 0.4, 1.0], [x1, y0, 0.4, 1.0], [x1, y1, 0.4, 1.0]],
                    [[0.0, 0.0, 1.0]; 3],
                    [[0.5, 0.6, 0.7]; 3],
                    0.0,
                    0.5,
                ),
                VisTri::from_screen(
                    1,
                    1,
                    [[x0, y0, 0.4, 1.0], [x1, y1, 0.4, 1.0], [x0, y1, 0.4, 1.0]],
                    [[0.0, 0.0, 1.0]; 3],
                    [[0.5, 0.7, 0.6]; 3],
                    0.0,
                    0.5,
                ),
            ]
        };

        // 1. Full-screen 4K diagonal quad: 0 cracks, 0 double-writes, scalar == AVX2.
        let fs = quad(0.0, 0.0, w as f32, h as f32);
        let mut fb_avx = VisFramebuffer::new_vis_only(w, h);
        let mut fb_sca = VisFramebuffer::new_vis_only(w, h);
        fb_avx.rasterize_visbuffer(&fs);
        fb_sca.rasterize_visbuffer_scalar(&fs);
        assert!(fb_avx.vis_id.iter().all(|&v| v != 0), "4K diagonal quad had a crack");
        assert_eq!(fb_avx.vis_id, fb_sca.vis_id);
        assert_eq!(fb_avx.depth, fb_sca.depth);

        // 2. Huge offscreen guard-band ground quad (|e| ~= 25.6e9 ~= 11.9x i32::MAX).
        let gb = quad(-8000.3, -4000.2, 12000.7, 6000.9);
        fb_avx.clear_vis_depth();
        fb_sca.clear_vis_depth();
        fb_avx.rasterize_visbuffer(&gb);
        fb_sca.rasterize_visbuffer_scalar(&gb);
        assert!(fb_avx.vis_id.iter().all(|&v| v != 0), "guard-band quad had a crack");
        assert_eq!(fb_avx.vis_id, fb_sca.vis_id);
        assert_eq!(fb_avx.depth, fb_sca.depth);

        // 3. Adversarial offscreen +/-3e9 and non-finite triangles: 0 coverage, 0 panic.
        let bad = [
            VisTri::from_screen(
                2,
                0,
                [
                    [3.0e9, 10.0, 0.5, 1.0],
                    [3.0e9 + 100.0, 10.0, 0.5, 1.0],
                    [3.0e9, 110.0, 0.5, 1.0],
                ],
                [[0.0, 0.0, 1.0]; 3],
                [[1.0, 0.0, 0.0]; 3],
                0.0,
                0.5,
            ),
            VisTri::from_screen(
                2,
                1,
                [
                    [-3.0e9, -3.0e9, 0.5, 1.0],
                    [-3.0e9 + 50.0, -3.0e9, 0.5, 1.0],
                    [-3.0e9, -3.0e9 + 50.0, 0.5, 1.0],
                ],
                [[0.0, 0.0, 1.0]; 3],
                [[1.0, 0.0, 0.0]; 3],
                0.0,
                0.5,
            ),
            VisTri::from_screen(
                2,
                2,
                [
                    [f32::NAN, 0.0, 0.5, 1.0],
                    [100.0, 0.0, 0.5, 1.0],
                    [0.0, 100.0, 0.5, 1.0],
                ],
                [[0.0, 0.0, 1.0]; 3],
                [[1.0, 0.0, 0.0]; 3],
                0.0,
                0.5,
            ),
            VisTri::from_screen(
                2,
                3,
                [
                    [10_000_000.0, 10_000_000.0, 0.5, 1.0],
                    [10_000_100.0, 10_000_000.0, 0.5, 1.0],
                    [10_000_000.0, 10_000_100.0, 0.5, 1.0],
                ],
                [[0.0, 0.0, 1.0]; 3],
                [[1.0, 0.0, 0.0]; 3],
                0.0,
                0.5,
            ),
        ];
        for t in &bad {
            assert!(TriSetup::from_tri(t, w, h).is_none());
        }
        fb_avx.clear_vis_depth();
        fb_avx.rasterize_visbuffer(&bad);
        assert!(fb_avx.tile_gen.iter().all(|&g| g != fb_avx.frame_gen));

        // 4. Near-plane clipped shared edge: bit-identical clipped vertex + watertight rasterization.
        let v0 = [-0.6f32, -0.5, 0.8, 1.3];
        let v1 = [0.35f32, -0.4, 0.7, 1.1];
        let v2 = [0.35f32, 0.8, 0.5, -0.4];
        let v3 = [-0.5f32, 0.25, 0.6, 0.9];
        let c0 = clip_and_project_tri(
            0,
            0,
            [v0, v1, v2],
            [[0.0, 0.0, 1.0]; 3],
            [[0.8, 0.2, 0.2]; 3],
            0.0,
            0.5,
            256,
            256,
            0.5,
        );
        let c1 = clip_and_project_tri(
            1,
            10,
            [v0, v2, v3],
            [[0.0, 0.0, 1.0]; 3],
            [[0.2, 0.8, 0.3]; 3],
            0.0,
            0.5,
            256,
            256,
            0.5,
        );
        assert_eq!(c0.len(), 2);
        assert_eq!(c1.len(), 2);
        let shared_bits = |tris: &[VisTri]| -> Vec<[u32; 4]> {
            tris.iter()
                .flat_map(|t| t.pos.iter().map(|p| p.map(f32::to_bits)))
                .collect()
        };
        let b0 = shared_bits(&c0);
        let b1 = shared_bits(&c1);
        let matches = b0.iter().filter(|v| b1.contains(v)).count();
        assert!(matches >= 2, "expected bit-identical shared clipped edge vertices, got {matches}");

        let mut f0 = VisFramebuffer::new_vis_only(256, 256);
        let mut f1 = VisFramebuffer::new_vis_only(256, 256);
        f0.rasterize_visbuffer(&c0);
        f1.rasterize_visbuffer(&c1);
        for y in 0..256 {
            for x in 0..256 {
                let idx = y * 256 + x;
                let t = (y / 64) * f0.bins_x + (x / 64);
                let a = if f0.tile_gen[t] == f0.frame_gen { f0.vis_id[idx] } else { 0 };
                let b = if f1.tile_gen[t] == f1.frame_gen { f1.vis_id[idx] } else { 0 };
                assert!(!(a != 0 && b != 0), "near-plane shared edge double-write at ({x},{y})");
            }
        }
        // Assert no cracks along the interior of the shared clipped edge segment.
        let mut f_all = VisFramebuffer::new_vis_only(256, 256);
        let mut both = c0.clone();
        both.extend(c1);
        f_all.rasterize_visbuffer(&both);
        let p_start = c0[0].pos[0];
        let p_end = c0
            .iter()
            .flat_map(|t| t.pos)
            .find(|p| p[0] != p_start[0] && b1.contains(&p.map(f32::to_bits)))
            .unwrap();
        assert!(
            p_start[0] > 1.0 && p_start[0] < 255.0 && p_start[1] > 1.0 && p_start[1] < 255.0,
            "p_start out of viewport: {p_start:?}"
        );
        assert!(
            p_end[0] > 1.0 && p_end[0] < 255.0 && p_end[1] > 1.0 && p_end[1] < 255.0,
            "p_end out of viewport: {p_end:?}"
        );
        for s in 1..64 {
            let t = s as f32 / 64.0;
            let px = (p_start[0] + (p_end[0] - p_start[0]) * t).floor() as usize;
            let py = (p_start[1] + (p_end[1] - p_start[1]) * t).floor() as usize;
            assert!(px < 256 && py < 256);
            let idx = py * 256 + px;
            let tile = (py / 64) * f_all.bins_x + (px / 64);
            assert!(
                f_all.tile_gen[tile] == f_all.frame_gen && f_all.vis_id[idx] != 0,
                "crack along clipped shared edge near ({px},{py})"
            );
        }
    }

    #[test]
    fn visfb_rejects_over_8gib() {
        let res = std::panic::catch_unwind(|| VisFramebuffer::new(32_768, 32_768));
        assert!(res.is_err(), "32768x32768 (~11 GiB) must be rejected before allocation");
    }

    #[test]
    fn find_meta_multi_draw_id_o1_resolves_all_parts() {
        let mut fb = VisFramebuffer::new(64, 64);
        let mut tris = Vec::new();
        for draw_id in 0u32..4 {
            let x0 = (draw_id as f32) * 14.0 + 2.0;
            tris.push(VisTri {
                draw_id,
                tri_id: 0,
                pos: [
                    [x0, 10.0, 0.5, 1.0],
                    [x0 + 12.0, 10.0, 0.5, 1.0],
                    [x0 + 6.0, 50.0, 0.5, 1.0],
                ],
                normals: [[0.0, 0.0, 1.0]; 3],
                albedo: [[0.2 + draw_id as f32 * 0.2, 0.5, 0.8]; 3],
                roughness: 0.5,
                metallic: 0.0,
                emissive: [0.0; 3],
            });
        }
        fb.rasterize_visbuffer(&tris);
        fb.resolve_visbuffer(&tris, RenderMode::LitPbr, [0.4, 0.8, 0.4], [0.1, 0.2, 0.4], [0.5, 0.6, 0.7]);
        let lit_pixels = fb.rgb().chunks_exact(3).filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0).count();
        assert!(lit_pixels > 400, "expected all 4 multi-draw_id parts to resolve, got {lit_pixels}");
    }

    #[test]
    fn test_project_to_screen_identity_vp() {
        let cam = CameraProj {
            vp: [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
            near_w: 0.1,
            focal_px: 100.0,
        };
        let sp = cam.project_to_screen([0.0, 0.0, 0.5], 200, 100);
        assert!(sp.visible);
        assert!((sp.x - 100.0).abs() < 1e-4);
        assert!((sp.y - 50.0).abs() < 1e-4);
        assert!((sp.z_rev - 0.5).abs() < 1e-4);
        assert!((sp.view_z - 1.0).abs() < 1e-4);

        let behind = cam.project_to_screen([0.0, 0.0, 2.0], 200, 100);
        assert!(!behind.visible);
    }

    #[test]
    fn test_render_scene_rgba8_lit_emissive_and_aces() {
        let w = 64;
        let h = 64;
        let lighting = SceneLighting::deep_navy_lab();
        let tri = VisTri::from_screen(
            0,
            0,
            [
                [10.0, 10.0, 0.5, 1.0],
                [54.0, 10.0, 0.5, 1.0],
                [32.0, 54.0, 0.5, 1.0],
            ],
            [[0.0, 0.0, 1.0]; 3],
            [[0.2, 0.3, 0.4]; 3],
            0.2,
            0.3,
        );
        let tri_em = tri.with_emissive([0.0, 0.8, 1.2]);

        let mut fb = VisFramebuffer::new_vis_only(w, h);
        let mut out_base = vec![0u8; w * h * 4];
        let mut out_em = vec![0u8; w * h * 4];
        fb.render_scene_rgba8_lit(&[tri], RenderMode::LitPbr, &lighting, [0.02, 0.04, 0.1], [0.04, 0.07, 0.14], &mut out_base);
        fb.render_scene_rgba8_lit(&[tri_em], RenderMode::LitPbr, &lighting, [0.02, 0.04, 0.1], [0.04, 0.07, 0.14], &mut out_em);

        let idx = (25 * w + 32) * 4;
        assert!(out_em[idx + 2] > out_base[idx + 2], "emissive triangle must be brighter in blue channel");
        assert!(aces_tonemap(10.0) <= 1.0 && aces_tonemap(0.0) == 0.0);
    }

    #[test]
    fn test_render_forward_rgba8_depth_tests_particles() {
        let w = 64;
        let h = 64;
        let cam = CameraProj {
            vp: [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
            near_w: 0.1,
            focal_px: 8.0,
        };
        // Opaque occluder quad at Reversed-Z = 0.6 covering center pixel (32, 32)
        let occ = VisTri::from_screen(
            0,
            0,
            [
                [10.0, 10.0, 0.6, 1.0],
                [54.0, 10.0, 0.6, 1.0],
                [54.0, 54.0, 0.6, 1.0],
            ],
            [[0.0, 0.0, 1.0]; 3],
            [[0.1, 0.1, 0.1]; 3],
            0.0,
            0.8,
        );
        let occ2 = VisTri::from_screen(
            0,
            1,
            [
                [10.0, 10.0, 0.6, 1.0],
                [54.0, 54.0, 0.6, 1.0],
                [10.0, 54.0, 0.6, 1.0],
            ],
            [[0.0, 0.0, 1.0]; 3],
            [[0.1, 0.1, 0.1]; 3],
            0.0,
            0.8,
        );
        let mut fb = VisFramebuffer::new_vis_only(w, h);
        let mut base = vec![0u8; w * h * 4];
        let lighting = SceneLighting::deep_navy_lab();
        fb.render_scene_rgba8_lit(&[occ, occ2], RenderMode::LitPbr, &lighting, [0.0; 3], [0.0; 3], &mut base);
        let before = base.clone();

        // Occluded particle (z_rev = 0.3 < 0.6) -> must NOT alter center pixel
        let hidden = BillboardParticle {
            pos: [0.0, 0.0, 0.3],
            radius: 0.5,
            rgba: [1.0, 0.2, 0.2, 1.0],
            glow: 0.5,
        };
        fb.render_forward_rgba8(&[], &[hidden], &cam, &mut base);
        let center_idx = (32 * w + 32) * 4;
        assert_eq!(&base[center_idx..center_idx + 4], &before[center_idx..center_idx + 4]);

        // Visible particle (z_rev = 0.8 > 0.6) -> MUST brighten center pixel
        let visible = BillboardParticle {
            pos: [0.0, 0.0, 0.8],
            radius: 0.5,
            rgba: [0.2, 1.0, 0.4, 1.0],
            glow: 0.8,
        };
        fb.render_forward_rgba8(&[], &[visible], &cam, &mut base);
        assert!(base[center_idx + 1] > before[center_idx + 1]);
    }
}
