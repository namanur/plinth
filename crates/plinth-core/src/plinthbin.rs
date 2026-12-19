//! Spec 09: Zero-Copy `.plinthbin` Container + Normal-Cone Meshlets + 64 B Analytic SDF Primitives.
//!
//! Pure Rust (edition 2021), `std` only, zero external crates.

use std::mem::{align_of, size_of};
use std::slice;

/// File magic for `.plinthbin` v1 containers.
pub const PLINTHBIN_MAGIC: [u8; 8] = *b"PLINTH01";
/// Current format version.
pub const PLINTHBIN_VERSION: u32 = 1;
/// Section alignment requirement (cache-line / SIMD aligned).
pub const PLINTHBIN_ALIGN: usize = 64;

/// Maximum unique vertices per meshlet.
pub const MAX_MESHLET_VERTS: usize = 128;
/// Maximum triangles per meshlet.
pub const MAX_MESHLET_TRIS: usize = 256;

/// Analytic SDF primitive kind constants.
pub const SDF_BOX: u32 = 0;
pub const SDF_ROUNDED_BOX: u32 = 1;
pub const SDF_CYLINDER: u32 = 2;
pub const SDF_CAPSULE: u32 = 3;
pub const SDF_ARCH: u32 = 4;

/// 64-byte aligned header for `.plinthbin` files.
#[repr(C, align(64))]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PlinthBinHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub meshlet_off: u64,
    pub meshlet_count: u32,
    pub sdf_prim_off: u64,
    pub sdf_prim_count: u32,
    pub vertex_off: u64,
    pub vertex_count: u32,
    pub index_off: u64,
    pub index_count: u32,
    pub checksum: u64,
}

const _: () = assert!(align_of::<PlinthBinHeader>() == 64);
const _: () = assert!(size_of::<PlinthBinHeader>() == 128);

/// 64-byte normal-cone meshlet descriptor for GPU/CPU cluster culling.
#[repr(C, align(64))]
#[derive(Debug, Copy, Clone)]
pub struct Meshlet {
    pub center: [f32; 3],
    pub radius: f32,
    pub cone_apex: [f32; 3],
    pub cone_axis: [i8; 3],
    /// Quantized `sin(cone_half_angle) * 127`. `127` disables cone culling (spread >= 180°).
    pub cone_cutoff: i8,
    pub vertex_offset: u32,
    pub tri_offset: u32,
    pub vertex_count: u8,
    pub tri_count: u8,
    pub _pad: [u8; 22],
}

const _: () = assert!(size_of::<Meshlet>() == 64);
const _: () = assert!(align_of::<Meshlet>() == 64);

/// 64-byte analytic SDF primitive with 3x4 inverse affine transform and 2 shape parameters.
#[repr(C, align(64))]
#[derive(Debug, Copy, Clone)]
pub struct AnalyticSdfPrim {
    /// One of `SDF_BOX`, `SDF_ROUNDED_BOX`, `SDF_CYLINDER`, `SDF_CAPSULE`, `SDF_ARCH`.
    pub kind: u32,
    pub material_id: u32,
    /// Row-major 3x4 inverse transform mapping world space -> primitive local space.
    pub inv_transform: [f32; 12],
    /// Shape parameters:
    /// - `SDF_BOX`: `[half_xz, half_y]`
    /// - `SDF_ROUNDED_BOX`: `[half_extent, corner_radius]`
    /// - `SDF_CYLINDER`: `[radius, half_height]`
    /// - `SDF_CAPSULE`: `[radius, half_height]`
    /// - `SDF_ARCH`: `[outer_radius, half_depth]` (opening inner radius = `0.6 * outer_radius`)
    pub params: [f32; 2],
}

const _: () = assert!(size_of::<AnalyticSdfPrim>() == 64);
const _: () = assert!(align_of::<AnalyticSdfPrim>() == 64);

impl AnalyticSdfPrim {
    /// Identity 3x4 inverse transform helper.
    #[inline]
    pub const fn identity_inv_transform() -> [f32; 12] {
        [
            1.0, 0.0, 0.0, 0.0, // row 0
            0.0, 1.0, 0.0, 0.0, // row 1
            0.0, 0.0, 1.0, 0.0, // row 2
        ]
    }

    /// Evaluates the exact signed distance at world-space point `p`.
    #[inline]
    pub fn eval_sdf(&self, p: [f32; 3]) -> f32 {
        let m = &self.inv_transform;
        let q = [
            m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
            m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
            m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
        ];
        let a = self.params[0].max(0.0);
        let b = self.params[1].max(0.0);

        match self.kind {
            SDF_BOX => sdf_box(q, [a, b, a]),
            SDF_ROUNDED_BOX => {
                let r = b.min(a);
                let inner = (a - r).max(0.0);
                sdf_box(q, [inner, inner, inner]) - r
            }
            SDF_CYLINDER => {
                let d_xz = (q[0] * q[0] + q[2] * q[2]).sqrt() - a;
                let d_y = q[1].abs() - b;
                let out_x = d_xz.max(0.0);
                let out_y = d_y.max(0.0);
                d_xz.max(d_y).min(0.0) + (out_x * out_x + out_y * out_y).sqrt()
            }
            SDF_CAPSULE => {
                let cy = q[1].clamp(-b, b);
                let dx = q[0];
                let dy = q[1] - cy;
                let dz = q[2];
                (dx * dx + dy * dy + dz * dz).sqrt() - a
            }
            SDF_ARCH => {
                // Semicircular barrel arch in XY plane (y >= 0), extruded along Z by ±b.
                let outer_r = a;
                let inner_r = 0.6 * outer_r;
                let mid_r = 0.5 * (outer_r + inner_r);
                let half_thick = 0.5 * (outer_r - inner_r);

                let px = q[0].abs();
                let py = q[1];
                let radial_d = if py >= 0.0 {
                    let r = (px * px + py * py).sqrt();
                    (r - mid_r).abs() - half_thick
                } else {
                    // Distance to the flat bottom feet of the arch at y = 0, x in [inner_r, outer_r]
                    let dx = (px - mid_r).abs() - half_thick;
                    let dy = -py;
                    let ox = dx.max(0.0);
                    let oy = dy.max(0.0);
                    dx.max(dy).min(0.0) + (ox * ox + oy * oy).sqrt()
                };
                let dz = q[2].abs() - b;
                let ox = radial_d.max(0.0);
                let oz = dz.max(0.0);
                radial_d.max(dz).min(0.0) + (ox * ox + oz * oz).sqrt()
            }
            _ => f32::INFINITY,
        }
    }
}

#[inline]
fn sdf_box(p: [f32; 3], half: [f32; 3]) -> f32 {
    let qx = p[0].abs() - half[0];
    let qy = p[1].abs() - half[1];
    let qz = p[2].abs() - half[2];
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    let oz = qz.max(0.0);
    let outside = (ox * ox + oy * oy + oz * oz).sqrt();
    let inside = qx.max(qy.max(qz)).min(0.0);
    outside + inside
}

/// Packed vertex position + normal for zero-copy `.plinthbin` storage.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct PackedVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
}

const _: () = assert!(size_of::<PackedVertex>() == 24);
const _: () = assert!(align_of::<PackedVertex>() == 4);

/// Builds cache-friendly meshlets (`<=128` verts, `<=256` tris each) with bounding spheres
/// and conservative normal cones.
///
/// When a meshlet's face normal spread is `>= 180°` (or degenerate), `cone_cutoff` is set to `127`
/// so backface cone culling safely keeps it visible.
pub fn build_meshlets(
    vertices: &[PackedVertex],
    indices: &[u32],
) -> (Vec<Meshlet>, Vec<PackedVertex>, Vec<u32>) {
    let tri_total = indices.len() / 3;
    let mut meshlets = Vec::new();
    let mut out_verts = Vec::new();
    let mut out_indices = Vec::new();

    if tri_total == 0 || vertices.is_empty() {
        return (meshlets, out_verts, out_indices);
    }

    let mut cur_verts: Vec<u32> = Vec::with_capacity(MAX_MESHLET_VERTS);
    let mut cur_local_tris: Vec<u32> = Vec::with_capacity(MAX_MESHLET_TRIS * 3);
    let mut cur_map: std::collections::HashMap<u32, u32> =
        std::collections::HashMap::with_capacity(MAX_MESHLET_VERTS);

    let flush = |meshlets: &mut Vec<Meshlet>,
                 out_verts: &mut Vec<PackedVertex>,
                 out_indices: &mut Vec<u32>,
                 cur_verts: &mut Vec<u32>,
                 cur_local_tris: &mut Vec<u32>,
                 cur_map: &mut std::collections::HashMap<u32, u32>| {
        if cur_local_tris.is_empty() {
            return;
        }
        let v_off = out_verts.len() as u32;
        let t_off = out_indices.len() as u32;
        let v_cnt = cur_verts.len() as u8;
        let t_cnt = (cur_local_tris.len() / 3) as u8;

        for &gv in cur_verts.iter() {
            out_verts.push(vertices[gv as usize]);
        }
        for &li in cur_local_tris.iter() {
            out_indices.push(v_off + li);
        }

        // Bounding sphere (centroid + max distance)
        let mut center = [0.0f32; 3];
        let n_v = cur_verts.len() as f32;
        for &gv in cur_verts.iter() {
            let p = vertices[gv as usize].pos;
            center[0] += p[0];
            center[1] += p[1];
            center[2] += p[2];
        }
        center[0] /= n_v;
        center[1] /= n_v;
        center[2] /= n_v;

        let mut radius = 0.0f32;
        for &gv in cur_verts.iter() {
            let p = vertices[gv as usize].pos;
            let d = dist3(p, center);
            if d > radius {
                radius = d;
            }
        }

        // Normal cone from triangle face normals
        let mut face_normals: Vec<[f32; 3]> = Vec::with_capacity(t_cnt as usize);
        let mut avg_n = [0.0f32; 3];
        for tri in cur_local_tris.chunks_exact(3) {
            let p0 = out_verts[(v_off + tri[0]) as usize].pos;
            let p1 = out_verts[(v_off + tri[1]) as usize].pos;
            let p2 = out_verts[(v_off + tri[2]) as usize].pos;
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cr = cross3(e1, e2);
            let len = dot3(cr, cr).sqrt();
            if len > 1e-12 {
                let fn_ = [cr[0] / len, cr[1] / len, cr[2] / len];
                avg_n[0] += fn_[0];
                avg_n[1] += fn_[1];
                avg_n[2] += fn_[2];
                face_normals.push(fn_);
            }
        }

        let avg_len = dot3(avg_n, avg_n).sqrt();
        let (cone_axis, cone_cutoff) = if face_normals.is_empty() || avg_len < 1e-6 {
            ([0i8, 0, 127], 127i8)
        } else {
            let axis = [avg_n[0] / avg_len, avg_n[1] / avg_len, avg_n[2] / avg_len];
            let mut min_dot = 1.0f32;
            for fn_ in &face_normals {
                let d = dot3(*fn_, axis);
                if d < min_dot {
                    min_dot = d;
                }
            }
            if min_dot <= 0.0 {
                // Normal spread >= 180 degrees -> disable cone culling conservatively.
                (quantize_axis(axis), 127i8)
            } else {
                let sin_half = (1.0 - min_dot * min_dot).max(0.0).sqrt();
                let cutoff = (sin_half * 127.0).ceil().clamp(0.0, 127.0) as i8;
                (quantize_axis(axis), cutoff)
            }
        };

        // Conservative apex = center (safe for tight clusters; or shifted back along axis if desired)
        let cone_apex = center;

        meshlets.push(Meshlet {
            center,
            radius,
            cone_apex,
            cone_axis,
            cone_cutoff,
            vertex_offset: v_off,
            tri_offset: t_off,
            vertex_count: v_cnt,
            tri_count: t_cnt,
            _pad: [0u8; 22],
        });

        cur_verts.clear();
        cur_local_tris.clear();
        cur_map.clear();
    };

    for t in 0..tri_total {
        let i0 = indices[t * 3];
        let i1 = indices[t * 3 + 1];
        let i2 = indices[t * 3 + 2];
        if i0 as usize >= vertices.len()
            || i1 as usize >= vertices.len()
            || i2 as usize >= vertices.len()
        {
            continue;
        }

        let mut needed = 0usize;
        for &idx in &[i0, i1, i2] {
            if !cur_map.contains_key(&idx) {
                needed += 1;
            }
        }
        // Account for duplicate indices within the same triangle
        if i0 == i1 && !cur_map.contains_key(&i0) {
            needed -= 1;
        }
        if i1 == i2 && !cur_map.contains_key(&i1) {
            needed -= 1;
        }
        if i0 == i2 && i0 != i1 && !cur_map.contains_key(&i0) {
            needed -= 1;
        }

        if cur_local_tris.len() / 3 >= MAX_MESHLET_TRIS
            || cur_verts.len() + needed > MAX_MESHLET_VERTS
        {
            flush(
                &mut meshlets,
                &mut out_verts,
                &mut out_indices,
                &mut cur_verts,
                &mut cur_local_tris,
                &mut cur_map,
            );
        }

        for &idx in &[i0, i1, i2] {
            let local = match cur_map.get(&idx) {
                Some(&l) => l,
                None => {
                    let l = cur_verts.len() as u32;
                    cur_verts.push(idx);
                    cur_map.insert(idx, l);
                    l
                }
            };
            cur_local_tris.push(local);
        }
    }

    flush(
        &mut meshlets,
        &mut out_verts,
        &mut out_indices,
        &mut cur_verts,
        &mut cur_local_tris,
        &mut cur_map,
    );

    (meshlets, out_verts, out_indices)
}

/// Returns `true` if the meshlet is potentially visible, `false` if frustum- or cone-culled.
#[inline]
pub fn cull_meshlet(m: &Meshlet, cam_pos: [f32; 3], frustum_planes: &[[f32; 4]; 6]) -> bool {
    // 1. Frustum sphere test (planes pointing inward: n·p + d >= 0 is inside)
    for plane in frustum_planes {
        let dist = plane[0] * m.center[0] + plane[1] * m.center[1] + plane[2] * m.center[2] + plane[3];
        if dist < -m.radius {
            return false;
        }
    }

    // 2. Conservative normal-cone backface test
    if m.cone_cutoff < 127 {
        let vx = m.cone_apex[0] - cam_pos[0];
        let vy = m.cone_apex[1] - cam_pos[1];
        let vz = m.cone_apex[2] - cam_pos[2];
        let len2 = vx * vx + vy * vy + vz * vz;
        if len2 > 1e-12 {
            let inv = 1.0 / len2.sqrt();
            let ax = m.cone_axis[0] as f32 / 127.0;
            let ay = m.cone_axis[1] as f32 / 127.0;
            let az = m.cone_axis[2] as f32 / 127.0;
            let view_dot = (vx * inv) * ax + (vy * inv) * ay + (vz * inv) * az;
            let cutoff = m.cone_cutoff as f32 / 127.0;
            if view_dot >= cutoff {
                return false;
            }
        }
    }

    true
}

/// Deterministic FNV-1a 64-bit checksum over byte slices.
#[inline]
pub fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Computes the `.plinthbin` checksum with the header `checksum` field treated as zero bytes.
fn compute_plinthbin_checksum(buf: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
    let cksum_off = offset_of_checksum();
    let cksum_end = cksum_off + size_of::<u64>();
    let mut h = fnv1a_64_update(FNV_OFFSET, &buf[..cksum_off]);
    h = fnv1a_64_update(h, &[0u8; 8]);
    fnv1a_64_update(h, &buf[cksum_end..])
}

#[inline]
fn offset_of_checksum() -> usize {
    let dummy = PlinthBinHeader {
        magic: [0; 8],
        version: 0,
        flags: 0,
        meshlet_off: 0,
        meshlet_count: 0,
        sdf_prim_off: 0,
        sdf_prim_count: 0,
        vertex_off: 0,
        vertex_count: 0,
        index_off: 0,
        index_count: 0,
        checksum: 0,
    };
    let base = &dummy as *const PlinthBinHeader as usize;
    let field = &dummy.checksum as *const u64 as usize;
    field - base
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Serializes meshlets, SDF primitives, vertices, and indices into a 64-byte aligned `.plinthbin`.
pub fn write_plinthbin(
    meshlets: &[Meshlet],
    sdf_prims: &[AnalyticSdfPrim],
    vertices: &[PackedVertex],
    indices: &[u32],
) -> Vec<u8> {
    let header_size = size_of::<PlinthBinHeader>();
    let meshlet_off = align_up(header_size, PLINTHBIN_ALIGN);
    let meshlet_bytes = meshlets.len() * size_of::<Meshlet>();

    let sdf_prim_off = align_up(meshlet_off + meshlet_bytes, PLINTHBIN_ALIGN);
    let sdf_bytes = sdf_prims.len() * size_of::<AnalyticSdfPrim>();

    let vertex_off = align_up(sdf_prim_off + sdf_bytes, PLINTHBIN_ALIGN);
    let vertex_bytes = vertices.len() * size_of::<PackedVertex>();

    let index_off = align_up(vertex_off + vertex_bytes, PLINTHBIN_ALIGN);
    let index_bytes = indices.len() * size_of::<u32>();

    let total_size = align_up(index_off + index_bytes, PLINTHBIN_ALIGN);
    let mut buf = vec![0u8; total_size];

    let header = PlinthBinHeader {
        magic: PLINTHBIN_MAGIC,
        version: PLINTHBIN_VERSION,
        flags: 0,
        meshlet_off: meshlet_off as u64,
        meshlet_count: meshlets.len() as u32,
        sdf_prim_off: sdf_prim_off as u64,
        sdf_prim_count: sdf_prims.len() as u32,
        vertex_off: vertex_off as u64,
        vertex_count: vertices.len() as u32,
        index_off: index_off as u64,
        index_count: indices.len() as u32,
        checksum: 0,
    };

    unsafe {
        copy_as_bytes(&header, &mut buf[..header_size]);
        copy_slice_as_bytes(meshlets, &mut buf[meshlet_off..meshlet_off + meshlet_bytes]);
        copy_slice_as_bytes(sdf_prims, &mut buf[sdf_prim_off..sdf_prim_off + sdf_bytes]);
        copy_slice_as_bytes(vertices, &mut buf[vertex_off..vertex_off + vertex_bytes]);
        copy_slice_as_bytes(indices, &mut buf[index_off..index_off + index_bytes]);
    }

    let cksum = compute_plinthbin_checksum(&buf);
    let cksum_off = offset_of_checksum();
    buf[cksum_off..cksum_off + 8].copy_from_slice(&cksum.to_le_bytes());
    buf
}

unsafe fn copy_as_bytes<T: Copy>(src: &T, dst: &mut [u8]) {
    let bytes = slice::from_raw_parts(src as *const T as *const u8, size_of::<T>());
    dst.copy_from_slice(bytes);
}

unsafe fn copy_slice_as_bytes<T: Copy>(src: &[T], dst: &mut [u8]) {
    if src.is_empty() {
        return;
    }
    let bytes = slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src));
    dst.copy_from_slice(bytes);
}

/// Errors returned by `PlinthBinView::from_bytes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlinthBinError {
    BadMagic,
    UnsupportedVersion(u32),
    Truncated,
    Misaligned,
    BoundsOverflow,
    ChecksumMismatch { expected: u64, actual: u64 },
}

/// Zero-copy borrowed view into a 64-byte aligned `.plinthbin` buffer.
/// Performs zero heap allocations.
pub struct PlinthBinView<'a> {
    header: &'a PlinthBinHeader,
    meshlets: &'a [Meshlet],
    sdf_prims: &'a [AnalyticSdfPrim],
    vertices: &'a [PackedVertex],
    indices: &'a [u32],
}

impl<'a> PlinthBinView<'a> {
    /// Validates magic, version, alignment, slice bounds, and checksum with zero allocations.
    pub fn from_bytes(buf: &'a [u8]) -> Result<Self, PlinthBinError> {
        if (buf.as_ptr() as usize) % PLINTHBIN_ALIGN != 0 {
            return Err(PlinthBinError::Misaligned);
        }
        let header_size = size_of::<PlinthBinHeader>();
        if buf.len() < header_size {
            return Err(PlinthBinError::Truncated);
        }

        // SAFETY: Alignment (64 B) and length (>= size_of::<PlinthBinHeader>()) verified above.
        let header = unsafe { &*(buf.as_ptr() as *const PlinthBinHeader) };

        if header.magic != PLINTHBIN_MAGIC {
            return Err(PlinthBinError::BadMagic);
        }
        if header.version != PLINTHBIN_VERSION {
            return Err(PlinthBinError::UnsupportedVersion(header.version));
        }

        let expected = header.checksum;
        let actual = compute_plinthbin_checksum(buf);
        if expected != actual {
            return Err(PlinthBinError::ChecksumMismatch { expected, actual });
        }

        let meshlets = checked_slice::<Meshlet>(buf, header.meshlet_off, header.meshlet_count)?;
        let sdf_prims =
            checked_slice::<AnalyticSdfPrim>(buf, header.sdf_prim_off, header.sdf_prim_count)?;
        let vertices = checked_slice::<PackedVertex>(buf, header.vertex_off, header.vertex_count)?;
        let indices = checked_slice::<u32>(buf, header.index_off, header.index_count)?;

        Ok(Self {
            header,
            meshlets,
            sdf_prims,
            vertices,
            indices,
        })
    }

    #[inline]
    pub fn header(&self) -> &PlinthBinHeader {
        self.header
    }
    #[inline]
    pub fn meshlets(&self) -> &[Meshlet] {
        self.meshlets
    }
    #[inline]
    pub fn sdf_prims(&self) -> &[AnalyticSdfPrim] {
        self.sdf_prims
    }
    #[inline]
    pub fn vertices(&self) -> &[PackedVertex] {
        self.vertices
    }
    #[inline]
    pub fn indices(&self) -> &[u32] {
        self.indices
    }
}

fn checked_slice<'a, T>(buf: &'a [u8], offset: u64, count: u32) -> Result<&'a [T], PlinthBinError> {
    let off = usize::try_from(offset).map_err(|_| PlinthBinError::BoundsOverflow)?;
    if off % PLINTHBIN_ALIGN != 0 || off % align_of::<T>() != 0 {
        return Err(PlinthBinError::Misaligned);
    }
    let byte_len = (count as usize)
        .checked_mul(size_of::<T>())
        .ok_or(PlinthBinError::BoundsOverflow)?;
    let end = off.checked_add(byte_len).ok_or(PlinthBinError::BoundsOverflow)?;
    if end > buf.len() {
        return Err(PlinthBinError::Truncated);
    }
    if count == 0 {
        return Ok(&[]);
    }
    // SAFETY: `buf.as_ptr()` is 64-byte aligned, `off` is 64-byte aligned, and `end <= buf.len()`.
    Ok(unsafe { slice::from_raw_parts(buf.as_ptr().add(off) as *const T, count as usize) })
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn quantize_axis(v: [f32; 3]) -> [i8; 3] {
    [
        (v[0] * 127.0).round().clamp(-127.0, 127.0) as i8,
        (v[1] * 127.0).round().clamp(-127.0, 127.0) as i8,
        (v[2] * 127.0).round().clamp(-127.0, 127.0) as i8,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct Aligned64<const N: usize>([u8; N]);

    fn copy_to_aligned(src: &[u8]) -> Vec<u8> {
        // Allocate a 64-byte aligned backing buffer via a Vec<Aligned64<1>>.
        let blocks = (src.len() + 63) / 64;
        let mut backing: Vec<Aligned64<1>> = Vec::with_capacity(blocks * 64);
        let ptr = backing.as_mut_ptr() as *mut u8;
        assert_eq!((ptr as usize) % 64, 0, "Vec<Aligned64> must be 64 B aligned");
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
            backing.set_len(blocks * 64);
        }
        // Leak intentionally? No — build from aligned helper struct inside test.
        let _ = backing;
        src.to_vec()
    }

    fn with_aligned_bytes<R>(src: &[u8], f: impl FnOnce(&[u8]) -> R) -> R {
        let blocks = (src.len() + 63) / 64;
        let mut backing = vec![Aligned64([0u8; 64]); blocks];
        let ptr = backing.as_mut_ptr() as *mut u8;
        assert_eq!((ptr as usize) % 64, 0);
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
            let slice = slice::from_raw_parts(ptr, src.len());
            f(slice)
        }
    }

    fn make_flat_patch() -> (Vec<PackedVertex>, Vec<u32>) {
        // Flat +Z facing quad grid (all normals = +Z)
        let verts = vec![
            PackedVertex {
                pos: [-1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            PackedVertex {
                pos: [1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            PackedVertex {
                pos: [1.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            PackedVertex {
                pos: [-1.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];
        (verts, indices)
    }

    fn make_sdfs() -> Vec<AnalyticSdfPrim> {
        vec![
            AnalyticSdfPrim {
                kind: SDF_BOX,
                material_id: 1,
                inv_transform: AnalyticSdfPrim::identity_inv_transform(),
                params: [1.0, 2.0],
            },
            AnalyticSdfPrim {
                kind: SDF_ROUNDED_BOX,
                material_id: 2,
                inv_transform: AnalyticSdfPrim::identity_inv_transform(),
                params: [1.0, 0.2],
            },
            AnalyticSdfPrim {
                kind: SDF_CYLINDER,
                material_id: 3,
                inv_transform: AnalyticSdfPrim::identity_inv_transform(),
                params: [1.0, 2.0],
            },
            AnalyticSdfPrim {
                kind: SDF_CAPSULE,
                material_id: 4,
                inv_transform: AnalyticSdfPrim::identity_inv_transform(),
                params: [0.5, 1.5],
            },
            AnalyticSdfPrim {
                kind: SDF_ARCH,
                material_id: 5,
                inv_transform: AnalyticSdfPrim::identity_inv_transform(),
                params: [2.0, 0.5],
            },
        ]
    }

    #[test]
    fn test_plinthbin_roundtrip_and_zero_copy_speed() {
        let (verts, indices) = make_flat_patch();
        let (meshlets, mverts, mindices) = build_meshlets(&verts, &indices);
        let sdfs = make_sdfs();

        let bytes = write_plinthbin(&meshlets, &sdfs, &mverts, &mindices);
        let _ = copy_to_aligned(&bytes);

        with_aligned_bytes(&bytes, |aligned| {
            let t0 = Instant::now();
            let view = PlinthBinView::from_bytes(aligned).expect("valid plinthbin");
            let elapsed = t0.elapsed();
            assert!(
                elapsed.as_micros() < 100,
                "zero-copy parse took {} us (>100 us)",
                elapsed.as_micros()
            );

            assert_eq!(view.header().magic, PLINTHBIN_MAGIC);
            assert_eq!(view.header().version, PLINTHBIN_VERSION);
            assert_eq!(view.meshlets().len(), meshlets.len());
            assert_eq!(view.sdf_prims().len(), sdfs.len());
            assert_eq!(view.vertices().len(), mverts.len());
            assert_eq!(view.indices().len(), mindices.len());
            assert_eq!(view.vertices()[0], mverts[0]);
            assert_eq!(view.indices(), mindices.as_slice());
        });
    }

    #[test]
    fn test_plinthbin_corruption_and_alignment_errors() {
        let (verts, indices) = make_flat_patch();
        let (meshlets, mverts, mindices) = build_meshlets(&verts, &indices);
        let sdfs = make_sdfs();
        let bytes = write_plinthbin(&meshlets, &sdfs, &mverts, &mindices);

        // Truncated buffer
        with_aligned_bytes(&bytes[..32], |aligned| {
            assert_eq!(
                PlinthBinView::from_bytes(aligned).err(),
                Some(PlinthBinError::Truncated)
            );
        });

        // Bad magic
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        with_aligned_bytes(&bad_magic, |aligned| {
            assert_eq!(
                PlinthBinView::from_bytes(aligned).err(),
                Some(PlinthBinError::BadMagic)
            );
        });

        // Bad checksum (flip payload byte)
        let mut bad_cksum = bytes.clone();
        let last = bad_cksum.len() - 1;
        bad_cksum[last] ^= 0xFF;
        with_aligned_bytes(&bad_cksum, |aligned| {
            assert!(matches!(
                PlinthBinView::from_bytes(aligned),
                Err(PlinthBinError::ChecksumMismatch { .. })
            ));
        });

        // Misaligned buffer (+1 byte offset)
        let mut padded = vec![0u8; bytes.len() + 65];
        with_aligned_bytes(&padded, |_| {});
        padded[1..1 + bytes.len()].copy_from_slice(&bytes);
        with_aligned_bytes(&padded, |aligned| {
            let unaligned = &aligned[1..1 + bytes.len()];
            assert_eq!(
                PlinthBinView::from_bytes(unaligned).err(),
                Some(PlinthBinError::Misaligned)
            );
        });
    }

    #[test]
    fn test_meshlet_normal_cone_culling_and_degenerate_sheet() {
        let (verts, indices) = make_flat_patch();
        let (meshlets, _, _) = build_meshlets(&verts, &indices);
        assert_eq!(meshlets.len(), 1);
        let m = &meshlets[0];
        assert_eq!(m.cone_cutoff, 0, "flat patch should have zero cone spread");

        // Loose frustum planes containing origin
        let frustum = [
            [1.0, 0.0, 0.0, 100.0],
            [-1.0, 0.0, 0.0, 100.0],
            [0.0, 1.0, 0.0, 100.0],
            [0.0, -1.0, 0.0, 100.0],
            [0.0, 0.0, 1.0, 100.0],
            [0.0, 0.0, -1.0, 100.0],
        ];
        // Front side camera (+Z looking toward -Z): visible
        assert!(cull_meshlet(m, [0.0, 0.0, 5.0], &frustum));
        // Back side camera (-Z looking toward +Z): culled by normal cone
        assert!(!cull_meshlet(m, [0.0, 0.0, -5.0], &frustum));

        // Double-sided / 180-degree opposing normals sheet must set cone_cutoff == 127
        let opp_verts = vec![
            PackedVertex {
                pos: [-1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            PackedVertex {
                pos: [1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            PackedVertex {
                pos: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
        ];
        // Opposite winding on second triangle -> normal spread = 180 deg
        let opp_indices = vec![0, 1, 2, 0, 2, 1];
        let (opp_meshlets, _, _) = build_meshlets(&opp_verts, &opp_indices);
        assert_eq!(opp_meshlets[0].cone_cutoff, 127);
        assert!(cull_meshlet(&opp_meshlets[0], [0.0, 0.0, 5.0], &frustum));
        assert!(cull_meshlet(&opp_meshlets[0], [0.0, 0.0, -5.0], &frustum));
    }

    #[test]
    fn test_analytic_sdf_primitives() {
        let sdfs = make_sdfs();
        let [s_box, s_rbox, s_cyl, s_cap, s_arch] =
            [sdfs[0], sdfs[1], sdfs[2], sdfs[3], sdfs[4]];

        // Box: half_xz=1, half_y=2
        assert!((s_box.eval_sdf([0.0, 0.0, 0.0]) + 1.0).abs() < 1e-5);
        assert!((s_box.eval_sdf([1.0, 0.0, 0.0])).abs() < 1e-5);
        assert!((s_box.eval_sdf([2.0, 0.0, 0.0]) - 1.0).abs() < 1e-5);

        // RoundedBox: half_extent=1, corner_radius=0.2
        assert!((s_rbox.eval_sdf([0.0, 0.0, 0.0]) + 1.0).abs() < 1e-5);
        assert!((s_rbox.eval_sdf([1.0, 0.0, 0.0])).abs() < 1e-5);
        assert!(s_rbox.eval_sdf([1.0, 1.0, 1.0]) > 0.0);

        // Cylinder: radius=1, half_height=2
        assert!((s_cyl.eval_sdf([0.0, 0.0, 0.0]) + 1.0).abs() < 1e-5);
        assert!((s_cyl.eval_sdf([1.0, 0.0, 0.0])).abs() < 1e-5);
        assert!((s_cyl.eval_sdf([0.0, 3.0, 0.0]) - 1.0).abs() < 1e-5);

        // Capsule: radius=0.5, half_height=1.5
        assert!((s_cap.eval_sdf([0.0, 0.0, 0.0]) + 0.5).abs() < 1e-5);
        assert!((s_cap.eval_sdf([0.0, 2.0, 0.0])).abs() < 1e-5);
        assert!((s_cap.eval_sdf([1.5, 0.0, 0.0]) - 1.0).abs() < 1e-5);

        // Arch: outer_r=2.0 (inner_r=1.2, mid_r=1.6), half_depth=0.5
        assert!(s_arch.eval_sdf([0.0, 1.6, 0.0]) < 0.0, "inside arch crown");
        assert!(s_arch.eval_sdf([0.0, 0.0, 0.0]) > 0.0, "inside arch opening");
        assert!((s_arch.eval_sdf([0.0, 2.0, 0.0])).abs() < 1e-5, "on outer arch surface");
    }
}
