//! Phase 1 Track P1 (Spec 11A–11C) for `plinth` (edition 2021, `std` only, zero external crates).
//!
//! - **11A Hash-Consed Parametric Parts**: `MeshId`, `PartKey`, `quantize_dmm`, `InstanceTrs`,
//!   `InstanceTrsSnorm16`, `PartRegistry<M>`, and `serialize_gpu_instancing_ext`.
//! - **11B Flat Pre-Allocated Directed-Edge Arena + 30-Bit Morton LBVH**: `DirectedEdge`,
//!   `he_next`/`he_prev`, `DirectedEdgeArena`, `morton3d_10bit`, 3-pass 10-bit radix sort,
//!   and Karras (2012) `Lbvh` with `CsgBvhNode`.
//! - **11C Precomputed Dihedral Creases + Object-Space AVX2 8-Wide Silhouettes**: `StaticEdge`,
//!   `EdgeTopologyCache`, and runtime-dispatched AVX2/scalar silhouette extraction.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::mem::size_of;

// ============================================================================
// 11A — Hash-Consed Parametric Parts
// ============================================================================

/// Compact opaque handle to a deduplicated mesh stored in [`PartRegistry`].
#[repr(transparent)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct MeshId(pub u32);

/// Canonical structural key for parametric part hash-consing.
///
/// Dimensions are quantized to 0.1 mm (`dims_dmm`) using [`quantize_dmm`] so
/// IEEE-754 `-0.0` and sub-0.1 mm noise collapse deterministically.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct PartKey {
    pub kind: u16,
    pub profile_id: u16,
    pub dims_dmm: [i32; 4],
    pub params_u32: [u32; 2],
}

/// Quantizes a length in meters to canonical 0.1 mm (decimillimeter) fixed-point.
///
/// Guarantees `-0.0` (and values rounding to zero) normalize to `0`, and clamps
/// out-of-range finite/infinite values to `[i32::MIN, i32::MAX]`.
#[inline]
pub fn quantize_dmm(meters: f64) -> i32 {
    let v = if meters == 0.0 { 0.0 } else { meters };
    let scaled = (v * 10_000.0).round();
    if scaled.is_nan() {
        0
    } else if scaled >= i32::MAX as f64 {
        i32::MAX
    } else if scaled <= i32::MIN as f64 {
        i32::MIN
    } else {
        let i = scaled as i32;
        if i == 0 {
            0
        } else {
            i
        }
    }
}

/// Instance flag indicating negative determinant (`scale.x * scale.y * scale.z < 0.0`),
/// requiring front-face winding reversal during rendering or export.
pub const FLAG_MIRRORED: u16 = 1;

/// Full-precision per-instance TRS transform (40 bytes).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct InstanceTrs {
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

const _: () = assert!(size_of::<InstanceTrs>() == 40);

/// Compact quantized per-instance TRS transform (32 bytes, 8-byte aligned).
///
/// The 28 bytes of payload plus 4 bytes of trailing alignment padding yield an
/// exact 32-byte stride ideal for GPU structured/storage buffers.
#[repr(C, align(8))]
#[derive(Debug, Copy, Clone)]
pub struct InstanceTrsSnorm16 {
    pub translation: [f32; 3],
    pub rotation_snorm16: [i16; 4],
    pub scale_snorm16: [i16; 3],
    pub flags: u16,
}

const _: () = assert!(size_of::<InstanceTrsSnorm16>() == 32);

#[inline]
fn f32_to_snorm16(v: f32) -> i16 {
    let c = v.clamp(-1.0, 1.0);
    (c * 32_767.0).round() as i16
}

impl InstanceTrs {
    /// Identity transform with translation `[0, 0, 0]`, rotation `[0, 0, 0, 1]`, scale `[1, 1, 1]`.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        }
    }

    /// Returns `true` when the scale causes a handedness/winding flip.
    #[inline]
    pub fn is_mirrored(&self) -> bool {
        (self.scale[0] * self.scale[1] * self.scale[2]) < 0.0
    }

    /// Quantizes this transform into a 32-byte [`InstanceTrsSnorm16`].
    ///
    /// `max_scale` is the positive normalization bound mapped to `±1.0` for `scale_snorm16`.
    #[inline]
    pub fn to_snorm16(&self, max_scale: f32) -> InstanceTrsSnorm16 {
        let inv_scale = if max_scale > 0.0 && max_scale.is_finite() {
            1.0 / max_scale
        } else {
            1.0
        };
        let mut r = self.rotation;
        let len_sq = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
        if len_sq > 0.0 {
            let inv_len = len_sq.sqrt().recip();
            r[0] *= inv_len;
            r[1] *= inv_len;
            r[2] *= inv_len;
            r[3] *= inv_len;
        } else {
            r = [0.0, 0.0, 0.0, 1.0];
        }
        let flags = if self.is_mirrored() {
            FLAG_MIRRORED
        } else {
            0
        };
        InstanceTrsSnorm16 {
            translation: self.translation,
            rotation_snorm16: [
                f32_to_snorm16(r[0]),
                f32_to_snorm16(r[1]),
                f32_to_snorm16(r[2]),
                f32_to_snorm16(r[3]),
            ],
            scale_snorm16: [
                f32_to_snorm16(self.scale[0] * inv_scale),
                f32_to_snorm16(self.scale[1] * inv_scale),
                f32_to_snorm16(self.scale[2] * inv_scale),
            ],
            flags,
        }
    }
}

/// Recorded instance entry pointing at a unique deduplicated mesh.
#[derive(Debug, Copy, Clone)]
pub struct InstanceRecord {
    pub mesh_id: MeshId,
    pub trs: InstanceTrs,
    pub mirrored: bool,
}

/// Deterministic 64-bit FNV-1a hasher so `PartRegistry` behavior never depends on random seeds.
#[derive(Debug, Default, Copy, Clone)]
pub struct FnvBuildHasher;

pub struct FnvHasher(u64);

impl Default for FnvHasher {
    #[inline]
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }
}

impl BuildHasher for FnvBuildHasher {
    type Hasher = FnvHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FnvHasher::default()
    }
}

/// Hash-consing registry storing unique parametric meshes once and tracking all instances.
///
/// Always verifies exact `PartKey == PartKey` structural equality via `HashMap<PartKey, MeshId, FnvBuildHasher>`.
pub struct PartRegistry<M> {
    map: HashMap<PartKey, MeshId, FnvBuildHasher>,
    meshes: Vec<M>,
    instances: Vec<InstanceRecord>,
}

impl<M> Default for PartRegistry<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M> PartRegistry<M> {
    pub fn new() -> Self {
        Self {
            map: HashMap::with_hasher(FnvBuildHasher),
            meshes: Vec::new(),
            instances: Vec::new(),
        }
    }

    pub fn with_capacity(unique_parts: usize, total_instances: usize) -> Self {
        Self {
            map: HashMap::with_capacity_and_hasher(unique_parts, FnvBuildHasher),
            meshes: Vec::with_capacity(unique_parts),
            instances: Vec::with_capacity(total_instances),
        }
    }

    /// Returns an existing `MeshId` on exact structural `PartKey` match, otherwise builds and inserts once.
    ///
    /// Returns `(mesh_id, inserted_new)`.
    pub fn get_or_insert_with<F>(&mut self, key: PartKey, build: F) -> (MeshId, bool)
    where
        F: FnOnce() -> M,
    {
        if let Some(&id) = self.map.get(&key) {
            return (id, false);
        }
        let id = MeshId(self.meshes.len() as u32);
        self.meshes.push(build());
        self.map.insert(key, id);
        (id, true)
    }

    /// Looks up a previously registered `MeshId` by exact `PartKey`.
    #[inline]
    pub fn lookup(&self, key: &PartKey) -> Option<MeshId> {
        self.map.get(key).copied()
    }

    /// Deduplicates the part mesh by `key` and appends an [`InstanceRecord`].
    pub fn instantiate<F>(&mut self, key: PartKey, trs: InstanceTrs, build: F) -> MeshId
    where
        F: FnOnce() -> M,
    {
        let (mesh_id, _) = self.get_or_insert_with(key, build);
        let mirrored = trs.is_mirrored();
        self.instances.push(InstanceRecord {
            mesh_id,
            trs,
            mirrored,
        });
        mesh_id
    }

    #[inline]
    pub fn get_mesh(&self, id: MeshId) -> Option<&M> {
        self.meshes.get(id.0 as usize)
    }

    #[inline]
    pub fn unique_mesh_count(&self) -> usize {
        self.meshes.len()
    }

    #[inline]
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    #[inline]
    pub fn meshes(&self) -> &[M] {
        &self.meshes
    }

    #[inline]
    pub fn instances(&self) -> &[InstanceRecord] {
        &self.instances
    }

    /// Computes the memory shrink ratio: `uninstanced_bytes / instanced_bytes`,
    /// assuming each instance stores a compact 32-byte [`InstanceTrsSnorm16`].
    pub fn memory_shrink_ratio(&self, bytes_per_mesh: usize) -> f64 {
        let inst = self.instances.len() as f64;
        let uniq = self.meshes.len() as f64;
        let bpm = bytes_per_mesh as f64;
        let naive = inst * bpm;
        let compact = uniq * bpm + inst * (size_of::<InstanceTrsSnorm16>() as f64);
        if compact <= 0.0 {
            1.0
        } else {
            naive / compact
        }
    }
}

/// Serializes instance transforms for the glTF `EXT_mesh_gpu_instancing` extension.
///
/// Emits tightly packed, 4-byte-aligned little-endian binary data in order:
/// 1. `TRANSLATION` (`VEC3`, `f32`) — `12 * N` bytes
/// 2. `ROTATION` (`VEC4`, `f32`) — `16 * N` bytes
/// 3. `SCALE` (`VEC3`, `f32`) — `12 * N` bytes
///
/// Returns `(binary_blob, json_snippet)` referencing buffer views starting at `buffer_view_base`
/// with identical accessor counts matching `instances.len()`.
pub fn serialize_gpu_instancing_ext(
    instances: &[InstanceTrs],
    buffer_view_base: usize,
) -> (Vec<u8>, String) {
    let count = instances.len();
    let trans_bytes = count * 12;
    let rot_bytes = count * 16;
    let scale_bytes = count * 12;
    let total_bytes = trans_bytes + rot_bytes + scale_bytes;

    let mut bin = Vec::with_capacity(total_bytes);

    let mut t_min = [f32::INFINITY; 3];
    let mut t_max = [f32::NEG_INFINITY; 3];

    for inst in instances {
        for k in 0..3 {
            let v = inst.translation[k];
            t_min[k] = t_min[k].min(v);
            t_max[k] = t_max[k].max(v);
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    if count == 0 {
        t_min = [0.0; 3];
        t_max = [0.0; 3];
    }

    for inst in instances {
        for k in 0..4 {
            bin.extend_from_slice(&inst.rotation[k].to_le_bytes());
        }
    }

    for inst in instances {
        for k in 0..3 {
            bin.extend_from_slice(&inst.scale[k].to_le_bytes());
        }
    }

    let bv_t = buffer_view_base;
    let bv_r = buffer_view_base + 1;
    let bv_s = buffer_view_base + 2;

    let json = format!(
        concat!(
            "{{\n",
            "  \"extensionsUsed\": [\"EXT_mesh_gpu_instancing\"],\n",
            "  \"bufferViews\": [\n",
            "    {{\"buffer\": 0, \"byteOffset\": 0, \"byteLength\": {trans_bytes}}},\n",
            "    {{\"buffer\": 0, \"byteOffset\": {rot_off}, \"byteLength\": {rot_bytes}}},\n",
            "    {{\"buffer\": 0, \"byteOffset\": {scale_off}, \"byteLength\": {scale_bytes}}}\n",
            "  ],\n",
            "  \"accessors\": [\n",
            "    {{\"bufferView\": {bv_t}, \"componentType\": 5126, \"count\": {count}, \"type\": \"VEC3\", ",
            "\"min\": [{tmin0}, {tmin1}, {tmin2}], \"max\": [{tmax0}, {tmax1}, {tmax2}]}},\n",
            "    {{\"bufferView\": {bv_r}, \"componentType\": 5126, \"count\": {count}, \"type\": \"VEC4\"}},\n",
            "    {{\"bufferView\": {bv_s}, \"componentType\": 5126, \"count\": {count}, \"type\": \"VEC3\"}}\n",
            "  ],\n",
            "  \"extensions\": {{\n",
            "    \"EXT_mesh_gpu_instancing\": {{\n",
            "      \"attributes\": {{\n",
            "        \"TRANSLATION\": 0,\n",
            "        \"ROTATION\": 1,\n",
            "        \"SCALE\": 2\n",
            "      }}\n",
            "    }}\n",
            "  }}\n",
            "}}"
        ),
        trans_bytes = trans_bytes,
        rot_off = trans_bytes,
        rot_bytes = rot_bytes,
        scale_off = trans_bytes + rot_bytes,
        scale_bytes = scale_bytes,
        bv_t = bv_t,
        bv_r = bv_r,
        bv_s = bv_s,
        count = count,
        tmin0 = t_min[0],
        tmin1 = t_min[1],
        tmin2 = t_min[2],
        tmax0 = t_max[0],
        tmax1 = t_max[1],
        tmax2 = t_max[2],
    );

    (bin, json)
}

// ============================================================================
// 11B — Flat Pre-Allocated Directed-Edge Arena + 30-Bit Morton LBVH
// ============================================================================

/// Opposite half-edge sentinel indicating an open boundary edge (1 incident triangle).
pub const BOUNDARY_HE: i32 = -1;
/// Opposite half-edge sentinel indicating a non-manifold edge (3+ incident triangles).
pub const NON_MANIFOLD_HE: i32 = -2;

/// Compact half-edge entry (8 bytes): target vertex `vb` and opposite half-edge index `opp`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct DirectedEdge {
    pub vb: u32,
    pub opp: i32,
}

const _: () = assert!(size_of::<DirectedEdge>() == 8);

/// Returns the next directed half-edge index within the same triangle.
#[inline]
pub const fn he_next(h: u32) -> u32 {
    let t = h / 3;
    let k = h % 3;
    t * 3 + if k == 2 { 0 } else { k + 1 }
}

/// Returns the previous directed half-edge index within the same triangle.
#[inline]
pub const fn he_prev(h: u32) -> u32 {
    let t = h / 3;
    let k = h % 3;
    t * 3 + if k == 0 { 2 } else { k - 1 }
}

#[derive(Copy, Clone, Default)]
struct EdgeSlot {
    key: u64,
    first_he: u32,
    second_he: u32,
    count: u32,
    gen: u32,
}

/// Pre-allocated directed-edge half-edge arena with O(1) generation-stamped `clear()`.
pub struct DirectedEdgeArena {
    pub edges: Vec<DirectedEdge>,
    slots: Vec<EdgeSlot>,
    slot_mask: usize,
    gen: u32,
    pub tri_count: usize,
    pub boundary_count: usize,
    pub non_manifold_count: usize,
}

impl DirectedEdgeArena {
    /// Pre-allocates arena capacity for up to `max_tris` triangles without further heap growth.
    pub fn with_capacity(max_tris: usize) -> Self {
        let he_cap = max_tris.saturating_mul(3);
        let table_len = he_cap.saturating_mul(2).max(16).next_power_of_two();
        Self {
            edges: Vec::with_capacity(he_cap),
            slots: vec![EdgeSlot::default(); table_len],
            slot_mask: table_len - 1,
            gen: 1,
            tri_count: 0,
            boundary_count: 0,
            non_manifold_count: 0,
        }
    }

    /// Resets logical state in O(1) time without releasing allocated memory.
    #[inline]
    pub fn clear(&mut self) {
        self.edges.clear();
        self.tri_count = 0;
        self.boundary_count = 0;
        self.non_manifold_count = 0;
        if self.gen == u32::MAX {
            self.slots.fill(EdgeSlot::default());
            self.gen = 1;
        } else {
            self.gen += 1;
        }
    }

    /// Current allocated triangle capacity of the half-edge buffer.
    #[inline]
    pub fn triangle_capacity(&self) -> usize {
        self.edges.capacity() / 3
    }

    /// Ensures internal buffers can hold `tris.len()` triangles without rehashing mid-build.
    fn ensure_capacity(&mut self, tri_count: usize) {
        let needed_he = tri_count.saturating_mul(3);
        if self.edges.capacity() < needed_he {
            self.edges.reserve(needed_he - self.edges.capacity());
        }
        let needed_slots = needed_he.saturating_mul(2).max(16).next_power_of_two();
        if self.slots.len() < needed_slots {
            self.slots.resize(needed_slots, EdgeSlot::default());
            self.slot_mask = needed_slots - 1;
            self.slots.fill(EdgeSlot::default());
            self.gen = 1;
        }
    }

    /// Rebuilds the directed-edge topology from an indexed triangle list.
    ///
    /// Performs zero heap allocations when `tris.len() <= self.triangle_capacity()`.
    pub fn build_from_triangles(&mut self, tris: &[[u32; 3]]) {
        self.clear();
        if tris.is_empty() {
            return;
        }
        self.ensure_capacity(tris.len());
        self.tri_count = tris.len();

        let mask = self.slot_mask;
        let gen = self.gen;

        for (t_idx, tri) in tris.iter().enumerate() {
            let base = (t_idx as u32) * 3;
            for k in 0..3 {
                let va = tri[k];
                let vb = tri[if k == 2 { 0 } else { k + 1 }];
                let he_idx = base + k as u32;
                self.edges.push(DirectedEdge {
                    vb,
                    opp: BOUNDARY_HE,
                });

                let (lo, hi) = if va <= vb { (va, vb) } else { (vb, va) };
                let key = ((lo as u64) << 32) | (hi as u64);
                let mut h = mix_u64(key) & mask;

                loop {
                    let slot = &mut self.slots[h];
                    if slot.gen != gen {
                        slot.key = key;
                        slot.first_he = he_idx;
                        slot.second_he = 0;
                        slot.count = 1;
                        slot.gen = gen;
                        self.boundary_count += 1;
                        break;
                    } else if slot.key == key {
                        match slot.count {
                            1 => {
                                let first = slot.first_he;
                                slot.second_he = he_idx;
                                slot.count = 2;
                                self.edges[first as usize].opp = he_idx as i32;
                                self.edges[he_idx as usize].opp = first as i32;
                                self.boundary_count -= 1;
                            }
                            2 => {
                                let first = slot.first_he;
                                let second = slot.second_he;
                                slot.count = 3;
                                self.edges[first as usize].opp = NON_MANIFOLD_HE;
                                self.edges[second as usize].opp = NON_MANIFOLD_HE;
                                self.edges[he_idx as usize].opp = NON_MANIFOLD_HE;
                                self.non_manifold_count += 3;
                            }
                            _ => {
                                slot.count += 1;
                                self.edges[he_idx as usize].opp = NON_MANIFOLD_HE;
                                self.non_manifold_count += 1;
                            }
                        }
                        break;
                    }
                    h = (h + 1) & mask;
                }
            }
        }
    }
}

#[inline]
fn mix_u64(mut x: u64) -> usize {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x as usize
}

#[inline]
fn expand_bits_10(mut v: u32) -> u32 {
    v &= 0x0000_03FF;
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

/// Computes a 30-bit 3D Morton code from 10-bit integer coordinates in `[0, 1023]`.
#[inline]
pub fn morton3d_10bit(x: u32, y: u32, z: u32) -> u32 {
    (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z)
}

/// Cache-aligned 32-byte LBVH node for CSG boolean/bevel triangle overlap queries.
///
/// - Internal node (`count == 0`): left child is at `left_or_first`, right child is at `left_or_first + 1`.
/// - Leaf node (`count > 0`): original triangle index is `left_or_first`.
#[repr(C, align(32))]
#[derive(Debug, Copy, Clone)]
pub struct CsgBvhNode {
    pub aabb_min: [f32; 3],
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub count: u32,
}

const _: () = assert!(size_of::<CsgBvhNode>() == 32);

#[inline]
fn aabb_overlaps(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> bool {
    a_min[0] <= b_max[0]
        && a_max[0] >= b_min[0]
        && a_min[1] <= b_max[1]
        && a_max[1] >= b_min[1]
        && a_min[2] <= b_max[2]
        && a_max[2] >= b_min[2]
}

#[derive(Copy, Clone, Default)]
struct MortonEntry {
    code: u32,
    tri_idx: u32,
}

#[derive(Copy, Clone, Default)]
struct RawNode {
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    left: u32,
    right: u32,
    parent: u32,
    tri_idx: u32,
    is_leaf: bool,
}

/// Karras (2012) Linear Bounding Volume Hierarchy built over 30-bit Morton codes
/// with a 3-pass 10-bit radix sort and zero hot-loop heap allocations.
pub struct Lbvh {
    pub nodes: Vec<CsgBvhNode>,
    // Pre-allocated scratch buffers for zero-alloc rebuilds.
    morton_a: Vec<MortonEntry>,
    morton_b: Vec<MortonEntry>,
    radix_hist: Vec<usize>,
    tri_min: Vec<[f32; 3]>,
    tri_max: Vec<[f32; 3]>,
    raw_nodes: Vec<RawNode>,
    visit_flags: Vec<u8>,
}

impl Default for Lbvh {
    fn default() -> Self {
        Self::new()
    }
}

impl Lbvh {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            morton_a: Vec::new(),
            morton_b: Vec::new(),
            radix_hist: vec![0usize; 1024],
            tri_min: Vec::new(),
            tri_max: Vec::new(),
            raw_nodes: Vec::new(),
            visit_flags: Vec::new(),
        }
    }

    pub fn with_capacity(max_tris: usize) -> Self {
        let max_nodes = max_tris.saturating_mul(2);
        Self {
            nodes: Vec::with_capacity(max_nodes),
            morton_a: Vec::with_capacity(max_tris),
            morton_b: Vec::with_capacity(max_tris),
            radix_hist: vec![0usize; 1024],
            tri_min: Vec::with_capacity(max_tris),
            tri_max: Vec::with_capacity(max_tris),
            raw_nodes: Vec::with_capacity(max_nodes),
            visit_flags: Vec::with_capacity(max_tris),
        }
    }

    /// 3-pass 10-bit LSD radix sort over 30-bit Morton codes using pre-allocated scratch buffers.
    fn radix_sort_30bit(&mut self, n: usize) {
        for pass in 0..3u32 {
            let shift = pass * 10;
            self.radix_hist.fill(0);
            for e in &self.morton_a[..n] {
                let bucket = ((e.code >> shift) & 0x3FF) as usize;
                self.radix_hist[bucket] += 1;
            }
            let mut sum = 0usize;
            for count in &mut self.radix_hist {
                let c = *count;
                *count = sum;
                sum += c;
            }
            for &e in &self.morton_a[..n] {
                let bucket = ((e.code >> shift) & 0x3FF) as usize;
                let dst = self.radix_hist[bucket];
                self.radix_hist[bucket] = dst + 1;
                self.morton_b[dst] = e;
            }
            std::mem::swap(&mut self.morton_a, &mut self.morton_b);
        }
    }

    /// Builds the LBVH from indexed triangles.
    pub fn build(&mut self, positions: &[[f32; 3]], tris: &[[u32; 3]]) {
        self.nodes.clear();
        let n = tris.len();
        if n == 0 {
            return;
        }

        // Resize scratch buffers only if growing beyond prior high-water mark.
        self.morton_a.resize(n, MortonEntry::default());
        self.morton_b.resize(n, MortonEntry::default());
        self.tri_min.resize(n, [0.0; 3]);
        self.tri_max.resize(n, [0.0; 3]);

        let mut scene_cmin = [f32::INFINITY; 3];
        let mut scene_cmax = [f32::NEG_INFINITY; 3];

        for (i, tri) in tris.iter().enumerate() {
            let p0 = positions[tri[0] as usize];
            let p1 = positions[tri[1] as usize];
            let p2 = positions[tri[2] as usize];
            let bmin = [
                p0[0].min(p1[0]).min(p2[0]),
                p0[1].min(p1[1]).min(p2[1]),
                p0[2].min(p1[2]).min(p2[2]),
            ];
            let bmax = [
                p0[0].max(p1[0]).max(p2[0]),
                p0[1].max(p1[1]).max(p2[1]),
                p0[2].max(p1[2]).max(p2[2]),
            ];
            self.tri_min[i] = bmin;
            self.tri_max[i] = bmax;
            for k in 0..3 {
                let c = 0.5 * (bmin[k] + bmax[k]);
                scene_cmin[k] = scene_cmin[k].min(c);
                scene_cmax[k] = scene_cmax[k].max(c);
            }
        }

        if n == 1 {
            self.nodes.push(CsgBvhNode {
                aabb_min: self.tri_min[0],
                left_or_first: 0,
                aabb_max: self.tri_max[0],
                count: 1,
            });
            return;
        }

        let mut inv_ext = [0.0f32; 3];
        for k in 0..3 {
            let ext = scene_cmax[k] - scene_cmin[k];
            inv_ext[k] = if ext > 0.0 { 1.0 / ext } else { 0.0 };
        }

        for i in 0..n {
            let cx = (0.5 * (self.tri_min[i][0] + self.tri_max[i][0]) - scene_cmin[0]) * inv_ext[0];
            let cy = (0.5 * (self.tri_min[i][1] + self.tri_max[i][1]) - scene_cmin[1]) * inv_ext[1];
            let cz = (0.5 * (self.tri_min[i][2] + self.tri_max[i][2]) - scene_cmin[2]) * inv_ext[2];
            let qx = (cx.clamp(0.0, 1.0) * 1023.0) as u32;
            let qy = (cy.clamp(0.0, 1.0) * 1023.0) as u32;
            let qz = (cz.clamp(0.0, 1.0) * 1023.0) as u32;
            self.morton_a[i] = MortonEntry {
                code: morton3d_10bit(qx, qy, qz),
                tri_idx: i as u32,
            };
        }

        self.radix_sort_30bit(n);

        // Karras (2012): internal nodes 0..n-1, leaves n-1..2n-1.
        let total_raw = 2 * n - 1;
        let leaf_offset = n - 1;
        self.raw_nodes.clear();
        self.raw_nodes.resize(total_raw, RawNode::default());
        self.visit_flags.clear();
        self.visit_flags.resize(n - 1, 0);

        for i in 0..n {
            let tri_idx = self.morton_a[i].tri_idx;
            self.raw_nodes[leaf_offset + i] = RawNode {
                aabb_min: self.tri_min[tri_idx as usize],
                aabb_max: self.tri_max[tri_idx as usize],
                left: 0,
                right: 0,
                parent: u32::MAX,
                tri_idx,
                is_leaf: true,
            };
        }

        let sorted = &self.morton_a[..n];
        for i in 0..(n - 1) {
            let (first, last) = karras_determine_range(sorted, i);
            let split = karras_find_split(sorted, first, last);

            let left = if split == first {
                leaf_offset + split
            } else {
                split
            };
            let right = if split + 1 == last {
                leaf_offset + split + 1
            } else {
                split + 1
            };

            self.raw_nodes[i].left = left as u32;
            self.raw_nodes[i].right = right as u32;
            self.raw_nodes[i].is_leaf = false;
            self.raw_nodes[left].parent = i as u32;
            self.raw_nodes[right].parent = i as u32;
        }

        // Bottom-up AABB refit starting from every leaf.
        for i in 0..n {
            let mut cur = leaf_offset + i;
            let mut p = self.raw_nodes[cur].parent;
            while p != u32::MAX {
                let p_idx = p as usize;
                let prev = self.visit_flags[p_idx];
                self.visit_flags[p_idx] = prev + 1;
                if prev == 0 {
                    // First child arrived; wait for sibling.
                    break;
                }
                let l = self.raw_nodes[p_idx].left as usize;
                let r = self.raw_nodes[p_idx].right as usize;
                let lmin = self.raw_nodes[l].aabb_min;
                let lmax = self.raw_nodes[l].aabb_max;
                let rmin = self.raw_nodes[r].aabb_min;
                let rmax = self.raw_nodes[r].aabb_max;
                self.raw_nodes[p_idx].aabb_min = [
                    lmin[0].min(rmin[0]),
                    lmin[1].min(rmin[1]),
                    lmin[2].min(rmin[2]),
                ];
                self.raw_nodes[p_idx].aabb_max = [
                    lmax[0].max(rmax[0]),
                    lmax[1].max(rmax[1]),
                    lmax[2].max(rmax[2]),
                ];
                cur = p_idx;
                p = self.raw_nodes[cur].parent;
            }
        }

        // Pack into contiguous child-pair layout so internal node right == left + 1.
        self.nodes.resize(
            total_raw,
            CsgBvhNode {
                aabb_min: [0.0; 3],
                left_or_first: 0,
                aabb_max: [0.0; 3],
                count: 0,
            },
        );
        let mut emit_cursor = 1usize;
        let mut stack = [(0usize, 0usize); 128];
        let mut sp = 1usize;
        stack[0] = (0, 0);

        while sp > 0 {
            sp -= 1;
            let (raw_idx, dst_idx) = stack[sp];
            let rn = self.raw_nodes[raw_idx];
            if rn.is_leaf {
                self.nodes[dst_idx] = CsgBvhNode {
                    aabb_min: rn.aabb_min,
                    left_or_first: rn.tri_idx,
                    aabb_max: rn.aabb_max,
                    count: 1,
                };
            } else {
                let child_base = emit_cursor;
                emit_cursor += 2;
                self.nodes[dst_idx] = CsgBvhNode {
                    aabb_min: rn.aabb_min,
                    left_or_first: child_base as u32,
                    aabb_max: rn.aabb_max,
                    count: 0,
                };
                if sp + 2 <= stack.len() {
                    stack[sp] = (rn.right as usize, child_base + 1);
                    stack[sp + 1] = (rn.left as usize, child_base);
                    sp += 2;
                }
            }
        }
    }

    /// Appends all triangle indices whose AABBs overlap `[query_min, query_max]`.
    pub fn query_aabb_overlaps(
        &self,
        query_min: [f32; 3],
        query_max: [f32; 3],
        out: &mut Vec<u32>,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 128];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp] as usize;
            let node = &self.nodes[idx];
            if !aabb_overlaps(node.aabb_min, node.aabb_max, query_min, query_max) {
                continue;
            }
            if node.count > 0 {
                out.push(node.left_or_first);
            } else {
                let left = node.left_or_first;
                if sp + 2 <= stack.len() {
                    stack[sp] = left + 1;
                    stack[sp + 1] = left;
                    sp += 2;
                }
            }
        }
    }
}

#[inline]
fn karras_delta(sorted: &[MortonEntry], i: usize, j: isize) -> i32 {
    let n = sorted.len() as isize;
    if j < 0 || j >= n {
        return -1;
    }
    let ju = j as usize;
    let a = sorted[i].code;
    let b = sorted[ju].code;
    if a != b {
        (a ^ b).leading_zeros() as i32
    } else {
        32 + ((i as u32) ^ (ju as u32)).leading_zeros() as i32
    }
}

#[inline]
fn karras_determine_range(sorted: &[MortonEntry], i: usize) -> (usize, usize) {
    let d_right = karras_delta(sorted, i, i as isize + 1);
    let d_left = karras_delta(sorted, i, i as isize - 1);
    let dir: isize = if d_right - d_left >= 0 { 1 } else { -1 };
    let delta_min = karras_delta(sorted, i, i as isize - dir);

    let mut l_max: isize = 2;
    while karras_delta(sorted, i, i as isize + l_max * dir) > delta_min {
        l_max <<= 1;
    }

    let mut l: isize = 0;
    let mut t = l_max >> 1;
    while t >= 1 {
        if karras_delta(sorted, i, i as isize + (l + t) * dir) > delta_min {
            l += t;
        }
        t >>= 1;
    }

    let j = (i as isize + l * dir) as usize;
    if i <= j {
        (i, j)
    } else {
        (j, i)
    }
}

#[inline]
fn karras_find_split(sorted: &[MortonEntry], first: usize, last: usize) -> usize {
    let common_prefix = karras_delta(sorted, first, last as isize);
    let mut split = first;
    let mut step = last - first;
    loop {
        step = step.div_ceil(2);
        let new_split = split + step;
        if new_split < last && karras_delta(sorted, first, new_split as isize) > common_prefix {
            split = new_split;
        }
        if step <= 1 {
            break;
        }
    }
    split
}

// ============================================================================
// 11C — Precomputed Dihedral Creases + Object-Space AVX2 8-Wide Silhouettes
// ============================================================================

pub const EDGE_BOUNDARY: u32 = 1;
pub const EDGE_NON_MANIFOLD: u32 = 2;
pub const EDGE_CREASE: u32 = 4;
pub const EDGE_CONCAVE: u32 = 8;
pub const EDGE_COPLANAR: u32 = 16;

const T1_MASK: u32 = 0x07FF_FFFF;
const NO_T1: u32 = T1_MASK;
const FLAGS_SHIFT: u32 = 27;

/// Packed 16-byte static topological edge record.
///
/// `flags_and_t1` stores the 5-bit `EDGE_*` flags in bits `27..32` and the second
/// incident triangle index (or sentinel `0x07FF_FFFF`) in bits `0..27`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct StaticEdge {
    pub va: u32,
    pub vb: u32,
    pub t0: u32,
    pub flags_and_t1: u32,
}

const _: () = assert!(size_of::<StaticEdge>() == 16);

impl StaticEdge {
    #[inline]
    pub const fn new(va: u32, vb: u32, t0: u32, t1: Option<u32>, flags: u32) -> Self {
        let t1_bits = match t1 {
            Some(idx) => idx & T1_MASK,
            None => NO_T1,
        };
        Self {
            va,
            vb,
            t0,
            flags_and_t1: (flags << FLAGS_SHIFT) | t1_bits,
        }
    }

    #[inline]
    pub const fn flags(&self) -> u32 {
        self.flags_and_t1 >> FLAGS_SHIFT
    }

    #[inline]
    pub const fn t1(&self) -> Option<u32> {
        let v = self.flags_and_t1 & T1_MASK;
        if v == NO_T1 {
            None
        } else {
            Some(v)
        }
    }
}

/// Precomputed dihedral crease classification and SoA smooth-edge arrays for
/// fast object-space silhouette extraction.
pub struct EdgeTopologyCache {
    pub edges: Vec<StaticEdge>,
    pub boundary_count: usize,
    pub non_manifold_count: usize,
    pub crease_count: usize,
    pub coplanar_count: usize,
    pub concave_count: usize,
    // SoA arrays containing ONLY smooth curved manifold edges.
    pub n0x: Vec<f32>,
    pub n0y: Vec<f32>,
    pub n0z: Vec<f32>,
    pub n1x: Vec<f32>,
    pub n1y: Vec<f32>,
    pub n1z: Vec<f32>,
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub pz: Vec<f32>,
    pub va: Vec<u32>,
    pub vb: Vec<u32>,
}

#[derive(Copy, Clone)]
struct EdgeAccum {
    t0: u32,
    t1: u32,
    opp_v1: u32,
    count: u32,
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len_sq = dot3(v, v);
    if len_sq > 0.0 {
        let inv = len_sq.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 0.0, 0.0]
    }
}

impl EdgeTopologyCache {
    /// Builds canonical undirected edges in O(3T), classifies creases/coplanar/boundary/
    /// non-manifold/concave flags, and packs smooth curved manifold edges into SoA arrays.
    pub fn build(positions: &[[f32; 3]], tris: &[[u32; 3]], crease_angle_rad: f32) -> Self {
        let mut normals = Vec::with_capacity(tris.len());
        for tri in tris {
            let p0 = positions[tri[0] as usize];
            let p1 = positions[tri[1] as usize];
            let p2 = positions[tri[2] as usize];
            normals.push(normalize3(cross3(sub3(p1, p0), sub3(p2, p0))));
        }

        let mut map: HashMap<u64, EdgeAccum, FnvBuildHasher> =
            HashMap::with_capacity_and_hasher(tris.len().saturating_mul(2), FnvBuildHasher);
        let mut edge_keys: Vec<u64> = Vec::with_capacity(tris.len().saturating_mul(2));

        for (t_idx, tri) in tris.iter().enumerate() {
            let t = t_idx as u32;
            for k in 0..3 {
                let va = tri[k];
                let vb = tri[if k == 2 { 0 } else { k + 1 }];
                let opp_v = tri[if k == 0 { 2 } else { k - 1 }];
                let (lo, hi) = if va <= vb { (va, vb) } else { (vb, va) };
                let key = ((lo as u64) << 32) | (hi as u64);
                match map.get_mut(&key) {
                    None => {
                        map.insert(
                            key,
                            EdgeAccum {
                                t0: t,
                                t1: NO_T1,
                                opp_v1: 0,
                                count: 1,
                            },
                        );
                        edge_keys.push(key);
                    }
                    Some(acc) => {
                        if acc.count == 1 {
                            acc.t1 = t;
                            acc.opp_v1 = opp_v;
                        }
                        acc.count += 1;
                    }
                }
            }
        }

        let cos_crease = crease_angle_rad.cos();
        let mut edges = Vec::with_capacity(edge_keys.len());
        let mut boundary_count = 0usize;
        let mut non_manifold_count = 0usize;
        let mut crease_count = 0usize;
        let mut coplanar_count = 0usize;
        let mut concave_count = 0usize;

        let mut n0x = Vec::new();
        let mut n0y = Vec::new();
        let mut n0z = Vec::new();
        let mut n1x = Vec::new();
        let mut n1y = Vec::new();
        let mut n1z = Vec::new();
        let mut px = Vec::new();
        let mut py = Vec::new();
        let mut pz = Vec::new();
        let mut va_soa = Vec::new();
        let mut vb_soa = Vec::new();

        for key in edge_keys {
            let va = (key >> 32) as u32;
            let vb = (key & 0xFFFF_FFFF) as u32;
            let acc = map[&key];

            let (flags, t1_opt) = if acc.count == 1 {
                boundary_count += 1;
                (EDGE_BOUNDARY, None)
            } else if acc.count >= 3 {
                non_manifold_count += 1;
                (EDGE_NON_MANIFOLD, Some(acc.t1))
            } else {
                let n0 = normals[acc.t0 as usize];
                let n1 = normals[acc.t1 as usize];
                let d = dot3(n0, n1);
                let mut f = 0u32;

                if d > 0.9999 {
                    f |= EDGE_COPLANAR;
                    coplanar_count += 1;
                } else if d < cos_crease {
                    f |= EDGE_CREASE;
                    crease_count += 1;
                }

                let pa = positions[va as usize];
                let opp_p = positions[acc.opp_v1 as usize];
                if dot3(sub3(opp_p, pa), n0) > 1e-6 {
                    f |= EDGE_CONCAVE;
                    concave_count += 1;
                }

                // Pack ONLY smooth curved manifold edges (exclude coplanar and hard creases).
                if (f & (EDGE_COPLANAR | EDGE_CREASE)) == 0 {
                    n0x.push(n0[0]);
                    n0y.push(n0[1]);
                    n0z.push(n0[2]);
                    n1x.push(n1[0]);
                    n1y.push(n1[1]);
                    n1z.push(n1[2]);
                    px.push(pa[0]);
                    py.push(pa[1]);
                    pz.push(pa[2]);
                    va_soa.push(va);
                    vb_soa.push(vb);
                }

                (f, Some(acc.t1))
            };

            edges.push(StaticEdge::new(va, vb, acc.t0, t1_opt, flags));
        }

        Self {
            edges,
            boundary_count,
            non_manifold_count,
            crease_count,
            coplanar_count,
            concave_count,
            n0x,
            n0y,
            n0z,
            n1x,
            n1y,
            n1z,
            px,
            py,
            pz,
            va: va_soa,
            vb: vb_soa,
        }
    }

    /// Number of smooth curved manifold edges packed into the SoA silhouette arrays.
    #[inline]
    pub fn smooth_edge_count(&self) -> usize {
        self.va.len()
    }

    /// Extracts object-space silhouette edges for `cam_local`, dispatching to the
    /// 8-wide AVX2 sign-bit XOR kernel when supported at runtime.
    pub fn extract_silhouettes_object_space(
        &self,
        cam_local: [f32; 3],
        out_edges: &mut Vec<(u32, u32)>,
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: runtime feature check verified AVX2 support.
                unsafe {
                    self.extract_silhouettes_avx2(cam_local, out_edges);
                }
                return;
            }
        }
        self.extract_silhouettes_scalar(cam_local, out_edges);
    }

    /// Scalar reference implementation matching the AVX2 sign-bit XOR kernel bit-for-bit.
    pub fn extract_silhouettes_scalar(
        &self,
        cam_local: [f32; 3],
        out_edges: &mut Vec<(u32, u32)>,
    ) {
        let cx = cam_local[0];
        let cy = cam_local[1];
        let cz = cam_local[2];
        let n = self.va.len();
        for i in 0..n {
            let vx = cx - self.px[i];
            let vy = cy - self.py[i];
            let vz = cz - self.pz[i];
            let d0 = (self.n0x[i] * vx + self.n0y[i] * vy) + self.n0z[i] * vz;
            let d1 = (self.n1x[i] * vx + self.n1y[i] * vy) + self.n1z[i] * vz;
            if ((d0.to_bits() ^ d1.to_bits()) & 0x8000_0000) != 0 {
                out_edges.push((self.va[i], self.vb[i]));
            }
        }
    }

    /// 8-wide AVX2 silhouette kernel using pure mul/add (no FMA) and sign-bit XOR
    /// for bit-exact parity with [`Self::extract_silhouettes_scalar`].
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub unsafe fn extract_silhouettes_avx2(
        &self,
        cam_local: [f32; 3],
        out_edges: &mut Vec<(u32, u32)>,
    ) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let cx = cam_local[0];
        let cy = cam_local[1];
        let cz = cam_local[2];
        let v_cx = _mm256_set1_ps(cx);
        let v_cy = _mm256_set1_ps(cy);
        let v_cz = _mm256_set1_ps(cz);

        let n = self.va.len();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: loop guard ensures `i + 8 <= n` for all identically sized SoA slices.
            let vx = _mm256_sub_ps(v_cx, _mm256_loadu_ps(self.px.as_ptr().add(i)));
            let vy = _mm256_sub_ps(v_cy, _mm256_loadu_ps(self.py.as_ptr().add(i)));
            let vz = _mm256_sub_ps(v_cz, _mm256_loadu_ps(self.pz.as_ptr().add(i)));

            let n0x = _mm256_loadu_ps(self.n0x.as_ptr().add(i));
            let n0y = _mm256_loadu_ps(self.n0y.as_ptr().add(i));
            let n0z = _mm256_loadu_ps(self.n0z.as_ptr().add(i));
            let d0 = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(n0x, vx), _mm256_mul_ps(n0y, vy)),
                _mm256_mul_ps(n0z, vz),
            );

            let n1x = _mm256_loadu_ps(self.n1x.as_ptr().add(i));
            let n1y = _mm256_loadu_ps(self.n1y.as_ptr().add(i));
            let n1z = _mm256_loadu_ps(self.n1z.as_ptr().add(i));
            let d1 = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(n1x, vx), _mm256_mul_ps(n1y, vy)),
                _mm256_mul_ps(n1z, vz),
            );

            let mut mask = _mm256_movemask_ps(_mm256_xor_ps(d0, d1)) as u32;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                out_edges.push((self.va[i + lane], self.vb[i + lane]));
                mask &= mask - 1;
            }
            i += 8;
        }

        // Scalar tail for remaining `< 8` edges.
        while i < n {
            let vx = cx - self.px[i];
            let vy = cy - self.py[i];
            let vz = cz - self.pz[i];
            let d0 = (self.n0x[i] * vx + self.n0y[i] * vy) + self.n0z[i] * vz;
            let d1 = (self.n1x[i] * vx + self.n1y[i] * vy) + self.n1z[i] * vz;
            if ((d0.to_bits() ^ d1.to_bits()) & 0x8000_0000) != 0 {
                out_edges.push((self.va[i], self.vb[i]));
            }
            i += 1;
        }
    }
}

// ============================================================================
// Unit Tests & Benchmarks
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::mem::align_of;
    use std::time::Instant;

    fn make_unit_cube() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let pos = vec![
            [0.0, 0.0, 0.0], // 0
            [1.0, 0.0, 0.0], // 1
            [1.0, 1.0, 0.0], // 2
            [0.0, 1.0, 0.0], // 3
            [0.0, 0.0, 1.0], // 4
            [1.0, 0.0, 1.0], // 5
            [1.0, 1.0, 1.0], // 6
            [0.0, 1.0, 1.0], // 7
        ];
        // Outward CCW winding
        let tris = vec![
            // -Z
            [0, 2, 1],
            [0, 3, 2],
            // +Z
            [4, 5, 6],
            [4, 6, 7],
            // -Y
            [0, 1, 5],
            [0, 5, 4],
            // +Y
            [3, 6, 2],
            [3, 7, 6],
            // -X
            [0, 4, 7],
            [0, 7, 3],
            // +X
            [1, 2, 6],
            [1, 6, 5],
        ];
        (pos, tris)
    }

    fn make_uv_sphere(stacks: usize, slices: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut pos = Vec::new();
        let mut tris = Vec::new();

        // Top pole
        pos.push([0.0, 1.0, 0.0]);
        for s in 1..stacks {
            let phi = PI * (s as f32) / (stacks as f32);
            let y = phi.cos();
            let r = phi.sin();
            for j in 0..slices {
                let theta = 2.0 * PI * (j as f32) / (slices as f32);
                pos.push([r * theta.cos(), y, r * theta.sin()]);
            }
        }
        let bottom_pole = pos.len() as u32;
        pos.push([0.0, -1.0, 0.0]);

        // Top cap
        for j in 0..slices {
            let next = (j + 1) % slices;
            tris.push([0, 1 + next as u32, 1 + j as u32]);
        }
        // Middle rings
        for s in 0..(stacks - 2) {
            let row0 = 1 + s * slices;
            let row1 = 1 + (s + 1) * slices;
            for j in 0..slices {
                let next = (j + 1) % slices;
                let a = (row0 + j) as u32;
                let b = (row0 + next) as u32;
                let c = (row1 + j) as u32;
                let d = (row1 + next) as u32;
                tris.push([a, b, d]);
                tris.push([a, d, c]);
            }
        }
        // Bottom cap
        let last_row = 1 + (stacks - 2) * slices;
        for j in 0..slices {
            let next = (j + 1) % slices;
            tris.push([
                bottom_pole,
                (last_row + j) as u32,
                (last_row + next) as u32,
            ]);
        }
        (pos, tris)
    }

    #[test]
    fn test_struct_sizes_and_alignments() {
        assert_eq!(size_of::<MeshId>(), 4);
        assert_eq!(size_of::<InstanceTrs>(), 40);
        assert_eq!(size_of::<InstanceTrsSnorm16>(), 32);
        assert_eq!(size_of::<DirectedEdge>(), 8);
        assert_eq!(size_of::<CsgBvhNode>(), 32);
        assert_eq!(align_of::<CsgBvhNode>(), 32);
        assert_eq!(size_of::<StaticEdge>(), 16);
    }

    #[test]
    fn test_part_key_normalization_equality_and_mirroring() {
        assert_eq!(quantize_dmm(0.0), 0);
        assert_eq!(quantize_dmm(-0.0), 0);
        assert_eq!(quantize_dmm(-0.000_04), 0);
        assert_eq!(quantize_dmm(1.2345), 12_345);
        assert_eq!(quantize_dmm(-1.2345), -12_345);

        let key_pos = PartKey {
            kind: 1,
            profile_id: 7,
            dims_dmm: [quantize_dmm(1.0), quantize_dmm(0.0), quantize_dmm(0.25), 0],
            params_u32: [42, 0],
        };
        let key_neg = PartKey {
            kind: 1,
            profile_id: 7,
            dims_dmm: [quantize_dmm(1.0), quantize_dmm(-0.0), quantize_dmm(0.25), 0],
            params_u32: [42, 0],
        };
        assert_eq!(key_pos, key_neg);

        let key_diff = PartKey {
            kind: 1,
            profile_id: 7,
            dims_dmm: [quantize_dmm(1.0), quantize_dmm(0.0), quantize_dmm(0.25), 1],
            params_u32: [42, 0],
        };
        assert_ne!(key_pos, key_diff);

        let mut reg: PartRegistry<Vec<u8>> = PartRegistry::new();
        let trs_normal = InstanceTrs::identity();
        let trs_mirrored = InstanceTrs {
            translation: [5.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [-1.0, 1.0, 1.0],
        };

        let mut builds = 0usize;
        let id0 = reg.instantiate(key_pos, trs_normal, || {
            builds += 1;
            vec![1; 8192]
        });
        let id1 = reg.instantiate(key_neg, trs_mirrored, || {
            builds += 1;
            vec![2; 8192]
        });
        let id2 = reg.instantiate(key_diff, trs_normal, || {
            builds += 1;
            vec![3; 8192]
        });

        assert_eq!(id0, id1);
        assert_ne!(id0, id2);
        assert_eq!(builds, 2);
        assert!(!reg.instances()[0].mirrored);
        assert!(reg.instances()[1].mirrored);

        assert_eq!(trs_normal.to_snorm16(1.0).flags & FLAG_MIRRORED, 0);
        assert_eq!(
            trs_mirrored.to_snorm16(1.0).flags & FLAG_MIRRORED,
            FLAG_MIRRORED
        );
    }

    #[test]
    fn test_instancing_shrink_ratio_5x_to_175x() {
        let bytes_per_mesh = 16_384; // 16 KB per parametric window/column mesh
        let mut reg: PartRegistry<u32> = PartRegistry::with_capacity(4, 1_000);
        for i in 0..1_000u32 {
            let key = PartKey {
                kind: 2,
                profile_id: (i % 4) as u16,
                dims_dmm: [12_000, 18_000, 1_500, 0],
                params_u32: [i % 4, 0],
            };
            let trs = InstanceTrs {
                translation: [i as f32 * 2.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            };
            reg.instantiate(key, trs, || i % 4);
        }
        assert_eq!(reg.unique_mesh_count(), 4);
        assert_eq!(reg.instance_count(), 1_000);
        let ratio = reg.memory_shrink_ratio(bytes_per_mesh);
        println!("instancing_shrink_ratio (4 unique / 1000 inst @ 16KB): {ratio:.2}x");
        assert!(
            (5.0..=175.0).contains(&ratio),
            "expected shrink ratio in 5x..175x, got {ratio:.2}x"
        );
    }

    #[test]
    fn test_serialize_gpu_instancing_ext() {
        let instances = vec![
            InstanceTrs {
                translation: [1.0, 2.0, 3.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            },
            InstanceTrs {
                translation: [4.0, 5.0, 6.0],
                rotation: [0.0, 0.707_106_77, 0.0, 0.707_106_77],
                scale: [2.0, 2.0, 2.0],
            },
        ];
        let (bin, json) = serialize_gpu_instancing_ext(&instances, 10);
        assert_eq!(bin.len(), instances.len() * 40);
        assert_eq!(bin.len() % 4, 0);
        assert!(json.contains("\"EXT_mesh_gpu_instancing\""));
        assert!(json.contains("\"TRANSLATION\": 0"));
        assert!(json.contains("\"ROTATION\": 1"));
        assert!(json.contains("\"SCALE\": 2"));
        assert_eq!(json.matches("\"count\": 2").count(), 3);
        assert!(json.contains("\"bufferView\": 10"));
        assert!(json.contains("\"bufferView\": 11"));
        assert!(json.contains("\"bufferView\": 12"));
    }

    #[test]
    fn test_directed_edge_arena_manifold_boundary_and_clear() {
        let (_, cube_tris) = make_unit_cube();
        let mut arena = DirectedEdgeArena::with_capacity(64);
        let cap_before = arena.edges.capacity();

        arena.build_from_triangles(&cube_tris);
        assert_eq!(arena.tri_count, 12);
        assert_eq!(arena.edges.len(), 36);
        assert_eq!(arena.boundary_count, 0);
        assert_eq!(arena.non_manifold_count, 0);
        for (h, e) in arena.edges.iter().enumerate() {
            assert!(e.opp >= 0);
            let opp = e.opp as usize;
            assert_eq!(arena.edges[opp].opp, h as i32);
            assert_eq!(he_prev(he_next(h as u32)), h as u32);
        }

        // O(1) clear preserves capacity
        arena.clear();
        assert_eq!(arena.edges.len(), 0);
        assert_eq!(arena.tri_count, 0);
        assert_eq!(arena.edges.capacity(), cap_before);

        // Open quad: 2 triangles sharing 1 diagonal => 4 boundary edges
        let quad_tris = vec![[0, 1, 2], [0, 2, 3]];
        arena.build_from_triangles(&quad_tris);
        assert_eq!(arena.boundary_count, 4);
        assert_eq!(arena.non_manifold_count, 0);

        // Non-manifold fan: 3 triangles sharing edge (0, 1)
        let nm_tris = vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]];
        arena.build_from_triangles(&nm_tris);
        assert_eq!(arena.non_manifold_count, 3);
        assert_eq!(arena.edges[0].opp, NON_MANIFOLD_HE);
        assert_eq!(arena.edges[3].opp, NON_MANIFOLD_HE);
        assert_eq!(arena.edges[6].opp, NON_MANIFOLD_HE);
    }

    #[test]
    fn test_lbvh_parity_and_speedup_2000_plus_tris() {
        // Deterministic LCG PRNG for reproducible triangle soup (2,500 tris).
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 40) as f32) / ((1u64 << 24) as f32)
        };

        let tri_count = 2_500usize;
        let mut pos = Vec::with_capacity(tri_count * 3);
        let mut tris = Vec::with_capacity(tri_count);
        let mut tri_aabbs = Vec::with_capacity(tri_count);

        for i in 0..tri_count {
            let ox = next_f32() * 100.0;
            let oy = next_f32() * 100.0;
            let oz = next_f32() * 100.0;
            let p0 = [ox, oy, oz];
            let p1 = [ox + next_f32() * 2.0, oy + next_f32() * 2.0, oz];
            let p2 = [ox, oy + next_f32() * 2.0, oz + next_f32() * 2.0];
            let b = (i * 3) as u32;
            pos.push(p0);
            pos.push(p1);
            pos.push(p2);
            tris.push([b, b + 1, b + 2]);
            let tmin = [
                p0[0].min(p1[0]).min(p2[0]),
                p0[1].min(p1[1]).min(p2[1]),
                p0[2].min(p1[2]).min(p2[2]),
            ];
            let tmax = [
                p0[0].max(p1[0]).max(p2[0]),
                p0[1].max(p1[1]).max(p2[1]),
                p0[2].max(p1[2]).max(p2[2]),
            ];
            tri_aabbs.push((tmin, tmax));
        }

        let mut lbvh = Lbvh::with_capacity(tri_count);
        let t_build = Instant::now();
        lbvh.build(&pos, &tris);
        let build_ms = t_build.elapsed().as_secs_f64() * 1_000.0;

        let num_queries = 500usize;
        let mut queries = Vec::with_capacity(num_queries);
        for _ in 0..num_queries {
            let qx = next_f32() * 100.0;
            let qy = next_f32() * 100.0;
            let qz = next_f32() * 100.0;
            queries.push(([qx, qy, qz], [qx + 3.0, qy + 3.0, qz + 3.0]));
        }

        let mut bvh_hits = Vec::new();
        let mut brute_hits = Vec::new();
        let mut total_hits = 0usize;

        let t_bvh = Instant::now();
        for &(qmin, qmax) in &queries {
            bvh_hits.clear();
            lbvh.query_aabb_overlaps(qmin, qmax, &mut bvh_hits);
            total_hits += bvh_hits.len();
        }
        let bvh_us = t_bvh.elapsed().as_secs_f64() * 1_000_000.0;

        let t_brute = Instant::now();
        for &(qmin, qmax) in &queries {
            brute_hits.clear();
            for (ti, &(tmin, tmax)) in tri_aabbs.iter().enumerate() {
                if aabb_overlaps(tmin, tmax, qmin, qmax) {
                    brute_hits.push(ti as u32);
                }
            }
        }
        let brute_us = t_brute.elapsed().as_secs_f64() * 1_000_000.0;

        // Verify 100% identical hit sets on every single query.
        for &(qmin, qmax) in &queries {
            bvh_hits.clear();
            brute_hits.clear();
            lbvh.query_aabb_overlaps(qmin, qmax, &mut bvh_hits);
            for (ti, &(tmin, tmax)) in tri_aabbs.iter().enumerate() {
                if aabb_overlaps(tmin, tmax, qmin, qmax) {
                    brute_hits.push(ti as u32);
                }
            }
            bvh_hits.sort_unstable();
            brute_hits.sort_unstable();
            assert_eq!(bvh_hits, brute_hits);
        }

        let speedup = brute_us / bvh_us.max(1e-6);
        println!(
            "LBVH ({tri_count} tris, {num_queries} queries, {total_hits} hits): build={build_ms:.3}ms, lbvh={bvh_us:.1}us, brute={brute_us:.1}us, speedup={speedup:.2}x"
        );
        assert!(speedup > 1.0, "expected LBVH speedup over brute force");
    }

    #[test]
    fn test_dihedral_creases_cube_and_silhouette_parity() {
        let (cube_pos, cube_tris) = make_unit_cube();
        let cube_cache = EdgeTopologyCache::build(&cube_pos, &cube_tris, 30.0_f32.to_radians());
        assert_eq!(cube_cache.crease_count, 12);
        assert_eq!(cube_cache.coplanar_count, 6);
        assert_eq!(cube_cache.boundary_count, 0);
        assert_eq!(cube_cache.non_manifold_count, 0);
        assert_eq!(cube_cache.smooth_edge_count(), 0);

        let (sphere_pos, sphere_tris) = make_uv_sphere(16, 32);
        let sphere_cache =
            EdgeTopologyCache::build(&sphere_pos, &sphere_tris, 45.0_f32.to_radians());
        assert!(sphere_cache.smooth_edge_count() > 500);
        assert_eq!(sphere_cache.boundary_count, 0);

        let cameras = [
            [4.0, 2.0, 3.0],
            [-3.5, 0.5, 5.0],
            [0.0, 6.0, 0.1],
            [2.2, -3.1, -4.4],
        ];
        let mut out_dispatch = Vec::new();
        let mut out_scalar = Vec::new();

        for &cam in &cameras {
            out_dispatch.clear();
            out_scalar.clear();
            sphere_cache.extract_silhouettes_object_space(cam, &mut out_dispatch);
            sphere_cache.extract_silhouettes_scalar(cam, &mut out_scalar);
            assert!(!out_scalar.is_empty());
            assert_eq!(out_dispatch, out_scalar);
        }
        println!(
            "Sphere silhouettes: smooth_edges={}, sample_cam_silhouettes={}",
            sphere_cache.smooth_edge_count(),
            out_scalar.len()
        );
    }
}
