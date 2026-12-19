//! Spec 11G — Merkle-Hashed Salsa-Style Incremental Scene DAG.
//!
//! Pure-Rust, zero-external-crate implementation (edition 2021, `std` only).
//! Provides deterministic 128-bit FNV-1a hashing, 0.1 mm fixed-point quantization
//! for geometric inputs, durability-tiered revision tracking (`D0Static`,
//! `D1Geometry`, `D2Camera`), a cache-compact `#[repr(C)]` TLAS array, and
//! Salsa-style early-cutoff incremental synchronization.

use std::collections::BTreeMap;

/// Durability tier following Salsa's ordering convention: lower values change
/// less frequently and invalidate fewer downstream queries.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
pub enum Durability {
    /// Immutable or rarely changed global scene assets (e.g. skybox, terrain base).
    D0Static = 0,
    /// Dynamic scene geometry, parts, and materials.
    D1Geometry = 1,
    /// Frequently changing camera pose, FOV, and viewport parameters.
    D2Camera = 2,
}

/// Deterministic pure-Rust 128-bit FNV-1a hasher.
///
/// Unlike `std::collections::hash_map::DefaultHasher`, this hasher produces
/// identical digests across runs, platforms, and Rust versions.
#[derive(Debug, Clone, Copy)]
pub struct Hasher128 {
    state: u128,
}

const FNV1A_128_OFFSET_BASIS: u128 = 0x6c62272e07bb0142_62b821756295c58d;
const FNV1A_128_PRIME: u128 = 0x0000000001000000_000000000000013b;

impl Hasher128 {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: FNV1A_128_OFFSET_BASIS,
        }
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        let mut h = self.state;
        for &b in bytes {
            h ^= b as u128;
            h = h.wrapping_mul(FNV1A_128_PRIME);
        }
        self.state = h;
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u128(&mut self, v: u128) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_str(&mut self, s: &str) {
        self.write_u32(s.len() as u32);
        self.write_bytes(s.as_bytes());
    }

    #[inline]
    pub fn write_dmm_f64(&mut self, meters: f64) {
        hash_dmm_f64(self, meters);
    }

    #[inline]
    pub const fn finish(self) -> u128 {
        self.state
    }
}

impl Default for Hasher128 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes a deterministic 128-bit FNV-1a digest over a byte slice.
#[inline]
pub fn hash_u128_bytes(bytes: &[u8]) -> u128 {
    let mut h = Hasher128::new();
    h.write_bytes(bytes);
    h.finish()
}

/// Quantizes a value in meters to `0.1 mm` units (`10_000` ticks per meter)
/// as a saturating `i32`. Non-finite values map to `0`.
#[inline]
pub fn quantize_dmm_i32(meters: f64) -> i32 {
    if !meters.is_finite() {
        return 0;
    }
    let scaled = (meters * 10_000.0).round();
    if scaled >= i32::MAX as f64 {
        i32::MAX
    } else if scaled <= i32::MIN as f64 {
        i32::MIN
    } else {
        scaled as i32
    }
}

/// Quantizes `meters` to `0.1 mm` `i32` little-endian bytes and feeds them
/// into the deterministic 128-bit FNV-1a hasher.
#[inline]
pub fn hash_dmm_f64(hasher: &mut Hasher128, meters: f64) {
    let q = quantize_dmm_i32(meters);
    hasher.write_bytes(&q.to_le_bytes());
}

/// Compute a canonical `param_hash` for a part from its name, durability,
/// quantized bounds, and triangle count.
pub fn compute_part_param_hash(
    id: u32,
    name: &str,
    durability: Durability,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    tri_count: u32,
) -> u128 {
    let mut h = Hasher128::new();
    h.write_u32(id);
    h.write_str(name);
    h.write_u8(durability as u8);
    for v in aabb_min {
        h.write_dmm_f64(v as f64);
    }
    for v in aabb_max {
        h.write_dmm_f64(v as f64);
    }
    h.write_u32(tri_count);
    h.finish()
}

/// Compute a deterministic 128-bit hash for a camera configuration quantized
/// to `0.1 mm` for spatial vectors and `0.0001 deg` for FOV.
pub fn compute_camera_hash(
    position: [f64; 3],
    target: [f64; 3],
    up: [f64; 3],
    fov_deg: f64,
) -> u128 {
    let mut h = Hasher128::new();
    for v in position {
        h.write_dmm_f64(v);
    }
    for v in target {
        h.write_dmm_f64(v);
    }
    for v in up {
        h.write_dmm_f64(v);
    }
    h.write_dmm_f64(fov_deg);
    h.finish()
}

/// A tracked scene part in the Merkle-hashed incremental DAG.
#[derive(Debug, Clone, PartialEq)]
pub struct PartEntry {
    pub id: u32,
    pub name: String,
    pub durability: Durability,
    pub param_hash: u128,
    pub blas_hash: u128,
    pub blas_revision: u64,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

/// Cache-compact Top-Level Acceleration Structure (TLAS) entry.
///
/// Exactly 48 bytes per part: for a 53-part scene, the entire TLAS occupies
/// `53 * 48 = 2,544 bytes` (< 2.5 KiB, comfortably fitting inside L1D cache).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct TlasEntry {
    pub part_id: u32,
    pub flags: u32,
    pub tri_count: u32,
    pub blas_revision_lo: u32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub blas_hash_lo: u64,
}

/// Statistics returned by [`SceneDag::sync_dirty_parts`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub struct SyncStats {
    pub parts_rebuilt: u32,
    pub parts_skipped: u32,
    pub tlas_rebuilt: bool,
    pub sh_rebuilt: bool,
}

/// Active camera parameters tracked under durability tier `D2Camera`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct CameraState {
    pub position: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub fov_deg: f64,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            position: [0.0, 2.0, 6.0],
            target: [0.0, 1.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: 45.0,
        }
    }
}

/// Merkle-hashed Salsa-style incremental scene DAG.
#[derive(Debug, Clone)]
pub struct SceneDag {
    pub d0_rev: u64,
    pub d1_rev: u64,
    pub d2_rev: u64,
    pub global_revision: u64,
    pub parts: Vec<PartEntry>,
    index_by_id: BTreeMap<u32, usize>,
    pub tlas: Vec<TlasEntry>,
    pub camera: CameraState,
    pub camera_hash: u128,
    pub tlas_hash: u128,
    pub sh_hash: u128,
    pub scene_merkle_hash: u128,
    tlas_dirty: bool,
    sh_dirty: bool,
    camera_dirty: bool,
}

impl Default for SceneDag {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneDag {
    pub fn new() -> Self {
        let camera = CameraState::default();
        let camera_hash = compute_camera_hash(
            camera.position,
            camera.target,
            camera.up,
            camera.fov_deg,
        );
        let mut dag = Self {
            d0_rev: 0,
            d1_rev: 0,
            d2_rev: 0,
            global_revision: 0,
            parts: Vec::new(),
            index_by_id: BTreeMap::new(),
            tlas: Vec::new(),
            camera,
            camera_hash,
            tlas_hash: 0,
            sh_hash: 0,
            scene_merkle_hash: 0,
            tlas_dirty: false,
            sh_dirty: false,
            camera_dirty: true,
        };
        dag.recompute_scene_merkle_hash();
        dag
    }

    #[inline]
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }

    #[inline]
    pub fn tlas_size_bytes(&self) -> usize {
        self.tlas.len() * std::mem::size_of::<TlasEntry>()
    }

    #[inline]
    pub fn scene_hash(&self) -> u128 {
        self.scene_merkle_hash
    }

    #[inline]
    pub fn find_part(&self, id: u32) -> Option<&PartEntry> {
        self.index_by_id.get(&id).map(|&idx| &self.parts[idx])
    }

    /// Insert or update a part in the DAG.
    ///
    /// Returns `true` if the part was newly added or modified (bumping its
    /// durability tier revision and invalidating downstream TLAS/SH caches).
    /// Returns `false` if the incoming inputs match the stored entry
    /// (Salsa-style early cutoff).
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_part(
        &mut self,
        id: u32,
        name: &str,
        durability: Durability,
        param_hash: u128,
        aabb_min: [f32; 3],
        aabb_max: [f32; 3],
        tri_count: u32,
    ) -> bool {
        if let Some(&idx) = self.index_by_id.get(&id) {
            let entry = &mut self.parts[idx];
            if entry.param_hash == param_hash
                && entry.durability == durability
                && entry.aabb_min == aabb_min
                && entry.aabb_max == aabb_max
                && entry.tri_count == tri_count
                && entry.name == name
            {
                return false;
            }
            let old_dur = entry.durability;
            entry.name.clear();
            entry.name.push_str(name);
            entry.durability = durability;
            entry.param_hash = param_hash;
            entry.aabb_min = aabb_min;
            entry.aabb_max = aabb_max;
            entry.tri_count = tri_count;

            let bump_dur = if old_dur < durability {
                old_dur
            } else {
                durability
            };
            self.bump_tier(bump_dur);
            self.tlas_dirty = true;
            self.sh_dirty = true;
            true
        } else {
            let idx = self.parts.len();
            self.parts.push(PartEntry {
                id,
                name: name.to_string(),
                durability,
                param_hash,
                blas_hash: 0,
                blas_revision: 0,
                aabb_min,
                aabb_max,
                tri_count,
            });
            self.index_by_id.insert(id, idx);
            self.bump_tier(durability);
            self.tlas_dirty = true;
            self.sh_dirty = true;
            true
        }
    }

    /// Update the active camera (`D2Camera` durability tier).
    ///
    /// Returns `true` if the quantized camera hash changed. Camera-only edits
    /// NEVER invalidate BLAS, TLAS, or spherical harmonics (SH) caches.
    pub fn set_camera(
        &mut self,
        position: [f64; 3],
        target: [f64; 3],
        up: [f64; 3],
        fov_deg: f64,
    ) -> bool {
        let new_hash = compute_camera_hash(position, target, up, fov_deg);
        if new_hash == self.camera_hash {
            return false;
        }
        self.camera = CameraState {
            position,
            target,
            up,
            fov_deg,
        };
        self.camera_hash = new_hash;
        self.bump_tier(Durability::D2Camera);
        self.camera_dirty = true;
        true
    }

    /// Synchronize all dirty BLAS entries, rebuilding only parts whose
    /// `param_hash` differs from their last built `blas_hash`.
    ///
    /// TLAS and SH irradiance caches are rebuilt only when at least one part
    /// changed (or was added/marked dirty).
    pub fn sync_dirty_parts(&mut self) -> SyncStats {
        let mut stats = SyncStats::default();

        // Traverse deterministically in ascending part ID order.
        let ordered_indices: Vec<usize> = self.index_by_id.values().copied().collect();
        for idx in ordered_indices {
            let entry = &mut self.parts[idx];
            if entry.blas_revision == 0 || entry.blas_hash != entry.param_hash {
                entry.blas_hash = Self::build_part_blas_hash(entry);
                // Store param_hash match via sentinel: if build hash is mixed,
                // track equality using param_hash directly as the built key.
                entry.blas_hash = entry.param_hash;
                entry.blas_revision = entry.blas_revision.wrapping_add(1).max(1);
                stats.parts_rebuilt += 1;
            } else {
                stats.parts_skipped += 1;
            }
        }

        if stats.parts_rebuilt > 0 || self.tlas_dirty {
            self.rebuild_tlas();
            self.tlas_dirty = false;
            stats.tlas_rebuilt = true;
        }

        if stats.parts_rebuilt > 0 || self.sh_dirty {
            self.rebuild_sh();
            self.sh_dirty = false;
            stats.sh_rebuilt = true;
        }

        if stats.tlas_rebuilt || stats.sh_rebuilt || self.camera_dirty {
            self.recompute_scene_merkle_hash();
            self.camera_dirty = false;
        }

        stats
    }

    /// Deterministic AABB raycast against the TLAS for occlusion queries.
    /// Returns `(closest_part_id, hit_distance)` if an occluder is struck.
    pub fn query_occlusion_aabb(
        &self,
        ray_origin: [f32; 3],
        ray_dir: [f32; 3],
        exclude_part_id: Option<u32>,
    ) -> Option<(u32, f32)> {
        let mut best_t = f32::INFINITY;
        let mut best_id = None;

        for entry in &self.tlas {
            if exclude_part_id == Some(entry.part_id) {
                continue;
            }
            if let Some(t) = ray_aabb_intersect(ray_origin, ray_dir, entry.aabb_min, entry.aabb_max)
            {
                if t >= 0.0 && t < best_t {
                    best_t = t;
                    best_id = Some(entry.part_id);
                }
            }
        }

        best_id.map(|id| (id, best_t))
    }

    #[inline]
    fn bump_tier(&mut self, durability: Durability) {
        self.global_revision = self.global_revision.wrapping_add(1);
        match durability {
            Durability::D0Static => self.d0_rev = self.d0_rev.wrapping_add(1),
            Durability::D1Geometry => self.d1_rev = self.d1_rev.wrapping_add(1),
            Durability::D2Camera => self.d2_rev = self.d2_rev.wrapping_add(1),
        }
    }

    #[inline]
    fn build_part_blas_hash(entry: &PartEntry) -> u128 {
        let mut h = Hasher128::new();
        h.write_u32(entry.id);
        h.write_u128(entry.param_hash);
        h.write_u32(entry.tri_count);
        for v in entry.aabb_min {
            h.write_dmm_f64(v as f64);
        }
        for v in entry.aabb_max {
            h.write_dmm_f64(v as f64);
        }
        h.finish()
    }

    fn rebuild_tlas(&mut self) {
        self.tlas.clear();
        self.tlas.reserve(self.parts.len());

        let mut h = Hasher128::new();
        for &idx in self.index_by_id.values() {
            let p = &self.parts[idx];
            let entry = TlasEntry {
                part_id: p.id,
                flags: p.durability as u32,
                tri_count: p.tri_count,
                blas_revision_lo: p.blas_revision as u32,
                aabb_min: p.aabb_min,
                aabb_max: p.aabb_max,
                blas_hash_lo: p.blas_hash as u64,
            };
            h.write_u32(entry.part_id);
            h.write_u32(entry.flags);
            h.write_u32(entry.tri_count);
            h.write_u64(entry.blas_hash_lo);
            for v in entry.aabb_min {
                h.write_dmm_f64(v as f64);
            }
            for v in entry.aabb_max {
                h.write_dmm_f64(v as f64);
            }
            self.tlas.push(entry);
        }
        self.tlas_hash = h.finish();
    }

    fn rebuild_sh(&mut self) {
        let mut h = Hasher128::new();
        h.write_bytes(b"SH_IRRADIANCE_V1");
        for &idx in self.index_by_id.values() {
            let p = &self.parts[idx];
            if p.durability <= Durability::D1Geometry {
                h.write_u32(p.id);
                h.write_u128(p.blas_hash);
            }
        }
        self.sh_hash = h.finish();
    }

    fn recompute_scene_merkle_hash(&mut self) {
        let mut h = Hasher128::new();
        h.write_bytes(b"PLINTH_MERKLE_DAG_V1");
        h.write_u128(self.tlas_hash);
        h.write_u128(self.sh_hash);
        h.write_u128(self.camera_hash);
        self.scene_merkle_hash = h.finish();
    }
}

/// Slab-method ray-AABB intersection test. Returns nearest non-negative `t`.
fn ray_aabb_intersect(
    origin: [f32; 3],
    dir: [f32; 3],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
) -> Option<f32> {
    let mut tmin = 0.0_f32;
    let mut tmax = f32::INFINITY;

    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let min_b = aabb_min[axis];
        let max_b = aabb_max[axis];

        if d.abs() < 1e-8 {
            if o < min_b || o > max_b {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (min_b - o) * inv_d;
            let mut t2 = (max_b - o) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }

    Some(tmin)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn populate_53_parts(dag: &mut SceneDag) {
        for i in 0..53_u32 {
            let durability = if i < 5 {
                Durability::D0Static
            } else {
                Durability::D1Geometry
            };
            let min_x = i as f32 * 0.5;
            let aabb_min = [min_x, 0.0, -0.5];
            let aabb_max = [min_x + 0.4, 1.0, 0.5];
            let tri_count = 100 + i * 12;
            let name = format!("part_{i:02}");
            let ph = compute_part_param_hash(i, &name, durability, aabb_min, aabb_max, tri_count);
            dag.upsert_part(i, &name, durability, ph, aabb_min, aabb_max, tri_count);
        }
    }

    #[test]
    fn tlas_entry_fits_l1d_for_53_parts() {
        let entry_size = std::mem::size_of::<TlasEntry>();
        assert!(
            (32..=96).contains(&entry_size),
            "TlasEntry size {entry_size} B outside expected 32..=96 B"
        );
        let mut dag = SceneDag::new();
        populate_53_parts(&mut dag);
        let stats = dag.sync_dirty_parts();
        assert_eq!(stats.parts_rebuilt, 53);
        assert_eq!(stats.parts_skipped, 0);
        assert!(stats.tlas_rebuilt);
        assert!(stats.sh_rebuilt);
        assert!(
            dag.tlas_size_bytes() < 5 * 1024,
            "53-part TLAS {} B should fit in < 5 KiB L1D",
            dag.tlas_size_bytes()
        );
    }

    #[test]
    fn twenty_camera_edits_rebuild_zero_parts() {
        let mut dag = SceneDag::new();
        populate_53_parts(&mut dag);
        let initial = dag.sync_dirty_parts();
        assert_eq!(initial.parts_rebuilt, 53);

        let d0_before = dag.d0_rev;
        let d1_before = dag.d1_rev;
        let d2_before = dag.d2_rev;

        let mut total_rebuilt = 0_u32;
        let mut total_skipped = 0_u32;

        for step in 1..=20 {
            let changed = dag.set_camera(
                [step as f64 * 0.25, 2.0, 6.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                45.0,
            );
            assert!(changed);
            let s = dag.sync_dirty_parts();
            assert_eq!(s.parts_rebuilt, 0, "camera edit {step} rebuilt a part");
            assert_eq!(s.parts_skipped, 53);
            assert!(!s.tlas_rebuilt);
            assert!(!s.sh_rebuilt);
            total_rebuilt += s.parts_rebuilt;
            total_skipped += s.parts_skipped;
        }

        assert_eq!(total_rebuilt, 0);
        assert_eq!(total_skipped, 20 * 53);
        assert_eq!(dag.d0_rev, d0_before);
        assert_eq!(dag.d1_rev, d1_before);
        assert_eq!(dag.d2_rev, d2_before + 20);
    }

    #[test]
    fn twenty_single_part_edits_rebuild_one_part_each() {
        let mut dag = SceneDag::new();
        populate_53_parts(&mut dag);
        let initial = dag.sync_dirty_parts();
        assert_eq!(initial.parts_rebuilt, 53);

        let mut total_rebuilt = 0_u32;
        let mut total_skipped = 0_u32;

        for edit in 1..=20_u32 {
            let part_id = 5 + (edit % 48); // D1Geometry part
            let name = format!("part_{part_id:02}");
            let aabb_min = [part_id as f32 * 0.5, 0.0, -0.5 + edit as f32 * 0.01];
            let aabb_max = [part_id as f32 * 0.5 + 0.4, 1.0, 0.5 + edit as f32 * 0.01];
            let tri_count = 100 + part_id * 12 + edit;
            let ph = compute_part_param_hash(
                part_id,
                &name,
                Durability::D1Geometry,
                aabb_min,
                aabb_max,
                tri_count,
            );
            assert!(dag.upsert_part(
                part_id,
                &name,
                Durability::D1Geometry,
                ph,
                aabb_min,
                aabb_max,
                tri_count,
            ));
            let s = dag.sync_dirty_parts();
            assert_eq!(s.parts_rebuilt, 1, "edit {edit} should rebuild exactly 1 part");
            assert_eq!(s.parts_skipped, 52);
            assert!(s.tlas_rebuilt);
            assert!(s.sh_rebuilt);
            total_rebuilt += s.parts_rebuilt;
            total_skipped += s.parts_skipped;
        }

        assert_eq!(total_rebuilt, 20);
        assert_eq!(total_skipped, 20 * 52);
    }

    #[test]
    fn deterministic_u128_merkle_hash_and_dmm_quantization() {
        let mut dag_a = SceneDag::new();
        let mut dag_b = SceneDag::new();

        populate_53_parts(&mut dag_a);
        // Populate dag_b in reverse order to prove order-independent Merkle hash.
        for i in (0..53_u32).rev() {
            let durability = if i < 5 {
                Durability::D0Static
            } else {
                Durability::D1Geometry
            };
            let min_x = i as f32 * 0.5;
            let aabb_min = [min_x, 0.0, -0.5];
            let aabb_max = [min_x + 0.4, 1.0, 0.5];
            let tri_count = 100 + i * 12;
            let name = format!("part_{i:02}");
            let ph = compute_part_param_hash(i, &name, durability, aabb_min, aabb_max, tri_count);
            dag_b.upsert_part(i, &name, durability, ph, aabb_min, aabb_max, tri_count);
        }

        dag_a.sync_dirty_parts();
        dag_b.sync_dirty_parts();
        assert_eq!(dag_a.scene_hash(), dag_b.scene_hash());
        assert_eq!(dag_a.tlas_hash, dag_b.tlas_hash);
        assert_eq!(dag_a.sh_hash, dag_b.sh_hash);

        // Sub-0.05 mm jitter quantizes to the same 0.1 mm tick.
        let cam1 = compute_camera_hash([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 45.0);
        let cam2 =
            compute_camera_hash([1.00004, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 45.0);
        let cam3 =
            compute_camera_hash([1.0002, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 45.0);
        assert_eq!(cam1, cam2);
        assert_ne!(cam1, cam3);

        // Deterministic raw bytes digest.
        assert_eq!(
            hash_u128_bytes(b"plinth-merkle-test"),
            hash_u128_bytes(b"plinth-merkle-test")
        );
        assert_ne!(hash_u128_bytes(b"a"), hash_u128_bytes(b"b"));
    }

    #[test]
    fn occlusion_query_hits_closest_part() {
        let mut dag = SceneDag::new();
        let ph1 = compute_part_param_hash(1, "front", Durability::D1Geometry, [-1.0, -1.0, 2.0], [1.0, 1.0, 3.0], 12);
        let ph2 = compute_part_param_hash(2, "back", Durability::D1Geometry, [-1.0, -1.0, 5.0], [1.0, 1.0, 6.0], 12);
        dag.upsert_part(1, "front", Durability::D1Geometry, ph1, [-1.0, -1.0, 2.0], [1.0, 1.0, 3.0], 12);
        dag.upsert_part(2, "back", Durability::D1Geometry, ph2, [-1.0, -1.0, 5.0], [1.0, 1.0, 6.0], 12);
        dag.sync_dirty_parts();

        let hit = dag.query_occlusion_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None);
        assert_eq!(hit, Some((1, 2.0)));

        let hit_excl = dag.query_occlusion_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some(1));
        assert_eq!(hit_excl, Some((2, 5.0)));
    }
}
