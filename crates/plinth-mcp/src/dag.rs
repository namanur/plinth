//! Minimal incremental scene revision DAG and Unix-socket JSON-RPC 2.0 daemon.
// shortcut: revision-only metadata tracker; wire real geometry/render invalidation when live MCP rendering is implemented

#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
pub enum Durability {
    D0Static = 0,
    D1Geometry = 1,
    D2Camera = 2,
}

/// Deterministic pure-Rust 128-bit FNV-1a hasher.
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
        self.write_bytes(&quantize_dmm_i32(meters).to_le_bytes());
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

/// Quantizes meters to 0.1 mm ticks (10_000 per meter); non-finite values map to 0.
#[inline]
pub fn quantize_dmm_i32(meters: f64) -> i32 {
    if !meters.is_finite() {
        return 0;
    }
    (meters * 10_000.0)
        .round()
        .clamp(i32::MIN as f64, i32::MAX as f64) as i32
}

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

#[derive(Debug, Clone, PartialEq)]
pub struct PartEntry {
    pub id: u32,
    pub name: String,
    pub durability: Durability,
    pub param_hash: u128,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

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

#[derive(Debug, Clone)]
pub struct SceneDag {
    pub d0_rev: u64,
    pub d1_rev: u64,
    pub d2_rev: u64,
    pub global_revision: u64,
    pub parts: Vec<PartEntry>,
    pub camera: CameraState,
    pub camera_hash: u128,
    pub scene_hash: u128,
}

impl Default for SceneDag {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneDag {
    pub fn new() -> Self {
        let camera = CameraState::default();
        let camera_hash =
            compute_camera_hash(camera.position, camera.target, camera.up, camera.fov_deg);
        let mut dag = Self {
            d0_rev: 0,
            d1_rev: 0,
            d2_rev: 0,
            global_revision: 0,
            parts: Vec::new(),
            camera,
            camera_hash,
            scene_hash: 0,
        };
        dag.recompute_scene_hash();
        dag
    }

    pub fn upsert_part(
        &mut self,
        id: u32,
        name: &str,
        durability: Durability,
        aabb_min: [f32; 3],
        aabb_max: [f32; 3],
        tri_count: u32,
    ) -> bool {
        let param_hash =
            compute_part_param_hash(id, name, durability, aabb_min, aabb_max, tri_count);
        match self.parts.binary_search_by_key(&id, |p| p.id) {
            Ok(idx) => {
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
                let bump = entry.durability.min(durability);
                entry.name.clear();
                entry.name.push_str(name);
                entry.durability = durability;
                entry.param_hash = param_hash;
                entry.aabb_min = aabb_min;
                entry.aabb_max = aabb_max;
                entry.tri_count = tri_count;
                self.bump_tier(bump);
            }
            Err(idx) => {
                self.parts.insert(
                    idx,
                    PartEntry {
                        id,
                        name: name.to_string(),
                        durability,
                        param_hash,
                        aabb_min,
                        aabb_max,
                        tri_count,
                    },
                );
                self.bump_tier(durability);
            }
        }
        self.recompute_scene_hash();
        true
    }

    pub fn remove_part(&mut self, id: u32) -> bool {
        let Ok(idx) = self.parts.binary_search_by_key(&id, |p| p.id) else {
            return false;
        };
        let removed = self.parts.remove(idx);
        self.bump_tier(removed.durability);
        self.recompute_scene_hash();
        true
    }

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
        self.recompute_scene_hash();
        true
    }

    fn bump_tier(&mut self, durability: Durability) {
        self.global_revision = self.global_revision.wrapping_add(1);
        match durability {
            Durability::D0Static => self.d0_rev = self.d0_rev.wrapping_add(1),
            Durability::D1Geometry => self.d1_rev = self.d1_rev.wrapping_add(1),
            Durability::D2Camera => self.d2_rev = self.d2_rev.wrapping_add(1),
        }
    }

    fn recompute_scene_hash(&mut self) {
        let mut h = Hasher128::new();
        h.write_bytes(b"PLINTH_SCENE_REV_V1");
        h.write_u128(self.camera_hash);
        for p in &self.parts {
            h.write_u32(p.id);
            h.write_u8(p.durability as u8);
            h.write_u128(p.param_hash);
        }
        self.scene_hash = h.finish();
    }
}
