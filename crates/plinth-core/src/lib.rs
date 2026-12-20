//! Plinth Core: pure-Rust, zero-dependency, Y-up meter 3D geometry & glTF 2.0 kernel.

pub mod glb;
pub mod plinthbin;
pub mod scene_spec;

use std::f64::consts::PI;
use std::fmt::Write as _;

/// Double-precision 3D vector (canonical right-handed Y-up meters).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    pub fn len_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn len(self) -> f64 {
        self.len_sq().sqrt()
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-12 {
            self.scale(1.0 / l)
        } else {
            Self::Y
        }
    }

    #[inline]
    pub fn lerp(self, o: Self, t: f64) -> Self {
        self.add(o.sub(self).scale(t))
    }

    #[inline]
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }

    #[inline]
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }

    #[inline]
    pub fn to_f32_array(self) -> [f32; 3] {
        [self.x as f32, self.y as f32, self.z as f32]
    }

    /// Rotate around an arbitrary unit axis by angle `rad` (Rodrigues formula).
    pub fn rotate_axis(self, axis: Self, rad: f64) -> Self {
        let k = axis.normalize();
        let (s, c) = rad.sin_cos();
        self.scale(c)
            .add(k.cross(self).scale(s))
            .add(k.scale(k.dot(self) * (1.0 - c)))
    }
}

/// Axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }

    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }

    pub fn expand(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn center(&self) -> Vec3 {
        self.min.add(self.max).scale(0.5)
    }

    pub fn size(&self) -> Vec3 {
        self.max.sub(self.min)
    }

    /// Signed clearance between two AABBs (negative = penetration depth along min axis).
    pub fn clearance_to(&self, other: &Aabb) -> f64 {
        let dx = (self.min.x - other.max.x).max(other.min.x - self.max.x);
        let dy = (self.min.y - other.max.y).max(other.min.y - self.max.y);
        let dz = (self.min.z - other.max.z).max(other.min.z - self.max.z);
        if dx <= 0.0 && dy <= 0.0 && dz <= 0.0 {
            dx.max(dy).max(dz)
        } else {
            let px = dx.max(0.0);
            let py = dy.max(0.0);
            let pz = dz.max(0.0);
            (px * px + py * py + pz * pz).sqrt()
        }
    }
}

/// FNV-1a 64-bit offset basis.
pub const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime multiplier.
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Feeds `bytes` into an existing FNV-1a 64-bit hash state.
#[inline]
pub fn fnv1a_64_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

/// Appends a JSON-quoted string to `out`, escaping quotes, backslashes, and control characters.
pub fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Appends a JSON number to `out` (non-finite values become `0.0`, integer floats keep `.0`).
pub fn push_json_f64(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push_str("0.0");
        return;
    }
    if v == 0.0 {
        out.push_str("0.0");
        return;
    }
    // Fast stack-formatted path for common bounded floats (exact to 1e-6, avoids core::fmt::float).
    let av = v.abs();
    if av >= 1e-4 && av < 1e9 {
        let scaled = (av * 1_000_000.0).round();
        if (scaled * 1e-6 - av).abs() <= 1e-11 * av.max(1.0) {
            let mut n = scaled as u64;
            if v < 0.0 {
                out.push('-');
            }
            let int_part = n / 1_000_000;
            let mut frac = (n % 1_000_000) as u32;
            let mut buf = [0u8; 20];
            let mut len = 0usize;
            if int_part == 0 {
                buf[0] = b'0';
                len = 1;
            } else {
                n = int_part;
                while n > 0 {
                    buf[len] = b'0' + (n % 10) as u8;
                    n /= 10;
                    len += 1;
                }
                buf[..len].reverse();
            }
            out.push_str(std::str::from_utf8(&buf[..len]).unwrap());
            out.push('.');
            if frac == 0 {
                out.push('0');
            } else {
                let mut fbuf = [b'0'; 6];
                for i in (0..6).rev() {
                    fbuf[i] = b'0' + (frac % 10) as u8;
                    frac /= 10;
                }
                let mut flen = 6;
                while flen > 1 && fbuf[flen - 1] == b'0' {
                    flen -= 1;
                }
                out.push_str(std::str::from_utf8(&fbuf[..flen]).unwrap());
            }
            return;
        }
    }
    let start = out.len();
    let _ = write!(out, "{v}");
    if !out[start..].bytes().any(|b| b == b'.' || b == b'e' || b == b'E') {
        out.push_str(".0");
    }
}

#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Normalizes an `f32` 3-vector, falling back to `+Y` (`[0.0, 1.0, 0.0]`) if degenerate.
#[inline]
pub fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l2 = dot3(v, v);
    if l2 > 1e-20 && l2.is_finite() {
        let inv = 1.0 / l2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Deterministic XorShift64* PRNG with named stream forking.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    pub fn fork(&self, label: &str) -> Self {
        Self::new(fnv1a_64_bytes(self.state ^ FNV1A_64_OFFSET, label.as_bytes()))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn range(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64()
    }
}

/// Linear RGBA color with Björn Ottosson OKLab perceptual mixing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Color {
    pub rgba: [f32; 4],
}

impl Color {
    pub const WHITE: Self = Self { rgba: [1.0, 1.0, 1.0, 1.0] };

    pub fn from_hex(hex: u32) -> Self {
        let sr = ((hex >> 16) & 0xFF) as f32 / 255.0;
        let sg = ((hex >> 8) & 0xFF) as f32 / 255.0;
        let sb = (hex & 0xFF) as f32 / 255.0;
        Self {
            rgba: [srgb_to_linear(sr), srgb_to_linear(sg), srgb_to_linear(sb), 1.0],
        }
    }

    pub fn mix_oklab(a: Self, b: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let la = linear_rgb_to_oklab(a.rgba[0], a.rgba[1], a.rgba[2]);
        let lb = linear_rgb_to_oklab(b.rgba[0], b.rgba[1], b.rgba[2]);
        let l = la[0] + (lb[0] - la[0]) * t;
        let ca = la[1] + (lb[1] - la[1]) * t;
        let cb = la[2] + (lb[2] - la[2]) * t;
        let [r, g, bl] = oklab_to_linear_rgb(l, ca, cb);
        let alpha = a.rgba[3] + (b.rgba[3] - a.rgba[3]) * t;
        Self {
            rgba: [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), bl.clamp(0.0, 1.0), alpha],
        }
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_rgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let l = (0.41222147 * r + 0.53633254 * g + 0.05144599 * b).cbrt();
    let m = (0.21190350 * r + 0.68069955 * g + 0.10739696 * b).cbrt();
    let s = (0.08830246 * r + 0.28171884 * g + 0.62997870 * b).cbrt();
    [
        0.21045426 * l + 0.79361779 * m - 0.00407205 * s,
        1.97799850 * l - 2.42859221 * m + 0.45059371 * s,
        0.02590404 * l + 0.78277177 * m - 0.80867577 * s,
    ]
}

fn oklab_to_linear_rgb(l: f32, a: f32, b: f32) -> [f32; 3] {
    let l_ = (l + 0.39633778 * a + 0.21580376 * b).powi(3);
    let m_ = (l - 0.10556135 * a - 0.06385417 * b).powi(3);
    let s_ = (l - 0.08948418 * a - 1.29148555 * b).powi(3);
    [
        4.07674166 * l_ - 3.30771159 * m_ + 0.23096993 * s_,
        -1.26843800 * l_ + 2.60975740 * m_ - 0.34131940 * s_,
        -0.00419609 * l_ - 0.70341861 * m_ + 1.70761470 * s_,
    ]
}

/// PBR material definition for glTF 2.0 export.
#[derive(Debug, Clone)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: [f32; 3],
    pub opacity: f32,
    pub double_sided: bool,
}

impl Material {
    pub fn matte(name: impl Into<String>, hex: u32, roughness: f32) -> Self {
        Self {
            name: name.into(),
            base_color: Color::from_hex(hex).rgba,
            roughness: roughness.clamp(0.04, 1.0),
            metallic: 0.0,
            emissive: [0.0; 3],
            opacity: 1.0,
            double_sided: false,
        }
    }

    pub fn foliage(name: impl Into<String>, hex: u32) -> Self {
        Self {
            name: name.into(),
            base_color: Color::from_hex(hex).rgba,
            roughness: 0.55,
            metallic: 0.0,
            emissive: [0.0; 3],
            opacity: 1.0,
            double_sided: true,
        }
    }

    pub fn metal(name: impl Into<String>, hex: u32, roughness: f32) -> Self {
        Self {
            name: name.into(),
            base_color: Color::from_hex(hex).rgba,
            roughness: roughness.clamp(0.04, 1.0),
            metallic: 0.85,
            emissive: [0.0; 3],
            opacity: 1.0,
            double_sided: false,
        }
    }
}

/// Semantic part role for structural linting and interior cutaway views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartRole {
    Solid,
    Floor,
    Wall,
    Roof,
    Prop,
    Foliage,
}

/// Indexed triangle mesh in f64 with per-vertex normals, linear RGBA colors, and per-triangle material IDs.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub colors: Vec<[f32; 4]>,
    pub triangles: Vec<[u32; 3]>,
    pub material_ids: Vec<u32>,
}

impl Mesh {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_vertex(&mut self, pos: Vec3, normal: Vec3, color: [f32; 4]) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push(pos);
        self.normals.push(normal);
        self.colors.push(color);
        idx
    }

    pub fn push_triangle(&mut self, a: u32, b: u32, c: u32, mat_id: u32) {
        debug_assert!((a as usize) < self.positions.len());
        debug_assert!((b as usize) < self.positions.len());
        debug_assert!((c as usize) < self.positions.len());
        self.triangles.push([a, b, c]);
        self.material_ids.push(mat_id);
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    pub fn aabb(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for &p in &self.positions {
            bb.expand(p);
        }
        bb
    }

    pub fn recompute_normals(&mut self) {
        self.normals.clear();
        self.normals.resize(self.positions.len(), Vec3::ZERO);
        for &[a, b, c] in &self.triangles {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            let pc = self.positions[c as usize];
            let fnrm = pb.sub(pa).cross(pc.sub(pa));
            self.normals[a as usize] = self.normals[a as usize].add(fnrm);
            self.normals[b as usize] = self.normals[b as usize].add(fnrm);
            self.normals[c as usize] = self.normals[c as usize].add(fnrm);
        }
        for n in &mut self.normals {
            *n = n.normalize();
        }
    }

    /// Baked stylization pass inspired by KILN `shade: { cavity, top, under }`.
    /// Modulates vertex `COLOR_0` by world-normal up/down bias and height gradient.
    pub fn apply_stylized_shade(&mut self, top_boost: f32, under_darken: f32, height_ao: f32) {
        let bb = self.aabb();
        let h = (bb.max.y - bb.min.y).max(1e-5);
        for i in 0..self.positions.len() {
            let ny = self.normals[i].y as f32;
            let hy = ((self.positions[i].y - bb.min.y) / h) as f32;
            let mut factor = 1.0f32;
            if ny > 0.0 {
                factor += ny * top_boost;
            } else {
                factor -= (-ny) * under_darken;
            }
            factor *= 1.0 - height_ao * (1.0 - hy.clamp(0.0, 1.0));
            let c = &mut self.colors[i];
            c[0] = (c[0] * factor).clamp(0.0, 1.0);
            c[1] = (c[1] * factor).clamp(0.0, 1.0);
            c[2] = (c[2] * factor).clamp(0.0, 1.0);
        }
    }

    pub fn translate(&mut self, delta: Vec3) {
        for p in &mut self.positions {
            *p = p.add(delta);
        }
    }

    pub fn scale(&mut self, s: Vec3) {
        for p in &mut self.positions {
            p.x *= s.x;
            p.y *= s.y;
            p.z *= s.z;
        }
        self.recompute_normals();
    }

    pub fn rotate_y(&mut self, rad: f64) {
        let (s, c) = rad.sin_cos();
        for p in &mut self.positions {
            let nx = p.x * c + p.z * s;
            let nz = -p.x * s + p.z * c;
            p.x = nx;
            p.z = nz;
        }
        for n in &mut self.normals {
            let nx = n.x * c + n.z * s;
            let nz = -n.x * s + n.z * c;
            n.x = nx;
            n.z = nz;
        }
    }

    pub fn merge(&mut self, other: &Mesh) {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        self.normals.extend_from_slice(&other.normals);
        self.colors.extend_from_slice(&other.colors);
        for &[a, b, c] in &other.triangles {
            self.triangles.push([a + base, b + base, c + base]);
        }
        self.material_ids.extend_from_slice(&other.material_ids);
    }
}

/// Named scene part with semantic role and PBR material.
#[derive(Debug, Clone)]
pub struct ScenePart {
    pub name: String,
    pub role: PartRole,
    pub mesh: Mesh,
    pub material: Material,
}

/// Multi-part scene container.
#[derive(Debug, Clone, Default)]
pub struct Scene {
    pub parts: Vec<ScenePart>,
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_part(
        &mut self,
        name: impl Into<String>,
        role: PartRole,
        mesh: Mesh,
        material: Material,
    ) {
        self.parts.push(ScenePart {
            name: name.into(),
            role,
            mesh,
            material,
        });
    }

    pub fn total_vertices(&self) -> usize {
        self.parts.iter().map(|p| p.mesh.vertex_count()).sum()
    }

    pub fn total_triangles(&self) -> usize {
        self.parts.iter().map(|p| p.mesh.triangle_count()).sum()
    }

    pub fn world_bbox(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for part in &self.parts {
            for &p in &part.mesh.positions {
                bb.expand(p);
            }
        }
        bb
    }

    pub fn export_glb(&self, path: &std::path::Path) -> std::io::Result<()> {
        glb::write_scene_glb(self, path)
    }
}

/// Clean-room procedural primitives (grounded at y = 0 unless noted).
pub mod primitives {
    use super::*;

    /// Grounded axis-aligned box: X in [-w/2, w/2], Y in [0, h], Z in [-d/2, d/2].
    pub fn box_grounded(w: f64, h: f64, d: f64, mat_id: u32) -> Mesh {
        assert!(w > 0.0 && h > 0.0 && d > 0.0, "box dimensions must be positive");
        let hw = w * 0.5;
        let hd = d * 0.5;
        let mut m = Mesh::new();
        let faces: [([Vec3; 4], Vec3); 6] = [
            // +Y top
            ([Vec3::new(-hw, h, hd), Vec3::new(hw, h, hd), Vec3::new(hw, h, -hd), Vec3::new(-hw, h, -hd)], Vec3::Y),
            // -Y bottom
            ([Vec3::new(-hw, 0.0, -hd), Vec3::new(hw, 0.0, -hd), Vec3::new(hw, 0.0, hd), Vec3::new(-hw, 0.0, hd)], Vec3::new(0.0, -1.0, 0.0)),
            // +Z front
            ([Vec3::new(-hw, 0.0, hd), Vec3::new(hw, 0.0, hd), Vec3::new(hw, h, hd), Vec3::new(-hw, h, hd)], Vec3::Z),
            // -Z back
            ([Vec3::new(hw, 0.0, -hd), Vec3::new(-hw, 0.0, -hd), Vec3::new(-hw, h, -hd), Vec3::new(hw, h, -hd)], Vec3::new(0.0, 0.0, -1.0)),
            // +X right
            ([Vec3::new(hw, 0.0, hd), Vec3::new(hw, 0.0, -hd), Vec3::new(hw, h, -hd), Vec3::new(hw, h, hd)], Vec3::X),
            // -X left
            ([Vec3::new(-hw, 0.0, -hd), Vec3::new(-hw, 0.0, hd), Vec3::new(-hw, h, hd), Vec3::new(-hw, h, -hd)], Vec3::new(-1.0, 0.0, 0.0)),
        ];
        for (verts, nrm) in faces {
            let base = m.vertex_count() as u32;
            for v in verts {
                m.push_vertex(v, nrm, Color::WHITE.rgba);
            }
            m.push_triangle(base, base + 1, base + 2, mat_id);
            m.push_triangle(base, base + 2, base + 3, mat_id);
        }
        m
    }

    /// Grounded frustum/cylinder: Y in [0, height].
    pub fn cylinder_grounded(r_bottom: f64, r_top: f64, height: f64, segs: usize, mat_id: u32) -> Mesh {
        assert!(segs >= 3 && height > 0.0);
        let mut m = Mesh::new();
        // Side wall
        for i in 0..segs {
            let a0 = (i as f64) * 2.0 * PI / (segs as f64);
            let a1 = ((i + 1) as f64) * 2.0 * PI / (segs as f64);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = Vec3::new(r_bottom * c0, 0.0, r_bottom * s0);
            let p1 = Vec3::new(r_bottom * c1, 0.0, r_bottom * s1);
            let p2 = Vec3::new(r_top * c1, height, r_top * s1);
            let p3 = Vec3::new(r_top * c0, height, r_top * s0);
            let n0 = Vec3::new(c0, 0.0, s0);
            let n1 = Vec3::new(c1, 0.0, s1);
            let base = m.vertex_count() as u32;
            m.push_vertex(p0, n0, Color::WHITE.rgba);
            m.push_vertex(p1, n1, Color::WHITE.rgba);
            m.push_vertex(p2, n1, Color::WHITE.rgba);
            m.push_vertex(p3, n0, Color::WHITE.rgba);
            m.push_triangle(base, base + 2, base + 1, mat_id);
            m.push_triangle(base, base + 3, base + 2, mat_id);
        }
        // Top cap
        let tc = m.push_vertex(Vec3::new(0.0, height, 0.0), Vec3::Y, Color::WHITE.rgba);
        for i in 0..segs {
            let a0 = (i as f64) * 2.0 * PI / (segs as f64);
            let a1 = ((i + 1) as f64) * 2.0 * PI / (segs as f64);
            let v0 = m.push_vertex(Vec3::new(r_top * a0.cos(), height, r_top * a0.sin()), Vec3::Y, Color::WHITE.rgba);
            let v1 = m.push_vertex(Vec3::new(r_top * a1.cos(), height, r_top * a1.sin()), Vec3::Y, Color::WHITE.rgba);
            m.push_triangle(tc, v1, v0, mat_id);
        }
        // Bottom cap
        let bc = m.push_vertex(Vec3::ZERO, Vec3::new(0.0, -1.0, 0.0), Color::WHITE.rgba);
        for i in 0..segs {
            let a0 = (i as f64) * 2.0 * PI / (segs as f64);
            let a1 = ((i + 1) as f64) * 2.0 * PI / (segs as f64);
            let v0 = m.push_vertex(Vec3::new(r_bottom * a0.cos(), 0.0, r_bottom * a0.sin()), Vec3::new(0.0, -1.0, 0.0), Color::WHITE.rgba);
            let v1 = m.push_vertex(Vec3::new(r_bottom * a1.cos(), 0.0, r_bottom * a1.sin()), Vec3::new(0.0, -1.0, 0.0), Color::WHITE.rgba);
            m.push_triangle(bc, v0, v1, mat_id);
        }
        m
    }

    /// UV sphere centered at origin.
    pub fn sphere(radius: f64, rings: usize, sectors: usize, mat_id: u32) -> Mesh {
        assert!(rings >= 2 && sectors >= 3 && radius > 0.0);
        let mut m = Mesh::new();
        for r in 0..=rings {
            let phi = PI * (r as f64) / (rings as f64);
            let y = radius * phi.cos();
            let rr = radius * phi.sin();
            for s in 0..=sectors {
                let theta = 2.0 * PI * (s as f64) / (sectors as f64);
                let pos = Vec3::new(rr * theta.cos(), y, rr * theta.sin());
                m.push_vertex(pos, pos.normalize(), Color::WHITE.rgba);
            }
        }
        let stride = (sectors + 1) as u32;
        for r in 0..rings as u32 {
            for s in 0..sectors as u32 {
                let i0 = r * stride + s;
                let i1 = i0 + 1;
                let i2 = (r + 1) * stride + s;
                let i3 = i2 + 1;
                if r > 0 {
                    m.push_triangle(i0, i2, i1, mat_id);
                }
                if r + 1 < rings as u32 {
                    m.push_triangle(i1, i2, i3, mat_id);
                }
            }
        }
        m
    }

    /// Sweep a circular cross-section along a polyline using twist-free Parallel Transport (Bishop) frames.
    pub fn sweep_tube_bishop(path: &[Vec3], radii: &[f64], sides: usize, color: [f32; 4], mat_id: u32) -> Mesh {
        assert!(path.len() >= 2 && path.len() == radii.len() && sides >= 3);
        let mut m = Mesh::new();
        let n = path.len();
        let mut tangents = Vec::with_capacity(n);
        for i in 0..n {
            let t = if i == 0 {
                path[1].sub(path[0])
            } else if i == n - 1 {
                path[n - 1].sub(path[n - 2])
            } else {
                path[i + 1].sub(path[i - 1])
            };
            tangents.push(t.normalize());
        }

        // Initial frame perpendicular to tangents[0]
        let t0 = tangents[0];
        let seed = if t0.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let mut u = t0.cross(seed).normalize();
        let mut v = t0.cross(u).normalize();

        for i in 0..n {
            if i > 0 {
                let prev_t = tangents[i - 1];
                let cur_t = tangents[i];
                let axis = prev_t.cross(cur_t);
                let sin_a = axis.len();
                let cos_a = prev_t.dot(cur_t).clamp(-1.0, 1.0);
                if sin_a > 1e-8 {
                    let angle = sin_a.atan2(cos_a);
                    u = u.rotate_axis(axis, angle).normalize();
                    v = cur_t.cross(u).normalize();
                }
            }
            let r = radii[i];
            for s in 0..sides {
                let ang = 2.0 * PI * (s as f64) / (sides as f64);
                let dir = u.scale(ang.cos()).add(v.scale(ang.sin()));
                let pos = path[i].add(dir.scale(r));
                m.push_vertex(pos, dir.normalize(), color);
            }
        }

        let sides_u = sides as u32;
        for i in 0..(n - 1) as u32 {
            for s in 0..sides_u {
                let sn = (s + 1) % sides_u;
                let a = i * sides_u + s;
                let b = i * sides_u + sn;
                let c = (i + 1) * sides_u + sn;
                let d = (i + 1) * sides_u + s;
                m.push_triangle(a, b, c, mat_id);
                m.push_triangle(a, c, d, mat_id);
            }
        }
        m
    }

    /// Y-up capsule centered at origin: cylindrical body of `height` plus two hemispherical caps of `radius`.
    pub fn capsule(radius: f64, height: f64, rings: usize, sectors: usize, mat_id: u32) -> Mesh {
        assert!(radius > 0.0 && height >= 0.0 && rings >= 2 && sectors >= 3);
        let half_h = height * 0.5;
        let hemi = (rings / 2).max(1);
        let mut m = Mesh::new();

        // Rings from top pole (+half_h + radius) down to bottom pole (-half_h - radius).
        // Middle splits into top-equator (+half_h) and bottom-equator (-half_h).
        let mut ring_info: Vec<(f64, f64)> = Vec::with_capacity(hemi * 2 + 2);
        for i in 0..=hemi {
            let phi = (PI * 0.5) * (i as f64) / (hemi as f64); // 0 -> PI/2
            ring_info.push((phi, half_h));
        }
        for i in 0..=hemi {
            let phi = (PI * 0.5) + (PI * 0.5) * (i as f64) / (hemi as f64); // PI/2 -> PI
            ring_info.push((phi, -half_h));
        }

        let n_rings = ring_info.len();
        for &(phi, y_off) in &ring_info {
            let ny = phi.cos();
            let rr = phi.sin();
            let y = y_off + radius * ny;
            for s in 0..=sectors {
                let theta = 2.0 * PI * (s as f64) / (sectors as f64);
                let nx = rr * theta.cos();
                let nz = rr * theta.sin();
                let pos = Vec3::new(radius * nx, y, radius * nz);
                let nrm = Vec3::new(nx, ny, nz).normalize();
                m.push_vertex(pos, nrm, Color::WHITE.rgba);
            }
        }

        let stride = (sectors + 1) as u32;
        for r in 0..(n_rings - 1) as u32 {
            for s in 0..sectors as u32 {
                let i0 = r * stride + s;
                let i1 = i0 + 1;
                let i2 = (r + 1) * stride + s;
                let i3 = i2 + 1;
                if r > 0 {
                    m.push_triangle(i0, i2, i1, mat_id);
                }
                if r + 1 < (n_rings - 1) as u32 {
                    m.push_triangle(i1, i2, i3, mat_id);
                }
            }
        }
        m
    }

    /// Y-up torus centered at origin lying in the XZ plane.
    pub fn torus(major_r: f64, minor_r: f64, major_segs: usize, minor_segs: usize, mat_id: u32) -> Mesh {
        assert!(major_r > 0.0 && minor_r > 0.0 && major_segs >= 3 && minor_segs >= 3);
        let mut m = Mesh::new();
        for i in 0..=major_segs {
            let u = 2.0 * PI * (i as f64) / (major_segs as f64);
            let (su, cu) = u.sin_cos();
            let center = Vec3::new(major_r * cu, 0.0, major_r * su);
            for j in 0..=minor_segs {
                let v = 2.0 * PI * (j as f64) / (minor_segs as f64);
                let (sv, cv) = v.sin_cos();
                let nrm = Vec3::new(cv * cu, sv, cv * su).normalize();
                let pos = center.add(nrm.scale(minor_r));
                m.push_vertex(pos, nrm, Color::WHITE.rgba);
            }
        }
        let stride = (minor_segs + 1) as u32;
        for i in 0..major_segs as u32 {
            for j in 0..minor_segs as u32 {
                let a = i * stride + j;
                let b = (i + 1) * stride + j;
                let c = (i + 1) * stride + (j + 1);
                let d = i * stride + (j + 1);
                m.push_triangle(a, b, c, mat_id);
                m.push_triangle(a, c, d, mat_id);
            }
        }
        m
    }

    /// Y-up thick annulus (ring / washer) centered at origin: Y in [-height/2, height/2].
    pub fn annulus(r_inner: f64, r_outer: f64, height: f64, segs: usize, mat_id: u32) -> Mesh {
        assert!(r_inner >= 0.0 && r_outer > r_inner && height > 0.0 && segs >= 3);
        let half_h = height * 0.5;
        let mut m = Mesh::new();
        for i in 0..segs {
            let a0 = 2.0 * PI * (i as f64) / (segs as f64);
            let a1 = 2.0 * PI * ((i + 1) as f64) / (segs as f64);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();

            // Outer wall
            let n0 = Vec3::new(c0, 0.0, s0);
            let n1 = Vec3::new(c1, 0.0, s1);
            let b = m.vertex_count() as u32;
            m.push_vertex(Vec3::new(r_outer * c0, -half_h, r_outer * s0), n0, Color::WHITE.rgba);
            m.push_vertex(Vec3::new(r_outer * c1, -half_h, r_outer * s1), n1, Color::WHITE.rgba);
            m.push_vertex(Vec3::new(r_outer * c1, half_h, r_outer * s1), n1, Color::WHITE.rgba);
            m.push_vertex(Vec3::new(r_outer * c0, half_h, r_outer * s0), n0, Color::WHITE.rgba);
            m.push_triangle(b, b + 2, b + 1, mat_id);
            m.push_triangle(b, b + 3, b + 2, mat_id);

            // Inner wall (normals point inward toward Y axis)
            if r_inner > 1e-12 {
                let in0 = Vec3::new(-c0, 0.0, -s0);
                let in1 = Vec3::new(-c1, 0.0, -s1);
                let b = m.vertex_count() as u32;
                m.push_vertex(Vec3::new(r_inner * c0, -half_h, r_inner * s0), in0, Color::WHITE.rgba);
                m.push_vertex(Vec3::new(r_inner * c1, -half_h, r_inner * s1), in1, Color::WHITE.rgba);
                m.push_vertex(Vec3::new(r_inner * c1, half_h, r_inner * s1), in1, Color::WHITE.rgba);
                m.push_vertex(Vec3::new(r_inner * c0, half_h, r_inner * s0), in0, Color::WHITE.rgba);
                m.push_triangle(b, b + 1, b + 2, mat_id);
                m.push_triangle(b, b + 2, b + 3, mat_id);
            }

            // Top cap (+Y)
            let b = m.vertex_count() as u32;
            m.push_vertex(Vec3::new(r_inner * c0, half_h, r_inner * s0), Vec3::Y, Color::WHITE.rgba);
            m.push_vertex(Vec3::new(r_outer * c0, half_h, r_outer * s0), Vec3::Y, Color::WHITE.rgba);
            m.push_vertex(Vec3::new(r_outer * c1, half_h, r_outer * s1), Vec3::Y, Color::WHITE.rgba);
            m.push_vertex(Vec3::new(r_inner * c1, half_h, r_inner * s1), Vec3::Y, Color::WHITE.rgba);
            m.push_triangle(b, b + 2, b + 1, mat_id);
            m.push_triangle(b, b + 3, b + 2, mat_id);

            // Bottom cap (-Y)
            let ny = Vec3::new(0.0, -1.0, 0.0);
            let b = m.vertex_count() as u32;
            m.push_vertex(Vec3::new(r_inner * c0, -half_h, r_inner * s0), ny, Color::WHITE.rgba);
            m.push_vertex(Vec3::new(r_outer * c0, -half_h, r_outer * s0), ny, Color::WHITE.rgba);
            m.push_vertex(Vec3::new(r_outer * c1, -half_h, r_outer * s1), ny, Color::WHITE.rgba);
            m.push_vertex(Vec3::new(r_inner * c1, -half_h, r_inner * s1), ny, Color::WHITE.rgba);
            m.push_triangle(b, b + 1, b + 2, mat_id);
            m.push_triangle(b, b + 2, b + 3, mat_id);
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklab_midpoint_stays_in_gamut() {
        let a = Color::from_hex(0xD9381E);
        let b = Color::from_hex(0x145A5A);
        let mid = Color::mix_oklab(a, b, 0.5);
        for c in mid.rgba {
            assert!((0.0..=1.0).contains(&c));
        }
    }

    #[test]
    fn bishop_tube_has_valid_bounds_and_tris() {
        let path = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.1, 0.5, 0.05),
            Vec3::new(-0.05, 1.0, 0.2),
        ];
        let radii = vec![0.04, 0.025, 0.01];
        let mesh = primitives::sweep_tube_bishop(&path, &radii, 8, Color::WHITE.rgba, 0);
        assert_eq!(mesh.vertex_count(), 24);
        assert_eq!(mesh.triangle_count(), 32);
        assert!(mesh.aabb().is_valid());
    }

    #[test]
    fn aabb_clearance_detects_gap_and_overlap() {
        let a = primitives::box_grounded(1.0, 1.0, 1.0, 0).aabb();
        let mut b_mesh = primitives::box_grounded(1.0, 1.0, 1.0, 0);
        b_mesh.translate(Vec3::new(1.5, 0.0, 0.0));
        assert!((a.clearance_to(&b_mesh.aabb()) - 0.5).abs() < 1e-9);
        b_mesh.translate(Vec3::new(-0.7, 0.0, 0.0));
        assert!(a.clearance_to(&b_mesh.aabb()) < 0.0);
    }

    #[test]
    fn shared_helpers_hash_json_and_vec3() {
        assert_eq!(fnv1a_64_bytes(FNV1A_64_OFFSET, b""), FNV1A_64_OFFSET);
        assert_eq!(
            fnv1a_64_bytes(FNV1A_64_OFFSET, b"plinth"),
            fnv1a_64_bytes(fnv1a_64_bytes(FNV1A_64_OFFSET, b"pli"), b"nth")
        );

        let mut s = String::new();
        push_json_str(&mut s, "a\"b\\c\n\r\t\u{08}\u{0c}\u{01}");
        assert_eq!(s, "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001\"");

        s.clear();
        push_json_f64(&mut s, 3.0);
        s.push(',');
        push_json_f64(&mut s, 1.25);
        s.push(',');
        push_json_f64(&mut s, f64::NAN);
        s.push(',');
        push_json_f64(&mut s, f64::INFINITY);
        s.push(',');
        push_json_f64(&mut s, -0.0);
        assert_eq!(s, "3.0,1.25,0.0,0.0,0.0");

        let x = [1.0f32, 0.0, 0.0];
        let y = [0.0f32, 1.0, 0.0];
        assert_eq!(cross3(x, y), [0.0, 0.0, 1.0]);
        assert_eq!(dot3(x, y), 0.0);
        assert_eq!(sub3([3.0, 2.0, 1.0], [1.0, 2.0, 3.0]), [2.0, 0.0, -2.0]);
        let n = normalize3([3.0, 4.0, 0.0]);
        assert!((n[0] - 0.6).abs() < 1e-6 && (n[1] - 0.8).abs() < 1e-6);
        assert_eq!(normalize3([0.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn capsule_torus_annulus_bounds_and_normals() {
        let cap = primitives::capsule(0.5, 1.0, 12, 16, 0);
        let cbb = cap.aabb();
        assert!(cbb.is_valid());
        assert!((cbb.max.y - 1.0).abs() < 1e-6);
        assert!((cbb.min.y + 1.0).abs() < 1e-6);
        assert!((cbb.max.x - 0.5).abs() < 1e-6);
        assert!(cap.normals.iter().all(|n| (n.len() - 1.0).abs() < 1e-5));

        let tor = primitives::torus(2.0, 0.5, 16, 12, 0);
        let tbb = tor.aabb();
        assert!(tbb.is_valid());
        assert!((tbb.max.x - 2.5).abs() < 1e-6);
        assert!((tbb.max.y - 0.5).abs() < 1e-6);
        assert!((tbb.min.y + 0.5).abs() < 1e-6);
        assert!(tor.normals.iter().all(|n| (n.len() - 1.0).abs() < 1e-5));

        let ann = primitives::annulus(1.0, 2.0, 0.4, 24, 0);
        let abb = ann.aabb();
        assert!(abb.is_valid());
        assert!((abb.max.y - 0.2).abs() < 1e-6);
        assert!((abb.min.y + 0.2).abs() < 1e-6);
        assert!((abb.max.x - 2.0).abs() < 1e-6);

        let mut scene = Scene::new();
        scene.add_part("cap", PartRole::Prop, cap, Material::matte("m", 0xFFFFFF, 0.5));
        let sbb = scene.world_bbox();
        assert!(sbb.is_valid());
        assert!((sbb.max.y - 1.0).abs() < 1e-6);
    }
}
