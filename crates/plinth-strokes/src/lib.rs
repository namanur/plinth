//! Plinth Strokes: pure-std Freestyle-style edge extraction, greedy polyline
//! chaining with normalized arc-length `t`, and JSON stroke export.

use std::fmt::Write as _;

use plinth_core::{Scene, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrokeKind {
    Crease,
    Boundary,
    MaterialSeam,
}

impl StrokeKind {
    #[inline]
    fn as_json_str(self) -> &'static str {
        match self {
            StrokeKind::Crease => "crease",
            StrokeKind::Boundary => "boundary",
            StrokeKind::MaterialSeam => "seam",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StrokePolyline {
    pub part: String,
    pub kind: StrokeKind,
    pub points: Vec<Vec3>,
    pub arc_t: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrokeConfig {
    pub crease_angle_deg: f64,
    pub include_boundaries: bool,
    pub include_material_seams: bool,
    pub max_chain_turn_deg: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QuantKey {
    x: i64,
    y: i64,
    z: i64,
}

const WELD_SCALE: f64 = 100_000.0;

#[inline]
fn quantize(p: Vec3) -> QuantKey {
    QuantKey {
        x: (p.x * WELD_SCALE).round() as i64,
        y: (p.y * WELD_SCALE).round() as i64,
        z: (p.z * WELD_SCALE).round() as i64,
    }
}

#[inline]
fn hash_quant(k: QuantKey) -> u64 {
    let mut h = (k.x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (k.y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (k.z as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 30)
}

#[inline]
fn hash_u64(k: u64) -> u64 {
    let mut h = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 30;
    h.wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

/// Fast open-addressing map: QuantKey -> u32 vertex id.
struct WeldMap {
    keys: Vec<QuantKey>,
    vals: Vec<u32>, // u32::MAX = empty
    mask: usize,
    len: usize,
}

impl WeldMap {
    fn with_capacity(cap_hint: usize) -> Self {
        let cap = (cap_hint.saturating_mul(2)).max(16).next_power_of_two();
        Self {
            keys: vec![QuantKey { x: 0, y: 0, z: 0 }; cap],
            vals: vec![u32::MAX; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![QuantKey { x: 0, y: 0, z: 0 }; new_cap];
        let mut new_vals = vec![u32::MAX; new_cap];
        for i in 0..=self.mask {
            let v = self.vals[i];
            if v != u32::MAX {
                let k = self.keys[i];
                let mut idx = (hash_quant(k) as usize) & new_mask;
                while new_vals[idx] != u32::MAX {
                    idx = (idx + 1) & new_mask;
                }
                new_keys[idx] = k;
                new_vals[idx] = v;
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
    }

    #[inline]
    fn get_or_insert(&mut self, k: QuantKey, next_id: u32) -> (u32, bool) {
        if (self.len + 1) * 10 >= (self.mask + 1) * 7 {
            self.grow();
        }
        let mut idx = (hash_quant(k) as usize) & self.mask;
        loop {
            let v = self.vals[idx];
            if v == u32::MAX {
                self.keys[idx] = k;
                self.vals[idx] = next_id;
                self.len += 1;
                return (next_id, true);
            }
            if self.keys[idx] == k {
                return (v, false);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FaceInfo {
    normal: Vec3,
    mat_id: u32,
}

const ZERO_FACE: FaceInfo = FaceInfo {
    normal: Vec3::ZERO,
    mat_id: 0,
};

#[derive(Clone, Copy)]
struct EdgeSlot {
    key: u64, // u64::MAX = empty
    count: u32,
    overflow_idx: u32, // u32::MAX = none
    f0: FaceInfo,
    f1: FaceInfo,
}

/// Fast open-addressing edge->faces table storing up to 2 faces inline.
struct EdgeMap {
    slots: Vec<EdgeSlot>,
    overflow: Vec<Vec<FaceInfo>>,
    mask: usize,
    len: usize,
}

impl EdgeMap {
    fn with_capacity(cap_hint: usize) -> Self {
        let cap = (cap_hint.saturating_mul(2)).max(16).next_power_of_two();
        Self {
            slots: vec![
                EdgeSlot {
                    key: u64::MAX,
                    count: 0,
                    overflow_idx: u32::MAX,
                    f0: ZERO_FACE,
                    f1: ZERO_FACE,
                };
                cap
            ],
            overflow: Vec::new(),
            mask: cap - 1,
            len: 0,
        }
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![
            EdgeSlot {
                key: u64::MAX,
                count: 0,
                overflow_idx: u32::MAX,
                f0: ZERO_FACE,
                f1: ZERO_FACE,
            };
            new_cap
        ];
        for s in &self.slots {
            if s.key != u64::MAX {
                let mut idx = (hash_u64(s.key) as usize) & new_mask;
                while new_slots[idx].key != u64::MAX {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = *s;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn push_face(&mut self, u: u32, v: u32, info: FaceInfo) {
        if (self.len + 1) * 10 >= (self.mask + 1) * 7 {
            self.grow();
        }
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        let key = ((a as u64) << 32) | (b as u64);
        let mut idx = (hash_u64(key) as usize) & self.mask;
        loop {
            let s = &mut self.slots[idx];
            if s.key == u64::MAX {
                s.key = key;
                s.count = 1;
                s.f0 = info;
                self.len += 1;
                return;
            }
            if s.key == key {
                match s.count {
                    1 => s.f1 = info,
                    2 => {
                        let oi = self.overflow.len() as u32;
                        self.overflow.push(vec![info]);
                        s.overflow_idx = oi;
                    }
                    _ => {
                        self.overflow[s.overflow_idx as usize].push(info);
                    }
                }
                s.count += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RawSegment {
    a: u32,
    b: u32,
}

#[inline]
fn unit_dir(from: Vec3, to: Vec3) -> Option<Vec3> {
    let d = to.sub(from);
    let l2 = d.x * d.x + d.y * d.y + d.z * d.z;
    if l2 > 1e-24 {
        let inv = 1.0 / l2.sqrt();
        Some(Vec3::new(d.x * inv, d.y * inv, d.z * inv))
    } else {
        None
    }
}

fn chain_segments(segments: &[RawSegment], positions: &[Vec3], max_turn_deg: f64) -> Vec<Vec<Vec3>> {
    let n_segs = segments.len();
    if n_segs == 0 {
        return Vec::new();
    }
    let n_verts = positions.len();

    // Build CSR adjacency list: O(V + E)
    let mut deg = vec![0u32; n_verts];
    for seg in segments {
        if seg.a != seg.b {
            deg[seg.a as usize] += 1;
            deg[seg.b as usize] += 1;
        }
    }
    let mut offsets = vec![0u32; n_verts + 1];
    for i in 0..n_verts {
        offsets[i + 1] = offsets[i] + deg[i];
    }
    let mut cursor = offsets[..n_verts].to_vec();
    let mut adj: Vec<(u32, u32)> = vec![(0, 0); offsets[n_verts] as usize];
    for (si, seg) in segments.iter().enumerate() {
        if seg.a != seg.b {
            let pa = cursor[seg.a as usize] as usize;
            adj[pa] = (si as u32, seg.b);
            cursor[seg.a as usize] += 1;
            let pb = cursor[seg.b as usize] as usize;
            adj[pb] = (si as u32, seg.a);
            cursor[seg.b as usize] += 1;
        }
    }

    let min_cos = ((max_turn_deg + 1e-9).clamp(0.0, 180.0)).to_radians().cos();
    let mut used = vec![false; n_segs];
    let mut chains = Vec::with_capacity(n_segs / 2 + 1);
    let mut next_start = 0usize;
    let mut head_ids: Vec<u32> = Vec::new();
    let mut tail_ids: Vec<u32> = Vec::new();

    loop {
        while next_start < n_segs && used[next_start] {
            next_start += 1;
        }
        if next_start >= n_segs {
            break;
        }
        let start = next_start;
        used[start] = true;
        next_start += 1;

        let sa = segments[start].a;
        let sb = segments[start].b;
        head_ids.clear();
        tail_ids.clear();
        tail_ids.push(sa);
        tail_ids.push(sb);

        let mut tail_in = unit_dir(positions[sa as usize], positions[sb as usize]).unwrap_or(Vec3::X);
        let mut head_in = unit_dir(positions[sb as usize], positions[sa as usize]).unwrap_or(Vec3::X);

        loop {
            let tail = *tail_ids.last().unwrap();
            let tail_pos = positions[tail as usize];
            let mut best_tail: Option<(u32, f64, f64, u32)> = None; // (seg_idx, cos_a, angle_deg, other)
            let range = offsets[tail as usize] as usize..offsets[tail as usize + 1] as usize;
            for &(si, other) in &adj[range] {
                if used[si as usize] {
                    continue;
                }
                let out_dir = match unit_dir(tail_pos, positions[other as usize]) {
                    Some(d) => d,
                    None => continue,
                };
                let cos_a = tail_in.dot(out_dir).clamp(-1.0, 1.0);
                if cos_a < min_cos - 1e-12 {
                    continue;
                }
                let angle = cos_a.acos().to_degrees();
                if angle > max_turn_deg + 1e-9 {
                    continue;
                }
                let better = match best_tail {
                    None => true,
                    Some((bi, _, ba, _)) => {
                        angle < ba - 1e-12 || ((angle - ba).abs() <= 1e-12 && si < bi)
                    }
                };
                if better {
                    best_tail = Some((si, cos_a, angle, other));
                }
            }

            if let Some((si, _, _, other)) = best_tail {
                used[si as usize] = true;
                tail_ids.push(other);
                tail_in = unit_dir(tail_pos, positions[other as usize]).unwrap_or(tail_in);
                continue;
            }

            let head = if let Some(&h) = head_ids.last() {
                h
            } else {
                tail_ids[0]
            };
            let head_pos = positions[head as usize];
            let mut best_head: Option<(u32, f64, f64, u32)> = None;
            let range = offsets[head as usize] as usize..offsets[head as usize + 1] as usize;
            for &(si, other) in &adj[range] {
                if used[si as usize] {
                    continue;
                }
                let out_dir = match unit_dir(head_pos, positions[other as usize]) {
                    Some(d) => d,
                    None => continue,
                };
                let cos_a = head_in.dot(out_dir).clamp(-1.0, 1.0);
                if cos_a < min_cos - 1e-12 {
                    continue;
                }
                let angle = cos_a.acos().to_degrees();
                if angle > max_turn_deg + 1e-9 {
                    continue;
                }
                let better = match best_head {
                    None => true,
                    Some((bi, _, ba, _)) => {
                        angle < ba - 1e-12 || ((angle - ba).abs() <= 1e-12 && si < bi)
                    }
                };
                if better {
                    best_head = Some((si, cos_a, angle, other));
                }
            }

            if let Some((si, _, _, other)) = best_head {
                used[si as usize] = true;
                head_ids.push(other);
                head_in = unit_dir(head_pos, positions[other as usize]).unwrap_or(head_in);
                continue;
            }

            break;
        }

        let mut pts = Vec::with_capacity(head_ids.len() + tail_ids.len());
        for &id in head_ids.iter().rev() {
            pts.push(positions[id as usize]);
        }
        for &id in &tail_ids {
            pts.push(positions[id as usize]);
        }
        chains.push(pts);
    }

    chains
}

#[inline]
fn compute_arc_t(points: &[Vec3]) -> Vec<f32> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }
    if n == 2 {
        let len_sq = points[1].sub(points[0]).len_sq();
        return if len_sq > 1e-24 {
            vec![0.0, 1.0]
        } else {
            vec![0.0, 1.0]
        };
    }
    let mut t = vec![0.0f32; n];
    let mut cum = 0.0f64;
    let mut acc = vec![0.0f64; n];
    for i in 1..n {
        cum += points[i].sub(points[i - 1]).len();
        acc[i] = cum;
    }
    if cum > 1e-12 {
        let inv = 1.0 / cum;
        for i in 1..(n - 1) {
            t[i] = (acc[i] * inv).clamp(0.0, 1.0) as f32;
        }
        t[n - 1] = 1.0;
    } else {
        t[n - 1] = 1.0;
    }
    t
}

fn extract_part_strokes(part: &plinth_core::ScenePart, cfg: &StrokeConfig) -> Vec<StrokePolyline> {
    let mesh = &part.mesh;
    if mesh.triangles.is_empty() || mesh.positions.is_empty() {
        return Vec::new();
    }

    let mut weld = WeldMap::with_capacity(mesh.positions.len());
    let mut welded_positions: Vec<Vec3> = Vec::with_capacity(mesh.positions.len());
    let mut vert_map: Vec<u32> = Vec::with_capacity(mesh.positions.len());

    for p in &mesh.positions {
        let key = quantize(*p);
        let next_id = welded_positions.len() as u32;
        let (id, inserted) = weld.get_or_insert(key, next_id);
        if inserted {
            welded_positions.push(*p);
        }
        vert_map.push(id);
    }

    let n_pos = mesh.positions.len();
    let mut edge_map = EdgeMap::with_capacity(mesh.triangles.len() * 2);

    for (ti, tri) in mesh.triangles.iter().enumerate() {
        let (v0, v1, v2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if v0 >= n_pos || v1 >= n_pos || v2 >= n_pos {
            continue;
        }
        let ia = vert_map[v0];
        let ib = vert_map[v1];
        let ic = vert_map[v2];
        let pa = welded_positions[ia as usize];
        let pb = welded_positions[ib as usize];
        let pc = welded_positions[ic as usize];
        let n = pb.sub(pa).cross(pc.sub(pa));
        let l2 = n.len_sq();
        let normal = if l2 > 1e-24 {
            let inv = 1.0 / l2.sqrt();
            Vec3::new(n.x * inv, n.y * inv, n.z * inv)
        } else {
            Vec3::Y
        };
        let mat_id = mesh.material_ids.get(ti).copied().unwrap_or(0);
        let info = FaceInfo { normal, mat_id };
        if ia != ib {
            edge_map.push_face(ia, ib, info);
        }
        if ib != ic {
            edge_map.push_face(ib, ic, info);
        }
        if ic != ia {
            edge_map.push_face(ic, ia, info);
        }
    }

    let crease_cos_thresh = ((cfg.crease_angle_deg - 1e-9).max(0.0)).to_radians().cos();
    let mut crease_segments: Vec<RawSegment> = Vec::new();
    let mut boundary_segments: Vec<RawSegment> = Vec::new();
    let mut seam_segments: Vec<RawSegment> = Vec::new();

    for s in &edge_map.slots {
        if s.key == u64::MAX {
            continue;
        }
        let u = (s.key >> 32) as u32;
        let v = s.key as u32;
        let seg = RawSegment { a: u, b: v };

        if s.count == 1 {
            if cfg.include_boundaries {
                boundary_segments.push(seg);
            }
            continue;
        }

        if s.count == 2 {
            let d = s.f0.normal.dot(s.f1.normal).clamp(-1.0, 1.0);
            if d <= crease_cos_thresh + 1e-12 {
                let a = d.acos().to_degrees();
                if a + 1e-9 >= cfg.crease_angle_deg {
                    crease_segments.push(seg);
                }
            }
            if cfg.include_material_seams && s.f0.mat_id != s.f1.mat_id {
                seam_segments.push(seg);
            }
        } else {
            let extra = &edge_map.overflow[s.overflow_idx as usize];
            let mut faces = Vec::with_capacity(s.count as usize);
            faces.push(s.f0);
            faces.push(s.f1);
            faces.extend_from_slice(extra);

            let mut max_angle_deg = 0.0f64;
            for i in 0..faces.len() {
                for j in (i + 1)..faces.len() {
                    let d = faces[i].normal.dot(faces[j].normal).clamp(-1.0, 1.0);
                    let a = d.acos().to_degrees();
                    if a > max_angle_deg {
                        max_angle_deg = a;
                    }
                }
            }
            if max_angle_deg + 1e-9 >= cfg.crease_angle_deg {
                crease_segments.push(seg);
            }
            if cfg.include_material_seams {
                let first_mat = faces[0].mat_id;
                if faces.iter().any(|f| f.mat_id != first_mat) {
                    seam_segments.push(seg);
                }
            }
        }
    }

    let groups: [(StrokeKind, Vec<RawSegment>); 3] = [
        (StrokeKind::Crease, crease_segments),
        (StrokeKind::Boundary, boundary_segments),
        (StrokeKind::MaterialSeam, seam_segments),
    ];

    let mut out = Vec::new();
    for (kind, mut segments) in groups {
        if segments.is_empty() {
            continue;
        }
        segments.sort_unstable_by_key(|s| (s.a, s.b));
        let chains = chain_segments(&segments, &welded_positions, cfg.max_chain_turn_deg);
        for points in chains {
            let arc_t = compute_arc_t(&points);
            out.push(StrokePolyline {
                part: part.name.clone(),
                kind,
                points,
                arc_t,
            });
        }
    }
    out
}

pub fn extract_scene_strokes(scene: &Scene, cfg: &StrokeConfig) -> Vec<StrokePolyline> {
    let n_parts = scene.parts.len();
    if n_parts <= 2 {
        let mut out = Vec::new();
        for part in &scene.parts {
            out.extend(extract_part_strokes(part, cfg));
        }
        return out;
    }

    // Parallelize across available cores (2 workers) while preserving exact part order.
    let mid = n_parts / 2;
    let (left, right) = scene.parts.split_at(mid);
    let (mut left_out, right_out) = std::thread::scope(|s| {
        let h_left = s.spawn(|| {
            let mut v = Vec::new();
            for part in left {
                v.extend(extract_part_strokes(part, cfg));
            }
            v
        });
        let mut r = Vec::new();
        for part in right {
            r.extend(extract_part_strokes(part, cfg));
        }
        (h_left.join().expect("stroke worker panicked"), r)
    });
    left_out.extend(right_out);
    left_out
}

#[inline]
fn push_json_string_bytes(out: &mut Vec<u8>, s: &str) {
    out.push(b'"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&[u8]> = match b {
            b'"' => Some(b"\\\""),
            b'\\' => Some(b"\\\\"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            0x08 => Some(b"\\b"),
            0x0c => Some(b"\\f"),
            c if c < 0x20 => {
                if start < i {
                    out.extend_from_slice(&bytes[start..i]);
                }
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(c >> 4) as usize],
                    HEX[(c & 0x0f) as usize],
                ]);
                start = i + 1;
                continue;
            }
            _ => None,
        };
        if let Some(rep) = esc {
            if start < i {
                out.extend_from_slice(&bytes[start..i]);
            }
            out.extend_from_slice(rep);
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.extend_from_slice(&bytes[start..]);
    }
    out.push(b'"');
}

struct StackFmt<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> std::fmt::Write for StackFmt<'a> {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        let end = self.len + bytes.len();
        if end > self.buf.len() {
            return Err(std::fmt::Error);
        }
        self.buf[self.len..end].copy_from_slice(bytes);
        self.len = end;
        Ok(())
    }
}

#[inline]
fn push_u64_digits(out: &mut Vec<u8>, mut n: u64) {
    if n < 10 {
        out.push(b'0' + n as u8);
        return;
    }
    let mut tmp = [0u8; 20];
    let mut i = 20usize;
    while n > 0 {
        i -= 1;
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    out.extend_from_slice(&tmp[i..]);
}

#[inline]
fn push_json_f64_bytes(out: &mut Vec<u8>, v: f64) {
    if !v.is_finite() {
        out.extend_from_slice(b"0.0");
        return;
    }
    let av = v.abs();
    if av == 0.0 {
        out.extend_from_slice(if v.is_sign_negative() { b"-0.0" } else { b"0.0" });
        return;
    }
    // Fast path: 6-decimal fixed-point (sub-micron accuracy for 3D scene coords).
    if (1e-5..1e9).contains(&av) {
        let scaled = (av * 1_000_000.0).round() as u64;
        if scaled == 0 {
            out.extend_from_slice(b"0.0");
            return;
        }
        if v.is_sign_negative() {
            out.push(b'-');
        }
        let int_part = scaled / 1_000_000;
        let mut frac = scaled % 1_000_000;
        push_u64_digits(out, int_part);
        if frac == 0 {
            out.extend_from_slice(b".0");
            return;
        }
        out.push(b'.');
        let mut fbuf = [b'0'; 6];
        let mut end = 6usize;
        for i in (0..6).rev() {
            fbuf[i] = b'0' + (frac % 10) as u8;
            frac /= 10;
        }
        while end > 1 && fbuf[end - 1] == b'0' {
            end -= 1;
        }
        out.extend_from_slice(&fbuf[..end]);
        return;
    }
    let mut raw = [0u8; 64];
    let mut fmt = StackFmt {
        buf: &mut raw,
        len: 0,
    };
    let _ = write!(fmt, "{}", v);
    let n = fmt.len;
    let bytes = &raw[..n];
    out.extend_from_slice(bytes);
    if !bytes.iter().any(|&b| b == b'.' || b == b'e' || b == b'E') {
        out.extend_from_slice(b".0");
    }
}

#[inline]
fn push_json_f32_bytes(out: &mut Vec<u8>, v: f32) {
    if !v.is_finite() {
        out.extend_from_slice(b"0.0");
        return;
    }
    if v == 0.0 {
        out.extend_from_slice(if v.is_sign_negative() { b"-0.0" } else { b"0.0" });
        return;
    }
    if v == 1.0 {
        out.extend_from_slice(b"1.0");
        return;
    }
    push_json_f64_bytes(out, v as f64);
}

fn encode_polylines_chunk(polylines: &[StrokePolyline], out: &mut Vec<u8>) {
    for (pi, pl) in polylines.iter().enumerate() {
        if pi > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"part\":");
        push_json_string_bytes(out, &pl.part);
        out.extend_from_slice(b",\"kind\":\"");
        out.extend_from_slice(pl.kind.as_json_str().as_bytes());
        out.extend_from_slice(b"\",\"points\":[");
        for (i, p) in pl.points.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.push(b'[');
            push_json_f64_bytes(out, p.x);
            out.push(b',');
            push_json_f64_bytes(out, p.y);
            out.push(b',');
            push_json_f64_bytes(out, p.z);
            out.push(b']');
        }
        out.extend_from_slice(b"],\"t\":[");
        for (i, t) in pl.arc_t.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            push_json_f32_bytes(out, *t);
        }
        out.extend_from_slice(b"]}");
    }
}

pub fn strokes_to_json(polylines: &[StrokePolyline]) -> String {
    if polylines.len() < 2048 {
        let mut out = Vec::with_capacity(polylines.len().saturating_mul(160) + 32);
        out.extend_from_slice(b"{\"version\":1,\"polylines\":[");
        encode_polylines_chunk(polylines, &mut out);
        out.extend_from_slice(b"]}");
        // SAFETY: all appended tokens are ASCII and `pl.part` is valid UTF-8.
        return unsafe { String::from_utf8_unchecked(out) };
    }

    let mid = polylines.len() / 2;
    let (left, right) = polylines.split_at(mid);
    let (mut buf_l, buf_r) = std::thread::scope(|s| {
        let hl = s.spawn(|| {
            let mut b = Vec::with_capacity(left.len().saturating_mul(160) + 32);
            b.extend_from_slice(b"{\"version\":1,\"polylines\":[");
            encode_polylines_chunk(left, &mut b);
            b
        });
        let mut r = Vec::with_capacity(right.len().saturating_mul(160) + 8);
        r.push(b',');
        encode_polylines_chunk(right, &mut r);
        r.extend_from_slice(b"]}");
        (hl.join().expect("json encode worker panicked"), r)
    });
    buf_l.extend_from_slice(&buf_r);
    // SAFETY: all appended tokens are ASCII and `pl.part` is valid UTF-8.
    unsafe { String::from_utf8_unchecked(buf_l) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plinth_core::{primitives, Material, PartRole};

    fn box_scene(name: &str) -> Scene {
        let mut scene = Scene::new();
        scene.add_part(
            name,
            PartRole::Solid,
            primitives::box_grounded(2.0, 1.0, 2.0, 0),
            Material::matte("box_mat", 0xCCCCCC, 0.7),
        );
        scene
    }

    fn cfg(crease: f64, max_turn: f64) -> StrokeConfig {
        StrokeConfig {
            crease_angle_deg: crease,
            include_boundaries: false,
            include_material_seams: false,
            max_chain_turn_deg: max_turn,
        }
    }

    #[test]
    fn box_crease_chaining() {
        let scene = box_scene("box");

        let straight = extract_scene_strokes(&scene, &cfg(45.0, 45.0));
        assert_eq!(straight.len(), 12);
        for s in &straight {
            assert_eq!(s.part, "box");
            assert_eq!(s.kind, StrokeKind::Crease);
            assert_eq!(s.points.len(), 2);
            assert_eq!(s.arc_t, vec![0.0, 1.0]);
            assert!((s.arc_t[0] - 0.0).abs() < 1e-6);
            assert!((s.arc_t[1] - 1.0).abs() < 1e-6);
        }

        let chained = extract_scene_strokes(&scene, &cfg(45.0, 90.0));
        assert!(!chained.is_empty());
        assert!(chained.len() < straight.len());
        let total_segments: usize = chained.iter().map(|s| s.points.len() - 1).sum();
        assert_eq!(total_segments, 12);
        assert!(chained.iter().any(|s| s.points.len() > 2));

        for s in &chained {
            assert_eq!(s.kind, StrokeKind::Crease);
            assert_eq!(s.arc_t.len(), s.points.len());
            for p in &s.points {
                assert!((p.x.abs() - 1.0).abs() < 1e-6, "x={}", p.x);
                assert!((p.z.abs() - 1.0).abs() < 1e-6, "z={}", p.z);
                assert!(p.y.abs() < 1e-6 || (p.y - 1.0).abs() < 1e-6, "y={}", p.y);
            }
        }
        let total_length: f64 = chained
            .iter()
            .map(|s| {
                s.points
                    .windows(2)
                    .map(|w| w[1].sub(w[0]).len())
                    .sum::<f64>()
            })
            .sum();
        assert!((total_length - 20.0).abs() < 1e-6, "length={}", total_length);
    }

    #[test]
    fn arc_t_starts_zero_ends_one_and_is_monotonic() {
        let scene = box_scene("box");
        let strokes = extract_scene_strokes(&scene, &cfg(45.0, 90.0));
        assert!(!strokes.is_empty());
        assert!(strokes.iter().any(|s| s.points.len() > 2));

        for s in &strokes {
            assert_eq!(s.points.len(), s.arc_t.len());
            assert!(s.points.len() >= 2);
            assert_eq!(s.arc_t[0], 0.0);
            assert_eq!(s.arc_t[s.arc_t.len() - 1], 1.0);

            let mut cum = vec![0.0f64; s.points.len()];
            for i in 1..s.points.len() {
                let d = s.points[i].sub(s.points[i - 1]).len();
                assert!(d > 1e-12);
                cum[i] = cum[i - 1] + d;
            }
            let total = cum[cum.len() - 1];
            for i in 0..s.arc_t.len() {
                let t = s.arc_t[i];
                assert!((0.0..=1.0).contains(&t));
                if i > 0 {
                    assert!(t >= s.arc_t[i - 1]);
                }
                let expected = (cum[i] / total) as f32;
                assert!(
                    (t - expected).abs() < 1e-5,
                    "t[{}]={} expected {}",
                    i,
                    t,
                    expected
                );
            }
        }
    }

    #[test]
    fn json_output_is_valid_and_well_formed() {
        let scene = box_scene("box \"front\"\n");
        let strokes = extract_scene_strokes(&scene, &cfg(45.0, 90.0));
        let json = strokes_to_json(&strokes);

        assert!(json.starts_with("{\"version\":1,\"polylines\":["));
        assert!(json.ends_with("]}"));
        assert!(json.contains("\"part\":\"box \\\"front\\\"\\n\""));
        assert!(json.contains("\"kind\":\"crease\""));
        assert!(json.contains("\"points\":[["));
        assert!(json.contains("\"t\":[0.0,"));
        assert!(!json.contains("NaN"));
        assert!(!json.contains("inf"));
        assert!(!json.is_empty());

        let empty_json = strokes_to_json(&[]);
        assert_eq!(empty_json, "{\"version\":1,\"polylines\":[]}");

        let mut stack: Vec<char> = Vec::new();
        let mut in_string = false;
        let mut escaped = false;
        for c in json.chars() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    in_string = false;
                }
                continue;
            }
            match c {
                '"' => in_string = true,
                '{' | '[' => stack.push(c),
                '}' => assert_eq!(stack.pop(), Some('{')),
                ']' => assert_eq!(stack.pop(), Some('[')),
                _ => {}
            }
        }
        assert!(!in_string);
        assert!(!escaped);
        assert!(stack.is_empty());
    }
}
