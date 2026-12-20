//! Deterministic structural linting, fail-closed receipts, and content-addressed
//! program revisions for Plinth scenes. Pure Rust `std` + `plinth_core`.

use plinth_core::{Aabb, Mesh, PartRole, Scene, Vec3};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x100_0000_01b3;
const HASH_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;

const GROUND_DIP_LIMIT: f64 = -0.002;
const FLOATING_MIN_Y: f64 = 0.01;
const SUPPORT_GAP_LIMIT: f64 = 0.015;
const FLUSH_NORMAL_OFFSET: f64 = 0.001;
const FLUSH_NUDGE: f64 = 0.002;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LintCode {
    FlushFaces,
    FloatingPart,
    GroundDip,
    Interpenetration,
}

impl LintCode {
    pub fn as_str(self) -> &'static str {
        match self {
            LintCode::FlushFaces => "FLUSH_FACES",
            LintCode::FloatingPart => "FLOATING_PART",
            LintCode::GroundDip => "GROUND_DIP",
            LintCode::Interpenetration => "INTERPENETRATION",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LintIssue {
    pub code: LintCode,
    pub part_a: String,
    pub part_b: Option<String>,
    pub message: String,
    pub nudge: Option<Vec3>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiptStatus {
    Holds,
    Stale,
    Violated,
}

impl ReceiptStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            ReceiptStatus::Holds => "holds",
            ReceiptStatus::Stale => "stale",
            ReceiptStatus::Violated => "violated",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AuditReceipt {
    pub scene_hash: String,
    pub status: ReceiptStatus,
    pub issues: Vec<LintIssue>,
    pub part_count: usize,
    pub triangle_count: usize,
}

pub fn audit_scene(scene: &Scene) -> AuditReceipt {
    let (scene_hash, issues) = std::thread::scope(|s| {
        let h_hash = s.spawn(|| hash_scene(scene));
        let mut issues = Vec::new();
        let boxes: Vec<Option<Aabb>> = scene
            .parts
            .iter()
            .map(|p| {
                let bb = p.mesh.aabb();
                if bb.is_valid() {
                    Some(bb)
                } else {
                    None
                }
            })
            .collect();
        check_ground_dip_with_boxes(scene, &boxes, &mut issues);
        check_floating_parts_with_boxes(scene, &boxes, &mut issues);
        check_flush_faces_with_boxes(scene, &boxes, &mut issues);
        (h_hash.join().expect("hash worker panicked"), issues)
    });

    let status = if issues.is_empty() {
        ReceiptStatus::Holds
    } else {
        ReceiptStatus::Violated
    };

    AuditReceipt {
        scene_hash,
        status,
        issues,
        part_count: scene.parts.len(),
        triangle_count: scene.total_triangles(),
    }
}

fn check_ground_dip_with_boxes(scene: &Scene, boxes: &[Option<Aabb>], issues: &mut Vec<LintIssue>) {
    for (part, bb_opt) in scene.parts.iter().zip(boxes.iter()) {
        if part.role == PartRole::Floor {
            continue;
        }
        let Some(bb) = *bb_opt else {
            continue;
        };
        if bb.min.y < GROUND_DIP_LIMIT {
            issues.push(LintIssue {
                code: LintCode::GroundDip,
                part_a: part.name.clone(),
                part_b: None,
                message: format!(
                    "part '{}' dips below ground: min.y={:.4} < {:.4}",
                    part.name, bb.min.y, GROUND_DIP_LIMIT
                ),
                nudge: None,
            });
        }
    }
}

fn check_floating_parts_with_boxes(
    scene: &Scene,
    boxes: &[Option<Aabb>],
    issues: &mut Vec<LintIssue>,
) {
    for (i, part) in scene.parts.iter().enumerate() {
        if matches!(part.role, PartRole::Roof | PartRole::Wall | PartRole::Floor) {
            continue;
        }
        let Some(bb) = boxes[i] else {
            continue;
        };
        if bb.min.y <= FLOATING_MIN_Y {
            continue;
        }

        let supported = boxes.iter().enumerate().any(|(j, obb_opt)| {
            if i == j {
                return false;
            }
            let Some(obb) = *obb_opt else {
                return false;
            };
            if !xz_footprint_overlaps(&bb, &obb) {
                return false;
            }
            let gap = bb.min.y - obb.max.y;
            gap >= -1e-6 && gap <= SUPPORT_GAP_LIMIT
        });

        if !supported {
            issues.push(LintIssue {
                code: LintCode::FloatingPart,
                part_a: part.name.clone(),
                part_b: None,
                message: format!(
                    "part '{}' floats at min.y={:.4} with no support within {:.4} m",
                    part.name, bb.min.y, SUPPORT_GAP_LIMIT
                ),
                nudge: None,
            });
        }
    }
}

#[inline]
fn xz_footprint_overlaps(a: &Aabb, b: &Aabb) -> bool {
    let eps = 1e-9;
    a.min.x <= b.max.x + eps
        && b.min.x <= a.max.x + eps
        && a.min.z <= b.max.z + eps
        && b.min.z <= a.max.z + eps
}

#[derive(Clone, Copy)]
struct Tri {
    p: [Vec3; 3],
    n: Vec3,
    d: f64,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

fn collect_triangles(mesh: &Mesh) -> Vec<Tri> {
    let mut out = Vec::with_capacity(mesh.triangles.len());
    let n_pos = mesh.positions.len();
    for &[ia, ib, ic] in &mesh.triangles {
        let (ia, ib, ic) = (ia as usize, ib as usize, ic as usize);
        if ia >= n_pos || ib >= n_pos || ic >= n_pos {
            continue;
        }
        let p0 = mesh.positions[ia];
        let p1 = mesh.positions[ib];
        let p2 = mesh.positions[ic];
        let raw_n = p1.sub(p0).cross(p2.sub(p0));
        let len_sq = raw_n.len_sq();
        if len_sq < 1e-24 {
            continue;
        }
        let inv = 1.0 / len_sq.sqrt();
        let n = Vec3::new(raw_n.x * inv, raw_n.y * inv, raw_n.z * inv);
        let d = n.dot(p0);
        let aabb_min = p0.min(p1).min(p2);
        let aabb_max = p0.max(p1).max(p2);
        out.push(Tri {
            p: [p0, p1, p2],
            n,
            d,
            aabb_min,
            aabb_max,
        });
    }
    out
}

#[inline]
fn tri_overlaps_box(t: &Tri, bmin: Vec3, bmax: Vec3) -> bool {
    !(t.aabb_max.x < bmin.x
        || t.aabb_min.x > bmax.x
        || t.aabb_max.y < bmin.y
        || t.aabb_min.y > bmax.y
        || t.aabb_max.z < bmin.z
        || t.aabb_min.z > bmax.z)
}

#[inline]
fn axis_val(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

struct BvhNode {
    min: Vec3,
    max: Vec3,
    left: u32,  // if count > 0, start index in `indices`
    right: u32, // if count == 0, right child index
    count: u32, // 0 = internal node, >0 = leaf
}

struct TriBvh {
    nodes: Vec<BvhNode>,
    indices: Vec<u32>,
}

impl TriBvh {
    fn build(tris: &[Tri], indices: Vec<u32>) -> Self {
        let mut nodes = Vec::with_capacity(indices.len() / 2 + 4);
        let mut indices = indices;
        let len = indices.len();
        if len > 0 {
            Self::build_node(tris, &mut indices, &mut nodes, 0, len);
        }
        Self { nodes, indices }
    }

    fn build_node(
        tris: &[Tri],
        indices: &mut [u32],
        nodes: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &idx in &indices[start..end] {
            let t = &tris[idx as usize];
            bmin = bmin.min(t.aabb_min);
            bmax = bmax.max(t.aabb_max);
        }
        let node_idx = nodes.len() as u32;
        let count = end - start;
        if count <= 8 {
            nodes.push(BvhNode {
                min: bmin,
                max: bmax,
                left: start as u32,
                right: 0,
                count: count as u32,
            });
            return node_idx;
        }
        let ext = bmax.sub(bmin);
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        indices[start..end].select_nth_unstable_by(count / 2, |&ia, &ib| {
            let ca = axis_val(tris[ia as usize].aabb_min, axis)
                + axis_val(tris[ia as usize].aabb_max, axis);
            let cb = axis_val(tris[ib as usize].aabb_min, axis)
                + axis_val(tris[ib as usize].aabb_max, axis);
            ca.total_cmp(&cb)
        });
        nodes.push(BvhNode {
            min: bmin,
            max: bmax,
            left: 0,
            right: 0,
            count: 0,
        });
        let left = Self::build_node(tris, indices, nodes, start, mid);
        let right = Self::build_node(tris, indices, nodes, mid, end);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        node_idx
    }

    fn first_flush(&self, tris: &[Tri], ta: &Tri, eps: f64) -> Option<(Vec3, String)> {
        if self.nodes.is_empty() {
            return None;
        }
        let qmin = Vec3::new(ta.aabb_min.x - eps, ta.aabb_min.y - eps, ta.aabb_min.z - eps);
        let qmax = Vec3::new(ta.aabb_max.x + eps, ta.aabb_max.y + eps, ta.aabb_max.z + eps);
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.max.x < qmin.x
                || node.min.x > qmax.x
                || node.max.y < qmin.y
                || node.min.y > qmax.y
                || node.max.z < qmin.z
                || node.min.z > qmax.z
            {
                continue;
            }
            if node.count > 0 {
                let s = node.left as usize;
                let e = s + node.count as usize;
                for &idx in &self.indices[s..e] {
                    let tb = &tris[idx as usize];
                    let dot = ta.n.dot(tb.n);
                    if dot < 0.9999 {
                        continue;
                    }
                    let offset = (ta.n.dot(tb.p[0]) - ta.d).abs();
                    if offset > FLUSH_NORMAL_OFFSET {
                        continue;
                    }
                    if ta.aabb_max.x < tb.aabb_min.x - eps
                        || tb.aabb_max.x < ta.aabb_min.x - eps
                        || ta.aabb_max.y < tb.aabb_min.y - eps
                        || tb.aabb_max.y < ta.aabb_min.y - eps
                        || ta.aabb_max.z < tb.aabb_min.z - eps
                        || tb.aabb_max.z < ta.aabb_min.z - eps
                    {
                        continue;
                    }
                    let drop = dominant_drop_axis(ta.n);
                    let pa = project_tri(&ta.p, drop);
                    let pb = project_tri(&tb.p, drop);
                    if triangles_overlap_2d(&pa, &pb) {
                        let nudge = ta.n.scale(FLUSH_NUDGE);
                        return Some((nudge, format!("normal offset {:.6} m", offset)));
                    }
                }
            } else {
                stack[sp] = node.right;
                sp += 1;
                stack[sp] = node.left;
                sp += 1;
            }
        }
        None
    }
}

fn check_flush_faces_with_boxes(
    scene: &Scene,
    boxes: &[Option<Aabb>],
    issues: &mut Vec<LintIssue>,
) {
    let n = scene.parts.len();
    let pad = FLUSH_NORMAL_OFFSET + 1e-9;

    // Collect candidate overlapping pairs first so we only build triangles for involved parts.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut needed = vec![false; n];
    for i in 0..n {
        let Some(bba) = boxes[i] else {
            continue;
        };
        for j in (i + 1)..n {
            let Some(bbb) = boxes[j] else {
                continue;
            };
            if bba.clearance_to(&bbb) <= pad {
                pairs.push((i, j));
                needed[i] = true;
                needed[j] = true;
            }
        }
    }
    if pairs.is_empty() {
        return;
    }

    let mut tris: Vec<Option<Vec<Tri>>> = (0..n).map(|_| None).collect();
    for i in 0..n {
        if needed[i] {
            tris[i] = Some(collect_triangles(&scene.parts[i].mesh));
        }
    }

    let eps = 1e-9;
    let mut a_cand: Vec<u32> = Vec::new();
    let mut b_cand: Vec<u32> = Vec::new();

    for (i, j) in pairs {
        let (Some(bba), Some(bbb)) = (boxes[i], boxes[j]) else {
            continue;
        };
        let a_tris = tris[i].as_deref().unwrap();
        let b_tris = tris[j].as_deref().unwrap();

        // Intersection AABB expanded by FLUSH_NORMAL_OFFSET + eps
        let imin = Vec3::new(
            bba.min.x.max(bbb.min.x) - pad,
            bba.min.y.max(bbb.min.y) - pad,
            bba.min.z.max(bbb.min.z) - pad,
        );
        let imax = Vec3::new(
            bba.max.x.min(bbb.max.x) + pad,
            bba.max.y.min(bbb.max.y) + pad,
            bba.max.z.min(bbb.max.z) + pad,
        );

        a_cand.clear();
        for (ti, t) in a_tris.iter().enumerate() {
            if tri_overlaps_box(t, imin, imax) {
                a_cand.push(ti as u32);
            }
        }
        if a_cand.is_empty() {
            continue;
        }

        b_cand.clear();
        for (ti, t) in b_tris.iter().enumerate() {
            if tri_overlaps_box(t, imin, imax) {
                b_cand.push(ti as u32);
            }
        }
        if b_cand.is_empty() {
            continue;
        }

        let found = if a_cand.len() * b_cand.len() <= 256 {
            let mut hit = None;
            'outer: for &ia in &a_cand {
                let ta = &a_tris[ia as usize];
                for &ib in &b_cand {
                    let tb = &b_tris[ib as usize];
                    let dot = ta.n.dot(tb.n);
                    if dot < 0.9999 {
                        continue;
                    }
                    let offset = (ta.n.dot(tb.p[0]) - ta.d).abs();
                    if offset > FLUSH_NORMAL_OFFSET {
                        continue;
                    }
                    if ta.aabb_max.x < tb.aabb_min.x - eps
                        || tb.aabb_max.x < ta.aabb_min.x - eps
                        || ta.aabb_max.y < tb.aabb_min.y - eps
                        || tb.aabb_max.y < ta.aabb_min.y - eps
                        || ta.aabb_max.z < tb.aabb_min.z - eps
                        || tb.aabb_max.z < ta.aabb_min.z - eps
                    {
                        continue;
                    }
                    let drop = dominant_drop_axis(ta.n);
                    let pa = project_tri(&ta.p, drop);
                    let pb = project_tri(&tb.p, drop);
                    if triangles_overlap_2d(&pa, &pb) {
                        hit = Some((ta.n.scale(FLUSH_NUDGE), format!("normal offset {:.6} m", offset)));
                        break 'outer;
                    }
                }
            }
            hit
        } else {
            let bvh = TriBvh::build(b_tris, b_cand.clone());
            let mut hit = None;
            for &ia in &a_cand {
                if let Some(res) = bvh.first_flush(b_tris, &a_tris[ia as usize], eps) {
                    hit = Some(res);
                    break;
                }
            }
            hit
        };

        if let Some((nudge, _msg)) = found {
            let a = &scene.parts[i];
            let b = &scene.parts[j];
            issues.push(LintIssue {
                code: LintCode::FlushFaces,
                part_a: a.name.clone(),
                part_b: Some(b.name.clone()),
                message: format!(
                    "parts '{}' and '{}' have coplanar overlapping faces within {:.4} m normal offset",
                    a.name, b.name, FLUSH_NORMAL_OFFSET
                ),
                nudge: Some(nudge),
            });
        }
    }
}

fn dominant_drop_axis(n: Vec3) -> usize {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if ax >= ay && ax >= az {
        0
    } else if ay >= az {
        1
    } else {
        2
    }
}

fn project_tri(p: &[Vec3; 3], drop: usize) -> [[f64; 2]; 3] {
    let mut out = [[0.0; 2]; 3];
    for (i, v) in p.iter().enumerate() {
        out[i] = match drop {
            0 => [v.y, v.z],
            1 => [v.x, v.z],
            _ => [v.x, v.y],
        };
    }
    out
}

fn triangles_overlap_2d(a: &[[f64; 2]; 3], b: &[[f64; 2]; 3]) -> bool {
    const EPS: f64 = 1e-9;
    for tri in [a, b] {
        for i in 0..3 {
            let p = tri[i];
            let q = tri[(i + 1) % 3];
            let ex = q[0] - p[0];
            let ey = q[1] - p[1];
            let len = (ex * ex + ey * ey).sqrt();
            if len < 1e-12 {
                continue;
            }
            let ax = -ey / len;
            let ay = ex / len;

            let mut amin = f64::INFINITY;
            let mut amax = f64::NEG_INFINITY;
            for v in a {
                let s = v[0] * ax + v[1] * ay;
                amin = amin.min(s);
                amax = amax.max(s);
            }
            let mut bmin = f64::INFINITY;
            let mut bmax = f64::NEG_INFINITY;
            for v in b {
                let s = v[0] * ax + v[1] * ay;
                bmin = bmin.min(s);
                bmax = bmax.max(s);
            }
            if amax <= bmin + EPS || bmax <= amin + EPS {
                return false;
            }
        }
    }
    true
}

fn fnv_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_u64(h: &mut u64, v: u64) {
    fnv_bytes(h, &v.to_le_bytes());
}

fn fnv_str(h: &mut u64, s: &str) {
    fnv_u64(h, s.len() as u64);
    fnv_bytes(h, s.as_bytes());
}

fn fnv_f64(h: &mut u64, v: f64) {
    fnv_u64(h, v.to_bits());
}

fn format_ref(h: u64) -> String {
    format!("p_{:012x}", h & HASH_MASK)
}

fn hash_scene(scene: &Scene) -> String {
    let mut h = FNV_OFFSET;
    fnv_u64(&mut h, scene.parts.len() as u64);
    for part in &scene.parts {
        fnv_str(&mut h, &part.name);
        let role_tag: u64 = match part.role {
            PartRole::Solid => 0,
            PartRole::Floor => 1,
            PartRole::Wall => 2,
            PartRole::Roof => 3,
            PartRole::Prop => 4,
            PartRole::Foliage => 5,
        };
        fnv_u64(&mut h, role_tag);

        fnv_str(&mut h, &part.material.name);
        for c in part.material.base_color {
            fnv_u64(&mut h, c.to_bits() as u64);
        }
        fnv_u64(&mut h, part.material.roughness.to_bits() as u64);
        fnv_u64(&mut h, part.material.metallic.to_bits() as u64);
        fnv_u64(&mut h, part.material.double_sided as u64);

        let m = &part.mesh;
        fnv_u64(&mut h, m.positions.len() as u64);
        for p in &m.positions {
            fnv_f64(&mut h, p.x);
            fnv_f64(&mut h, p.y);
            fnv_f64(&mut h, p.z);
        }
        fnv_u64(&mut h, m.normals.len() as u64);
        for n in &m.normals {
            fnv_f64(&mut h, n.x);
            fnv_f64(&mut h, n.y);
            fnv_f64(&mut h, n.z);
        }
        fnv_u64(&mut h, m.colors.len() as u64);
        for c in &m.colors {
            for v in c {
                fnv_u64(&mut h, v.to_bits() as u64);
            }
        }
        fnv_u64(&mut h, m.triangles.len() as u64);
        for t in &m.triangles {
            fnv_u64(&mut h, t[0] as u64);
            fnv_u64(&mut h, t[1] as u64);
            fnv_u64(&mut h, t[2] as u64);
        }
        fnv_u64(&mut h, m.material_ids.len() as u64);
        for id in &m.material_ids {
            fnv_u64(&mut h, *id as u64);
        }
    }
    format_ref(h)
}

pub fn receipt_to_json(r: &AuditReceipt) -> String {
    let mut s = String::new();
    s.push('{');
    s.push_str("\"scene_hash\":");
    push_json_str(&mut s, &r.scene_hash);
    s.push_str(",\"status\":");
    push_json_str(&mut s, r.status.as_str());
    s.push_str(",\"issues\":[");
    for (idx, issue) in r.issues.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        s.push('{');
        s.push_str("\"code\":");
        push_json_str(&mut s, issue.code.as_str());
        s.push_str(",\"part_a\":");
        push_json_str(&mut s, &issue.part_a);
        s.push_str(",\"part_b\":");
        match &issue.part_b {
            Some(b) => push_json_str(&mut s, b),
            None => s.push_str("null"),
        }
        s.push_str(",\"message\":");
        push_json_str(&mut s, &issue.message);
        s.push_str(",\"nudge\":");
        match issue.nudge {
            Some(v) => {
                s.push('[');
                push_json_f64(&mut s, v.x);
                s.push(',');
                push_json_f64(&mut s, v.y);
                s.push(',');
                push_json_f64(&mut s, v.z);
                s.push(']');
            }
            None => s.push_str("null"),
        }
        s.push('}');
    }
    s.push_str("],\"part_count\":");
    let _ = write!(s, "{}", r.part_count);
    s.push_str(",\"triangle_count\":");
    let _ = write!(s, "{}", r.triangle_count);
    s.push('}');
    s
}

fn push_json_f64(s: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(s, "{}", v);
    } else {
        s.push_str("0.0");
    }
}

fn push_json_str(s: &mut String, v: &str) {
    s.push('"');
    for ch in v.chars() {
        match ch {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(s, "\\u{:04x}", c as u32);
            }
            c => s.push(c),
        }
    }
    s.push('"');
}

#[derive(Debug, Clone, Default)]
pub struct ProgramStore {
    dir: Option<PathBuf>,
}

impl ProgramStore {
    pub fn new() -> Self {
        Self { dir: None }
    }

    pub fn open(dir: impl Into<PathBuf>) -> std::io::Result<Self> {
        let dir = dir.into();
        fs::create_dir_all(&dir)?;
        Ok(Self { dir: Some(dir) })
    }

    pub fn dir(&self) -> Option<&PathBuf> {
        self.dir.as_ref()
    }

    pub fn hash_source(src: &str) -> String {
        let mut h = FNV_OFFSET;
        fnv_bytes(&mut h, src.as_bytes());
        format_ref(h)
    }

    pub fn anchored_edit(src: &str, old_str: &str, new_str: &str) -> Result<(String, String), String> {
        if old_str.is_empty() {
            return Err("anchor is empty".to_string());
        }
        let matches = src.match_indices(old_str).count();
        if matches == 0 {
            return Err("anchor not found".to_string());
        }
        if matches > 1 {
            return Err(format!("anchor ambiguous: {} matches", matches));
        }
        let new_source = src.replacen(old_str, new_str, 1);
        let new_ref = Self::hash_source(&new_source);
        Ok((new_ref, new_source))
    }

    pub fn save_source(&self, src: &str) -> std::io::Result<String> {
        let r = Self::hash_source(src);
        if let Some(dir) = &self.dir {
            let path = dir.join(format!("{}.rs", r));
            if !path.exists() {
                let tmp = dir.join(format!("{}.rs.tmp", r));
                fs::write(&tmp, src)?;
                fs::rename(tmp, path)?;
            }
        }
        Ok(r)
    }

    pub fn load_source(&self, source_ref: &str) -> std::io::Result<Option<String>> {
        let Some(dir) = &self.dir else {
            return Ok(None);
        };
        let path = dir.join(format!("{}.rs", source_ref));
        match fs::read_to_string(path) {
            Ok(s) => Ok(Some(s)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plinth_core::primitives::box_grounded;
    use plinth_core::{Material, PartRole};

    fn mat() -> Material {
        Material::matte("plaster", 0xCCCCCC, 0.8)
    }

    fn add(scene: &mut Scene, name: &str, role: PartRole, mesh: Mesh) {
        scene.add_part(name, role, mesh, mat());
    }

    #[test]
    fn flush_faces_detected_with_nudge_vector() {
        let mut scene = Scene::new();
        add(
            &mut scene,
            "wall_a",
            PartRole::Wall,
            box_grounded(1.0, 1.0, 1.0, 0),
        );
        let mut b = box_grounded(1.0, 1.0, 1.0, 0);
        b.translate(Vec3::new(0.5, 0.0, 0.0));
        add(&mut scene, "wall_b", PartRole::Wall, b);

        let receipt = audit_scene(&scene);
        assert_eq!(receipt.status, ReceiptStatus::Violated);
        let flush: Vec<&LintIssue> = receipt
            .issues
            .iter()
            .filter(|i| i.code == LintCode::FlushFaces)
            .collect();
        assert!(!flush.is_empty(), "expected FLUSH_FACES issue");
        let issue = flush[0];
        assert_eq!(issue.part_a, "wall_a");
        assert_eq!(issue.part_b.as_deref(), Some("wall_b"));
        let nudge = issue.nudge.expect("flush issue must carry nudge");
        assert!((nudge.len() - 0.002).abs() < 1e-12);
        assert!(nudge.y.abs() > 0.0019);
        assert!(receipt.part_count == 2);
        assert!(receipt.triangle_count == 24);

        let json = receipt_to_json(&receipt);
        assert!(json.contains("\"code\":\"FLUSH_FACES\""));
        assert!(json.contains("\"status\":\"violated\""));
        assert!(json.contains("\"nudge\":["));
    }

    #[test]
    fn floating_part_requires_support_within_footprint() {
        let mut scene = Scene::new();
        add(
            &mut scene,
            "floor",
            PartRole::Floor,
            box_grounded(4.0, 0.2, 4.0, 0),
        );
        let mut lifted = box_grounded(0.5, 0.5, 0.5, 0);
        lifted.translate(Vec3::new(0.0, 0.5, 0.0));
        add(&mut scene, "crate", PartRole::Prop, lifted);

        let mut tall_pedestal = box_grounded(0.4, 1.0, 0.4, 0);
        tall_pedestal.translate(Vec3::new(1.2, 0.2, 0.0));
        add(&mut scene, "pedestal", PartRole::Solid, tall_pedestal);

        let mut resting = box_grounded(0.3, 0.3, 0.3, 0);
        resting.translate(Vec3::new(1.2, 1.2, 0.0));
        add(&mut scene, "vase", PartRole::Prop, resting);

        let receipt = audit_scene(&scene);
        let floating: Vec<&LintIssue> = receipt
            .issues
            .iter()
            .filter(|i| i.code == LintCode::FloatingPart)
            .collect();
        assert_eq!(floating.len(), 1, "only the unsupported crate floats");
        assert_eq!(floating[0].part_a, "crate");
        assert!(floating[0].part_b.is_none());
        assert!(floating[0].nudge.is_none());
        assert_eq!(receipt.status, ReceiptStatus::Violated);

        let mut supported_scene = Scene::new();
        add(
            &mut supported_scene,
            "floor",
            PartRole::Floor,
            box_grounded(4.0, 0.2, 4.0, 0),
        );
        let mut on_floor = box_grounded(0.5, 0.5, 0.5, 0);
        on_floor.translate(Vec3::new(0.0, 0.2, 0.0));
        add(&mut supported_scene, "crate", PartRole::Prop, on_floor);
        let receipt2 = audit_scene(&supported_scene);
        assert!(receipt2
            .issues
            .iter()
            .all(|i| i.code != LintCode::FloatingPart));
    }

    #[test]
    fn ground_dip_detected_but_floor_exempt() {
        let mut scene = Scene::new();
        add(
            &mut scene,
            "floor",
            PartRole::Floor,
            box_grounded(4.0, 0.2, 4.0, 0),
        );
        let mut sunk = box_grounded(0.5, 0.5, 0.5, 0);
        sunk.translate(Vec3::new(0.0, -0.05, 0.0));
        add(&mut scene, "sunken", PartRole::Solid, sunk);

        let receipt = audit_scene(&scene);
        let dips: Vec<&LintIssue> = receipt
            .issues
            .iter()
            .filter(|i| i.code == LintCode::GroundDip)
            .collect();
        assert_eq!(dips.len(), 1);
        assert_eq!(dips[0].part_a, "sunken");
        assert!(dips[0].message.contains("GROUND") || dips[0].message.contains("min.y"));
        assert_eq!(receipt.status, ReceiptStatus::Violated);

        let mut floor_deep = Scene::new();
        let mut floor_mesh = box_grounded(4.0, 0.5, 4.0, 0);
        floor_mesh.translate(Vec3::new(0.0, -0.5, 0.0));
        add(&mut floor_deep, "ground", PartRole::Floor, floor_mesh);
        let floor_receipt = audit_scene(&floor_deep);
        assert!(floor_receipt
            .issues
            .iter()
            .all(|i| i.code != LintCode::GroundDip));
        assert_eq!(floor_receipt.status, ReceiptStatus::Holds);
    }

    #[test]
    fn clean_room_holds_and_receipt_json_is_deterministic() {
        let mut scene = Scene::new();
        let mut floor = box_grounded(4.0, 0.2, 4.0, 0);
        floor.translate(Vec3::new(0.0, -0.2, 0.0));
        add(&mut scene, "floor", PartRole::Floor, floor);
        add(
            &mut scene,
            "wall_back",
            PartRole::Wall,
            box_grounded(4.0, 2.4, 0.2, 0),
        );
        let mut roof = box_grounded(4.0, 0.2, 4.0, 0);
        roof.translate(Vec3::new(0.0, 2.4, 0.0));
        add(&mut scene, "roof", PartRole::Roof, roof);
        let mut crate_mesh = box_grounded(0.5, 0.5, 0.5, 0);
        crate_mesh.translate(Vec3::new(0.5, 0.0, 0.5));
        add(&mut scene, "crate", PartRole::Prop, crate_mesh);

        let receipt = audit_scene(&scene);
        assert!(
            receipt.issues.is_empty(),
            "clean room should have no issues, got: {:?}",
            receipt.issues
        );
        assert_eq!(receipt.status, ReceiptStatus::Holds);
        assert_eq!(receipt.part_count, 4);
        assert_eq!(receipt.triangle_count, 48);
        assert!(receipt.scene_hash.starts_with("p_"));
        assert_eq!(receipt.scene_hash.len(), 14);

        let again = audit_scene(&scene);
        assert_eq!(receipt.scene_hash, again.scene_hash);
        assert_eq!(receipt, again);

        let json = receipt_to_json(&receipt);
        assert!(json.starts_with('{'));
        assert!(json.ends_with('}'));
        assert!(json.contains("\"scene_hash\":\"p_"));
        assert!(json.contains("\"status\":\"holds\""));
        assert!(json.contains("\"issues\":[]"));
        assert!(json.contains("\"part_count\":4"));
        assert!(json.contains("\"triangle_count\":48"));
    }

    #[test]
    fn program_store_hash_and_atomic_anchored_edit() {
        let src = "part floor {\n  material plaster;\n}\n";
        let h1 = ProgramStore::hash_source(src);
        let h2 = ProgramStore::hash_source(src);
        assert_eq!(h1, h2);
        assert!(h1.starts_with("p_"));
        assert_eq!(h1.len(), 14);
        assert_eq!(&h1[2..], h1[2..].to_ascii_lowercase());
        assert_ne!(h1, ProgramStore::hash_source("part floor {}"));

        let (new_ref, new_src) =
            ProgramStore::anchored_edit(src, "material plaster;", "material oak;").unwrap();
        assert_eq!(new_src, "part floor {\n  material oak;\n}\n");
        assert_eq!(new_ref, ProgramStore::hash_source(&new_src));
        assert_ne!(new_ref, h1);
        assert_eq!(src, "part floor {\n  material plaster;\n}\n");

        let missing = ProgramStore::anchored_edit(src, "material marble;", "material oak;");
        assert!(missing.is_err());
        let ambiguous =
            ProgramStore::anchored_edit("aa aa", "aa", "bb");
        assert!(ambiguous.is_err());
        let empty = ProgramStore::anchored_edit(src, "", "x");
        assert!(empty.is_err());

        let dir = std::env::temp_dir().join(format!("plinth_store_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = ProgramStore::open(&dir).unwrap();
        let stored_ref = store.save_source(&new_src).unwrap();
        assert_eq!(stored_ref, new_ref);
        assert_eq!(store.load_source(&stored_ref).unwrap(), Some(new_src));
        assert_eq!(store.load_source("p_000000000000").unwrap(), None);
        let _ = fs::remove_dir_all(&dir);
    }
}
