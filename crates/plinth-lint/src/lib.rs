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
    let scene_hash = hash_scene(scene);
    let mut issues = Vec::new();

    check_ground_dip(scene, &mut issues);
    check_floating_parts(scene, &mut issues);
    check_flush_faces(scene, &mut issues);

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

fn check_ground_dip(scene: &Scene, issues: &mut Vec<LintIssue>) {
    for part in &scene.parts {
        if part.role == PartRole::Floor {
            continue;
        }
        let bb = part.mesh.aabb();
        if !bb.is_valid() {
            continue;
        }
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

fn check_floating_parts(scene: &Scene, issues: &mut Vec<LintIssue>) {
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

        let supported = scene.parts.iter().enumerate().any(|(j, _)| {
            if i == j {
                return false;
            }
            let Some(obb) = boxes[j] else {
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
    for &[ia, ib, ic] in &mesh.triangles {
        let (ia, ib, ic) = (ia as usize, ib as usize, ic as usize);
        if ia >= mesh.positions.len() || ib >= mesh.positions.len() || ic >= mesh.positions.len() {
            continue;
        }
        let p0 = mesh.positions[ia];
        let p1 = mesh.positions[ib];
        let p2 = mesh.positions[ic];
        let raw_n = p1.sub(p0).cross(p2.sub(p0));
        let len = raw_n.len();
        if len < 1e-12 {
            continue;
        }
        let n = raw_n.scale(1.0 / len);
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

fn check_flush_faces(scene: &Scene, issues: &mut Vec<LintIssue>) {
    let tris: Vec<Vec<Tri>> = scene
        .parts
        .iter()
        .map(|part| collect_triangles(&part.mesh))
        .collect();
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

    for i in 0..scene.parts.len() {
        for j in (i + 1)..scene.parts.len() {
            let (Some(bba), Some(bbb)) = (boxes[i], boxes[j]) else {
                continue;
            };
            if bba.clearance_to(&bbb) > FLUSH_NORMAL_OFFSET + 1e-9 {
                continue;
            }
            if let Some((nudge, _msg)) = first_flush_between(&tris[i], &tris[j]) {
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
}

fn first_flush_between(a_tris: &[Tri], b_tris: &[Tri]) -> Option<(Vec3, String)> {
    for ta in a_tris {
        for tb in b_tris {
            let dot = ta.n.dot(tb.n);
            if dot < 0.9999 {
                continue;
            }
            let offset = (ta.n.dot(tb.p[0]) - ta.d).abs();
            if offset > FLUSH_NORMAL_OFFSET {
                continue;
            }
            let eps = 1e-9;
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
                return Some((
                    nudge,
                    format!("normal offset {:.6} m", offset),
                ));
            }
        }
    }
    None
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
