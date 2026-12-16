//! Plinth Strokes: pure-std Freestyle-style edge extraction, greedy polyline
//! chaining with normalized arc-length `t`, and JSON stroke export.

use std::collections::BTreeMap;

use plinth_core::{Scene, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrokeKind {
    Crease,
    Boundary,
    MaterialSeam,
}

impl StrokeKind {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct QuantKey {
    x: i64,
    y: i64,
    z: i64,
}

const WELD_SCALE: f64 = 100_000.0;

fn quantize(p: Vec3) -> QuantKey {
    QuantKey {
        x: (p.x * WELD_SCALE).round() as i64,
        y: (p.y * WELD_SCALE).round() as i64,
        z: (p.z * WELD_SCALE).round() as i64,
    }
}

#[derive(Debug, Clone, Copy)]
struct FaceInfo {
    normal: Vec3,
    mat_id: u32,
}

#[derive(Debug, Clone, Copy)]
struct RawSegment {
    a: u32,
    b: u32,
}

fn unit_dir(from: Vec3, to: Vec3) -> Option<Vec3> {
    let d = to.sub(from);
    let l = d.len();
    if l > 1e-12 {
        Some(d.scale(1.0 / l))
    } else {
        None
    }
}

fn chain_segments(segments: &[RawSegment], positions: &[Vec3], max_turn_deg: f64) -> Vec<Vec<Vec3>> {
    let mut used = vec![false; segments.len()];
    let mut chains = Vec::new();

    loop {
        let start = match used.iter().position(|&u| !u) {
            Some(i) => i,
            None => break,
        };
        used[start] = true;

        let mut ids = vec![segments[start].a, segments[start].b];
        let mut tail_in = unit_dir(positions[ids[0] as usize], positions[ids[1] as usize])
            .unwrap_or(Vec3::X);
        let mut head_in = unit_dir(positions[ids[1] as usize], positions[ids[0] as usize])
            .unwrap_or(Vec3::X);

        loop {
            let tail = *ids.last().unwrap();
            let tail_pos = positions[tail as usize];
            let mut best_tail: Option<(usize, f64, u32)> = None;

            for (i, seg) in segments.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let other = if seg.a == tail && seg.b != tail {
                    seg.b
                } else if seg.b == tail && seg.a != tail {
                    seg.a
                } else {
                    continue;
                };
                let other_pos = positions[other as usize];
                let out_dir = match unit_dir(tail_pos, other_pos) {
                    Some(d) => d,
                    None => continue,
                };
                let cos_a = tail_in.dot(out_dir).clamp(-1.0, 1.0);
                let angle = cos_a.acos().to_degrees();
                if angle > max_turn_deg + 1e-9 {
                    continue;
                }
                let better = match best_tail {
                    None => true,
                    Some((bi, ba, _)) => {
                        angle < ba - 1e-12 || ((angle - ba).abs() <= 1e-12 && i < bi)
                    }
                };
                if better {
                    best_tail = Some((i, angle, other));
                }
            }

            if let Some((i, _angle, other)) = best_tail {
                used[i] = true;
                ids.push(other);
                tail_in = unit_dir(tail_pos, positions[other as usize]).unwrap_or(tail_in);
                continue;
            }

            let head = ids[0];
            let head_pos = positions[head as usize];
            let mut best_head: Option<(usize, f64, u32)> = None;

            for (i, seg) in segments.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let other = if seg.a == head && seg.b != head {
                    seg.b
                } else if seg.b == head && seg.a != head {
                    seg.a
                } else {
                    continue;
                };
                let other_pos = positions[other as usize];
                let out_dir = match unit_dir(head_pos, other_pos) {
                    Some(d) => d,
                    None => continue,
                };
                let cos_a = head_in.dot(out_dir).clamp(-1.0, 1.0);
                let angle = cos_a.acos().to_degrees();
                if angle > max_turn_deg + 1e-9 {
                    continue;
                }
                let better = match best_head {
                    None => true,
                    Some((bi, ba, _)) => {
                        angle < ba - 1e-12 || ((angle - ba).abs() <= 1e-12 && i < bi)
                    }
                };
                if better {
                    best_head = Some((i, angle, other));
                }
            }

            if let Some((i, _angle, other)) = best_head {
                used[i] = true;
                ids.insert(0, other);
                head_in = unit_dir(head_pos, positions[other as usize]).unwrap_or(head_in);
                continue;
            }

            break;
        }

        chains.push(ids.into_iter().map(|i| positions[i as usize]).collect());
    }

    chains
}

fn compute_arc_t(points: &[Vec3]) -> Vec<f32> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    let mut t = vec![0.0f32; n];
    if n == 1 {
        return t;
    }
    let mut cum = vec![0.0f64; n];
    for i in 1..n {
        cum[i] = cum[i - 1] + points[i].sub(points[i - 1]).len();
    }
    let total = cum[n - 1];
    if total > 1e-12 {
        for i in 0..n {
            t[i] = (cum[i] / total).clamp(0.0, 1.0) as f32;
        }
        t[0] = 0.0;
        t[n - 1] = 1.0;
    } else {
        for i in 1..n {
            t[i] = if i + 1 == n { 1.0 } else { 0.0 };
        }
    }
    t
}

pub fn extract_scene_strokes(scene: &Scene, cfg: &StrokeConfig) -> Vec<StrokePolyline> {
    let mut out = Vec::new();

    for part in &scene.parts {
        let mesh = &part.mesh;
        if mesh.triangles.is_empty() || mesh.positions.is_empty() {
            continue;
        }

        let mut weld: BTreeMap<QuantKey, u32> = BTreeMap::new();
        let mut welded_positions: Vec<Vec3> = Vec::new();

        for p in &mesh.positions {
            let key = quantize(*p);
            weld.entry(key).or_insert_with(|| {
                let id = welded_positions.len() as u32;
                welded_positions.push(*p);
                id
            });
        }

        let mut triangle_vertex_ids: Vec<[u32; 3]> = Vec::with_capacity(mesh.triangles.len());
        for tri in &mesh.triangles {
            let mut ids = [0u32; 3];
            let mut valid = true;
            for (k, &vi) in tri.iter().enumerate() {
                match mesh.positions.get(vi as usize) {
                    Some(p) => {
                        ids[k] = *weld.get(&quantize(*p)).unwrap_or(&0);
                    }
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid {
                triangle_vertex_ids.push(ids);
            }
        }

        let mut edge_faces: BTreeMap<(u32, u32), Vec<FaceInfo>> = BTreeMap::new();
        for (ti, &[ia, ib, ic]) in triangle_vertex_ids.iter().enumerate() {
            let pa = welded_positions[ia as usize];
            let pb = welded_positions[ib as usize];
            let pc = welded_positions[ic as usize];
            let n = pb.sub(pa).cross(pc.sub(pa));
            let normal = if n.len_sq() > 1e-24 { n.normalize() } else { Vec3::Y };
            let mat_id = mesh.material_ids.get(ti).copied().unwrap_or(0);
            let info = FaceInfo { normal, mat_id };
            for (u, v) in [(ia, ib), (ib, ic), (ic, ia)] {
                if u == v {
                    continue;
                }
                let key = if u < v { (u, v) } else { (v, u) };
                edge_faces.entry(key).or_default().push(info);
            }
        }

        let mut crease_segments: Vec<RawSegment> = Vec::new();
        let mut boundary_segments: Vec<RawSegment> = Vec::new();
        let mut seam_segments: Vec<RawSegment> = Vec::new();

        for (&(u, v), faces) in &edge_faces {
            let seg = RawSegment { a: u, b: v };

            if faces.len() == 1 {
                if cfg.include_boundaries {
                    boundary_segments.push(seg);
                }
                continue;
            }

            if faces.len() < 2 {
                continue;
            }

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

        let groups: [(StrokeKind, Vec<RawSegment>); 3] = [
            (StrokeKind::Crease, crease_segments),
            (StrokeKind::Boundary, boundary_segments),
            (StrokeKind::MaterialSeam, seam_segments),
        ];

        for (kind, segments) in groups {
            if segments.is_empty() {
                continue;
            }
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
    }

    out
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f64(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push_str("0.0");
        return;
    }
    let txt = format!("{}", v);
    out.push_str(&txt);
    if !txt.contains('.') && !txt.contains('e') && !txt.contains('E') {
        out.push_str(".0");
    }
}

fn push_json_f32(out: &mut String, v: f32) {
    if !v.is_finite() {
        out.push_str("0.0");
        return;
    }
    let txt = format!("{}", v);
    out.push_str(&txt);
    if !txt.contains('.') && !txt.contains('e') && !txt.contains('E') {
        out.push_str(".0");
    }
}

pub fn strokes_to_json(polylines: &[StrokePolyline]) -> String {
    let mut out = String::new();
    out.push_str("{\"version\":1,\"polylines\":[");
    for (pi, pl) in polylines.iter().enumerate() {
        if pi > 0 {
            out.push(',');
        }
        out.push_str("{\"part\":");
        push_json_string(&mut out, &pl.part);
        out.push_str(",\"kind\":\"");
        out.push_str(pl.kind.as_json_str());
        out.push_str("\",\"points\":[");
        for (i, p) in pl.points.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('[');
            push_json_f64(&mut out, p.x);
            out.push(',');
            push_json_f64(&mut out, p.y);
            out.push(',');
            push_json_f64(&mut out, p.z);
            out.push(']');
        }
        out.push_str("],\"t\":[");
        for (i, t) in pl.arc_t.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_f32(&mut out, *t);
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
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
