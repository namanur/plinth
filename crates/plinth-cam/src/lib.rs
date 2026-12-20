//! Plinth Cam: pure-std cinema CameraRig verbs, dual-spline camera/lookAt
//! shot lists, LookRig lighting spec, camera-path clearance/occlusion linting,
//! and deterministic JSON export.

use plinth_core::{push_json_f64, push_json_str, Aabb, PartRole, Scene, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Easing {
    Linear,
    EaseInOut,
    SmoothStep,
}

impl Easing {
    pub fn apply(self, t: f64) -> f64 {
        let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
        match self {
            Easing::Linear => t,
            Easing::EaseInOut => {
                if t < 0.5 {
                    2.0 * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(2) / 2.0
                }
            }
            Easing::SmoothStep => t * t * (3.0 - 2.0 * t),
        }
    }

    fn as_json_str(self) -> &'static str {
        match self {
            Easing::Linear => "linear",
            Easing::EaseInOut => "ease_in_out",
            Easing::SmoothStep => "smooth_step",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigVerb {
    Establishing,
    Dolly,
    Truck,
    Crane,
    Orbit,
    Tracking,
}

impl RigVerb {
    fn as_json_str(self) -> &'static str {
        match self {
            RigVerb::Establishing => "establishing",
            RigVerb::Dolly => "dolly",
            RigVerb::Truck => "truck",
            RigVerb::Crane => "crane",
            RigVerb::Orbit => "orbit",
            RigVerb::Tracking => "tracking",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LookRig {
    pub preset: String,
    pub sun_azimuth_deg: f64,
    pub sun_elevation_deg: f64,
    pub exposure: f64,
    pub fog_density: f64,
    pub sky_hex: u32,
    pub sun_hex: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShotSpec {
    pub name: String,
    pub rig: RigVerb,
    pub lens_mm: f64,
    pub duration_sec: f64,
    pub easing: Easing,
    pub cam_path: Vec<Vec3>,
    pub look_path: Vec<Vec3>,
    pub handheld_amp: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShotSample {
    pub pos: Vec3,
    pub look_at: Vec3,
    pub fov_deg: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CameraLintIssue {
    pub shot: String,
    pub t: f64,
    pub part: String,
    pub message: String,
}

/// Converts a focal length to vertical FOV for a full-frame 24mm-tall sensor.
pub fn lens_mm_to_vfov_deg(lens_mm: f64) -> f64 {
    if !lens_mm.is_finite() || lens_mm <= 0.0 {
        return 180.0;
    }
    2.0 * (12.0 / lens_mm).atan().to_degrees()
}

fn catmull_rom_eval(points: &[Vec3], u: f64) -> Vec3 {
    let n = points.len();
    if n == 0 {
        return Vec3::ZERO;
    }
    if n == 1 {
        return points[0];
    }
    let u = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.0 };
    let seg_f = u * (n - 1) as f64;
    let mut seg = seg_f.floor() as usize;
    if seg >= n - 1 {
        seg = n - 2;
    }
    let t = (seg_f - seg as f64).clamp(0.0, 1.0);
    let p1 = points[seg];
    let p2 = points[seg + 1];
    let p0 = if seg == 0 {
        p1.scale(2.0).sub(p2)
    } else {
        points[seg - 1]
    };
    let p3 = if seg + 2 < n {
        points[seg + 2]
    } else {
        p2.scale(2.0).sub(p1)
    };
    let t2 = t * t;
    let t3 = t2 * t;
    let d = p1.scale(2.0);
    let c = p2.sub(p0);
    let b = p0
        .scale(2.0)
        .sub(p1.scale(5.0))
        .add(p2.scale(4.0))
        .sub(p3);
    let a = p1.scale(3.0).sub(p0).sub(p2.scale(3.0)).add(p3);
    a.scale(t3)
        .add(b.scale(t2))
        .add(c.scale(t))
        .add(d)
        .scale(0.5)
}

pub fn sample_shot(shot: &ShotSpec, t_norm: f64) -> ShotSample {
    let t = if t_norm.is_finite() {
        t_norm.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let eased = shot.easing.apply(t);
    let pos = catmull_rom_eval(&shot.cam_path, eased);
    let look_at = catmull_rom_eval(&shot.look_path, eased);
    ShotSample {
        pos,
        look_at,
        fov_deg: lens_mm_to_vfov_deg(shot.lens_mm),
    }
}

fn point_in_aabb(p: Vec3, bb: &Aabb) -> bool {
    p.x >= bb.min.x
        && p.x <= bb.max.x
        && p.y >= bb.min.y
        && p.y <= bb.max.y
        && p.z >= bb.min.z
        && p.z <= bb.max.z
}

fn segment_aabb_entry(p0: Vec3, p1: Vec3, bb: &Aabb) -> Option<f64> {
    if !bb.is_valid() {
        return None;
    }
    let d = p1.sub(p0);
    let mut tmin = 0.0f64;
    let mut tmax = 1.0f64;
    let axes = [
        (p0.x, d.x, bb.min.x, bb.max.x),
        (p0.y, d.y, bb.min.y, bb.max.y),
        (p0.z, d.z, bb.min.z, bb.max.z),
    ];
    for (o, dir, bmin, bmax) in axes {
        if dir.abs() < 1e-12 {
            if o < bmin || o > bmax {
                return None;
            }
        } else {
            let mut t1 = (bmin - o) / dir;
            let mut t2 = (bmax - o) / dir;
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
    if tmax < 0.0 || tmin > 1.0 {
        None
    } else {
        Some(tmin.max(0.0))
    }
}

struct LintPart<'a> {
    name: &'a str,
    role: PartRole,
    aabb: Aabb,
}

fn is_intrusive_role(role: PartRole) -> bool {
    matches!(role, PartRole::Solid | PartRole::Wall | PartRole::Roof)
}

fn is_opaque_role(role: PartRole) -> bool {
    matches!(role, PartRole::Solid | PartRole::Wall)
}

const BVH_DIRECT_THRESHOLD: usize = 64;
const BVH_LEAF_SIZE: usize = 4;

struct AabbNode {
    bounds: Aabb,
    left_or_first: u32,
    right: u32,
    count: u32,
}

struct AabbBvh {
    nodes: Vec<AabbNode>,
    part_ids: Vec<u32>,
}

impl AabbBvh {
    fn build(parts: &[LintPart<'_>]) -> Self {
        let mut part_ids: Vec<u32> = (0..parts.len() as u32).collect();
        let mut nodes = Vec::with_capacity(parts.len());
        if !part_ids.is_empty() {
            Self::build_node(parts, &mut part_ids, 0, parts.len(), &mut nodes);
        }
        Self { nodes, part_ids }
    }

    fn build_node(
        parts: &[LintPart<'_>],
        part_ids: &mut [u32],
        start: usize,
        end: usize,
        nodes: &mut Vec<AabbNode>,
    ) -> u32 {
        let mut bounds = Aabb::empty();
        let mut cbounds = Aabb::empty();
        for &pid in &part_ids[start..end] {
            let bb = parts[pid as usize].aabb;
            bounds.min = bounds.min.min(bb.min);
            bounds.max = bounds.max.max(bb.max);
            cbounds.expand(bb.center());
        }
        let node_idx = nodes.len() as u32;
        let len = end - start;
        if len <= BVH_LEAF_SIZE {
            nodes.push(AabbNode {
                bounds,
                left_or_first: start as u32,
                right: 0,
                count: len as u32,
            });
            return node_idx;
        }
        let extent = cbounds.size();
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let coord = |v: Vec3| match axis {
            0 => v.x,
            1 => v.y,
            _ => v.z,
        };
        let mid = len / 2;
        part_ids[start..end].select_nth_unstable_by(mid, |&a, &b| {
            let ca = coord(parts[a as usize].aabb.center());
            let cb = coord(parts[b as usize].aabb.center());
            ca.total_cmp(&cb).then_with(|| a.cmp(&b))
        });
        nodes.push(AabbNode {
            bounds,
            left_or_first: 0,
            right: 0,
            count: 0,
        });
        let left = Self::build_node(parts, part_ids, start, start + mid, nodes);
        let right = Self::build_node(parts, part_ids, start + mid, end, nodes);
        nodes[node_idx as usize].left_or_first = left;
        nodes[node_idx as usize].right = right;
        node_idx
    }

    fn query_hits(
        &self,
        q_pos: Vec3,
        q_pad: Vec3,
        look_at: Vec3,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let inflated = Aabb {
                min: node.bounds.min.sub(q_pad),
                max: node.bounds.max.add(q_pad),
            };
            if !point_in_aabb(q_pos, &inflated)
                && segment_aabb_entry(q_pos, look_at, &node.bounds).is_none()
            {
                continue;
            }
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                out.extend_from_slice(&self.part_ids[first..end]);
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.right;
                sp += 2;
            }
        }
    }
}

fn check_part(
    shot_name: &str,
    t: f64,
    sample: ShotSample,
    part: &LintPart<'_>,
    clearance: f64,
    pad: Vec3,
    issues: &mut Vec<CameraLintIssue>,
) {
    let inflated = Aabb {
        min: part.aabb.min.sub(pad),
        max: part.aabb.max.add(pad),
    };
    if is_intrusive_role(part.role) && point_in_aabb(sample.pos, &inflated) {
        issues.push(CameraLintIssue {
            shot: shot_name.to_string(),
            t,
            part: part.name.to_string(),
            message: format!(
                "camera clips {} within {:.3}m clearance",
                part.name, clearance
            ),
        });
    }
    if is_opaque_role(part.role) {
        if let Some(hit_t) = segment_aabb_entry(sample.pos, sample.look_at, &part.aabb) {
            if hit_t < 1.0 - 1e-9 {
                issues.push(CameraLintIssue {
                    shot: shot_name.to_string(),
                    t,
                    part: part.name.to_string(),
                    message: format!(
                        "line of sight to look_at occluded by {} at t={:.3}",
                        part.name, hit_t
                    ),
                });
            }
        }
    }
}

pub fn lint_shot_clearances(
    shot: &ShotSpec,
    scene: &Scene,
    samples: usize,
    min_clearance: f64,
) -> Vec<CameraLintIssue> {
    let mut issues = Vec::new();
    if samples == 0 {
        return issues;
    }
    let clearance = if min_clearance.is_finite() {
        min_clearance
    } else {
        0.0
    };
    let pad = Vec3::new(clearance, clearance, clearance);
    let q_pad = Vec3::new(clearance.max(0.0), clearance.max(0.0), clearance.max(0.0));
    let parts: Vec<LintPart<'_>> = scene
        .parts
        .iter()
        .filter_map(|part| {
            if !is_intrusive_role(part.role) {
                return None;
            }
            let bb = part.mesh.aabb();
            if !bb.is_valid() {
                return None;
            }
            Some(LintPart {
                name: part.name.as_str(),
                role: part.role,
                aabb: bb,
            })
        })
        .collect();
    if parts.is_empty() {
        return issues;
    }

    if parts.len() < BVH_DIRECT_THRESHOLD {
        for i in 0..samples {
            let t = if samples <= 1 {
                0.0
            } else {
                i as f64 / (samples - 1) as f64
            };
            let sample = sample_shot(shot, t);
            for part in &parts {
                check_part(&shot.name, t, sample, part, clearance, pad, &mut issues);
            }
        }
        return issues;
    }

    let bvh = AabbBvh::build(&parts);
    let mut cands: Vec<u32> = Vec::with_capacity(32);
    for i in 0..samples {
        let t = if samples <= 1 {
            0.0
        } else {
            i as f64 / (samples - 1) as f64
        };
        let sample = sample_shot(shot, t);
        bvh.query_hits(sample.pos, q_pad, sample.look_at, &mut cands);
        if cands.is_empty() {
            continue;
        }
        cands.sort_unstable();
        cands.dedup();
        for &pid in &cands {
            check_part(
                &shot.name,
                t,
                sample,
                &parts[pid as usize],
                clearance,
                pad,
                &mut issues,
            );
        }
    }
    issues
}

fn push_json_path(out: &mut String, path: &[Vec3]) {
    out.push('[');
    for (i, p) in path.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        push_json_f64(out, p.x);
        out.push(',');
        push_json_f64(out, p.y);
        out.push(',');
        push_json_f64(out, p.z);
        out.push(']');
    }
    out.push(']');
}

pub fn shot_list_to_json(look_rig: &LookRig, shots: &[ShotSpec]) -> String {
    let mut out = String::new();
    out.push_str("{\"version\":1,\"look_rig\":{\"preset\":");
    push_json_str(&mut out, &look_rig.preset);
    out.push_str(",\"sun_azimuth_deg\":");
    push_json_f64(&mut out, look_rig.sun_azimuth_deg);
    out.push_str(",\"sun_elevation_deg\":");
    push_json_f64(&mut out, look_rig.sun_elevation_deg);
    out.push_str(",\"exposure\":");
    push_json_f64(&mut out, look_rig.exposure);
    out.push_str(",\"fog_density\":");
    push_json_f64(&mut out, look_rig.fog_density);
    out.push_str(",\"sky_hex\":");
    out.push_str(&look_rig.sky_hex.to_string());
    out.push_str(",\"sun_hex\":");
    out.push_str(&look_rig.sun_hex.to_string());
    out.push_str("},\"shots\":[");
    for (i, shot) in shots.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_str(&mut out, &shot.name);
        out.push_str(",\"rig\":\"");
        out.push_str(shot.rig.as_json_str());
        out.push_str("\",\"lens_mm\":");
        push_json_f64(&mut out, shot.lens_mm);
        out.push_str(",\"duration_sec\":");
        push_json_f64(&mut out, shot.duration_sec);
        out.push_str(",\"easing\":\"");
        out.push_str(shot.easing.as_json_str());
        out.push_str("\",\"cam_path\":");
        push_json_path(&mut out, &shot.cam_path);
        out.push_str(",\"look_path\":");
        push_json_path(&mut out, &shot.look_path);
        out.push_str(",\"handheld_amp\":");
        push_json_f64(&mut out, shot.handheld_amp);
        out.push('}');
    }
    out.push_str("]}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use plinth_core::{primitives, Material};

    fn test_shot(cam_path: Vec<Vec3>, look_path: Vec<Vec3>) -> ShotSpec {
        ShotSpec {
            name: "test_shot".to_string(),
            rig: RigVerb::Establishing,
            lens_mm: 35.0,
            duration_sec: 4.0,
            easing: Easing::Linear,
            cam_path,
            look_path,
            handheld_amp: 0.0,
        }
    }

    #[test]
    fn lens_mm_conversion_matches_35mm_full_frame() {
        let vfov_24 = lens_mm_to_vfov_deg(24.0);
        let expected_24 = 2.0 * (12.0f64 / 24.0).atan().to_degrees();
        assert!((vfov_24 - expected_24).abs() < 1e-12);
        assert!((vfov_24 - 53.13010235415598).abs() < 1e-9);

        let vfov_35 = lens_mm_to_vfov_deg(35.0);
        let expected_35 = 2.0 * (12.0f64 / 35.0).atan().to_degrees();
        assert!((vfov_35 - expected_35).abs() < 1e-12);
        assert!((vfov_35 - 37.84928805003409).abs() < 1e-6);

        let vfov_50 = lens_mm_to_vfov_deg(50.0);
        assert!(vfov_50 > 0.0 && vfov_50.is_finite());
        assert!(vfov_24 > vfov_35 && vfov_35 > vfov_50);
    }

    #[test]
    fn sample_shot_interpolates_endpoints_and_midpoint() {
        let cam_path = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
        ];
        let look_path = vec![
            Vec3::new(0.0, 2.0, 10.0),
            Vec3::new(0.0, 2.0, 10.0),
            Vec3::new(0.0, 2.0, 10.0),
        ];

        for easing in [Easing::Linear, Easing::EaseInOut, Easing::SmoothStep] {
            let mut shot = test_shot(cam_path.clone(), look_path.clone());
            shot.easing = easing;

            let start = sample_shot(&shot, 0.0);
            assert_eq!(start.pos, cam_path[0]);
            assert_eq!(start.look_at, look_path[0]);
            assert!((start.fov_deg - lens_mm_to_vfov_deg(35.0)).abs() < 1e-12);

            let end = sample_shot(&shot, 1.0);
            assert_eq!(end.pos, cam_path[2]);
            assert_eq!(end.look_at, look_path[2]);

            let mid = sample_shot(&shot, 0.5);
            assert!((mid.pos.x - 2.0).abs() < 1e-9, "x={}", mid.pos.x);
            assert!((mid.pos.y).abs() < 1e-9);
            assert!((mid.pos.z).abs() < 1e-9);
            assert!((mid.look_at.y - 2.0).abs() < 1e-9);
            assert!((mid.look_at.z - 10.0).abs() < 1e-9);

            assert_eq!(sample_shot(&shot, -1.0).pos, cam_path[0]);
            assert_eq!(sample_shot(&shot, 2.0).pos, cam_path[2]);
        }

        let linear = test_shot(cam_path.clone(), look_path.clone());
        let mut eased = test_shot(cam_path, look_path);
        eased.easing = Easing::EaseInOut;
        let q = sample_shot(&linear, 0.25);
        let qe = sample_shot(&eased, 0.25);
        assert!((q.pos.x - 1.0).abs() < 1e-9);
        assert!(qe.pos.x < q.pos.x, "ease-in-out should lag linear early");
    }

    #[test]
    fn camera_lint_catches_wall_clipping_and_occlusion() {
        let mut scene = Scene::new();
        scene.add_part(
            "blocking_wall",
            PartRole::Wall,
            primitives::box_grounded(2.0, 4.0, 0.5, 0),
            Material::matte("wall_mat", 0xCCCCCC, 0.8),
        );

        let clip_shot = ShotSpec {
            name: "clip_shot".to_string(),
            rig: RigVerb::Dolly,
            lens_mm: 28.0,
            duration_sec: 3.0,
            easing: Easing::Linear,
            cam_path: vec![Vec3::new(0.0, 2.0, 0.0)],
            look_path: vec![Vec3::new(0.0, 2.0, 5.0)],
            handheld_amp: 0.0,
        };
        let clip_issues = lint_shot_clearances(&clip_shot, &scene, 4, 0.2);
        assert!(!clip_issues.is_empty());
        assert!(clip_issues
            .iter()
            .any(|i| i.part == "blocking_wall"
                && i.shot == "clip_shot"
                && i.message.to_lowercase().contains("clip")));
        assert!(clip_issues
            .iter()
            .all(|i| i.t >= 0.0 && i.t <= 1.0));

        let occluded_shot = ShotSpec {
            name: "occluded_shot".to_string(),
            rig: RigVerb::Truck,
            lens_mm: 28.0,
            duration_sec: 3.0,
            easing: Easing::Linear,
            cam_path: vec![Vec3::new(-3.0, 2.0, 0.0)],
            look_path: vec![Vec3::new(3.0, 2.0, 0.0)],
            handheld_amp: 0.0,
        };
        let occluded_issues = lint_shot_clearances(&occluded_shot, &scene, 3, 0.2);
        assert!(occluded_issues
            .iter()
            .any(|i| i.part == "blocking_wall"
                && i.message.to_lowercase().contains("occlud")));

        let clear_shot = ShotSpec {
            name: "clear_shot".to_string(),
            rig: RigVerb::Tracking,
            lens_mm: 28.0,
            duration_sec: 3.0,
            easing: Easing::Linear,
            cam_path: vec![Vec3::new(-3.0, 2.0, 5.0), Vec3::new(3.0, 2.0, 5.0)],
            look_path: vec![Vec3::new(-3.0, 2.0, 10.0), Vec3::new(3.0, 2.0, 10.0)],
            handheld_amp: 0.0,
        };
        let clear_issues = lint_shot_clearances(&clear_shot, &scene, 5, 0.2);
        assert!(clear_issues.is_empty(), "unexpected issues: {:?}", clear_issues);
        assert!(lint_shot_clearances(&clip_shot, &scene, 0, 0.2).is_empty());
    }

    #[test]
    fn shot_list_json_is_well_formed() {
        let look_rig = LookRig {
            preset: "dusk \"golden\"\n".to_string(),
            sun_azimuth_deg: 135.0,
            sun_elevation_deg: 18.5,
            exposure: 1.1,
            fog_density: 0.004,
            sky_hex: 0x1B2A3C,
            sun_hex: 0xFFD08A,
        };
        let shots = vec![
            ShotSpec {
                name: "hero \"dolly\"\n".to_string(),
                rig: RigVerb::Dolly,
                lens_mm: 35.0,
                duration_sec: 4.0,
                easing: Easing::EaseInOut,
                cam_path: vec![Vec3::new(0.0, 1.5, 5.0), Vec3::new(1.0, 1.5, 3.0)],
                look_path: vec![Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 2.0, 0.0)],
                handheld_amp: 0.02,
            },
            test_shot(
                vec![Vec3::new(f64::NAN, 0.0, 0.0)],
                vec![Vec3::new(0.0, 1.0, 0.0)],
            ),
        ];

        let json = shot_list_to_json(&look_rig, &shots);
        assert!(json.starts_with("{\"version\":1,\"look_rig\":{\"preset\":"));
        assert!(json.ends_with("]}"));
        assert!(json.contains("\"preset\":\"dusk \\\"golden\\\"\\n\""));
        assert!(json.contains("\"sun_azimuth_deg\":135.0"));
        assert!(json.contains("\"sky_hex\":"));
        assert!(json.contains("\"sun_hex\":"));
        assert!(json.contains("\"shots\":[{\"name\":\"hero \\\"dolly\\\"\\n\""));
        assert!(json.contains("\"rig\":\"dolly\""));
        assert!(json.contains("\"easing\":\"ease_in_out\""));
        assert!(json.contains("\"cam_path\":[["));
        assert!(json.contains("\"look_path\":[["));
        assert!(json.contains("\"handheld_amp\":"));
        assert!(!json.contains("NaN"));
        assert!(!json.contains("inf"));
        assert!(!json.contains("Infinity"));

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

        let empty = shot_list_to_json(&look_rig, &[]);
        assert!(empty.starts_with("{\"version\":1,\"look_rig\":{"));
        assert!(empty.ends_with(",\"shots\":[]}"));
    }

    #[test]
    fn camera_lint_aabb_bvh_matches_direct_scan_over_64_parts() {
        let mut scene = Scene::new();
        let mat = Material::matte("mat", 0xCCCCCC, 0.8);
        let grid = 10usize; // 100 parts > BVH_DIRECT_THRESHOLD
        for gx in 0..grid {
            for gz in 0..grid {
                let mut m = primitives::box_grounded(1.0, 3.0, 1.0, 0);
                m.translate(Vec3::new(
                    (gx as f64 - 4.5) * 3.0,
                    0.0,
                    (gz as f64 - 4.5) * 3.0,
                ));
                let role = if (gx + gz) % 5 == 0 {
                    PartRole::Roof
                } else if (gx + gz) % 2 == 0 {
                    PartRole::Wall
                } else {
                    PartRole::Solid
                };
                scene.add_part(format!("p_{}_{}", gx, gz), role, m, mat.clone());
            }
        }
        let shot = ShotSpec {
            name: "flythrough".to_string(),
            rig: RigVerb::Tracking,
            lens_mm: 35.0,
            duration_sec: 5.0,
            easing: Easing::Linear,
            cam_path: vec![
                Vec3::new(-15.0, 1.8, -15.0),
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(15.0, 1.8, 15.0),
            ],
            look_path: vec![
                Vec3::new(-10.0, 1.5, -10.0),
                Vec3::new(4.0, 1.5, 4.0),
                Vec3::new(18.0, 1.5, 18.0),
            ],
            handheld_amp: 0.0,
        };
        let samples = 64usize;
        let clearance = 0.25;
        let pad = Vec3::new(clearance, clearance, clearance);
        let parts: Vec<LintPart<'_>> = scene
            .parts
            .iter()
            .filter_map(|p| {
                let bb = p.mesh.aabb();
                (is_intrusive_role(p.role) && bb.is_valid()).then_some(LintPart {
                    name: p.name.as_str(),
                    role: p.role,
                    aabb: bb,
                })
            })
            .collect();
        assert_eq!(parts.len(), 100);
        let mut expected = Vec::new();
        for i in 0..samples {
            let t = i as f64 / (samples - 1) as f64;
            let sample = sample_shot(&shot, t);
            for part in &parts {
                check_part(&shot.name, t, sample, part, clearance, pad, &mut expected);
            }
        }
        let actual = lint_shot_clearances(&shot, &scene, samples, clearance);
        assert!(!actual.is_empty());
        assert_eq!(actual, expected);
    }
}
