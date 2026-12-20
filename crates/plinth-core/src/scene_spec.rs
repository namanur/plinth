//! Pure-std declarative JSON Scene Spec loader (`load_scene_spec`) with strict
//! unknown-key diagnostics, alias suggestions, Levenshtein fuzzy matching,
//! hierarchical groups, `ring_array` instancing, and `tube_along_points` sweeps.

use crate::glb::{parse_json, JsonVal};
use crate::primitives;
use crate::{Color, Material, Mesh, PartRole, Scene, Vec3};
use std::collections::HashMap;
use std::f64::consts::PI;

const ROOT_KEYS: &[&str] = &["version", "materials", "groups", "parts"];
const MATERIAL_KEYS: &[&str] = &[
    "color",
    "roughness",
    "metallic",
    "emissive",
    "opacity",
    "double_sided",
];
const GROUP_KEYS: &[&str] = &[
    "name",
    "parent",
    "pivot",
    "translate",
    "rotate_deg",
    "scale",
];
const PART_KEYS: &[&str] = &[
    "name",
    "group",
    "role",
    "material",
    "primitive",
    "translate",
    "rotate_deg",
    "scale",
    "ring_array",
    "tube_along_points",
];
const PRIM_KEYS: &[&str] = &[
    "type",
    "radius",
    "r",
    "r_bottom",
    "r_top",
    "r_inner",
    "r_outer",
    "major_r",
    "minor_r",
    "height",
    "rings",
    "sectors",
    "segs",
    "major_segs",
    "minor_segs",
];
const RING_ARRAY_KEYS: &[&str] = &["count", "radius", "y", "phase_deg", "twist_deg", "tilt_deg", "scale"];
const TUBE_KEYS: &[&str] = &["points", "radius", "radii", "sides", "segs"];

/// Diagnostic emitted by `load_scene_spec` on validation or parsing errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneDiagnostic {
    pub path: String,
    pub code: &'static str,
    pub msg: String,
    pub did_you_mean: Option<&'static str>,
}

/// World-space bounding box summary for a parsed scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldBbox {
    pub min: Vec3,
    pub max: Vec3,
    pub center: Vec3,
    pub radius: f64,
}

/// Named hierarchical group entry mapping back to `Scene::parts` indices.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneGroup {
    pub name: String,
    pub parent: Option<String>,
    pub pivot: Vec3,
    pub part_indices: Vec<usize>,
}

/// Result of successfully parsing and constructing a scene from JSON spec bytes.
#[derive(Debug, Clone)]
pub struct ParsedSceneSpec {
    pub scene: Scene,
    pub bbox: WorldBbox,
    pub groups: Vec<SceneGroup>,
}

fn levenshtein(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut cur = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = if ca.to_ascii_lowercase() == cb.to_ascii_lowercase() {
                0
            } else {
                1
            };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[bb.len()]
}

fn suggest_key(key: &str, allowed: &'static [&'static str]) -> Option<&'static str> {
    let alias = match key {
        "metalness" => Some("metallic"),
        "emissiveIntensity" | "emissiveColor" => Some("emissive"),
        "alpha" | "transparency" => Some("opacity"),
        "albedo" | "baseColor" => Some("color"),
        "pos" | "position" => Some("translate"),
        "rot" | "rotation" => Some("rotate_deg"),
        "segments" => Some("segs"),
        _ => None,
    };
    if let Some(a) = alias {
        if allowed.contains(&a) {
            return Some(a);
        }
    }
    let mut best: Option<(&'static str, usize)> = None;
    for &cand in allowed {
        let d = levenshtein(key, cand);
        if d <= 2 && best.map_or(true, |(_, bd)| d < bd) {
            best = Some((cand, d));
        }
    }
    best.map(|(k, _)| k)
}

fn check_unknown_keys(
    entries: &[(String, JsonVal)],
    allowed: &'static [&'static str],
    path: &str,
    diags: &mut Vec<SceneDiagnostic>,
) {
    for (k, _) in entries {
        if !allowed.contains(&k.as_str()) {
            let suggestion = suggest_key(k, allowed);
            let msg = match suggestion {
                Some(s) => format!("unknown key '{k}' (did you mean '{s}'?)"),
                None => format!("unknown key '{k}'"),
            };
            diags.push(SceneDiagnostic {
                path: if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                },
                code: "unknown_key",
                msg,
                did_you_mean: suggestion,
            });
        }
    }
}

fn parse_vec3(v: &JsonVal, path: &str, diags: &mut Vec<SceneDiagnostic>) -> Option<Vec3> {
    let Some(arr) = v.as_arr() else {
        diags.push(SceneDiagnostic {
            path: path.into(),
            code: "invalid_type",
            msg: "expected [x, y, z] array".into(),
            did_you_mean: None,
        });
        return None;
    };
    if arr.len() != 3 {
        diags.push(SceneDiagnostic {
            path: path.into(),
            code: "invalid_len",
            msg: format!("expected 3 elements, got {}", arr.len()),
            did_you_mean: None,
        });
        return None;
    }
    let (Some(x), Some(y), Some(z)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64()) else {
        diags.push(SceneDiagnostic {
            path: path.into(),
            code: "invalid_type",
            msg: "expected finite numbers in vec3".into(),
            did_you_mean: None,
        });
        return None;
    };
    Some(Vec3::new(x, y, z))
}

fn parse_rgb_or_hex(v: &JsonVal, path: &str, diags: &mut Vec<SceneDiagnostic>) -> Option<[f32; 3]> {
    if let Some(s) = v.as_str() {
        let hex_str = s.trim_start_matches('#');
        if let Ok(hex) = u32::from_str_radix(hex_str, 16) {
            if hex_str.len() == 6 {
                let c = Color::from_hex(hex).rgba;
                return Some([c[0], c[1], c[2]]);
            }
        }
        diags.push(SceneDiagnostic {
            path: path.into(),
            code: "invalid_color",
            msg: format!("invalid hex color '{s}'"),
            did_you_mean: None,
        });
        return None;
    }
    if let Some(arr) = v.as_arr() {
        if arr.len() == 3 || arr.len() == 4 {
            let (Some(r), Some(g), Some(b)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
            else {
                diags.push(SceneDiagnostic {
                    path: path.into(),
                    code: "invalid_type",
                    msg: "expected numeric RGB array".into(),
                    did_you_mean: None,
                });
                return None;
            };
            return Some([r as f32, g as f32, b as f32]);
        }
    }
    diags.push(SceneDiagnostic {
        path: path.into(),
        code: "invalid_color",
        msg: "expected '#RRGGBB' string or [r, g, b] array".into(),
        did_you_mean: None,
    });
    None
}

fn parse_role(s: Option<&str>) -> PartRole {
    match s {
        Some("Floor") | Some("floor") => PartRole::Floor,
        Some("Wall") | Some("wall") => PartRole::Wall,
        Some("Roof") | Some("roof") => PartRole::Roof,
        Some("Prop") | Some("prop") => PartRole::Prop,
        Some("Foliage") | Some("foliage") => PartRole::Foliage,
        _ => PartRole::Solid,
    }
}

fn rotate_xyz_deg(v: Vec3, deg: Vec3) -> Vec3 {
    let mut p = v;
    if deg.x != 0.0 {
        p = p.rotate_axis(Vec3::X, deg.x.to_radians());
    }
    if deg.y != 0.0 {
        p = p.rotate_axis(Vec3::Y, deg.y.to_radians());
    }
    if deg.z != 0.0 {
        p = p.rotate_axis(Vec3::Z, deg.z.to_radians());
    }
    p
}

fn transform_mesh(mesh: &mut Mesh, translate: Vec3, rotate_deg: Vec3, scale: Vec3) {
    let has_rot = rotate_deg.x != 0.0 || rotate_deg.y != 0.0 || rotate_deg.z != 0.0;
    let has_scale = scale.x != 1.0 || scale.y != 1.0 || scale.z != 1.0;
    for p in &mut mesh.positions {
        let mut q = Vec3::new(p.x * scale.x, p.y * scale.y, p.z * scale.z);
        if has_rot {
            q = rotate_xyz_deg(q, rotate_deg);
        }
        *p = q.add(translate);
    }
    if has_scale {
        mesh.recompute_normals();
    } else if has_rot {
        for n in &mut mesh.normals {
            *n = rotate_xyz_deg(*n, rotate_deg).normalize();
        }
    }
}

#[derive(Clone)]
struct GroupTransform {
    translate: Vec3,
    rotate_deg: Vec3,
    scale: Vec3,
    parent: Option<String>,
}

fn apply_group_chain(
    mesh: &mut Mesh,
    start_group: Option<&str>,
    transforms: &HashMap<String, GroupTransform>,
) {
    let mut cur = start_group;
    let mut guard = 0usize;
    while let Some(name) = cur {
        if guard > 64 {
            break;
        }
        guard += 1;
        let Some(gt) = transforms.get(name) else {
            break;
        };
        transform_mesh(mesh, gt.translate, gt.rotate_deg, gt.scale);
        cur = gt.parent.as_deref();
    }
}

fn build_primitive(prim: &JsonVal, path: &str, diags: &mut Vec<SceneDiagnostic>) -> Option<Mesh> {
    let Some(entries) = prim.as_obj() else {
        diags.push(SceneDiagnostic {
            path: path.into(),
            code: "invalid_type",
            msg: "primitive must be a JSON object".into(),
            did_you_mean: None,
        });
        return None;
    };
    check_unknown_keys(entries, PRIM_KEYS, path, diags);
    let ty = prim.get("type").and_then(JsonVal::as_str).unwrap_or("");
    match ty {
        "sphere" => {
            let r = prim
                .get("radius")
                .or_else(|| prim.get("r"))
                .and_then(JsonVal::as_f64)
                .unwrap_or(1.0);
            let rings = prim.get("rings").and_then(JsonVal::as_usize).unwrap_or(16).max(2);
            let sectors = prim
                .get("sectors")
                .or_else(|| prim.get("segs"))
                .and_then(JsonVal::as_usize)
                .unwrap_or(24)
                .max(3);
            if r <= 0.0 {
                diags.push(SceneDiagnostic {
                    path: format!("{path}.radius"),
                    code: "invalid_value",
                    msg: "sphere radius must be > 0".into(),
                    did_you_mean: None,
                });
                return None;
            }
            Some(primitives::sphere(r, rings, sectors, 0))
        }
        "capsule" => {
            let r = prim
                .get("radius")
                .or_else(|| prim.get("r"))
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.5);
            let h = prim.get("height").and_then(JsonVal::as_f64).unwrap_or(1.0);
            let rings = prim.get("rings").and_then(JsonVal::as_usize).unwrap_or(12).max(2);
            let sectors = prim
                .get("sectors")
                .or_else(|| prim.get("segs"))
                .and_then(JsonVal::as_usize)
                .unwrap_or(16)
                .max(3);
            if r <= 0.0 || h < 0.0 {
                diags.push(SceneDiagnostic {
                    path: path.into(),
                    code: "invalid_value",
                    msg: "capsule requires radius > 0 and height >= 0".into(),
                    did_you_mean: None,
                });
                return None;
            }
            Some(primitives::capsule(r, h, rings, sectors, 0))
        }
        "cylinder" => {
            let r = prim
                .get("radius")
                .or_else(|| prim.get("r"))
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.5);
            let r_bot = prim.get("r_bottom").and_then(JsonVal::as_f64).unwrap_or(r);
            let r_top = prim.get("r_top").and_then(JsonVal::as_f64).unwrap_or(r);
            let h = prim.get("height").and_then(JsonVal::as_f64).unwrap_or(1.0);
            let segs = prim.get("segs").and_then(JsonVal::as_usize).unwrap_or(20).max(3);
            if h <= 0.0 {
                diags.push(SceneDiagnostic {
                    path: format!("{path}.height"),
                    code: "invalid_value",
                    msg: "cylinder height must be > 0".into(),
                    did_you_mean: None,
                });
                return None;
            }
            Some(primitives::cylinder_grounded(r_bot, r_top, h, segs, 0))
        }
        "torus" => {
            let major_r = prim.get("major_r").and_then(JsonVal::as_f64).unwrap_or(1.0);
            let minor_r = prim.get("minor_r").and_then(JsonVal::as_f64).unwrap_or(0.25);
            let major_segs = prim
                .get("major_segs")
                .or_else(|| prim.get("segs"))
                .and_then(JsonVal::as_usize)
                .unwrap_or(24)
                .max(3);
            let minor_segs = prim
                .get("minor_segs")
                .and_then(JsonVal::as_usize)
                .unwrap_or(12)
                .max(3);
            if major_r <= 0.0 || minor_r <= 0.0 {
                diags.push(SceneDiagnostic {
                    path: path.into(),
                    code: "invalid_value",
                    msg: "torus requires major_r > 0 and minor_r > 0".into(),
                    did_you_mean: None,
                });
                return None;
            }
            Some(primitives::torus(major_r, minor_r, major_segs, minor_segs, 0))
        }
        "annulus" => {
            let r_in = prim.get("r_inner").and_then(JsonVal::as_f64).unwrap_or(0.5);
            let r_out = prim.get("r_outer").and_then(JsonVal::as_f64).unwrap_or(1.0);
            let h = prim.get("height").and_then(JsonVal::as_f64).unwrap_or(0.2);
            let segs = prim.get("segs").and_then(JsonVal::as_usize).unwrap_or(24).max(3);
            if r_in < 0.0 || r_out <= r_in || h <= 0.0 {
                diags.push(SceneDiagnostic {
                    path: path.into(),
                    code: "invalid_value",
                    msg: "annulus requires 0 <= r_inner < r_outer and height > 0".into(),
                    did_you_mean: None,
                });
                return None;
            }
            Some(primitives::annulus(r_in, r_out, h, segs, 0))
        }
        other => {
            diags.push(SceneDiagnostic {
                path: format!("{path}.type"),
                code: "unknown_primitive",
                msg: format!("unsupported primitive '{other}'"),
                did_you_mean: None,
            });
            None
        }
    }
}

fn build_tube(tube: &JsonVal, path: &str, diags: &mut Vec<SceneDiagnostic>) -> Option<Mesh> {
    let Some(entries) = tube.as_obj() else {
        diags.push(SceneDiagnostic {
            path: path.into(),
            code: "invalid_type",
            msg: "tube_along_points must be a JSON object".into(),
            did_you_mean: None,
        });
        return None;
    };
    check_unknown_keys(entries, TUBE_KEYS, path, diags);
    let Some(pts_arr) = tube.get("points").and_then(JsonVal::as_arr) else {
        diags.push(SceneDiagnostic {
            path: format!("{path}.points"),
            code: "missing_field",
            msg: "tube_along_points requires 'points' array".into(),
            did_you_mean: None,
        });
        return None;
    };
    let mut pts = Vec::with_capacity(pts_arr.len());
    for (i, p) in pts_arr.iter().enumerate() {
        if let Some(v) = parse_vec3(p, &format!("{path}.points[{i}]"), diags) {
            pts.push(v);
        }
    }
    if pts.len() < 2 {
        diags.push(SceneDiagnostic {
            path: format!("{path}.points"),
            code: "invalid_len",
            msg: "tube_along_points requires at least 2 points".into(),
            did_you_mean: None,
        });
        return None;
    }
    let default_r = tube.get("radius").and_then(JsonVal::as_f64).unwrap_or(0.05);
    let radii: Vec<f64> = if let Some(rarr) = tube.get("radii").and_then(JsonVal::as_arr) {
        if rarr.len() != pts.len() {
            diags.push(SceneDiagnostic {
                path: format!("{path}.radii"),
                code: "invalid_len",
                msg: format!("radii len ({}) must match points len ({})", rarr.len(), pts.len()),
                did_you_mean: None,
            });
            return None;
        }
        rarr.iter()
            .map(|x| x.as_f64().unwrap_or(default_r).max(1e-4))
            .collect()
    } else {
        vec![default_r.max(1e-4); pts.len()]
    };
    let sides = tube
        .get("sides")
        .or_else(|| tube.get("segs"))
        .and_then(JsonVal::as_usize)
        .unwrap_or(10)
        .max(3);
    Some(primitives::sweep_tube_bishop(&pts, &radii, sides, Color::WHITE.rgba, 0))
}

/// Parses and validates a declarative JSON scene spec into a `Scene`, world bounding box,
/// and hierarchical group table.
pub fn load_scene_spec(json_bytes: &[u8]) -> Result<ParsedSceneSpec, Vec<SceneDiagnostic>> {
    let root = parse_json(json_bytes).map_err(|e| {
        vec![SceneDiagnostic {
            path: String::new(),
            code: "json_parse_error",
            msg: e,
            did_you_mean: None,
        }]
    })?;
    let mut diags = Vec::new();
    let Some(root_entries) = root.as_obj() else {
        return Err(vec![SceneDiagnostic {
            path: String::new(),
            code: "invalid_type",
            msg: "root must be a JSON object".into(),
            did_you_mean: None,
        }]);
    };
    check_unknown_keys(root_entries, ROOT_KEYS, "", &mut diags);

    // 1. Materials
    let mut materials: HashMap<String, Material> = HashMap::new();
    if let Some(mats_val) = root.get("materials") {
        if let Some(entries) = mats_val.as_obj() {
            for (mname, mval) in entries {
                let mpath = format!("materials.{mname}");
                let Some(mentries) = mval.as_obj() else {
                    diags.push(SceneDiagnostic {
                        path: mpath,
                        code: "invalid_type",
                        msg: "material must be a JSON object".into(),
                        did_you_mean: None,
                    });
                    continue;
                };
                check_unknown_keys(mentries, MATERIAL_KEYS, &mpath, &mut diags);
                let rgb = mval
                    .get("color")
                    .and_then(|c| parse_rgb_or_hex(c, &format!("{mpath}.color"), &mut diags))
                    .unwrap_or([0.8, 0.8, 0.8]);
                let roughness = mval
                    .get("roughness")
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(0.6) as f32;
                let metallic = mval
                    .get("metallic")
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(0.0) as f32;
                let emissive = mval
                    .get("emissive")
                    .and_then(|e| parse_rgb_or_hex(e, &format!("{mpath}.emissive"), &mut diags))
                    .unwrap_or([0.0; 3]);
                let opacity = mval
                    .get("opacity")
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(1.0) as f32;
                let double_sided = mval
                    .get("double_sided")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false);
                materials.insert(
                    mname.clone(),
                    Material {
                        name: mname.clone(),
                        base_color: [rgb[0], rgb[1], rgb[2], opacity.clamp(0.0, 1.0)],
                        roughness: roughness.clamp(0.04, 1.0),
                        metallic: metallic.clamp(0.0, 1.0),
                        emissive,
                        opacity: opacity.clamp(0.0, 1.0),
                        double_sided,
                    },
                );
            }
        } else {
            diags.push(SceneDiagnostic {
                path: "materials".into(),
                code: "invalid_type",
                msg: "materials must be an object".into(),
                did_you_mean: None,
            });
        }
    }

    // 2. Groups
    let mut groups: Vec<SceneGroup> = Vec::new();
    let mut group_idx: HashMap<String, usize> = HashMap::new();
    let mut group_xforms: HashMap<String, GroupTransform> = HashMap::new();
    if let Some(groups_val) = root.get("groups") {
        if let Some(arr) = groups_val.as_arr() {
            for (gi, gval) in arr.iter().enumerate() {
                let gpath = format!("groups[{gi}]");
                let Some(gentries) = gval.as_obj() else {
                    diags.push(SceneDiagnostic {
                        path: gpath,
                        code: "invalid_type",
                        msg: "group must be an object".into(),
                        did_you_mean: None,
                    });
                    continue;
                };
                check_unknown_keys(gentries, GROUP_KEYS, &gpath, &mut diags);
                let Some(name) = gval.get("name").and_then(JsonVal::as_str) else {
                    diags.push(SceneDiagnostic {
                        path: format!("{gpath}.name"),
                        code: "missing_field",
                        msg: "group requires 'name'".into(),
                        did_you_mean: None,
                    });
                    continue;
                };
                let parent = gval.get("parent").and_then(JsonVal::as_str).map(str::to_owned);
                let pivot = gval
                    .get("pivot")
                    .and_then(|v| parse_vec3(v, &format!("{gpath}.pivot"), &mut diags))
                    .unwrap_or(Vec3::ZERO);
                let translate = gval
                    .get("translate")
                    .and_then(|v| parse_vec3(v, &format!("{gpath}.translate"), &mut diags))
                    .unwrap_or(Vec3::ZERO);
                let rotate_deg = gval
                    .get("rotate_deg")
                    .and_then(|v| parse_vec3(v, &format!("{gpath}.rotate_deg"), &mut diags))
                    .unwrap_or(Vec3::ZERO);
                let scale = gval
                    .get("scale")
                    .and_then(|v| parse_vec3(v, &format!("{gpath}.scale"), &mut diags))
                    .unwrap_or(Vec3::new(1.0, 1.0, 1.0));
                group_idx.insert(name.to_owned(), groups.len());
                group_xforms.insert(
                    name.to_owned(),
                    GroupTransform {
                        translate,
                        rotate_deg,
                        scale,
                        parent: parent.clone(),
                    },
                );
                groups.push(SceneGroup {
                    name: name.to_owned(),
                    parent,
                    pivot,
                    part_indices: Vec::new(),
                });
            }
        } else {
            diags.push(SceneDiagnostic {
                path: "groups".into(),
                code: "invalid_type",
                msg: "groups must be an array".into(),
                did_you_mean: None,
            });
        }
    }

    // 3. Parts
    let mut scene = Scene::new();
    if let Some(parts_val) = root.get("parts") {
        if let Some(arr) = parts_val.as_arr() {
            for (pi, pval) in arr.iter().enumerate() {
                let ppath = format!("parts[{pi}]");
                let Some(pentries) = pval.as_obj() else {
                    diags.push(SceneDiagnostic {
                        path: ppath,
                        code: "invalid_type",
                        msg: "part must be an object".into(),
                        did_you_mean: None,
                    });
                    continue;
                };
                check_unknown_keys(pentries, PART_KEYS, &ppath, &mut diags);
                let name = pval
                    .get("name")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("part");
                let group_name = pval.get("group").and_then(JsonVal::as_str);
                let role = parse_role(pval.get("role").and_then(JsonVal::as_str));
                let mat = if let Some(mname) = pval.get("material").and_then(JsonVal::as_str) {
                    if let Some(m) = materials.get(mname) {
                        m.clone()
                    } else {
                        diags.push(SceneDiagnostic {
                            path: format!("{ppath}.material"),
                            code: "unknown_material",
                            msg: format!("material '{mname}' not found"),
                            did_you_mean: None,
                        });
                        Material::matte(mname, 0xCCCCCC, 0.7)
                    }
                } else {
                    Material::matte("default", 0xCCCCCC, 0.7)
                };

                let base_mesh = if let Some(prim) = pval.get("primitive") {
                    build_primitive(prim, &format!("{ppath}.primitive"), &mut diags)
                } else if let Some(tube) = pval.get("tube_along_points") {
                    build_tube(tube, &format!("{ppath}.tube_along_points"), &mut diags)
                } else {
                    diags.push(SceneDiagnostic {
                        path: ppath.clone(),
                        code: "missing_geometry",
                        msg: "part requires either 'primitive' or 'tube_along_points'".into(),
                        did_you_mean: None,
                    });
                    None
                };

                let Some(mut local_mesh) = base_mesh else {
                    continue;
                };
                let translate = pval
                    .get("translate")
                    .and_then(|v| parse_vec3(v, &format!("{ppath}.translate"), &mut diags))
                    .unwrap_or(Vec3::ZERO);
                let rotate_deg = pval
                    .get("rotate_deg")
                    .and_then(|v| parse_vec3(v, &format!("{ppath}.rotate_deg"), &mut diags))
                    .unwrap_or(Vec3::ZERO);
                let scale = pval
                    .get("scale")
                    .and_then(|v| parse_vec3(v, &format!("{ppath}.scale"), &mut diags))
                    .unwrap_or(Vec3::new(1.0, 1.0, 1.0));
                transform_mesh(&mut local_mesh, translate, rotate_deg, scale);

                if let Some(ra) = pval.get("ring_array") {
                    let rpath = format!("{ppath}.ring_array");
                    let Some(rentries) = ra.as_obj() else {
                        diags.push(SceneDiagnostic {
                            path: rpath,
                            code: "invalid_type",
                            msg: "ring_array must be an object".into(),
                            did_you_mean: None,
                        });
                        continue;
                    };
                    check_unknown_keys(rentries, RING_ARRAY_KEYS, &rpath, &mut diags);
                    let count = ra.get("count").and_then(JsonVal::as_usize).unwrap_or(1).max(1);
                    let radius = ra.get("radius").and_then(JsonVal::as_f64).unwrap_or(1.0);
                    let y = ra.get("y").and_then(JsonVal::as_f64).unwrap_or(0.0);
                    let phase_deg = ra.get("phase_deg").and_then(JsonVal::as_f64).unwrap_or(0.0);
                    let twist_deg = ra.get("twist_deg").and_then(JsonVal::as_f64).unwrap_or(0.0);
                    let tilt_deg = ra.get("tilt_deg").and_then(JsonVal::as_f64).unwrap_or(0.0);
                    let ra_scale = ra
                        .get("scale")
                        .and_then(|v| parse_vec3(v, &format!("{rpath}.scale"), &mut diags))
                        .unwrap_or(Vec3::new(1.0, 1.0, 1.0));

                    for i in 0..count {
                        let ang_deg = phase_deg + 360.0 * (i as f64) / (count as f64);
                        let ang_rad = ang_deg * (PI / 180.0);
                        let mut inst = local_mesh.clone();
                        let pos = Vec3::new(radius * ang_rad.cos(), y, radius * ang_rad.sin());
                        let rot = Vec3::new(tilt_deg, ang_deg + twist_deg, 0.0);
                        transform_mesh(&mut inst, pos, rot, ra_scale);
                        apply_group_chain(&mut inst, group_name, &group_xforms);
                        let part_i = scene.parts.len();
                        scene.add_part(format!("{name}_{i}"), role, inst, mat.clone());
                        if let Some(gn) = group_name {
                            if let Some(&idx) = group_idx.get(gn) {
                                groups[idx].part_indices.push(part_i);
                            }
                        }
                    }
                } else {
                    apply_group_chain(&mut local_mesh, group_name, &group_xforms);
                    let part_i = scene.parts.len();
                    scene.add_part(name, role, local_mesh, mat);
                    if let Some(gn) = group_name {
                        if let Some(&idx) = group_idx.get(gn) {
                            groups[idx].part_indices.push(part_i);
                        }
                    }
                }
            }
        } else {
            diags.push(SceneDiagnostic {
                path: "parts".into(),
                code: "invalid_type",
                msg: "parts must be an array".into(),
                did_you_mean: None,
            });
        }
    }

    if !diags.is_empty() {
        return Err(diags);
    }

    let bb = scene.world_bbox();
    let bbox = if bb.is_valid() {
        let center = bb.center();
        let half = bb.size().scale(0.5);
        WorldBbox {
            min: bb.min,
            max: bb.max,
            center,
            radius: half.len(),
        }
    } else {
        WorldBbox {
            min: Vec3::ZERO,
            max: Vec3::ZERO,
            center: Vec3::ZERO,
            radius: 0.0,
        }
    };

    Ok(ParsedSceneSpec {
        scene,
        bbox,
        groups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_atp_style_spec_loads_ring_array_tube_and_groups() {
        let spec = br##"{
            "version": "0.0.2",
            "materials": {
                "stalk": { "color": "#4A90E2", "roughness": 0.4, "metallic": 0.2 },
                "subunit": { "color": [0.2, 0.8, 0.6], "roughness": 0.35, "metallic": 0.1, "emissive": [0.05, 0.15, 0.2] },
                "helix": { "color": "#FFAA33", "roughness": 0.5, "opacity": 0.85, "double_sided": true }
            },
            "groups": [
                { "name": "f0_ring", "pivot": [0, 0, 0], "translate": [0, 0.5, 0] },
                { "name": "f1_head", "parent": "f0_ring", "pivot": [0, 1.5, 0], "translate": [0, 1.2, 0] }
            ],
            "parts": [
                {
                    "name": "c_subunit",
                    "group": "f0_ring",
                    "role": "Prop",
                    "material": "subunit",
                    "primitive": { "type": "capsule", "radius": 0.2, "height": 0.6, "rings": 8, "sectors": 12 },
                    "ring_array": { "count": 10, "radius": 1.2, "y": 0.0 }
                },
                {
                    "name": "gamma_stalk",
                    "group": "f1_head",
                    "role": "Solid",
                    "material": "stalk",
                    "tube_along_points": {
                        "points": [[0, 0, 0], [0.1, 0.5, 0.05], [-0.05, 1.1, 0.0]],
                        "radii": [0.12, 0.1, 0.08],
                        "sides": 10
                    }
                },
                {
                    "name": "membrane_ring",
                    "role": "Floor",
                    "material": "helix",
                    "primitive": { "type": "annulus", "r_inner": 0.8, "r_outer": 2.0, "height": 0.2, "segs": 24 }
                }
            ]
        }"##;
        let parsed = load_scene_spec(spec).expect("ATP-style spec should parse");
        assert_eq!(parsed.groups.len(), 2);
        assert_eq!(parsed.groups[0].part_indices.len(), 10);
        assert_eq!(parsed.groups[1].part_indices.len(), 1);
        assert_eq!(parsed.scene.parts.len(), 12);
        assert!(parsed.bbox.radius > 1.0);
        assert!(parsed.scene.total_triangles() > 500);
        assert!((parsed.scene.parts[0].material.emissive[2] - 0.2).abs() < 1e-6);
        assert!((parsed.scene.parts[11].material.opacity - 0.85).abs() < 1e-6);
    }

    #[test]
    fn unknown_key_metalness_suggests_metallic() {
        let bad = br##"{
            "materials": {
                "bad_mat": { "color": "#FFFFFF", "metalness": 0.9 }
            },
            "parts": []
        }"##;
        let err = load_scene_spec(bad).expect_err("expected unknown key diagnostic");
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].code, "unknown_key");
        assert_eq!(err[0].did_you_mean, Some("metallic"));
        assert!(err[0].path.contains("metalness"));
    }
}
