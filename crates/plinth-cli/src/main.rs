//! Plinth CLI: headless pure-Rust 3D virtual-set builder, city architecture, botany,
//! chained Freestyle strokes, cinema camera rigs, and fail-closed structural QA.
//!
//! Unix conventions:
//! - Atomic file writes via temp file + rename(2)
//! - Exit code 0: success (and audit Holds)
//! - Exit code 2: structural or camera-occlusion lint Violated (under --strict)
//! - Exit code 1: I/O or usage error

use plinth_arch::{
    anchors_to_json, build_building, build_street, BuildingSpec, CellFeature, FacadeGrid,
    FloorBand, StreetSpec,
};
use plinth_botany::{
    build_potted_plant, build_space_colonization_tree, scatter_points, LeafStyle, PlantSpec,
};
use plinth_cam::{
    lint_shot_clearances, shot_list_to_json, Easing, LookRig, RigVerb, ShotSpec,
};
use plinth_core::{primitives, Color, Material, Mesh, PartRole, Rng, Scene, Vec3};
use plinth_lint::{audit_scene, receipt_to_json, ReceiptStatus};
use plinth_strokes::{extract_scene_strokes, strokes_to_json, StrokeConfig};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

fn unique_tmp_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".{}.tmp", process::id()));
    PathBuf::from(name)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = unique_tmp_path(path);
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Add architectural projecting belt courses, roofline cornice, window sills/lintels, and mullions.
fn add_hero_building_trim(
    scene: &mut Scene,
    prefix: &str,
    origin: Vec3,
    width: f64,
    depth: f64,
    floor_heights: &[f64],
    trim_hex: u32,
    glass_glow_hex: u32,
) {
    let mut trim_mesh = Mesh::new();
    let mut glow_mesh = Mesh::new();
    let mut y = 0.0;

    // Ground plinth / stone base molding
    let mut base_molding = primitives::box_grounded(width + 0.18, 0.45, depth + 0.18, 0);
    base_molding.translate(Vec3::new(origin.x, 0.0, origin.z));
    trim_mesh.merge(&base_molding);

    for (fi, &fh) in floor_heights.iter().enumerate() {
        y += fh;
        // Projecting horizontal stone belt course between stories
        let overhang = if fi + 1 == floor_heights.len() { 0.42 } else { 0.22 };
        let belt_h = if fi + 1 == floor_heights.len() { 0.28 } else { 0.14 };
        let mut belt = primitives::box_grounded(width + overhang, belt_h, depth + overhang, 0);
        belt.translate(Vec3::new(origin.x, y - belt_h * 0.5, origin.z));
        trim_mesh.merge(&belt);

        // Dentil cornice brackets along top story
        if fi + 1 == floor_heights.len() {
            let count_x = ((width / 0.55) as usize).max(4);
            for i in 0..=count_x {
                let t = (i as f64) / (count_x as f64);
                let x = origin.x - width * 0.48 + t * width * 0.96;
                for &sz in &[-1.0, 1.0] {
                    let mut dentil = primitives::box_grounded(0.14, 0.18, 0.22, 0);
                    dentil.translate(Vec3::new(x, y - 0.30, origin.z + sz * (depth * 0.5 + 0.08)));
                    trim_mesh.merge(&dentil);
                }
            }
        }

        // Projecting window sills, lintels & warm lit interior panes on front (+Z) and right (+X) facades
        let win_y_base = y - fh + if fi == 0 { 0.85 } else { 0.95 };
        let win_h = if fi == 0 { 2.05 } else { 1.65 };
        let cols = ((width / 2.1) as usize).max(2);
        for c in 0..cols {
            let wx = origin.x - width * 0.36 + (c as f64) * (width * 0.72 / (cols - 1).max(1) as f64);
            // Front (+Z) sill & lintel
            let mut sill = primitives::box_grounded(1.18, 0.10, 0.22, 0);
            sill.translate(Vec3::new(wx, win_y_base - 0.08, origin.z + depth * 0.5 + 0.06));
            trim_mesh.merge(&sill);

            let mut lintel = primitives::box_grounded(1.24, 0.14, 0.24, 0);
            lintel.translate(Vec3::new(wx, win_y_base + win_h + 0.02, origin.z + depth * 0.5 + 0.07));
            trim_mesh.merge(&lintel);

            // Mullion crossbars
            let mut m_v = primitives::box_grounded(0.05, win_h, 0.06, 0);
            m_v.translate(Vec3::new(wx, win_y_base, origin.z + depth * 0.5 + 0.01));
            trim_mesh.merge(&m_v);
            let mut m_h = primitives::box_grounded(1.04, 0.05, 0.06, 0);
            m_h.translate(Vec3::new(wx, win_y_base + win_h * 0.52, origin.z + depth * 0.5 + 0.01));
            trim_mesh.merge(&m_h);

            // Subtle warm lit window pane (recessed slightly)
            if fi == 0 || (c + fi) % 2 == 0 {
                let mut pane = primitives::box_grounded(0.96, win_h - 0.08, 0.04, 1);
                pane.translate(Vec3::new(wx, win_y_base + 0.04, origin.z + depth * 0.5 - 0.04));
                glow_mesh.merge(&pane);
            }
        }
    }

    trim_mesh.apply_stylized_shade(0.08, 0.14, 0.08);
    scene.add_part(
        format!("{}_architectural_trim", prefix),
        PartRole::Solid,
        trim_mesh,
        Material::matte(format!("{}_stone_trim", prefix), trim_hex, 0.72),
    );
    if glow_mesh.triangle_count() > 0 {
        scene.add_part(
            format!("{}_warm_windows", prefix),
            PartRole::Prop,
            glow_mesh,
            Material::matte(format!("{}_window_glow", prefix), glass_glow_hex, 0.18),
        );
    }
}

/// Build a lush leafy Space-Colonization sidewalk tree (woody trunk + clustered foliage crown).
fn build_leafy_urban_tree(pos: Vec3, seed: u64, scene: &mut Scene, idx: usize) {
    let mut planter = primitives::box_grounded(0.92, 0.58, 0.92, 30);
    planter.translate(pos);
    planter.apply_stylized_shade(0.08, 0.12, 0.12);
    scene.add_part(
        format!("sidewalk_planter_{}", idx),
        PartRole::Prop,
        planter,
        Material::matte("terracotta_planter", 0xBA5D3A, 0.80),
    );

    // Planter rim lip
    let mut rim = primitives::box_grounded(1.02, 0.09, 1.02, 30);
    rim.translate(Vec3::new(pos.x, pos.y + 0.52, pos.z));
    scene.add_part(
        format!("sidewalk_planter_rim_{}", idx),
        PartRole::Prop,
        rim,
        Material::matte("terracotta_rim", 0xC96C48, 0.76),
    );

    // Woody Space-Colonization trunk & branches
    let mut trunk = build_space_colonization_tree(2.9, 1.25, 85, seed, 31);
    trunk.translate(Vec3::new(pos.x, pos.y + 0.58, pos.z));
    scene.add_part(
        format!("sidewalk_trunk_{}", idx),
        PartRole::Foliage,
        trunk,
        Material::matte("urban_bark", 0x563D2E, 0.90),
    );

    // Sculpted multi-lobe foliage crown (OKLab varied greens so it reads as a real tree canopy, not bare sticks)
    let mut rng = Rng::new(seed ^ 0x55AA_1234);
    let mut canopy = Mesh::new();
    let c_dark = Color::from_hex(0x3E6B3A);
    let c_bright = Color::from_hex(0x76A454);
    for _ in 0..22 {
        let ang = rng.range(0.0, std::f64::consts::TAU);
        let rad = rng.range(0.12, 1.05);
        let cy = rng.range(2.25, 3.65);
        let r = rng.range(0.32, 0.56);
        let mut lobe = primitives::sphere(r, 7, 9, 32);
        let tint = Color::mix_oklab(c_dark, c_bright, rng.range(0.0, 1.0) as f32);
        for c in &mut lobe.colors {
            *c = tint.rgba;
        }
        lobe.scale(Vec3::new(rng.range(0.9, 1.25), rng.range(0.75, 1.05), rng.range(0.9, 1.25)));
        lobe.translate(Vec3::new(
            pos.x + rad * ang.cos(),
            pos.y + cy,
            pos.z + rad * ang.sin(),
        ));
        canopy.merge(&lobe);
    }
    canopy.apply_stylized_shade(0.14, 0.18, 0.10);
    scene.add_part(
        format!("sidewalk_canopy_{}", idx),
        PartRole::Foliage,
        canopy,
        Material::foliage("urban_canopy_leaf", 0x5B8C4A),
    );
}

/// Add sidewalk cafe bistro tables & chairs for human-scale grounding.
fn add_cafe_bistro_set(scene: &mut Scene, center: Vec3, idx: usize) {
    let mut metal = Mesh::new();
    let mut wood = Mesh::new();

    // Table pedestal + round top
    let mut leg = primitives::cylinder_grounded(0.03, 0.03, 0.72, 10, 0);
    leg.translate(center);
    metal.merge(&leg);
    let mut base = primitives::cylinder_grounded(0.22, 0.18, 0.04, 12, 0);
    base.translate(center);
    metal.merge(&base);
    let mut top = primitives::cylinder_grounded(0.36, 0.36, 0.04, 16, 1);
    top.translate(Vec3::new(center.x, center.y + 0.72, center.z));
    wood.merge(&top);

    // 2 opposite chairs
    for &side in &[-0.58, 0.58] {
        let cx = center.x + side;
        let cz = center.z;
        let mut seat = primitives::box_grounded(0.40, 0.04, 0.40, 1);
        seat.translate(Vec3::new(cx, center.y + 0.44, cz));
        wood.merge(&seat);
        let mut back = primitives::box_grounded(0.04, 0.44, 0.38, 1);
        back.translate(Vec3::new(cx + side.signum() * 0.18, center.y + 0.46, cz));
        wood.merge(&back);
        for &(lx, lz) in &[(-0.16, -0.16), (0.16, -0.16), (-0.16, 0.16), (0.16, 0.16)] {
            let mut cleg = primitives::cylinder_grounded(0.015, 0.015, 0.44, 6, 0);
            cleg.translate(Vec3::new(cx + lx, center.y, cz + lz));
            metal.merge(&cleg);
        }
    }

    scene.add_part(
        format!("bistro_metal_{}", idx),
        PartRole::Prop,
        metal,
        Material::metal("bistro_iron", 0x24282C, 0.45),
    );
    scene.add_part(
        format!("bistro_wood_{}", idx),
        PartRole::Prop,
        wood,
        Material::matte("bistro_oak", 0x9C6B43, 0.62),
    );
}

fn build_city_corner_set() -> (Scene, Vec<plinth_arch::Anchor>, LookRig, Vec<ShotSpec>) {
    let mut scene = Scene::new();
    let mut all_anchors = Vec::new();

    // Base ground plane 0.015m below asphalt road top (zero FLUSH_FACES)
    let mut ground = primitives::box_grounded(64.0, 0.25, 64.0, 0);
    ground.translate(Vec3::new(0.0, -0.265, 0.0));
    scene.add_part("city_ground", PartRole::Floor, ground, Material::matte("asphalt_base", 0x454A50, 0.92));

    // 1. Main Boulevard (along X) + Cross Avenue (along Z)
    let main_st = StreetSpec {
        name: "main_boulevard".into(),
        start: Vec3::new(-26.0, 0.0, 7.5),
        end: Vec3::new(26.0, 0.0, 7.5),
        road_width: 7.0,
        sidewalk_width: 2.6,
        curb_height: 0.16,
        lamp_spacing: 11.0,
    };
    all_anchors.extend(build_street(&main_st, &mut scene));

    let cross_st = StreetSpec {
        name: "cross_avenue".into(),
        start: Vec3::new(9.5, 0.0, -24.0),
        end: Vec3::new(9.5, 0.0, 24.0),
        road_width: 6.4,
        sidewalk_width: 2.4,
        curb_height: 0.16,
        lamp_spacing: 12.0,
    };
    all_anchors.extend(build_street(&cross_st, &mut scene));

    // Cobblestone side alley paving between corner cafe and sage townhouse
    let mut alley = primitives::box_grounded(2.9, 0.16, 11.5, 0);
    alley.translate(Vec3::new(-7.35, 0.0, -3.5));
    scene.add_part("cobblestone_alley", PartRole::Floor, alley, Material::matte("alley_cobble", 0x6F6B64, 0.90));

    // 2. Hero 4-Story Cream Plaster Corner Cafe Building
    let mut cafe_ground = FacadeGrid::new(9, 4, 1.0, 0.9);
    let _ = cafe_ground.place(1, 0, 2, 3, CellFeature::Window { recess: 0.24 });
    let _ = cafe_ground.place(4, 0, 1, 3, CellFeature::Door { recess: 0.30 });
    let _ = cafe_ground.place(6, 0, 2, 3, CellFeature::Window { recess: 0.24 });

    let mut cafe_upper = FacadeGrid::new(9, 4, 1.0, 0.8);
    let _ = cafe_upper.place(1, 1, 1, 2, CellFeature::Window { recess: 0.22 });
    let _ = cafe_upper.place(3, 1, 1, 2, CellFeature::Window { recess: 0.22 });
    let _ = cafe_upper.place(5, 1, 1, 2, CellFeature::Window { recess: 0.22 });
    let _ = cafe_upper.place(7, 1, 1, 2, CellFeature::Window { recess: 0.22 });

    let corner_building = BuildingSpec {
        name: "corner_cafe_building".into(),
        origin: Vec3::new(-1.5, 0.0, -3.5),
        width: 9.0,
        depth: 8.0,
        bands: vec![
            FloorBand {
                name: "cafe_ground".into(),
                floors: 1,
                floor_height: 3.6,
                facade: cafe_ground,
                wall_hex: 0xE8D8BC,
                trim_hex: 0x2C3136,
            },
            FloorBand {
                name: "cafe_upper".into(),
                floors: 3,
                floor_height: 3.2,
                facade: cafe_upper,
                wall_hex: 0xEFE2CA,
                trim_hex: 0x2F343A,
            },
        ],
        parapet_height: 0.85,
    };
    all_anchors.extend(build_building(&corner_building, &mut scene));
    add_hero_building_trim(
        &mut scene,
        "corner_cafe",
        Vec3::new(-1.5, 0.0, -3.5),
        9.0,
        8.0,
        &[3.6, 3.2, 3.2, 3.2],
        0xD7C7AB,
        0xFFD993,
    );

    // Sloped dark cafe awnings (front +Z and right +X) + iron support posts
    let mut awning_front = primitives::box_grounded(8.4, 0.14, 1.45, 20);
    awning_front.translate(Vec3::new(-1.5, 3.05, 1.25));
    scene.add_part("cafe_awning_front", PartRole::Prop, awning_front, Material::matte("awning_charcoal", 0x242A30, 0.85));

    let mut awning_side = primitives::box_grounded(1.45, 0.14, 6.8, 20);
    awning_side.translate(Vec3::new(3.75, 3.05, -3.5));
    scene.add_part("cafe_awning_side", PartRole::Prop, awning_side, Material::matte("awning_charcoal", 0x242A30, 0.85));

    // Cafe outdoor bistro tables & chairs along sidewalk
    add_cafe_bistro_set(&mut scene, Vec3::new(-3.6, 0.16, 1.55), 1);
    add_cafe_bistro_set(&mut scene, Vec3::new(0.6, 0.16, 1.55), 2);
    add_cafe_bistro_set(&mut scene, Vec3::new(4.1, 0.16, -1.6), 3);

    // Rooftop penthouse stairhead + AC condenser units + ducting on corner cafe roof (y = 13.2m)
    let mut penthouse = primitives::box_grounded(2.4, 2.1, 2.2, 22);
    penthouse.translate(Vec3::new(-3.5, 13.205, -5.2));
    scene.add_part("rooftop_penthouse", PartRole::Solid, penthouse, Material::matte("plaster_roof", 0xDDD0B8, 0.86));

    for i in 0..3 {
        let mut ac = primitives::box_grounded(0.95, 0.72, 0.65, 21);
        ac.translate(Vec3::new(-0.8 + (i as f64) * 1.35, 13.205, -4.6));
        scene.add_part(format!("rooftop_ac_{}", i + 1), PartRole::Prop, ac, Material::metal("ac_steel", 0xB8BDC2, 0.50));
    }
    let mut duct = primitives::box_grounded(3.8, 0.42, 0.45, 21);
    duct.translate(Vec3::new(0.5, 13.205, -5.6));
    scene.add_part("rooftop_hvac_duct", PartRole::Prop, duct, Material::metal("hvac_galvanized", 0x9FA6AD, 0.42));

    // 3. 3-Story Sage-Green Townhouse across narrow cobblestone alley
    let mut sage_ground = FacadeGrid::new(7, 4, 1.0, 0.85);
    let _ = sage_ground.place(1, 0, 1, 3, CellFeature::Door { recess: 0.28 });
    let _ = sage_ground.place(3, 1, 1, 2, CellFeature::Window { recess: 0.20 });
    let _ = sage_ground.place(5, 1, 1, 2, CellFeature::Window { recess: 0.20 });

    let mut sage_upper = FacadeGrid::new(7, 4, 1.0, 0.80);
    let _ = sage_upper.place(1, 1, 1, 2, CellFeature::Window { recess: 0.18 });
    let _ = sage_upper.place(3, 1, 1, 2, CellFeature::Balcony { depth: 0.95 });
    let _ = sage_upper.place(5, 1, 1, 2, CellFeature::Window { recess: 0.18 });

    let sage_townhouse = BuildingSpec {
        name: "sage_townhouse".into(),
        origin: Vec3::new(-12.3, 0.0, -3.5),
        width: 7.0,
        depth: 7.6,
        bands: vec![
            FloorBand {
                name: "sage_ground".into(),
                floors: 1,
                floor_height: 3.4,
                facade: sage_ground,
                wall_hex: 0x93AB90,
                trim_hex: 0x2A322E,
            },
            FloorBand {
                name: "sage_upper".into(),
                floors: 2,
                floor_height: 3.2,
                facade: sage_upper,
                wall_hex: 0x9EB69A,
                trim_hex: 0x2A322E,
            },
        ],
        parapet_height: 0.65,
    };
    all_anchors.extend(build_building(&sage_townhouse, &mut scene));
    add_hero_building_trim(
        &mut scene,
        "sage_townhouse",
        Vec3::new(-12.3, 0.0, -3.5),
        7.0,
        7.6,
        &[3.4, 3.2, 3.2],
        0xC7D1C2,
        0xFFE4AE,
    );

    // 4. Opposite Warm Brick Corner Building (across cross avenue)
    let mut brick_upper = FacadeGrid::new(8, 4, 1.0, 0.8);
    let _ = brick_upper.place(1, 1, 1, 2, CellFeature::Window { recess: 0.20 });
    let _ = brick_upper.place(3, 1, 1, 2, CellFeature::Window { recess: 0.20 });
    let _ = brick_upper.place(5, 1, 1, 2, CellFeature::Window { recess: 0.20 });

    let brick_building = BuildingSpec {
        name: "opposite_brick_building".into(),
        origin: Vec3::new(19.2, 0.0, -4.0),
        width: 8.0,
        depth: 8.0,
        bands: vec![FloorBand {
            name: "brick_stories".into(),
            floors: 3,
            floor_height: 3.2,
            facade: brick_upper,
            wall_hex: 0xBD6F57,
            trim_hex: 0x3A312D,
        }],
        parapet_height: 0.72,
    };
    all_anchors.extend(build_building(&brick_building, &mut scene));
    add_hero_building_trim(
        &mut scene,
        "opposite_brick",
        Vec3::new(19.2, 0.0, -4.0),
        8.0,
        8.0,
        &[3.2, 3.2, 3.2],
        0xD9C8B4,
        0xFFD993,
    );

    // 5. Lush Leafy Space-Colonization Sidewalk Trees
    build_leafy_urban_tree(Vec3::new(-7.4, 0.16, 2.65), 501, &mut scene, 1);
    build_leafy_urban_tree(Vec3::new(4.9, 0.16, 2.65), 502, &mut scene, 2);
    build_leafy_urban_tree(Vec3::new(4.9, 0.16, -6.4), 503, &mut scene, 3);
    build_leafy_urban_tree(Vec3::new(-16.2, 0.16, 2.65), 504, &mut scene, 4);

    // Golden-hour late-afternoon LookRig
    let look_rig = LookRig {
        preset: "golden_hour_european_street".into(),
        sun_azimuth_deg: 38.0,
        sun_elevation_deg: 24.0,
        exposure: 1.12,
        fog_density: 0.0045,
        sky_hex: 0xEBDCCB,
        sun_hex: 0xFFD9A0,
    };

    // 4 Unobstructed Cinema Shots matching all 4 panels of the concept turnaround sheet
    let shots = vec![
        ShotSpec {
            name: "01_birds_eye_orbit".into(),
            rig: RigVerb::Orbit,
            lens_mm: 35.0,
            duration_sec: 6.0,
            easing: Easing::EaseInOut,
            cam_path: vec![
                Vec3::new(18.0, 16.5, 21.0),
                Vec3::new(5.0, 15.5, 23.0),
                Vec3::new(-10.0, 16.5, 19.0),
            ],
            look_path: vec![
                Vec3::new(1.5, 4.2, 2.8),
                Vec3::new(-1.5, 4.0, 2.8),
                Vec3::new(-4.5, 4.2, 2.8),
            ],
            handheld_amp: 0.0,
        },
        ShotSpec {
            name: "02_street_dolly_35mm".into(),
            rig: RigVerb::Dolly,
            lens_mm: 35.0,
            duration_sec: 5.0,
            easing: Easing::SmoothStep,
            cam_path: vec![
                Vec3::new(-16.5, 1.75, 5.4),
                Vec3::new(-6.0, 1.75, 5.6),
                Vec3::new(5.5, 1.85, 5.4),
            ],
            look_path: vec![
                Vec3::new(-2.0, 3.2, 2.4),
                Vec3::new(0.5, 3.0, 2.4),
                Vec3::new(3.5, 2.8, 2.4),
            ],
            handheld_amp: 0.015,
        },
        ShotSpec {
            name: "03_alley_low_24mm".into(),
            rig: RigVerb::Tracking,
            lens_mm: 24.0,
            duration_sec: 4.5,
            easing: Easing::EaseInOut,
            cam_path: vec![
                Vec3::new(-7.35, 1.4, -7.0),
                Vec3::new(-7.35, 1.5, -3.2),
                Vec3::new(-7.35, 1.7, 0.8),
            ],
            look_path: vec![
                Vec3::new(-7.35, 6.2, 2.0),
                Vec3::new(-6.8, 5.5, 4.0),
                Vec3::new(-4.0, 4.0, 7.0),
            ],
            handheld_amp: 0.02,
        },
        ShotSpec {
            name: "04_rooftop_crane".into(),
            rig: RigVerb::Crane,
            lens_mm: 32.0,
            duration_sec: 5.0,
            easing: Easing::SmoothStep,
            cam_path: vec![
                Vec3::new(-0.5, 16.8, 0.2),
                Vec3::new(3.0, 16.2, 3.5),
                Vec3::new(6.8, 15.6, 7.2),
            ],
            look_path: vec![
                Vec3::new(4.5, 3.5, 5.8),
                Vec3::new(6.5, 2.5, 6.8),
                Vec3::new(8.5, 1.5, 7.5),
            ],
            handheld_amp: 0.0,
        },
    ];

    (scene, all_anchors, look_rig, shots)
}

fn build_demo_room() -> Scene {
    let mut scene = Scene::new();
    let mut floor = primitives::box_grounded(4.2, 0.12, 3.6, 0);
    floor.translate(Vec3::new(0.0, -0.12, 0.0));
    scene.add_part("floor_oak", PartRole::Floor, floor, Material::matte("oak_floor", 0xD8C3A5, 0.72));

    let (mut m_stems, m_leaves) = build_potted_plant(
        &PlantSpec {
            style: LeafStyle::Monstera,
            stem_count: 7,
            height: 0.72,
            spread: 0.48,
            seed: 42,
        },
        8,
        9,
    );
    m_stems.merge(&m_leaves);
    scene.add_part("monstera_plant", PartRole::Foliage, m_stems, Material::foliage("monstera_leaf", 0x1F7A4C));

    let pebbles = scatter_points([0.4, -0.5], [1.2, 0.5], 6, 0.22, 99);
    for (i, inst) in pebbles.iter().enumerate() {
        let mut stone = primitives::sphere(0.03 * inst.scale, 6, 8, 15);
        let bb = stone.aabb();
        stone.translate(Vec3::new(inst.pos.x, -bb.min.y, inst.pos.z));
        scene.add_part(format!("pebble_{}", i + 1), PartRole::Prop, stone, Material::matte("river_stone", 0x8D867C, 0.85));
    }
    scene
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    let strict = args.iter().any(|a| a == "--strict");

    match cmd {
        "city-demo" => {
            let out_dir = PathBuf::from(
                args.get(2)
                    .filter(|s| !s.starts_with("--"))
                    .map(|s| s.as_str())
                    .unwrap_or("viewer"),
            );
            fs::create_dir_all(&out_dir).expect("failed to create output dir");

            let prof = env::var_os("PLINTH_PROFILE").is_some();
            let t0 = std::time::Instant::now();
            let (scene, anchors, look_rig, shots) = build_city_corner_set();
            let t1 = std::time::Instant::now();
            let glb_path = out_dir.join("city_demo.glb");
            let strokes_path = out_dir.join("city_strokes.json");
            let shots_path = out_dir.join("city_shots.json");
            let anchors_path = out_dir.join("city_anchors.json");
            let audit_path = out_dir.join("city_audit.json");

            let stroke_cfg = StrokeConfig {
                crease_angle_deg: 34.0,
                include_boundaries: true,
                include_material_seams: true,
                max_chain_turn_deg: 55.0,
            };

            let glb_tmp = unique_tmp_path(&glb_path);
            let tg0 = std::time::Instant::now();
            scene.export_glb(&glb_tmp).expect("failed to export city GLB");
            fs::rename(&glb_tmp, &glb_path).expect("failed atomic rename GLB");
            let tg1 = std::time::Instant::now();

            let ts0 = std::time::Instant::now();
            let polylines = extract_scene_strokes(&scene, &stroke_cfg);
            let ts1 = std::time::Instant::now();
            let strokes_json = strokes_to_json(&polylines);
            let ts2 = std::time::Instant::now();
            atomic_write(&strokes_path, strokes_json.as_bytes()).expect("write strokes");
            atomic_write(&shots_path, shot_list_to_json(&look_rig, &shots).as_bytes())
                .expect("write shots");
            atomic_write(&anchors_path, anchors_to_json(&anchors).as_bytes())
                .expect("write anchors");
            let ts3 = std::time::Instant::now();

            let ta0 = std::time::Instant::now();
            let receipt = audit_scene(&scene);
            let ta1 = std::time::Instant::now();
            atomic_write(&audit_path, receipt_to_json(&receipt).as_bytes())
                .expect("write audit");

            let tc0 = std::time::Instant::now();
            let mut cam_issues = Vec::new();
            for s in &shots {
                cam_issues.extend(lint_shot_clearances(s, &scene, 24, 0.25));
            }
            let tc1 = std::time::Instant::now();

            if prof {
                eprintln!(
                    "PROFILE ms: build={:.2} glb={:.2} extract_strokes={:.2} strokes_to_json={:.2} write_json={:.2} audit={:.2} cam_lint={:.2} wall_total={:.2}",
                    (t1 - t0).as_secs_f64() * 1000.0,
                    (tg1 - tg0).as_secs_f64() * 1000.0,
                    (ts1 - ts0).as_secs_f64() * 1000.0,
                    (ts2 - ts1).as_secs_f64() * 1000.0,
                    (ts3 - ts2).as_secs_f64() * 1000.0,
                    (ta1 - ta0).as_secs_f64() * 1000.0,
                    (tc1 - tc0).as_secs_f64() * 1000.0,
                    (tc1 - t0).as_secs_f64() * 1000.0,
                );
            }
            let polyline_count = polylines.len();

            println!(
                "Plinth city-demo built:\n  GLB:      {}\n  Strokes:  {} ({} chained polylines)\n  Shots:    {} ({} cinema shots, {} camera lint issues)\n  Anchors:  {} ({} semantic anchors)\n  Audit:    {} (hash={}, status={:?}, issues={})\n  Geometry: {} parts, {} verts, {} tris",
                glb_path.display(),
                strokes_path.display(),
                polyline_count,
                shots_path.display(),
                shots.len(),
                cam_issues.len(),
                anchors_path.display(),
                anchors.len(),
                audit_path.display(),
                receipt.scene_hash,
                receipt.status,
                receipt.issues.len(),
                scene.parts.len(),
                scene.total_vertices(),
                scene.total_triangles()
            );
            for ci in &cam_issues {
                eprintln!("  [CAM-LINT] {} @ t={:.2} ({}): {}", ci.shot, ci.t, ci.part, ci.message);
            }
            if strict && (receipt.status == ReceiptStatus::Violated || !cam_issues.is_empty()) {
                process::exit(2);
            }
        }
        "demo-room" => {
            let out_dir = PathBuf::from(
                args.get(2)
                    .filter(|s| !s.starts_with("--"))
                    .map(|s| s.as_str())
                    .unwrap_or("viewer"),
            );
            fs::create_dir_all(&out_dir).expect("failed to create output dir");
            let scene = build_demo_room();
            let glb_path = out_dir.join("demo_room.glb");
            let glb_tmp = unique_tmp_path(&glb_path);
            scene.export_glb(&glb_tmp).expect("failed to export GLB");
            fs::rename(&glb_tmp, &glb_path).expect("failed atomic rename GLB");
            println!("Plinth demo-room built: {} parts, {} tris", scene.parts.len(), scene.total_triangles());
        }
        "version" => {
            println!(concat!("plinth ", env!("CARGO_PKG_VERSION"), " (core, arch, botany, strokes, cam, lint)"));
        }
        _ => {
            println!(concat!("Plinth v", env!("CARGO_PKG_VERSION"), " — Pure-Rust Virtual-Set & Cinema Engine\n\nUsage:\n  plinth city-demo [out_dir] [--strict]\n  plinth demo-room [out_dir]\n  plinth version"));
        }
    }
}
