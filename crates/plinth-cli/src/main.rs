//! Plinth CLI: pure-Rust LLM-native 3D scene, botany, Freestyle strokes, and structural-QA runner.

use plinth_botany::{
    build_potted_plant, build_space_colonization_tree, scatter_points, LeafStyle, PlantSpec,
};
use plinth_core::{primitives, Material, PartRole, Scene, Vec3};
use plinth_lint::{audit_scene, receipt_to_json, ReceiptStatus};
use plinth_strokes::{extract_scene_strokes, strokes_to_json, StrokeConfig};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

fn build_demo_room() -> Scene {
    let mut scene = Scene::new();

    // 1. Floor slab (top surface sits cleanly at y = 0.0)
    let mut floor = primitives::box_grounded(4.2, 0.12, 3.6, 0);
    floor.translate(Vec3::new(0.0, -0.12, 0.0));
    floor.apply_stylized_shade(0.06, 0.08, 0.05);
    scene.add_part("floor_oak", PartRole::Floor, floor, Material::matte("oak_floor", 0xD8C3A5, 0.72));

    // 2. Back & left architectural walls (tiny 0.002m clearance from each other to prevent FLUSH_FACES)
    let mut back_wall = primitives::box_grounded(4.2, 2.7, 0.14, 1);
    back_wall.translate(Vec3::new(0.0, 0.0, -1.73));
    back_wall.apply_stylized_shade(0.05, 0.08, 0.12);
    scene.add_part("wall_back", PartRole::Wall, back_wall, Material::matte("plaster_cream", 0xEFE7DA, 0.88));

    let mut left_wall = primitives::box_grounded(0.14, 2.7, 3.45, 2);
    left_wall.translate(Vec3::new(-2.03, 0.0, 0.07));
    left_wall.apply_stylized_shade(0.05, 0.08, 0.12);
    scene.add_part("wall_left", PartRole::Wall, left_wall, Material::matte("plaster_sage", 0xDCE5DF, 0.88));

    // 3. Removable Roof slab (for interior cutaway views)
    let mut roof = primitives::box_grounded(4.2, 0.10, 3.6, 3);
    roof.translate(Vec3::new(0.0, 2.705, 0.0));
    scene.add_part("roof_slab", PartRole::Roof, roof, Material::matte("roof_plaster", 0xE6DFD3, 0.90));

    // 4. Stepped Architectural Plinth Pedestal (signature hero centerpiece)
    let mut plinth_base = primitives::box_grounded(0.86, 0.10, 0.86, 4);
    plinth_base.translate(Vec3::new(-0.95, 0.0, -0.75));
    plinth_base.apply_stylized_shade(0.08, 0.12, 0.10);
    scene.add_part("plinth_step_1", PartRole::Solid, plinth_base, Material::matte("plinth_stone", 0xEAE3D6, 0.75));

    let mut plinth_top = primitives::box_grounded(0.68, 0.56, 0.68, 4);
    plinth_top.translate(Vec3::new(-0.95, 0.102, -0.75));
    plinth_top.apply_stylized_shade(0.08, 0.12, 0.12);
    scene.add_part("plinth_step_2", PartRole::Solid, plinth_top, Material::matte("plinth_teal", 0x145A5A, 0.65));

    // 5. Studio Desk (legs + top with clean non-flush seams)
    let desk_x = 0.75;
    let desk_z = -0.95;
    let leg_offsets = [(-0.62, -0.28), (0.62, -0.28), (-0.62, 0.28), (0.62, 0.28)];
    for (idx, (lx, lz)) in leg_offsets.iter().enumerate() {
        let mut leg = primitives::cylinder_grounded(0.028, 0.032, 0.72, 12, 5);
        leg.translate(Vec3::new(desk_x + lx, 0.0, desk_z + lz));
        scene.add_part(
            format!("desk_leg_{}", idx + 1),
            PartRole::Prop,
            leg,
            Material::metal("steel_dark", 0x222629, 0.42),
        );
    }
    let mut desk_top = primitives::box_grounded(1.42, 0.045, 0.72, 6);
    desk_top.translate(Vec3::new(desk_x, 0.722, desk_z));
    desk_top.apply_stylized_shade(0.08, 0.10, 0.05);
    scene.add_part("desk_top", PartRole::Prop, desk_top, Material::matte("walnut_desk", 0x8A5A3B, 0.55));

    // 6. Hero Fenestrated Monstera on the Plinth Pedestal
    let mut pot_monstera = primitives::cylinder_grounded(0.14, 0.19, 0.28, 18, 7);
    pot_monstera.translate(Vec3::new(-0.95, 0.664, -0.75));
    pot_monstera.apply_stylized_shade(0.08, 0.12, 0.15);
    scene.add_part("pot_monstera", PartRole::Prop, pot_monstera, Material::matte("terracotta", 0xD9381E, 0.78));

    let (mut m_stems, mut m_leaves) = build_potted_plant(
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
    m_stems.translate(Vec3::new(-0.95, 0.944, -0.75));
    m_leaves.translate(Vec3::new(-0.95, 0.944, -0.75));
    m_leaves.apply_stylized_shade(0.10, 0.12, 0.08);
    m_stems.merge(&m_leaves);
    scene.add_part("monstera_plant", PartRole::Foliage, m_stems, Material::foliage("monstera_leaf", 0x1F7A4C));

    // 7. Desk Pothos Plant
    let mut pot_pothos = primitives::cylinder_grounded(0.08, 0.11, 0.16, 16, 10);
    pot_pothos.translate(Vec3::new(desk_x + 0.42, 0.769, desk_z - 0.10));
    scene.add_part("pot_pothos", PartRole::Prop, pot_pothos, Material::matte("ceramic_mustard", 0xE8A825, 0.48));

    let (mut p_stems, mut p_leaves) = build_potted_plant(
        &PlantSpec {
            style: LeafStyle::Pothos,
            stem_count: 9,
            height: 0.34,
            spread: 0.28,
            seed: 1337,
        },
        11,
        12,
    );
    p_stems.translate(Vec3::new(desk_x + 0.42, 0.929, desk_z - 0.10));
    p_leaves.translate(Vec3::new(desk_x + 0.42, 0.929, desk_z - 0.10));
    p_leaves.apply_stylized_shade(0.10, 0.10, 0.08);
    p_stems.merge(&p_leaves);
    scene.add_part("pothos_plant", PartRole::Foliage, p_stems, Material::foliage("pothos_leaf", 0x4EA854));

    // 8. Space-Colonization Woody Ficus Tree in Floor Planter
    let mut pot_tree = primitives::cylinder_grounded(0.18, 0.23, 0.34, 20, 13);
    pot_tree.translate(Vec3::new(1.35, 0.0, 0.65));
    scene.add_part("pot_ficus", PartRole::Prop, pot_tree, Material::matte("stone_planter", 0x4A4E54, 0.80));

    let mut ficus_trunk = build_space_colonization_tree(1.45, 0.52, 90, 2026, 14);
    ficus_trunk.translate(Vec3::new(1.35, 0.340, 0.65));
    scene.add_part("ficus_branches", PartRole::Foliage, ficus_trunk, Material::matte("bark_warm", 0x5C4033, 0.88));

    // 9. Deterministic Scattered Studio Pebbles around Planter
    let pebbles = scatter_points([0.85, 0.15], [1.85, 1.15], 12, 0.16, 99);
    for (i, inst) in pebbles.iter().enumerate() {
        let dx = inst.pos.x - 1.35;
        let dz = inst.pos.z - 0.65;
        if (dx * dx + dz * dz).sqrt() < 0.28 {
            continue;
        }
        let r = 0.032 * inst.scale;
        let mut stone = primitives::sphere(r, 6, 8, 15);
        stone.scale(Vec3::new(1.2, 0.55, 0.9));
        stone.rotate_y(inst.yaw);
        let bb = stone.aabb();
        stone.translate(Vec3::new(inst.pos.x, -bb.min.y, inst.pos.z));
        scene.add_part(format!("pebble_{}", i + 1), PartRole::Prop, stone, Material::matte("river_stone", 0x8D867C, 0.85));
    }

    scene
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");

    match cmd {
        "demo-room" => {
            let out_dir = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("viewer"));
            if let Err(e) = fs::create_dir_all(&out_dir) {
                eprintln!("error: failed to create output dir {:?}: {}", out_dir, e);
                process::exit(1);
            }

            let scene = build_demo_room();
            let glb_path = out_dir.join("demo_room.glb");
            let strokes_path = out_dir.join("demo_strokes.json");
            let audit_path = out_dir.join("demo_audit.json");

            scene.export_glb(&glb_path).expect("failed to export GLB");

            let stroke_cfg = StrokeConfig {
                crease_angle_deg: 32.0,
                include_boundaries: true,
                include_material_seams: true,
                max_chain_turn_deg: 55.0,
            };
            let polylines = extract_scene_strokes(&scene, &stroke_cfg);
            fs::write(&strokes_path, strokes_to_json(&polylines)).expect("failed to write strokes");

            let receipt = audit_scene(&scene);
            let receipt_json = receipt_to_json(&receipt);
            fs::write(&audit_path, &receipt_json).expect("failed to write audit receipt");

            println!(
                "Plinth demo-room built:\n  GLB:      {}\n  Strokes:  {} ({} chained polylines)\n  Audit:    {} (hash={}, status={:?}, issues={})\n  Geometry: {} parts, {} verts, {} tris",
                glb_path.display(),
                strokes_path.display(),
                polylines.len(),
                audit_path.display(),
                receipt.scene_hash,
                receipt.status,
                receipt.issues.len(),
                scene.parts.len(),
                scene.total_vertices(),
                scene.total_triangles()
            );
            if receipt.status == ReceiptStatus::Violated {
                for issue in &receipt.issues {
                    eprintln!("  [LINT {:?}] {}: {}", issue.code, issue.part_a, issue.message);
                }
            }
        }
        "version" => {
            println!("plinth 0.1.0 (plinth-core, plinth-botany, plinth-strokes, plinth-lint)");
        }
        _ => {
            println!("Plinth — Pure-Rust LLM-Native 3D Engine\n\nUsage:\n  plinth demo-room [out_dir]   Build demo room GLB + chained strokes + structural audit\n  plinth version               Print version info");
        }
    }
}
