//! Plinth Vehicle: Exact-blueprint 11th-generation Honda Civic Sedan (2024–2026)
//! in right-handed Y-up meters, facing +Z, centered at X=0, ground at Y=0.

use plinth_core::{primitives, Color, Material, Mesh, PartRole, Scene, Vec3};
use std::f64::consts::PI;

pub const CIVIC_LENGTH: f64 = 4.694;
pub const CIVIC_WIDTH: f64 = 1.802;
pub const CIVIC_HEIGHT: f64 = 1.415;
pub const FRONT_AXLE_Z: f64 = 1.418;
pub const REAR_AXLE_Z: f64 = -1.317;
pub const TIRE_RADIUS: f64 = 0.3226;
pub const TIRE_WIDTH: f64 = 0.235;
pub const DRIVER_HINGE: Vec3 = Vec3::new(0.865, 0.60, 0.96);
pub const DRIVER_HPOINT: Vec3 = Vec3::new(0.36, 0.52, -0.05);
pub const STEERING_WHEEL_POS: Vec3 = Vec3::new(0.36, 0.84, 0.46);

#[derive(Debug, Clone)]
pub struct CivicState {
    pub position: Vec3,
    pub yaw_rad: f64,
    pub wheel_spin_rad: f64,
    pub driver_door_deg: f64,
    pub headlights_on: bool,
    pub paint_hex: u32,
}

impl Default for CivicState {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            yaw_rad: 0.0,
            wheel_spin_rad: 0.0,
            driver_door_deg: 0.0,
            headlights_on: true,
            paint_hex: 0x7C8B96, // Sonic Gray Pearl
        }
    }
}

fn transform_mesh(m: &mut Mesh, yaw_rad: f64, pos: Vec3) {
    m.rotate_y(yaw_rad);
    m.translate(pos);
}

/// Rotate mesh around a pivot point by `angle_rad` around +Y.
fn rotate_around_y_pivot(m: &mut Mesh, pivot: Vec3, angle_rad: f64) {
    m.translate(pivot.scale(-1.0));
    m.rotate_y(angle_rad);
    m.translate(pivot);
}

/// Build a sculpted tapered prism along Z from `(z0, y0_bot, y0_top, hw0)` to `(z1, y1_bot, y1_top, hw1)`.
fn loft_section(
    stations: &[(f64, f64, f64, f64)], // (z, y_bot, y_top, half_w_top, or symmetrical)
    half_w_bot_scale: f64,
    x_offset: f64,
    mat_id: u32,
) -> Mesh {
    let mut m = Mesh::new();
    let n = stations.len();
    assert!(n >= 2);

    // 4-point cross-section per station (BL, BR, TR, TL)
    for i in 0..(n - 1) {
        let (z0, yb0, yt0, hw0) = stations[i];
        let (z1, yb1, yt1, hw1) = stations[i + 1];
        let hwb0 = hw0 * half_w_bot_scale;
        let hwb1 = hw1 * half_w_bot_scale;

        let ring0 = [
            Vec3::new(x_offset - hwb0, yb0, z0),
            Vec3::new(x_offset + hwb0, yb0, z0),
            Vec3::new(x_offset + hw0, yt0, z0),
            Vec3::new(x_offset - hw0, yt0, z0),
        ];
        let ring1 = [
            Vec3::new(x_offset - hwb1, yb1, z1),
            Vec3::new(x_offset + hwb1, yb1, z1),
            Vec3::new(x_offset + hw1, yt1, z1),
            Vec3::new(x_offset - hw1, yt1, z1),
        ];

        for side in 0..4 {
            let sn = (side + 1) % 4;
            let a = ring0[side];
            let b = ring0[sn];
            let c = ring1[sn];
            let d = ring1[side];
            let nrm = b.sub(a).cross(c.sub(a)).normalize();
            let base = m.vertex_count() as u32;
            for p in [a, b, c, d] {
                m.push_vertex(p, nrm, Color::WHITE.rgba);
            }
            m.push_triangle(base, base + 1, base + 2, mat_id);
            m.push_triangle(base, base + 2, base + 3, mat_id);
        }
    }

    // End caps
    let (zf, ybf, ytf, hwf) = stations[0];
    let hwbf = hwf * half_w_bot_scale;
    let b0 = m.vertex_count() as u32;
    let nf = Vec3::new(0.0, 0.0, -1.0);
    for p in [
        Vec3::new(x_offset - hwbf, ybf, zf),
        Vec3::new(x_offset - hwf, ytf, zf),
        Vec3::new(x_offset + hwf, ytf, zf),
        Vec3::new(x_offset + hwbf, ybf, zf),
    ] {
        m.push_vertex(p, nf, Color::WHITE.rgba);
    }
    m.push_triangle(b0, b0 + 1, b0 + 2, mat_id);
    m.push_triangle(b0, b0 + 2, b0 + 3, mat_id);

    let (zl, ybl, ytl, hwl) = stations[n - 1];
    let hwbl = hwl * half_w_bot_scale;
    let b1 = m.vertex_count() as u32;
    let nl = Vec3::new(0.0, 0.0, 1.0);
    for p in [
        Vec3::new(x_offset - hwbl, ybl, zl),
        Vec3::new(x_offset + hwbl, ybl, zl),
        Vec3::new(x_offset + hwl, ytl, zl),
        Vec3::new(x_offset - hwl, ytl, zl),
    ] {
        m.push_vertex(p, nl, Color::WHITE.rgba);
    }
    m.push_triangle(b1, b1 + 1, b1 + 2, mat_id);
    m.push_triangle(b1, b1 + 2, b1 + 3, mat_id);

    m
}

/// Build a detailed wheel (tire + 5-spoke black alloy rim + brake rotor) centered at origin, axis along X.
fn build_wheel(spin_rad: f64, mat_tire: u32, mat_rim: u32) -> (Mesh, Mesh) {
    let segs = 20usize;
    let hw = TIRE_WIDTH * 0.5;
    let r_out = TIRE_RADIUS;
    let r_rim = 0.228; // 18-inch alloy rim

    let mut tire = Mesh::new();
    let mut rim = Mesh::new();

    for i in 0..segs {
        let a0 = (i as f64) * 2.0 * PI / (segs as f64) + spin_rad;
        let a1 = ((i + 1) as f64) * 2.0 * PI / (segs as f64) + spin_rad;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();

        // Outer tread
        let p0 = Vec3::new(-hw, r_out * s0, r_out * c0);
        let p1 = Vec3::new(hw, r_out * s0, r_out * c0);
        let p2 = Vec3::new(hw, r_out * s1, r_out * c1);
        let p3 = Vec3::new(-hw, r_out * s1, r_out * c1);
        let n0 = Vec3::new(0.0, s0, c0);
        let n1 = Vec3::new(0.0, s1, c1);
        let base = tire.vertex_count() as u32;
        tire.push_vertex(p0, n0, Color::WHITE.rgba);
        tire.push_vertex(p1, n0, Color::WHITE.rgba);
        tire.push_vertex(p2, n1, Color::WHITE.rgba);
        tire.push_vertex(p3, n1, Color::WHITE.rgba);
        tire.push_triangle(base, base + 1, base + 2, mat_tire);
        tire.push_triangle(base, base + 2, base + 3, mat_tire);

        // Sidewalls (+X and -X)
        for &sx in &[-1.0f64, 1.0f64] {
            let x = sx * hw;
            let nrm = Vec3::new(sx, 0.0, 0.0);
            let b = tire.vertex_count() as u32;
            tire.push_vertex(Vec3::new(x, r_rim * s0, r_rim * c0), nrm, Color::WHITE.rgba);
            tire.push_vertex(Vec3::new(x, r_out * s0, r_out * c0), nrm, Color::WHITE.rgba);
            tire.push_vertex(Vec3::new(x, r_out * s1, r_out * c1), nrm, Color::WHITE.rgba);
            tire.push_vertex(Vec3::new(x, r_rim * s1, r_rim * c1), nrm, Color::WHITE.rgba);
            if sx > 0.0 {
                tire.push_triangle(b, b + 1, b + 2, mat_tire);
                tire.push_triangle(b, b + 2, b + 3, mat_tire);
            } else {
                tire.push_triangle(b, b + 2, b + 1, mat_tire);
                tire.push_triangle(b, b + 3, b + 2, mat_tire);
            }
        }
    }

    // Rim hub & 5 spokes
    for &sx in &[-1.0f64, 1.0f64] {
        let x = sx * (hw - 0.015);
        let nrm = Vec3::new(sx, 0.0, 0.0);
        let c_idx = rim.push_vertex(Vec3::new(x, 0.0, 0.0), nrm, Color::WHITE.rgba);
        for k in 0..5 {
            let ang = (k as f64) * 2.0 * PI / 5.0 + spin_rad;
            let a_l = ang - 0.14;
            let a_r = ang + 0.14;
            let v1 = rim.push_vertex(Vec3::new(x, r_rim * a_l.sin(), r_rim * a_l.cos()), nrm, Color::WHITE.rgba);
            let v2 = rim.push_vertex(Vec3::new(x, r_rim * a_r.sin(), r_rim * a_r.cos()), nrm, Color::WHITE.rgba);
            if sx > 0.0 {
                rim.push_triangle(c_idx, v1, v2, mat_rim);
            } else {
                rim.push_triangle(c_idx, v2, v1, mat_rim);
            }
        }
    }

    (tire, rim)
}

/// Build the complete articulated 11th-gen Honda Civic Sedan into `scene`.
pub fn build_honda_civic(state: &CivicState, scene: &mut Scene) {
    let paint_mat = Material {
        name: "civic_sonic_gray".into(),
        base_color: Color::from_hex(state.paint_hex).rgba,
        roughness: 0.24,
        metallic: 0.55,
        double_sided: false,
    };
    let trim_mat = Material::matte("civic_trim_black", 0x1A1D21, 0.65);
    let glass_mat = Material {
        name: "civic_tinted_glass".into(),
        base_color: Color::from_hex(0x23303B).rgba,
        roughness: 0.10,
        metallic: 0.35,
        double_sided: true,
    };
    let interior_mat = Material::matte("civic_interior_charcoal", 0x25282D, 0.85);
    let tire_mat = Material::matte("civic_tire_rubber", 0x181A1D, 0.90);
    let rim_mat = Material::metal("civic_alloy_black", 0x2A2E34, 0.32);
    let drl_mat = Material::matte(
        "civic_led_headlight",
        if state.headlights_on { 0xFFFDF2 } else { 0xC8D2DC },
        0.15,
    );
    let tail_mat = Material::matte("civic_boomerang_tail", 0xD91E1E, 0.20);
    let chrome_mat = Material::metal("civic_chrome", 0xD8DEE4, 0.18);

    // 1. Sculpted front nose + hood + front fenders (Z: +0.96 .. +2.347)
    let mut body = loft_section(
        &[
            (0.96, 0.18, 0.90, 0.89),
            (1.42, 0.18, 0.84, 0.901),
            (1.98, 0.20, 0.75, 0.86),
            (2.26, 0.22, 0.69, 0.78),
            (2.347, 0.26, 0.64, 0.68),
        ],
        0.96,
        0.0,
        0,
    );

    // 2. Rear body + fastback trunk deck (Z: -2.347 .. -0.12)
    let rear_body = loft_section(
        &[
            (-2.347, 0.24, 0.96, 0.72),
            (-2.18, 0.21, 1.02, 0.84),
            (-1.78, 0.19, 1.03, 0.89),
            (-1.32, 0.18, 0.96, 0.901),
            (-0.12, 0.18, 0.92, 0.89),
        ],
        0.96,
        0.0,
        0,
    );
    body.merge(&rear_body);

    // 3. Rocker sills & floorpan bridging front & rear (leaving open driver doorway on +X)
    let mut floorpan = primitives::box_grounded(1.74, 0.10, 1.12, 0);
    floorpan.translate(Vec3::new(0.0, 0.14, 0.42));
    body.merge(&floorpan);

    // Passenger side (-X) solid front door skin (Z: -0.12 .. +0.96)
    let mut pass_door = primitives::box_grounded(0.14, 0.74, 1.08, 0);
    pass_door.translate(Vec3::new(-0.83, 0.18, 0.42));
    body.merge(&pass_door);

    // 4. Fastback roof + C-pillar + rear greenhouse (Y: 0.92 .. 1.415)
    let roof_shell = loft_section(
        &[
            (-1.72, 1.02, 1.05, 0.76),
            (-0.92, 1.32, 1.38, 0.68),
            (-0.10, 1.36, 1.415, 0.68),
            (0.62, 1.33, 1.38, 0.67),
        ],
        1.04,
        0.0,
        0,
    );
    body.merge(&roof_shell);

    // A-pillars & B-pillars
    for &sx in &[-1.0f64, 1.0f64] {
        let a_pillar = primitives::sweep_tube_bishop(
            &[Vec3::new(sx * 0.82, 0.90, 1.02), Vec3::new(sx * 0.67, 1.36, 0.60)],
            &[0.045, 0.038],
            6,
            Color::WHITE.rgba,
            0,
        );
        body.merge(&a_pillar);
        let b_pillar = primitives::sweep_tube_bishop(
            &[Vec3::new(sx * 0.84, 0.91, -0.12), Vec3::new(sx * 0.68, 1.39, -0.12)],
            &[0.045, 0.040],
            6,
            Color::WHITE.rgba,
            0,
        );
        body.merge(&b_pillar);
    }

    body.apply_stylized_shade(0.08, 0.10, 0.06);
    transform_mesh(&mut body, state.yaw_rad, state.position);
    scene.add_part("civic_body", PartRole::Solid, body, paint_mat.clone());

    // 5. Hinged Driver Door (+X side, pivot at (+0.865, 0.60, +0.96), swings outward by -driver_door_deg)
    let door_rad = -state.driver_door_deg.clamp(0.0, 65.0).to_radians();
    let mut drv_door = primitives::box_grounded(0.11, 0.72, 1.06, 0);
    drv_door.translate(Vec3::new(0.84, 0.20, 0.43));
    // Upper door window frame
    let top_rail = primitives::sweep_tube_bishop(
        &[
            Vec3::new(0.84, 0.92, 0.94),
            Vec3::new(0.69, 1.34, 0.58),
            Vec3::new(0.69, 1.36, -0.10),
            Vec3::new(0.84, 0.92, -0.10),
        ],
        &[0.025, 0.025, 0.025, 0.025],
        6,
        Color::WHITE.rgba,
        0,
    );
    drv_door.merge(&top_rail);
    // Door-mounted side mirror
    let mut mirror = primitives::box_grounded(0.18, 0.11, 0.14, 0);
    mirror.translate(Vec3::new(0.95, 0.86, 0.72));
    drv_door.merge(&mirror);
    rotate_around_y_pivot(&mut drv_door, DRIVER_HINGE, door_rad);
    transform_mesh(&mut drv_door, state.yaw_rad, state.position);
    scene.add_part("civic_driver_door", PartRole::Prop, drv_door, paint_mat);

    // 6. Tinted Windshield, Rear Glass, and Passenger Windows
    let mut glass = loft_section(
        &[
            (0.60, 1.34, 1.35, 0.64),
            (1.04, 0.90, 0.92, 0.78),
        ],
        1.0,
        0.0,
        1,
    );
    let rear_glass = loft_section(
        &[
            (-1.75, 1.02, 1.04, 0.74),
            (-0.92, 1.34, 1.36, 0.65),
        ],
        1.0,
        0.0,
        1,
    );
    glass.merge(&rear_glass);
    // Right-side and rear-left window panes
    let mut pass_win = primitives::box_grounded(0.03, 0.42, 1.85, 1);
    pass_win.translate(Vec3::new(-0.75, 0.93, -0.22));
    glass.merge(&pass_win);
    let mut rear_left_win = primitives::box_grounded(0.03, 0.40, 0.96, 1);
    rear_left_win.translate(Vec3::new(0.75, 0.93, -0.64));
    glass.merge(&rear_left_win);
    transform_mesh(&mut glass, state.yaw_rad, state.position);
    scene.add_part("civic_glass", PartRole::Prop, glass, glass_mat);

    // 7. Grille, Lower Intake, Chrome Badge, Headlights & Taillights
    let mut trim = primitives::box_grounded(1.18, 0.24, 0.08, 2);
    trim.translate(Vec3::new(0.0, 0.24, 2.33));
    let mut upper_grille = primitives::box_grounded(0.92, 0.11, 0.08, 2);
    upper_grille.translate(Vec3::new(0.0, 0.56, 2.33));
    trim.merge(&upper_grille);
    let mut rear_diffuser = primitives::box_grounded(1.36, 0.14, 0.08, 2);
    rear_diffuser.translate(Vec3::new(0.0, 0.20, -2.33));
    trim.merge(&rear_diffuser);
    transform_mesh(&mut trim, state.yaw_rad, state.position);
    scene.add_part("civic_grille_trim", PartRole::Prop, trim, trim_mat);

    let mut badge = primitives::box_grounded(0.11, 0.09, 0.03, 3);
    badge.translate(Vec3::new(0.0, 0.58, 2.365));
    transform_mesh(&mut badge, state.yaw_rad, state.position);
    scene.add_part("civic_badge", PartRole::Prop, badge, chrome_mat);

    let mut lights = Mesh::new();
    for &sx in &[-1.0f64, 1.0f64] {
        let mut hl = primitives::box_grounded(0.34, 0.09, 0.14, 4);
        hl.translate(Vec3::new(sx * 0.62, 0.62, 2.26));
        lights.merge(&hl);
    }
    transform_mesh(&mut lights, state.yaw_rad, state.position);
    scene.add_part("civic_headlights", PartRole::Prop, lights, drl_mat);

    let mut tails = Mesh::new();
    for &sx in &[-1.0f64, 1.0f64] {
        let mut tl = primitives::box_grounded(0.46, 0.12, 0.10, 5);
        tl.translate(Vec3::new(sx * 0.58, 0.84, -2.31));
        tails.merge(&tl);
    }
    transform_mesh(&mut tails, state.yaw_rad, state.position);
    scene.add_part("civic_taillights", PartRole::Prop, tails, tail_mat);

    // 8. Interior Cabin (Dashboard, Tablet, Bucket Seats, Steering Wheel)
    let mut interior = primitives::box_grounded(1.48, 0.30, 0.44, 6);
    interior.translate(Vec3::new(0.0, 0.60, 0.80));
    // Infotainment tablet
    let mut tablet = primitives::box_grounded(0.24, 0.15, 0.03, 6);
    tablet.translate(Vec3::new(0.0, 0.89, 0.68));
    interior.merge(&tablet);
    // Driver & passenger bucket seats
    for &sx in &[-1.0f64, 1.0f64] {
        let mut cushion = primitives::box_grounded(0.48, 0.16, 0.50, 6);
        cushion.translate(Vec3::new(sx * DRIVER_HPOINT.x, 0.36, DRIVER_HPOINT.z + 0.04));
        interior.merge(&cushion);
        let mut backrest = primitives::box_grounded(0.46, 0.62, 0.14, 6);
        backrest.translate(Vec3::new(sx * DRIVER_HPOINT.x, 0.48, DRIVER_HPOINT.z - 0.20));
        interior.merge(&backrest);
    }
    // Steering wheel ring at (+0.36, 0.84, +0.46)
    let mut wheel_pts = Vec::new();
    let sw_r = 0.182;
    for i in 0..=16 {
        let a = (i as f64) * 2.0 * PI / 16.0;
        wheel_pts.push(Vec3::new(
            STEERING_WHEEL_POS.x + sw_r * a.cos(),
            STEERING_WHEEL_POS.y + sw_r * a.sin(),
            STEERING_WHEEL_POS.z,
        ));
    }
    let sw_radii = vec![0.018; wheel_pts.len()];
    let sw = primitives::sweep_tube_bishop(&wheel_pts, &sw_radii, 6, Color::WHITE.rgba, 6);
    interior.merge(&sw);
    transform_mesh(&mut interior, state.yaw_rad, state.position);
    scene.add_part("civic_interior", PartRole::Prop, interior, interior_mat);

    // 9. Four Rotating 5-Spoke Alloy Wheels (grounded at Y = 0.0)
    let wheel_positions = [
        ("fl", Vec3::new(0.825, TIRE_RADIUS, FRONT_AXLE_Z)),
        ("fr", Vec3::new(-0.825, TIRE_RADIUS, FRONT_AXLE_Z)),
        ("rl", Vec3::new(0.835, TIRE_RADIUS, REAR_AXLE_Z)),
        ("rr", Vec3::new(-0.835, TIRE_RADIUS, REAR_AXLE_Z)),
    ];
    let mut all_tires = Mesh::new();
    let mut all_rims = Mesh::new();
    for (_, wp) in wheel_positions {
        let (mut t, mut r) = build_wheel(state.wheel_spin_rad, 7, 8);
        t.translate(wp);
        r.translate(wp);
        all_tires.merge(&t);
        all_rims.merge(&r);
    }
    transform_mesh(&mut all_tires, state.yaw_rad, state.position);
    transform_mesh(&mut all_rims, state.yaw_rad, state.position);
    scene.add_part("civic_tires", PartRole::Prop, all_tires, tire_mat);
    scene.add_part("civic_rims", PartRole::Prop, all_rims, rim_mat);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civic_dimensions_match_blueprint() {
        let mut s = Scene::new();
        build_honda_civic(&CivicState::default(), &mut s);
        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for p in &s.parts {
            let bb = p.mesh.aabb();
            min_z = min_z.min(bb.min.z);
            max_z = max_z.max(bb.max.z);
            max_y = max_y.max(bb.max.y);
        }
        let len = max_z - min_z;
        assert!((len - CIVIC_LENGTH).abs() < 0.08, "len={}", len);
        assert!((max_y - CIVIC_HEIGHT).abs() < 0.08, "h={}", max_y);
    }

    #[test]
    fn driver_door_swings_outward() {
        let mut s_closed = Scene::new();
        build_honda_civic(&CivicState { driver_door_deg: 0.0, ..Default::default() }, &mut s_closed);
        let mut s_open = Scene::new();
        build_honda_civic(&CivicState { driver_door_deg: 60.0, ..Default::default() }, &mut s_open);
        let x_closed = s_closed.parts.iter().find(|p| p.name == "civic_driver_door").unwrap().mesh.aabb().max.x;
        let x_open = s_open.parts.iter().find(|p| p.name == "civic_driver_door").unwrap().mesh.aabb().max.x;
        assert!(x_open > x_closed + 0.5, "door should swing outward +X: {} vs {}", x_open, x_closed);
    }

    #[test]
    fn wheel_spin_preserves_ground_contact() {
        let mut s = Scene::new();
        build_honda_civic(&CivicState { wheel_spin_rad: 1.23, ..Default::default() }, &mut s);
        let tires = s.parts.iter().find(|p| p.name == "civic_tires").unwrap();
        assert!(tires.mesh.aabb().min.y.abs() < 0.015);
    }
}
