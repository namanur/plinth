//! Articulated, anatomically proportioned humanoid actor builder.
//! Pure Rust `std` + `plinth_core`.

use plinth_core::{primitives, Color, Material, Mesh, PartRole, Scene, Vec3};
use std::f64::consts::PI;

const DEFAULT_HIP_HEIGHT: f64 = 0.94;
const THIGH_LEN: f64 = 0.43;
const SHIN_LEN: f64 = 0.41;
const UPPER_ARM_LEN: f64 = 0.30;
const FOREARM_LEN: f64 = 0.27;
const HIP_HALF_WIDTH: f64 = 0.095;
const SHOULDER_HALF_WIDTH: f64 = 0.195;
const SHOULDER_LOCAL_Y: f64 = 0.465;
const NECK_BASE_LOCAL_Y: f64 = 0.49;
const HEAD_LOCAL_Y: f64 = 0.70;
const HEAD_LOCAL_Z: f64 = 0.008;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActorPose {
    pub root_pos: Vec3,
    pub yaw_rad: f64,
    pub hip_height: f64,
    pub torso_pitch: f64,
    pub head_yaw: f64,
    pub head_pitch: f64,
    pub l_hip_pitch: f64,
    pub r_hip_pitch: f64,
    pub l_knee_bend: f64,
    pub r_knee_bend: f64,
    pub l_shoulder_pitch: f64,
    pub r_shoulder_pitch: f64,
    pub l_shoulder_roll: f64,
    pub r_shoulder_roll: f64,
    pub l_elbow_bend: f64,
    pub r_elbow_bend: f64,
}

impl Default for ActorPose {
    fn default() -> Self {
        Self {
            root_pos: Vec3::ZERO,
            yaw_rad: 0.0,
            hip_height: DEFAULT_HIP_HEIGHT,
            torso_pitch: 0.0,
            head_yaw: 0.0,
            head_pitch: 0.0,
            l_hip_pitch: 0.0,
            r_hip_pitch: 0.0,
            l_knee_bend: 0.0,
            r_knee_bend: 0.0,
            l_shoulder_pitch: 0.0,
            r_shoulder_pitch: 0.0,
            l_shoulder_roll: 0.0,
            r_shoulder_roll: 0.0,
            l_elbow_bend: 0.0,
            r_elbow_bend: 0.0,
        }
    }
}

pub fn walk_pose(root_pos: Vec3, yaw_rad: f64, phase_rad: f64, stride_amp: f64) -> ActorPose {
    let s = phase_rad.sin();
    let leg = stride_amp * s;
    let bob = 0.018 * (0.5 - 0.5 * (2.0 * phase_rad).cos());
    ActorPose {
        root_pos,
        yaw_rad,
        hip_height: DEFAULT_HIP_HEIGHT - bob,
        torso_pitch: 0.045,
        head_yaw: 0.0,
        head_pitch: 0.015,
        l_hip_pitch: leg,
        r_hip_pitch: -leg,
        l_knee_bend: 0.10 + 0.85 * stride_amp * (-s).max(0.0),
        r_knee_bend: 0.10 + 0.85 * stride_amp * s.max(0.0),
        l_shoulder_pitch: -0.78 * leg,
        r_shoulder_pitch: 0.78 * leg,
        l_shoulder_roll: 0.08,
        r_shoulder_roll: 0.08,
        l_elbow_bend: 0.18 + 0.25 * stride_amp * (-s).max(0.0),
        r_elbow_bend: 0.18 + 0.25 * stride_amp * s.max(0.0),
    }
}

pub fn reach_door_pose(root_pos: Vec3, yaw_rad: f64, reach_t: f64) -> ActorPose {
    let t = reach_t.clamp(0.0, 1.0);
    ActorPose {
        root_pos,
        yaw_rad,
        hip_height: DEFAULT_HIP_HEIGHT - 0.015 * t,
        torso_pitch: 0.05 + 0.06 * t,
        head_yaw: -0.18 * t,
        head_pitch: 0.02,
        l_hip_pitch: 0.08 * t,
        r_hip_pitch: -0.08 * t,
        l_knee_bend: 0.06,
        r_knee_bend: 0.06 + 0.04 * t,
        l_shoulder_pitch: -0.12 * t,
        r_shoulder_pitch: 0.08 + 0.72 * t,
        l_shoulder_roll: 0.08,
        r_shoulder_roll: 0.10 + 0.18 * t,
        l_elbow_bend: 0.20,
        r_elbow_bend: 0.28 - 0.14 * t,
    }
}

pub fn seated_driver_pose(seat_hpoint: Vec3, yaw_rad: f64, hands_on_wheel: f64) -> ActorPose {
    let t = hands_on_wheel.clamp(0.0, 1.0);
    ActorPose {
        root_pos: Vec3::new(seat_hpoint.x, 0.0, seat_hpoint.z),
        yaw_rad,
        hip_height: seat_hpoint.y,
        torso_pitch: 0.02,
        head_yaw: 0.0,
        head_pitch: 0.02,
        l_hip_pitch: 1.55,
        r_hip_pitch: 1.55,
        l_knee_bend: 1.48,
        r_knee_bend: 1.48,
        l_shoulder_pitch: 0.22 + 0.82 * t,
        r_shoulder_pitch: 0.22 + 0.82 * t,
        l_shoulder_roll: 0.10 + 0.05 * t,
        r_shoulder_roll: 0.10 + 0.05 * t,
        l_elbow_bend: 0.18 + 0.80 * t,
        r_elbow_bend: 0.18 + 0.80 * t,
    }
}

pub fn lerp_pose(a: &ActorPose, b: &ActorPose, t: f64) -> ActorPose {
    let t = t.clamp(0.0, 1.0);
    let l = |x: f64, y: f64| x + (y - x) * t;
    ActorPose {
        root_pos: a.root_pos.lerp(b.root_pos, t),
        yaw_rad: l(a.yaw_rad, b.yaw_rad),
        hip_height: l(a.hip_height, b.hip_height),
        torso_pitch: l(a.torso_pitch, b.torso_pitch),
        head_yaw: l(a.head_yaw, b.head_yaw),
        head_pitch: l(a.head_pitch, b.head_pitch),
        l_hip_pitch: l(a.l_hip_pitch, b.l_hip_pitch),
        r_hip_pitch: l(a.r_hip_pitch, b.r_hip_pitch),
        l_knee_bend: l(a.l_knee_bend, b.l_knee_bend),
        r_knee_bend: l(a.r_knee_bend, b.r_knee_bend),
        l_shoulder_pitch: l(a.l_shoulder_pitch, b.l_shoulder_pitch),
        r_shoulder_pitch: l(a.r_shoulder_pitch, b.r_shoulder_pitch),
        l_shoulder_roll: l(a.l_shoulder_roll, b.l_shoulder_roll),
        r_shoulder_roll: l(a.r_shoulder_roll, b.r_shoulder_roll),
        l_elbow_bend: l(a.l_elbow_bend, b.l_elbow_bend),
        r_elbow_bend: l(a.r_elbow_bend, b.r_elbow_bend),
    }
}

#[inline]
fn rot_x(v: Vec3, a: f64) -> Vec3 {
    let (s, c) = a.sin_cos();
    Vec3::new(v.x, v.y * c - v.z * s, v.y * s + v.z * c)
}

#[inline]
fn rot_y(v: Vec3, a: f64) -> Vec3 {
    let (s, c) = a.sin_cos();
    Vec3::new(v.x * c + v.z * s, v.y, -v.x * s + v.z * c)
}

#[inline]
fn rot_z(v: Vec3, a: f64) -> Vec3 {
    let (s, c) = a.sin_cos();
    Vec3::new(v.x * c - v.y * s, v.x * s + v.y * c, v.z)
}

fn apply_rot_x(m: &mut Mesh, a: f64) {
    for p in &mut m.positions {
        *p = rot_x(*p, a);
    }
    for n in &mut m.normals {
        *n = rot_x(*n, a).normalize();
    }
}

fn apply_rot_y(m: &mut Mesh, a: f64) {
    for p in &mut m.positions {
        *p = rot_y(*p, a);
    }
    for n in &mut m.normals {
        *n = rot_y(*n, a).normalize();
    }
}

fn apply_translate(m: &mut Mesh, t: Vec3) {
    for p in &mut m.positions {
        *p = p.add(t);
    }
}

fn apply_scale(m: &mut Mesh, s: Vec3) {
    for p in &mut m.positions {
        p.x *= s.x;
        p.y *= s.y;
        p.z *= s.z;
    }
    for n in &mut m.normals {
        n.x /= s.x;
        n.y /= s.y;
        n.z /= s.z;
        *n = n.normalize();
    }
}

fn orient_y_to(m: &mut Mesh, dir: Vec3) {
    let d = dir.normalize();
    let axis = Vec3::Y.cross(d);
    let sin_a = axis.len();
    let cos_a = Vec3::Y.dot(d).clamp(-1.0, 1.0);
    let angle = if sin_a > 1e-8 {
        sin_a.atan2(cos_a)
    } else if cos_a < 0.0 {
        PI
    } else {
        return;
    };
    let rot_axis = if sin_a > 1e-8 { axis } else { Vec3::X };
    for p in &mut m.positions {
        *p = p.rotate_axis(rot_axis, angle);
    }
    for n in &mut m.normals {
        *n = n.rotate_axis(rot_axis, angle).normalize();
    }
}

fn sphere_unit(rings: usize, sectors: usize) -> Mesh {
    primitives::sphere(1.0, rings, sectors, 0)
}

fn ellipsoid(radii: Vec3, rings: usize, sectors: usize, center: Vec3) -> Mesh {
    let mut m = sphere_unit(rings, sectors);
    apply_scale(&mut m, radii);
    apply_translate(&mut m, center);
    m
}

fn oriented_ellipsoid(radii: Vec3, rings: usize, sectors: usize, center: Vec3, dir: Vec3) -> Mesh {
    let mut m = sphere_unit(rings, sectors);
    apply_scale(&mut m, radii);
    orient_y_to(&mut m, dir);
    apply_translate(&mut m, center);
    m
}

fn merge(dst: &mut Mesh, src: Mesh) {
    dst.merge(&src);
}

/// Builds a closed elliptical loft. Each station is (y, rx, rz, z_center).
fn loft_elliptical(
    stations: &[(f64, f64, f64, f64)],
    sectors: usize,
    cap_bottom: bool,
    cap_top: bool,
) -> Mesh {
    assert!(stations.len() >= 2 && sectors >= 3);
    let mut m = Mesh::new();
    for &(y, rx, rz, zc) in stations {
        for s in 0..sectors {
            let theta = 2.0 * PI * (s as f64) / (sectors as f64);
            let (st, ct) = theta.sin_cos();
            let pos = Vec3::new(rx * ct, y, zc + rz * st);
            m.push_vertex(pos, Vec3::Y, Color::WHITE.rgba);
        }
    }
    let su = sectors as u32;
    for i in 0..(stations.len() - 1) as u32 {
        for s in 0..su {
            let sn = (s + 1) % su;
            let a = i * su + s;
            let b = i * su + sn;
            let c = (i + 1) * su + sn;
            let d = (i + 1) * su + s;
            m.push_triangle(a, c, b, 0);
            m.push_triangle(a, d, c, 0);
        }
    }
    if cap_bottom {
        let (y, _, _, zc) = stations[0];
        let c = m.push_vertex(Vec3::new(0.0, y, zc), Vec3::new(0.0, -1.0, 0.0), Color::WHITE.rgba);
        for s in 0..su {
            let sn = (s + 1) % su;
            m.push_triangle(c, s, sn, 0);
        }
    }
    if cap_top {
        let (y, _, _, zc) = stations[stations.len() - 1];
        let c = m.push_vertex(Vec3::new(0.0, y, zc), Vec3::Y, Color::WHITE.rgba);
        let base = ((stations.len() - 1) as u32) * su;
        for s in 0..su {
            let sn = (s + 1) % su;
            m.push_triangle(c, base + sn, base + s, 0);
        }
    }
    m.recompute_normals();
    m
}

fn torus_ellipse(
    major_rx: f64,
    major_rz: f64,
    tube_r: f64,
    y0: f64,
    major_segs: usize,
    minor_segs: usize,
) -> Mesh {
    let mut m = Mesh::new();
    for i in 0..major_segs {
        let a = 2.0 * PI * (i as f64) / (major_segs as f64);
        let (sa, ca) = a.sin_cos();
        let center = Vec3::new(major_rx * ca, y0, major_rz * sa);
        let radial = Vec3::new(ca, 0.0, sa).normalize();
        for j in 0..minor_segs {
            let b = 2.0 * PI * (j as f64) / (minor_segs as f64);
            let (sb, cb) = b.sin_cos();
            let pos = center
                .add(radial.scale(tube_r * cb))
                .add(Vec3::Y.scale(tube_r * sb));
            m.push_vertex(pos, Vec3::Y, Color::WHITE.rgba);
        }
    }
    let mi = minor_segs as u32;
    for i in 0..major_segs as u32 {
        let i1 = (i + 1) % (major_segs as u32);
        for j in 0..mi {
            let j1 = (j + 1) % mi;
            let v00 = i * mi + j;
            let v01 = i * mi + j1;
            let v10 = i1 * mi + j;
            let v11 = i1 * mi + j1;
            m.push_triangle(v00, v01, v10, 0);
            m.push_triangle(v10, v01, v11, 0);
        }
    }
    m.recompute_normals();
    m
}

/// Short hair cap over an ellipsoid head with a raised front hairline.
fn hair_cap(rx: f64, ry: f64, rz: f64, rings: usize, sectors: usize) -> Mesh {
    let mut m = Mesh::new();
    let top = m.push_vertex(Vec3::new(0.0, ry, 0.0), Vec3::Y, Color::WHITE.rgba);
    for r in 1..=rings {
        let frac = (r as f64) / (rings as f64);
        for s in 0..sectors {
            let theta = 2.0 * PI * (s as f64) / (sectors as f64);
            let phi_max = 1.45 - 0.40 * theta.sin();
            let phi = phi_max * frac;
            let (sp, cp) = phi.sin_cos();
            let (st, ct) = theta.sin_cos();
            let pos = Vec3::new(rx * sp * ct, ry * cp, rz * sp * st);
            let nrm = Vec3::new(sp * ct / rx, cp / ry, sp * st / rz).normalize();
            m.push_vertex(pos, nrm, Color::WHITE.rgba);
        }
    }
    let su = sectors as u32;
    for s in 0..su {
        let sn = (s + 1) % su;
        let v0 = 1 + s;
        let v1 = 1 + sn;
        m.push_triangle(top, v1, v0, 0);
    }
    for r in 1..rings {
        let base_top = 1 + ((r - 1) as u32) * su;
        let base_bot = 1 + (r as u32) * su;
        for s in 0..su {
            let sn = (s + 1) % su;
            let t0 = base_top + s;
            let t1 = base_top + sn;
            let b0 = base_bot + s;
            let b1 = base_bot + sn;
            m.push_triangle(t0, t1, b1, 0);
            m.push_triangle(t0, b1, b0, 0);
        }
    }
    m.recompute_normals();
    m
}

fn v_tee_patch() -> Mesh {
    let rows: [(f64, f64, f64); 4] = [
        (0.305, 0.005, 0.129),
        (0.370, 0.028, 0.131),
        (0.430, 0.046, 0.128),
        (0.485, 0.058, 0.118),
    ];
    let mut m = Mesh::new();
    for &(dy, hw, zc) in &rows {
        m.push_vertex(Vec3::new(-hw, dy, zc - 0.010), Vec3::Z, Color::WHITE.rgba);
        m.push_vertex(Vec3::new(0.0, dy, zc + 0.002), Vec3::Z, Color::WHITE.rgba);
        m.push_vertex(Vec3::new(hw, dy, zc - 0.010), Vec3::Z, Color::WHITE.rgba);
    }
    for r in 0..(rows.len() - 1) as u32 {
        let b = r * 3;
        let t = (r + 1) * 3;
        for c in 0..2u32 {
            let bl = b + c;
            let br = b + c + 1;
            let tl = t + c;
            let tr = t + c + 1;
            m.push_triangle(bl, br, tr, 0);
            m.push_triangle(bl, tr, tl, 0);
        }
    }
    m.recompute_normals();
    m
}

pub fn build_actor(name: &str, pose: &ActorPose, scene: &mut Scene) {
    let hip = Vec3::new(0.0, pose.hip_height, 0.0);
    let torso_pt = |local: Vec3| hip.add(rot_x(local, pose.torso_pitch));

    let mut jacket = Mesh::new();
    let mut tee = Mesh::new();
    let mut jeans = Mesh::new();
    let mut sneakers = Mesh::new();
    let mut skin = Mesh::new();
    let mut hair = Mesh::new();

    // --- Tapered bomber-jacket torso ---
    let torso_stations = [
        (-0.065, 0.158, 0.112, 0.0),
        (-0.020, 0.176, 0.122, 0.0),
        (0.050, 0.186, 0.128, 0.0),
        (0.160, 0.180, 0.124, 0.0),
        (0.290, 0.195, 0.128, 0.0),
        (0.400, 0.214, 0.126, 0.0),
        (0.480, 0.196, 0.112, 0.0),
        (0.525, 0.108, 0.096, 0.0),
    ];
    let mut torso = loft_elliptical(&torso_stations, 24, true, true);
    apply_rot_x(&mut torso, pose.torso_pitch);
    apply_translate(&mut torso, hip);
    merge(&mut jacket, torso);

    // Ribbed stand collar.
    let mut collar = torus_ellipse(0.102, 0.094, 0.021, 0.532, 24, 8);
    apply_rot_x(&mut collar, pose.torso_pitch);
    apply_translate(&mut collar, hip);
    merge(&mut jacket, collar);

    // White V-chest tee visible through open jacket collar.
    let mut vest = v_tee_patch();
    apply_rot_x(&mut vest, pose.torso_pitch);
    apply_translate(&mut vest, hip);
    merge(&mut tee, vest);

    // --- Head, neck, and facial sculpting ---
    let head_center = torso_pt(Vec3::new(0.0, HEAD_LOCAL_Y, HEAD_LOCAL_Z));
    let total_pitch = pose.torso_pitch + pose.head_pitch;
    let head_xform = |m: &mut Mesh| {
        apply_rot_y(m, pose.head_yaw);
        apply_rot_x(m, total_pitch);
        apply_translate(m, head_center);
    };

    let neck_base = torso_pt(Vec3::new(0.0, NECK_BASE_LOCAL_Y, 0.0));
    let neck_top = head_center.add(rot_x(
        Vec3::new(0.0, -0.090, -0.006),
        total_pitch,
    ));
    let neck_mid = neck_base.lerp(neck_top, 0.5).add(Vec3::new(0.0, 0.0, 0.004));
    {
        let path = [neck_base, neck_mid, neck_top];
        let radii = [0.056, 0.049, 0.051];
        let n = primitives::sweep_tube_bishop(&path, &radii, 14, Color::WHITE.rgba, 0);
        merge(&mut skin, n);
    }

    let mut head = ellipsoid(Vec3::new(0.084, 0.113, 0.094), 14, 22, Vec3::ZERO);
    merge(&mut head, ellipsoid(Vec3::new(0.064, 0.052, 0.068), 10, 16, Vec3::new(0.0, -0.070, 0.016)));
    merge(&mut head, ellipsoid(Vec3::new(0.014, 0.027, 0.020), 8, 12, Vec3::new(0.0, -0.010, 0.094)));
    merge(&mut head, ellipsoid(Vec3::new(0.010, 0.021, 0.014), 8, 12, Vec3::new(0.0, 0.013, 0.088)));
    merge(&mut head, ellipsoid(Vec3::new(0.014, 0.030, 0.020), 8, 12, Vec3::new(-0.084, -0.005, 0.0)));
    merge(&mut head, ellipsoid(Vec3::new(0.014, 0.030, 0.020), 8, 12, Vec3::new(0.084, -0.005, 0.0)));
    head_xform(&mut head);
    merge(&mut skin, head);

    // Eyes (whites use the white tee material; pupils/brows use the dark hair material).
    let mut eyes_white = Mesh::new();
    for side in [-1.0, 1.0] {
        merge(
            &mut eyes_white,
            ellipsoid(
                Vec3::new(0.016, 0.010, 0.010),
                8,
                12,
                Vec3::new(side * 0.031, 0.018, 0.079),
            ),
        );
    }
    head_xform(&mut eyes_white);
    merge(&mut tee, eyes_white);

    let mut hair_parts = hair_cap(0.088, 0.120, 0.099, 10, 28);
    apply_translate(&mut hair_parts, Vec3::new(0.0, 0.0, -0.002));
    for side in [-1.0, 1.0] {
        merge(
            &mut hair_parts,
            ellipsoid(
                Vec3::new(0.006, 0.0075, 0.006),
                6,
                10,
                Vec3::new(side * 0.031, 0.018, 0.086),
            ),
        );
        merge(
            &mut hair_parts,
            ellipsoid(
                Vec3::new(0.022, 0.0045, 0.009),
                6,
                10,
                Vec3::new(side * 0.032, 0.041, 0.081),
            ),
        );
    }
    head_xform(&mut hair_parts);
    merge(&mut hair, hair_parts);

    // --- Pelvis and arms ---
    let pelvis = ellipsoid(
        Vec3::new(0.165, 0.125, 0.112),
        12,
        20,
        Vec3::new(0.0, hip.y - 0.005, 0.0),
    );
    merge(&mut jeans, pelvis);

    for (side, shoulder_pitch, shoulder_roll, elbow_bend) in [
        (1.0, pose.l_shoulder_pitch, pose.l_shoulder_roll, pose.l_elbow_bend),
        (-1.0, pose.r_shoulder_pitch, pose.r_shoulder_roll, pose.r_elbow_bend),
    ] {
        let shoulder = torso_pt(Vec3::new(
            side * SHOULDER_HALF_WIDTH,
            SHOULDER_LOCAL_Y,
            0.0,
        ));
        let down = Vec3::new(0.0, -1.0, 0.0);
        let rolled = rot_z(down, side * shoulder_roll);
        let upper_dir = rot_x(rolled, -shoulder_pitch).normalize();
        let fore_dir = rot_x(upper_dir, -elbow_bend).normalize();
        let elbow = shoulder.add(upper_dir.scale(UPPER_ARM_LEN));
        let wrist = elbow.add(fore_dir.scale(FOREARM_LEN));

        merge(&mut jacket, ellipsoid(Vec3::new(0.075, 0.071, 0.074), 8, 14, shoulder));
        let upper_mid = shoulder.lerp(elbow, 0.5).add(Vec3::new(0.0, 0.0, 0.0));
        let upper_path = [shoulder, upper_mid, elbow];
        let upper_radii = [0.072, 0.062, 0.052];
        merge(
            &mut jacket,
            primitives::sweep_tube_bishop(&upper_path, &upper_radii, 12, Color::WHITE.rgba, 0),
        );
        merge(&mut jacket, ellipsoid(Vec3::new(0.054, 0.054, 0.054), 8, 12, elbow));
        let fore_mid = elbow.lerp(wrist, 0.5);
        let fore_path = [elbow, fore_mid, wrist];
        let fore_radii = [0.052, 0.047, 0.038];
        merge(
            &mut jacket,
            primitives::sweep_tube_bishop(&fore_path, &fore_radii, 12, Color::WHITE.rgba, 0),
        );

        // Hand, fingers, and thumb.
        let lateral = {
            let mut lat = fore_dir.cross(Vec3::Z);
            if lat.len() < 1e-4 {
                lat = Vec3::X;
            }
            lat.normalize()
        };
        let palm_center = wrist.add(fore_dir.scale(0.055));
        merge(
            &mut skin,
            oriented_ellipsoid(
                Vec3::new(0.041, 0.078, 0.025),
                8,
                14,
                palm_center,
                fore_dir,
            ),
        );
        for fi in 0..4 {
            let off = ((fi as f64) - 1.5) * 0.016;
            let base = wrist
                .add(fore_dir.scale(0.105))
                .add(lateral.scale(off));
            let mid = base.add(fore_dir.scale(0.032)).add(lateral.scale(off * 0.15));
            let tip = base.add(fore_dir.scale(0.063));
            let path = [base, mid, tip];
            let radii = [0.0095, 0.0085, 0.0062];
            merge(
                &mut skin,
                primitives::sweep_tube_bishop(&path, &radii, 7, Color::WHITE.rgba, 0),
            );
        }
        let thumb_center = wrist
            .add(fore_dir.scale(0.048))
            .add(lateral.scale(-side * 0.033));
        merge(
            &mut skin,
            oriented_ellipsoid(
                Vec3::new(0.014, 0.038, 0.014),
                8,
                10,
                thumb_center,
                fore_dir,
            ),
        );
    }

    // --- Legs and sneakers ---
    for (side, hip_pitch, knee_bend) in [
        (1.0, pose.l_hip_pitch, pose.l_knee_bend),
        (-1.0, pose.r_hip_pitch, pose.r_knee_bend),
    ] {
        let hip_joint = Vec3::new(side * HIP_HALF_WIDTH, hip.y, 0.0);
        let thigh_dir = rot_x(Vec3::new(0.0, -1.0, 0.0), -hip_pitch).normalize();
        let shin_dir = rot_x(thigh_dir, knee_bend).normalize();
        let knee = hip_joint.add(thigh_dir.scale(THIGH_LEN));
        let ankle = knee.add(shin_dir.scale(SHIN_LEN));

        let thigh_mid = hip_joint.lerp(knee, 0.5);
        let thigh_path = [hip_joint, thigh_mid, knee];
        let thigh_radii = [0.090, 0.082, 0.067];
        merge(
            &mut jeans,
            primitives::sweep_tube_bishop(&thigh_path, &thigh_radii, 14, Color::WHITE.rgba, 0),
        );
        merge(&mut jeans, ellipsoid(Vec3::new(0.066, 0.066, 0.066), 8, 14, knee));
        let calf_mid = knee.lerp(ankle, 0.50);
        let calf_path = [knee, calf_mid, ankle];
        let calf_radii = [0.064, 0.068, 0.046];
        merge(
            &mut jeans,
            primitives::sweep_tube_bishop(&calf_path, &calf_radii, 14, Color::WHITE.rgba, 0),
        );

        let foot_pitch = 0.45 * (-hip_pitch + knee_bend);
        let mut shoe = Mesh::new();
        // Sole (bottom exactly 0.100 m below the ankle joint).
        merge(
            &mut shoe,
            ellipsoid(
                Vec3::new(0.052, 0.025, 0.145),
                8,
                16,
                Vec3::new(0.0, -0.075, 0.055),
            ),
        );
        // Upper, toe cap, and ankle collar.
        merge(
            &mut shoe,
            ellipsoid(
                Vec3::new(0.050, 0.048, 0.115),
                10,
                16,
                Vec3::new(0.0, -0.047, 0.045),
            ),
        );
        merge(
            &mut shoe,
            ellipsoid(
                Vec3::new(0.049, 0.036, 0.055),
                8,
                14,
                Vec3::new(0.0, -0.058, 0.135),
            ),
        );
        merge(
            &mut shoe,
            ellipsoid(
                Vec3::new(0.046, 0.055, 0.048),
                8,
                14,
                Vec3::new(0.0, -0.020, -0.020),
            ),
        );
        apply_rot_x(&mut shoe, foot_pitch);
        apply_translate(&mut shoe, ankle);
        merge(&mut sneakers, shoe);
    }

    // --- Materials and scene parts ---
    let jacket_mat = Material::matte(
        format!("{}_charcoal_bomber_jacket", name),
        0x363A3F,
        0.78,
    );
    let tee_mat = {
        let mut m = Material::matte(format!("{}_white_tee", name), 0xF0EFEA, 0.86);
        m.double_sided = true;
        m
    };
    let jeans_mat = Material::matte(format!("{}_dark_indigo_jeans", name), 0x24334A, 0.87);
    let sneaker_mat = Material::matte(format!("{}_white_sneakers", name), 0xECECE8, 0.66);
    let skin_mat = Material::matte(format!("{}_warm_skin", name), 0xC68E68, 0.60);
    let hair_mat = {
        let mut m = Material::matte(format!("{}_dark_hair", name), 0x1B1816, 0.82);
        m.double_sided = true;
        m
    };

    let mut parts = [
        (format!("{}_jacket", name), jacket, jacket_mat),
        (format!("{}_tee", name), tee, tee_mat),
        (format!("{}_jeans", name), jeans, jeans_mat),
        (format!("{}_sneakers", name), sneakers, sneaker_mat),
        (format!("{}_skin", name), skin, skin_mat),
        (format!("{}_hair", name), hair, hair_mat),
    ];

    for (part_name, mesh, material) in &mut parts {
        mesh.rotate_y(pose.yaw_rad);
        mesh.translate(pose.root_pos);
        scene.add_part(part_name.clone(), PartRole::Prop, std::mem::take(mesh), material.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene_bounds(scene: &Scene) -> (Vec3, Vec3) {
        let mut min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for part in &scene.parts {
            let bb = part.mesh.aabb();
            min = min.min(bb.min);
            max = max.max(bb.max);
        }
        (min, max)
    }

    #[test]
    fn actor_standing_height_is_realistic() {
        let pose = ActorPose::default();
        let mut scene = Scene::new();
        build_actor("test_actor", &pose, &mut scene);
        assert!(!scene.parts.is_empty());
        let (min, max) = scene_bounds(&scene);
        let height = max.y - min.y;
        assert!(
            (height - 1.76).abs() < 0.035,
            "expected ~1.76m standing height, got {height}"
        );
        assert!(min.y.abs() < 0.015, "feet should rest near y=0, got {}", min.y);
        assert!((max.y - 1.76).abs() < 0.035, "head top should be ~1.76m, got {}", max.y);
    }

    #[test]
    fn walk_pose_swings_opposite_limbs() {
        let pose = walk_pose(Vec3::ZERO, 0.0, PI * 0.5, 0.45);
        assert!(pose.l_hip_pitch * pose.r_hip_pitch < 0.0);
        assert!(pose.l_shoulder_pitch * pose.r_shoulder_pitch < 0.0);
        assert!(pose.l_hip_pitch * pose.l_shoulder_pitch < 0.0);
        assert!(pose.r_hip_pitch * pose.r_shoulder_pitch < 0.0);
        assert!(pose.r_knee_bend > pose.l_knee_bend);
        assert!((pose.hip_height - 0.94).abs() < 0.05);
    }

    #[test]
    fn seated_pose_places_hips_at_seat_hpoint() {
        let hp = Vec3::new(0.36, 0.52, -0.05);
        let pose = seated_driver_pose(hp, 0.0, 1.0);
        let hip_x = pose.root_pos.x;
        let hip_y = pose.root_pos.y + pose.hip_height;
        let hip_z = pose.root_pos.z;
        assert!((hip_x - hp.x).abs() < 1e-9);
        assert!((hip_y - hp.y).abs() < 1e-9);
        assert!((hip_z - hp.z).abs() < 1e-9);
        assert!((pose.l_hip_pitch - std::f64::consts::FRAC_PI_2).abs() < 0.15);
        assert!((pose.r_hip_pitch - std::f64::consts::FRAC_PI_2).abs() < 0.15);
        assert!((pose.l_knee_bend - 1.48).abs() < 0.15);
        assert!(pose.l_shoulder_pitch > 0.5 && pose.l_elbow_bend > 0.5);

        let mut scene = Scene::new();
        build_actor("seated_driver", &pose, &mut scene);
        assert!(scene.total_triangles() > 1000);
    }
}
