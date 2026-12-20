//! Plinth Render: zero-dependency, Chrome-less pure-Rust CPU PBR rasterizer.
//! Outputs RGB24 frames ready to pipe directly to `ffmpeg -f rawvideo -pix_fmt rgb24`.

pub mod revz_ibl;
pub mod visbuf_avx2;

pub use visbuf_avx2::{
    count_occluded_tiles, is_tile_occluded, OpaqueTileMask, RenderMode, VisFramebuffer, VisTri,
};

use plinth_core::{Scene, Vec3};

const NEAR: f32 = 0.15;
const FAR: f32 = 200.0;
const FOG_DENSITY: f32 = 0.012;

#[derive(Debug, Clone)]
pub struct RenderConfig {
    pub width: usize,
    pub height: usize,
    pub sun_dir: Vec3,
    pub sky_top: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub sun_color: [f32; 3],
    pub exposure: f32,
}

#[derive(Debug, Clone)]
pub struct Framebuffer {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

#[inline]
fn srgb_encode(c: f32) -> u8 {
    let c = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn aces_filmic(x: f32) -> f32 {
    let x = x.max(0.0);
    const A: f32 = 2.51;
    const B: f32 = 0.03;
    const C: f32 = 2.43;
    const D: f32 = 0.59;
    const E: f32 = 0.14;
    ((x * (A * x + B)) / (x * (C * x + D) + E)).clamp(0.0, 1.0)
}

#[inline]
fn encode_pixel(color: [f32; 3], exposure: f32) -> [u8; 3] {
    [
        srgb_encode(aces_filmic(color[0] * exposure)),
        srgb_encode(aces_filmic(color[1] * exposure)),
        srgb_encode(aces_filmic(color[2] * exposure)),
    ]
}

/// Camera-space + shading vertex used by clipping and projection.
#[derive(Clone, Copy)]
struct ClipVert {
    px: f32,
    py: f32,
    pz: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    r: f32,
    g: f32,
    b: f32,
}

impl ClipVert {
    #[inline]
    fn lerp(self, o: Self, t: f32) -> Self {
        let mt = 1.0 - t;
        Self {
            px: self.px * mt + o.px * t,
            py: self.py * mt + o.py * t,
            pz: self.pz * mt + o.pz * t,
            wx: self.wx * mt + o.wx * t,
            wy: self.wy * mt + o.wy * t,
            wz: self.wz * mt + o.wz * t,
            nx: self.nx * mt + o.nx * t,
            ny: self.ny * mt + o.ny * t,
            nz: self.nz * mt + o.nz * t,
            r: self.r * mt + o.r * t,
            g: self.g * mt + o.g * t,
            b: self.b * mt + o.b * t,
        }
    }
}

/// Projected screen-space vertex.
#[derive(Clone, Copy)]
struct ProjVert {
    x: f32,
    y: f32,
    invw: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    r: f32,
    g: f32,
    b: f32,
}

struct ShadeParams {
    albedo: [f32; 3],
    diffuse: [f32; 3],
    f0: [f32; 3],
    metallic: f32,
    shininess: f32,
    double_sided: bool,
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l2 > 1e-20 {
        let inv = 1.0 / l2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn shade_fragment(
    n_world: [f32; 3],
    world_pos: [f32; 3],
    cam_pos: [f32; 3],
    view_ray: [f32; 3],
    params: &ShadeParams,
    sun_dir: [f32; 3],
    sky_top: [f32; 3],
    sky_horizon: [f32; 3],
    sun_color: [f32; 3],
) -> [f32; 3] {
    let mut n = normalize3(n_world);
    let v = [cam_pos[0] - world_pos[0], cam_pos[1] - world_pos[1], cam_pos[2] - world_pos[2]];
    let vlen = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let v_dir = if vlen > 1e-6 {
        [v[0] / vlen, v[1] / vlen, v[2] / vlen]
    } else {
        [-view_ray[0], -view_ray[1], -view_ray[2]]
    };
    let ndv = n[0] * v_dir[0] + n[1] * v_dir[1] + n[2] * v_dir[2];
    if params.double_sided && ndv < 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }

    // Hemisphere ambient (sky above, horizon-tinted ground below).
    let hemi_t = 0.5 + 0.5 * n[1];
    let ground = [sky_horizon[0] * 0.28, sky_horizon[1] * 0.28, sky_horizon[2] * 0.28];
    let ambient = [
        ground[0] + (sky_top[0] - ground[0]) * hemi_t,
        ground[1] + (sky_top[1] - ground[1]) * hemi_t,
        ground[2] + (sky_top[2] - ground[2]) * hemi_t,
    ];

    let mut col = [
        params.diffuse[0] * ambient[0] * 0.42,
        params.diffuse[1] * ambient[1] * 0.42,
        params.diffuse[2] * ambient[2] * 0.42,
    ];

    let ndl_raw = n[0] * sun_dir[0] + n[1] * sun_dir[1] + n[2] * sun_dir[2];
    if ndl_raw > 0.0 {
        let ndl = ndl_raw;
        col[0] += params.diffuse[0] * sun_color[0] * ndl;
        col[1] += params.diffuse[1] * sun_color[1] * ndl;
        col[2] += params.diffuse[2] * sun_color[2] * ndl;

        // Blinn-Phong half-vector with roughness-controlled exponent & Fresnel.
        let mut h = [
            sun_dir[0] + v_dir[0],
            sun_dir[1] + v_dir[1],
            sun_dir[2] + v_dir[2],
        ];
        let hl = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
        if hl > 1e-6 {
            h[0] /= hl;
            h[1] /= hl;
            h[2] /= hl;
        }
        let ndh = (n[0] * h[0] + n[1] * h[1] + n[2] * h[2]).max(0.0);
        let vdh = (v_dir[0] * h[0] + v_dir[1] * h[1] + v_dir[2] * h[2]).max(0.0);
        if ndh > 0.0 {
            let spec_pow = ndh.powf(params.shininess);
            let norm = (params.shininess + 8.0) / 8.0;
            let spec_val = spec_pow * norm * ndl;
            let one_minus = 1.0 - vdh;
            let fresnel_boost = one_minus * one_minus * one_minus * one_minus * one_minus;
            for c in 0..3 {
                let f0 = params.f0[c];
                let f = f0 + (1.0 - f0) * fresnel_boost;
                col[c] += f * sun_color[c] * spec_val * 1.35;
            }
        }
    }

    // Subtle environment reflection for metallic/glossy surfaces.
    let refl_t = (1.0 - params.metallic) * (1.0 - params.shininess.min(64.0) / 64.0) * 0.04;
    col[0] += params.f0[0] * sky_top[0] * refl_t;
    col[1] += params.f0[1] * sky_top[1] * refl_t;
    col[2] += params.f0[2] * sky_top[2] * refl_t;

    // Distance atmospheric fog toward sky_horizon.
    let dist = vlen;
    let fog = (1.0 - (-dist * FOG_DENSITY).exp()).clamp(0.0, 0.92);
    let m = 1.0 - fog;
    [
        col[0] * m + sky_horizon[0] * fog,
        col[1] * m + sky_horizon[1] * fog,
        col[2] * m + sky_horizon[2] * fog,
    ]
}

#[inline]
fn rasterize_triangle(
    v: [ProjVert; 3],
    params: &ShadeParams,
    width: usize,
    height: usize,
    rgb: &mut [u8],
    zbuf: &mut [f32],
    cfg: &RenderConfig,
    cam_f: [f64; 3],
    sun_dir_f: [f32; 3],
) {
    let p0 = v[0];
    let p1 = v[1];
    let p2 = v[2];

    let area = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
    if area.abs() < 1e-8 {
        return;
    }
    let inv_area = 1.0 / area;

    let min_x = p0.x.min(p1.x).min(p2.x).floor().max(0.0) as i32;
    let max_x = (p0.x.max(p1.x).max(p2.x).ceil() as i32).min(width as i32) - 1;
    let min_y = p0.y.min(p1.y).min(p2.y).floor().max(0.0) as i32;
    let max_y = (p0.y.max(p1.y).max(p2.y).ceil() as i32).min(height as i32) - 1;
    if min_x > max_x || min_y > max_y {
        return;
    }

    // Edge functions for screen-space barycentric coordinates:
    // b0 = edge(p1,p2,p)/area, b1 = edge(p2,p0,p)/area, b2 = edge(p0,p1,p)/area.
    let sx = min_x as f32 + 0.5;
    let sy = min_y as f32 + 0.5;
    let mut b0_row = ((p2.x - p1.x) * (sy - p1.y) - (p2.y - p1.y) * (sx - p1.x)) * inv_area;
    let mut b1_row = ((p0.x - p2.x) * (sy - p2.y) - (p0.y - p2.y) * (sx - p2.x)) * inv_area;
    let mut b2_row = ((p1.x - p0.x) * (sy - p0.y) - (p1.y - p0.y) * (sx - p0.x)) * inv_area;

    let db0_dx = (p1.y - p2.y) * inv_area;
    let db1_dx = (p2.y - p0.y) * inv_area;
    let db2_dx = (p0.y - p1.y) * inv_area;
    let db0_dy = (p2.x - p1.x) * inv_area;
    let db1_dy = (p0.x - p2.x) * inv_area;
    let db2_dy = (p1.x - p0.x) * inv_area;

    let iw0 = p0.invw;
    let iw1 = p1.invw;
    let iw2 = p2.invw;

    let cam_p = [cam_f[0] as f32, cam_f[1] as f32, cam_f[2] as f32];

    for py in min_y..=max_y {
        let mut b0 = b0_row;
        let mut b1 = b1_row;
        let mut b2 = b2_row;
        for px in min_x..=max_x {
            if b0 >= 0.0 && b1 >= 0.0 && b2 >= 0.0 {
                let iw = b0 * iw0 + b1 * iw1 + b2 * iw2;
                if iw > 1e-9 {
                    let depth = 1.0 / iw;
                    let idx = py as usize * width + px as usize;
                    if depth < zbuf[idx] {
                        zbuf[idx] = depth;
                        let depth_clamped = depth.min(FAR);
                        let scale = depth_clamped;
                        let k0 = b0 * iw0 * scale;
                        let k1 = b1 * iw1 * scale;
                        let k2 = b2 * iw2 * scale;

                        let mut n = [
                            p0.nx * k0 + p1.nx * k1 + p2.nx * k2,
                            p0.ny * k0 + p1.ny * k1 + p2.ny * k2,
                            p0.nz * k0 + p1.nz * k1 + p2.nz * k2,
                        ];
                        let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                        if nl > 1e-8 {
                            let inv_nl = 1.0 / nl;
                            n[0] *= inv_nl;
                            n[1] *= inv_nl;
                            n[2] *= inv_nl;
                        }

                        let wp = [
                            p0.wx * k0 + p1.wx * k1 + p2.wx * k2,
                            p0.wy * k0 + p1.wy * k1 + p2.wy * k2,
                            p0.wz * k0 + p1.wz * k1 + p2.wz * k2,
                        ];
                        let vc = [
                            p0.r * k0 + p1.r * k1 + p2.r * k2,
                            p0.g * k0 + p1.g * k1 + p2.g * k2,
                            p0.b * k0 + p1.b * k1 + p2.b * k2,
                        ];
                        let albedo_col = [
                            params.albedo[0] * vc[0],
                            params.albedo[1] * vc[1],
                            params.albedo[2] * vc[2],
                        ];

                        // Shade with vertex material color applied to albedo/f0.
                        let vray = normalize3([wp[0] - cam_p[0], wp[1] - cam_p[1], wp[2] - cam_p[2]]);
                        let local_params = ShadeParams {
                            albedo: albedo_col,
                            diffuse: [
                                albedo_col[0] * (1.0 - params.metallic),
                                albedo_col[1] * (1.0 - params.metallic),
                                albedo_col[2] * (1.0 - params.metallic),
                            ],
                            f0: [
                                params.f0[0] + (albedo_col[0] - params.f0[0]) * params.metallic,
                                params.f0[1] + (albedo_col[1] - params.f0[1]) * params.metallic,
                                params.f0[2] + (albedo_col[2] - params.f0[2]) * params.metallic,
                            ],
                            metallic: params.metallic,
                            shininess: params.shininess,
                            double_sided: params.double_sided,
                        };
                        let color = shade_fragment(
                            n,
                            wp,
                            cam_p,
                            vray,
                            &local_params,
                            sun_dir_f,
                            cfg.sky_top,
                            cfg.sky_horizon,
                            cfg.sun_color,
                        );
                        let out = encode_pixel(color, cfg.exposure);
                        let base = idx * 3;
                        rgb[base] = out[0];
                        rgb[base + 1] = out[1];
                        rgb[base + 2] = out[2];
                    }
                }
            }
            b0 += db0_dx;
            b1 += db1_dx;
            b2 += db2_dx;
        }
        b0_row += db0_dy;
        b1_row += db1_dy;
        b2_row += db2_dy;
    }
}

pub fn render_scene_frame(
    scene: &Scene,
    cam_pos: Vec3,
    look_at: Vec3,
    vfov_deg: f64,
    cfg: &RenderConfig,
) -> Framebuffer {
    let width = cfg.width.max(0);
    let height = cfg.height.max(0);
    let mut rgb = vec![0u8; width * height * 3];
    let mut zbuf = vec![f32::INFINITY; width * height];

    if width == 0 || height == 0 {
        return Framebuffer {
            width,
            height,
            rgb,
        };
    }

    // Camera basis (right-handed Y-up, camera looks down -Z in camera space).
    let fwd = look_at.sub(cam_pos).normalize();
    let world_up = Vec3::Y;
    let mut right = fwd.cross(world_up);
    if right.len_sq() < 1e-12 {
        right = Vec3::X;
    }
    let right = right.normalize();
    let up = right.cross(fwd).normalize();

    let vfov = if vfov_deg.is_finite() && vfov_deg > 0.0 {
        vfov_deg.clamp(1.0, 179.0)
    } else {
        60.0
    };
    let tan_half_y = (vfov.to_radians() * 0.5).tan() as f32;
    let aspect = width as f32 / height as f32;
    let tan_half_x = tan_half_y * aspect;

    let sun_dir = normalize3(cfg.sun_dir.normalize().to_f32_array());
    let sky_top = cfg.sky_top;
    let sky_horizon = cfg.sky_horizon;
    let sun_color = cfg.sun_color;

    // Fill sky backdrop: elevation gradient + subtle sun glow.
    let cam_fwd = fwd.to_f32_array();
    let cam_right = right.to_f32_array();
    let cam_up = up.to_f32_array();
    let inv_w = 1.0 / width as f32;
    let inv_h = 1.0 / height as f32;
    for y in 0..height {
        let ndc_y = 1.0 - 2.0 * ((y as f32 + 0.5) * inv_h);
        for x in 0..width {
            let ndc_x = 2.0 * ((x as f32 + 0.5) * inv_w) - 1.0;
            let dir = normalize3([
                cam_fwd[0]
                    + cam_right[0] * ndc_x * tan_half_x
                    + cam_up[0] * ndc_y * tan_half_y,
                cam_fwd[1]
                    + cam_right[1] * ndc_x * tan_half_x
                    + cam_up[1] * ndc_y * tan_half_y,
                cam_fwd[2]
                    + cam_right[2] * ndc_x * tan_half_x
                    + cam_up[2] * ndc_y * tan_half_y,
            ]);
            let elev = dir[1].max(0.0);
            let t = elev.sqrt();
            let mut col = [
                sky_horizon[0] + (sky_top[0] - sky_horizon[0]) * t,
                sky_horizon[1] + (sky_top[1] - sky_horizon[1]) * t,
                sky_horizon[2] + (sky_top[2] - sky_horizon[2]) * t,
            ];
            let cosang = (dir[0] * sun_dir[0] + dir[1] * sun_dir[1] + dir[2] * sun_dir[2]).max(0.0);
            if cosang > 0.0 {
                let glow = cosang.powf(256.0) * 1.4 + cosang.powf(16.0) * 0.12;
                col[0] += sun_color[0] * glow;
                col[1] += sun_color[1] * glow;
                col[2] += sun_color[2] * glow;
            }
            let out = encode_pixel(col, cfg.exposure);
            let base = (y * width + x) * 3;
            rgb[base] = out[0];
            rgb[base + 1] = out[1];
            rgb[base + 2] = out[2];
        }
    }

    let cam_f_arr = [cam_pos.x, cam_pos.y, cam_pos.z];

    for part in &scene.parts {
        let mat = &part.material;
        let base = mat.base_color;
        let metallic = mat.metallic.clamp(0.0, 1.0);
        let roughness = mat.roughness.clamp(0.04, 1.0);
        let rough4 = roughness * roughness * roughness * roughness;
        let shininess = ((2.0 / rough4.max(1e-4)) - 2.0).clamp(1.0, 512.0);
        let f0_base = [0.04, 0.04, 0.04];
        let params = ShadeParams {
            albedo: [base[0], base[1], base[2]],
            diffuse: [
                base[0] * (1.0 - metallic),
                base[1] * (1.0 - metallic),
                base[2] * (1.0 - metallic),
            ],
            f0: f0_base,
            metallic,
            shininess,
            double_sided: mat.double_sided,
        };

        let mesh = &part.mesh;
        let nverts = mesh.positions.len();
        for tri in mesh.triangles.iter() {
            let ia = tri[0] as usize;
            let ib = tri[1] as usize;
            let ic = tri[2] as usize;
            if ia >= nverts || ib >= nverts || ic >= nverts {
                continue;
            }
            let pa = mesh.positions[ia];
            let pb = mesh.positions[ib];
            let pc = mesh.positions[ic];

            let na = mesh
                .normals
                .get(ia)
                .copied()
                .unwrap_or(Vec3::Y)
                .to_f32_array();
            let nb = mesh.normals.get(ib).copied().unwrap_or(Vec3::Y).to_f32_array();
            let nc = mesh.normals.get(ic).copied().unwrap_or(Vec3::Y).to_f32_array();

            let ca = mesh.colors.get(ia).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let cb = mesh.colors.get(ib).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let cc = mesh.colors.get(ic).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]);

            let to_cam = |p: Vec3| -> (f32, f32, f32) {
                let d = p.sub(cam_pos);
                let x = d.dot(right) as f32;
                let y = d.dot(up) as f32;
                let z = -(d.dot(fwd)) as f32;
                (x, y, z)
            };
            let (ax, ay, az) = to_cam(pa);
            let (bx, by, bz) = to_cam(pb);
            let (cx, cy, cz) = to_cam(pc);

            // Near/far reject: all behind near or beyond far.
            if az > -NEAR && bz > -NEAR && cz > -NEAR {
                continue;
            }
            if az < -FAR && bz < -FAR && cz < -FAR {
                continue;
            }

            // Backface culling in camera space (camera at origin).
            let e1 = [bx - ax, by - ay, bz - az];
            let e2 = [cx - ax, cy - ay, cz - az];
            let fnrm = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let facing = fnrm[0] * ax + fnrm[1] * ay + fnrm[2] * az;
            if facing >= 0.0 && !mat.double_sided {
                continue;
            }

            let va = ClipVert {
                px: ax,
                py: ay,
                pz: az,
                wx: pa.x as f32,
                wy: pa.y as f32,
                wz: pa.z as f32,
                nx: na[0],
                ny: na[1],
                nz: na[2],
                r: ca[0],
                g: ca[1],
                b: ca[2],
            };
            let vb = ClipVert {
                px: bx,
                py: by,
                pz: bz,
                wx: pb.x as f32,
                wy: pb.y as f32,
                wz: pb.z as f32,
                nx: nb[0],
                ny: nb[1],
                nz: nb[2],
                r: cb[0],
                g: cb[1],
                b: cb[2],
            };
            let vc = ClipVert {
                px: cx,
                py: cy,
                pz: cz,
                wx: pc.x as f32,
                wy: pc.y as f32,
                wz: pc.z as f32,
                nx: nc[0],
                ny: nc[1],
                nz: nc[2],
                r: cc[0],
                g: cc[1],
                b: cc[2],
            };

            // Clip against z_cam <= -NEAR using fixed stack storage.
            let input = [va, vb, vc];
            let mut out = [va; 8];
            let mut out_count = 0usize;
            for i in 0..3 {
                let cur = input[i];
                let next = input[(i + 1) % 3];
                let cur_in = cur.pz <= -NEAR;
                let nxt_in = next.pz <= -NEAR;
                if cur_in && nxt_in {
                    out[out_count] = next;
                    out_count += 1;
                } else if cur_in && !nxt_in {
                    let denom = next.pz - cur.pz;
                    if denom.abs() > 1e-12 {
                        let t = (-NEAR - cur.pz) / denom;
                        out[out_count] = cur.lerp(next, t.clamp(0.0, 1.0));
                        out_count += 1;
                    }
                } else if !cur_in && nxt_in {
                    let denom = next.pz - cur.pz;
                    if denom.abs() > 1e-12 {
                        let t = (-NEAR - cur.pz) / denom;
                        out[out_count] = cur.lerp(next, t.clamp(0.0, 1.0));
                        out_count += 1;
                    }
                    out[out_count] = next;
                    out_count += 1;
                }
            }
            if out_count < 3 {
                continue;
            }

            // Project clipped vertices.
            let w_f = width as f32;
            let h_f = height as f32;
            let mut pv = [ProjVert {
                x: 0.0,
                y: 0.0,
                invw: 0.0,
                wx: 0.0,
                wy: 0.0,
                wz: 0.0,
                nx: 0.0,
                ny: 0.0,
                nz: 0.0,
                r: 0.0,
                g: 0.0,
                b: 0.0,
            }; 8];
            let scale_x = 1.0 / tan_half_x;
            let scale_y = 1.0 / tan_half_y;
            for i in 0..out_count {
                let cv = out[i];
                let w = (-cv.pz).max(1e-6);
                let ndc_x = cv.px * scale_x / w;
                let ndc_y = cv.py * scale_y / w;
                let sx = (ndc_x * 0.5 + 0.5) * w_f;
                let sy = (0.5 - ndc_y * 0.5) * h_f;
                pv[i] = ProjVert {
                    x: sx,
                    y: sy,
                    invw: 1.0 / w,
                    wx: cv.wx,
                    wy: cv.wy,
                    wz: cv.wz,
                    nx: cv.nx,
                    ny: cv.ny,
                    nz: cv.nz,
                    r: cv.r,
                    g: cv.g,
                    b: cv.b,
                };
            }

            for i in 1..(out_count - 1) {
                rasterize_triangle(
                    [pv[0], pv[i], pv[i + 1]],
                    &params,
                    width,
                    height,
                    &mut rgb,
                    &mut zbuf,
                    cfg,
                    cam_f_arr,
                    sun_dir,
                );
            }
        }
    }

    Framebuffer {
        width,
        height,
        rgb,
    }
}

pub fn write_ppm(fb: &Framebuffer, path: &std::path::Path) -> std::io::Result<()> {
    use std::io::Write;
    let file = std::fs::File::create(path)?;
    let mut writer = std::io::BufWriter::new(file);
    write!(writer, "P6\n{} {}\n255\n", fb.width, fb.height)?;
    let expected = fb.width * fb.height * 3;
    let data = if fb.rgb.len() >= expected {
        &fb.rgb[..expected]
    } else {
        &fb.rgb[..]
    };
    writer.write_all(data)?;
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use plinth_core::{primitives, Material, Mesh, PartRole, Scene};

    fn default_cfg(width: usize, height: usize) -> RenderConfig {
        RenderConfig {
            width,
            height,
            sun_dir: Vec3::new(0.4, 0.8, 0.5),
            sky_top: [0.18, 0.32, 0.62],
            sky_horizon: [0.56, 0.64, 0.76],
            sun_color: [1.0, 0.95, 0.86],
            exposure: 1.0,
        }
    }

    fn quad_z(z: f64, half: f64, mat_id: u32) -> Mesh {
        let mut m = Mesh::new();
        let p = [
            Vec3::new(-half, -half, z),
            Vec3::new(half, -half, z),
            Vec3::new(half, half, z),
            Vec3::new(-half, half, z),
        ];
        let base = m.vertex_count() as u32;
        for v in p {
            m.push_vertex(v, Vec3::Z, [1.0, 1.0, 1.0, 1.0]);
        }
        m.push_triangle(base, base + 1, base + 2, mat_id);
        m.push_triangle(base, base + 2, base + 3, mat_id);
        m
    }

    #[test]
    fn renders_non_empty_box_with_shading() {
        let mut scene = Scene::new();
        scene.add_part(
            "box",
            PartRole::Solid,
            primitives::box_grounded(1.0, 1.0, 1.0, 0),
            Material::matte("box_mat", 0xCC8844, 0.5),
        );
        let cfg = default_cfg(96, 64);
        let fb = render_scene_frame(
            &scene,
            Vec3::new(1.6, 1.3, 2.6),
            Vec3::new(0.0, 0.5, 0.0),
            50.0,
            &cfg,
        );
        assert_eq!(fb.width, 96);
        assert_eq!(fb.height, 64);
        assert_eq!(fb.rgb.len(), 96 * 64 * 3);

        // Verify the image is non-trivial: multiple colors, not all black.
        let mut min_lum = 255u32;
        let mut max_lum = 0u32;
        let mut unique = std::collections::BTreeSet::new();
        for chunk in fb.rgb.chunks_exact(3) {
            let lum = chunk[0] as u32 + chunk[1] as u32 + chunk[2] as u32;
            min_lum = min_lum.min(lum);
            max_lum = max_lum.max(lum);
            if unique.len() < 64 {
                unique.insert((chunk[0], chunk[1], chunk[2]));
            }
        }
        assert!(max_lum > 0, "rendered frame must not be fully black");
        assert!(max_lum > min_lum, "expected shading variation across frame");
        assert!(unique.len() > 4, "expected multiple distinct colors");
    }

    #[test]
    fn near_plane_clipping_prevents_panic() {
        let mut scene = Scene::new();
        // Huge box enclosing the camera; triangles cross the near plane.
        scene.add_part(
            "enclosing_box",
            PartRole::Solid,
            primitives::box_grounded(10.0, 10.0, 10.0, 0),
            Material::matte("walls", 0x8899AA, 0.7),
        );
        let mut shifted = scene.parts.pop().unwrap();
        shifted.mesh.translate(Vec3::new(0.0, -5.0, -5.0));
        scene.parts.push(shifted);

        let cfg = default_cfg(64, 48);
        let fb = render_scene_frame(
            &scene,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            70.0,
            &cfg,
        );
        assert_eq!(fb.rgb.len(), 64 * 48 * 3);

        // Also test geometry straddling near plane from a normal viewpoint.
        let mut scene2 = Scene::new();
        scene2.add_part(
            "near_wall",
            PartRole::Wall,
            quad_z(-0.2, 2.0, 0),
            Material::matte("wall_mat", 0x996633, 0.6),
        );
        let fb2 = render_scene_frame(
            &scene2,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            60.0,
            &cfg,
        );
        assert_eq!(fb2.rgb.len(), 64 * 48 * 3);
    }

    #[test]
    fn zbuffer_occludes_far_surface() {
        let mut scene = Scene::new();
        scene.add_part(
            "far_blue",
            PartRole::Solid,
            quad_z(-5.0, 3.0, 0),
            Material::matte("blue", 0x0000FF, 0.8),
        );
        scene.add_part(
            "near_red",
            PartRole::Solid,
            quad_z(-2.0, 0.5, 0),
            Material::matte("red", 0xFF0000, 0.8),
        );
        let cfg = RenderConfig {
            width: 64,
            height: 64,
            sun_dir: Vec3::new(0.2, 0.5, 1.0),
            sky_top: [0.10, 0.10, 0.10],
            sky_horizon: [0.15, 0.15, 0.15],
            sun_color: [1.0, 1.0, 1.0],
            exposure: 1.0,
        };
        let fb = render_scene_frame(
            &scene,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            60.0,
            &cfg,
        );
        let idx = (32 * 64 + 32) * 3;
        let r = fb.rgb[idx];
        let b = fb.rgb[idx + 2];
        assert!(r > b, "near red quad should occlude far blue quad: r={r} b={b}");
        assert!(r > 40, "near surface should be visibly shaded red: r={r}");

        // Corner pixel should show the far blue quad (red quad only covers center).
        let corner = (5 * 64 + 5) * 3;
        let cr = fb.rgb[corner];
        let cb = fb.rgb[corner + 2];
        assert!(cb > cr, "far blue quad should be visible outside near quad: r={cr} b={cb}");
    }
}
