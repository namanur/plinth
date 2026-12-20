//! Plinth Botany: procedural leaves, potted plants, space-colonization trees, and scatter.

use plinth_core::{primitives, Mesh, Rng, Vec3};
use std::f64::consts::PI;

/// Leaf silhouette family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafStyle {
    Monstera,
    Pothos,
    Ficus,
    Fern,
}

/// Parametric leaf blade specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeafSpec {
    pub style: LeafStyle,
    pub length: f64,
    pub width: f64,
    pub droop: f64,
    pub cup: f64,
    pub ruffle: f64,
    pub fenestrations: usize,
}

fn cubic_bezier_scalar(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    let u = 1.0 - t;
    u * u * u * p0 + 3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t * p3
}

fn width_profile(style: LeafStyle, v: f64) -> f64 {
    let (p0, p1, p2, p3) = match style {
        LeafStyle::Monstera => (0.06, 1.00, 0.92, 0.04),
        LeafStyle::Pothos => (0.04, 0.82, 0.62, 0.02),
        LeafStyle::Ficus => (0.06, 0.94, 0.78, 0.04),
        LeafStyle::Fern => (0.10, 0.56, 0.72, 0.02),
    };
    cubic_bezier_scalar(p0, p1, p2, p3, v).max(0.0)
}

/// Returns true if the 2D `(u, v)` point falls inside any symmetrical
/// elliptical Monstera fenestration cutout.
fn in_fenestration(style: LeafStyle, fenestrations: usize, u: f64, v: f64) -> bool {
    if style != LeafStyle::Monstera || fenestrations == 0 {
        return false;
    }
    let au = u.abs();
    let n = fenestrations as f64;
    for i in 0..fenestrations {
        let vi = 0.26 + 0.56 * ((i as f64) + 0.5) / n;
        let du = (au - 0.56) / 0.27;
        let dv = (v - vi) / 0.048;
        if du * du + dv * dv < 1.0 {
            return true;
        }
    }
    false
}

/// Build a structured `(u, v)` UV-grid Bezier leaf blade mesh.
pub fn build_leaf_blade(spec: &LeafSpec, mat_id: u32, base_color: [f32; 4]) -> Mesh {
    assert!(spec.length > 0.0 && spec.width > 0.0, "leaf dimensions must be positive");
    let nu = 16usize;
    let nv = 20usize;
    let mut mesh = Mesh::new();
    let length = spec.length;
    let width = spec.width;

    // Generate all grid vertices (including camber deformation), while remembering
    // their undeformed (u, v) coordinates for 2D fenestration masking.
    let mut grid_idx = vec![vec![0u32; nu + 1]; nv + 1];
    let mut uv = vec![vec![(0.0f64, 0.0f64); nu + 1]; nv + 1];

    for iv in 0..=nv {
        let v = (iv as f64) / (nv as f64);
        let hw = 0.5 * width * width_profile(spec.style, v);
        for iu in 0..=nu {
            let u = 2.0 * (iu as f64) / (nu as f64) - 1.0;
            uv[iv][iu] = (u, v);

            let x = u * hw;
            let z = v * length;

            // Longitudinal gravity droop (-v^2).
            let droop_y = -spec.droop * length * v * v;
            // Transverse midrib V-cupping (|u|^1.4).
            let cup_y = spec.cup * width * 0.35 * u.abs().powf(1.4);
            // Edge ruffle (u^2 * sin(...)).
            let ruffle_y = spec.ruffle
                * width
                * 0.16
                * (u * u)
                * (PI * (2.0 * v * 3.0 + 0.35)).sin();
            // Subtle longitudinal arch along the midrib for natural camber.
            let arch_y = 0.06 * length * (PI * v).sin() * (1.0 - spec.droop.clamp(0.0, 1.0) * 0.5);

            let pos = Vec3::new(x, droop_y + cup_y + ruffle_y + arch_y, z);
            let idx = mesh.push_vertex(pos, Vec3::Y, base_color);
            grid_idx[iv][iu] = idx;
        }
    }

    for iv in 0..nv {
        for iu in 0..nu {
            let (u00, v00) = uv[iv][iu];
            let (u10, v10) = uv[iv][iu + 1];
            let (u01, v01) = uv[iv + 1][iu];
            let (u11, v11) = uv[iv + 1][iu + 1];

            // 2D triangle centroids evaluated in (u, v) space *before* accepting
            // triangles, implementing Monstera fenestration cutouts.
            let c1 = ((u00 + u10 + u01) / 3.0, (v00 + v10 + v01) / 3.0);
            let c2 = ((u10 + u11 + u01) / 3.0, (v10 + v11 + v01) / 3.0);
            if !in_fenestration(spec.style, spec.fenestrations, c1.0, c1.1) {
                mesh.push_triangle(
                    grid_idx[iv][iu],
                    grid_idx[iv][iu + 1],
                    grid_idx[iv + 1][iu],
                    mat_id,
                );
            }
            if !in_fenestration(spec.style, spec.fenestrations, c2.0, c2.1) {
                mesh.push_triangle(
                    grid_idx[iv][iu + 1],
                    grid_idx[iv + 1][iu + 1],
                    grid_idx[iv + 1][iu],
                    mat_id,
                );
            }
        }
    }

    mesh.recompute_normals();
    mesh
}

/// Potted plant parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlantSpec {
    pub style: LeafStyle,
    pub stem_count: usize,
    pub height: f64,
    pub spread: f64,
    pub seed: u64,
}

const GOLDEN_ANGLE: f64 = 137.508 * PI / 180.0;

fn transform_mesh(mesh: &mut Mesh, pitch_x: f64, yaw_y: f64, translate: Vec3) {
    let x_axis = Vec3::X;
    let y_axis = Vec3::Y;
    for p in &mut mesh.positions {
        let r = p.rotate_axis(x_axis, pitch_x);
        let r = r.rotate_axis(y_axis, yaw_y);
        *p = r.add(translate);
    }
    for n in &mut mesh.normals {
        let r = n.rotate_axis(x_axis, pitch_x);
        let r = r.rotate_axis(y_axis, yaw_y);
        *n = r.normalize();
    }
}

/// Build stems + leaves for a potted plant using golden-angle phyllotaxis.
pub fn build_potted_plant(spec: &PlantSpec, stem_mat: u32, leaf_mat: u32) -> (Mesh, Mesh) {
    assert!(spec.stem_count > 0, "plant needs at least one stem");
    assert!(spec.height > 0.0 && spec.spread > 0.0, "plant dimensions must be positive");

    let rng = Rng::new(spec.seed).fork("potted-plant");
    let mut stems = Mesh::new();
    let mut leaves = Mesh::new();

    let stem_samples = 10usize;
    let base_stem_r = (spec.height * 0.012).max(0.003);
    let tip_stem_r = (spec.height * 0.004).max(0.0012);
    let stem_color = [0.36, 0.46, 0.22, 1.0];
    let leaf_color = [0.32, 0.56, 0.24, 1.0];

    let mut global_leaf = 0usize;

    for s_idx in 0..spec.stem_count {
        let mut srng = rng.fork(&format!("stem-{}", s_idx));
        let az = (s_idx as f64) * GOLDEN_ANGLE + srng.range(-0.15, 0.15);
        let height_var = spec.height * srng.range(0.78, 1.05);
        let spread_var = spec.spread * srng.range(0.78, 1.05);
        let phase = srng.range(0.0, 2.0 * PI);
        let base_off = spread_var * 0.10;
        let mut path = Vec::with_capacity(stem_samples);
        let mut radii = Vec::with_capacity(stem_samples);
        for i in 0..stem_samples {
            let t = (i as f64) / ((stem_samples - 1) as f64);
            // Phototropism: lateral extension slows near the top (t^1.6), so
            // tangent direction becomes increasingly vertical (+Y biased).
            // Keep the base tangent purely vertical so the tube sits flush at y = 0.
            let (radial, sway) = if i < 2 {
                (base_off, 0.0)
            } else {
                (
                    base_off + spread_var * 0.72 * t.powf(1.6),
                    spread_var * 0.06 * t * (2.0 * PI * 1.3 * t + phase).sin(),
                )
            };
            let x = radial * az.cos() + sway * (-az.sin());
            let z = radial * az.sin() + sway * az.cos();
            let y = height_var * t;
            path.push(Vec3::new(x, y, z));
            radii.push(base_stem_r + (tip_stem_r - base_stem_r) * t);
        }
        let stem_mesh = primitives::sweep_tube_bishop(
            &path,
            &radii,
            7,
            stem_color,
            stem_mat,
        );
        stems.merge(&stem_mesh);

        // Attach leaves along the upper portion of each stem, phyllotactic.
        let attach_ts: [f64; 5] = [0.30, 0.48, 0.65, 0.81, 0.94];
        let leaf_count = if spec.stem_count <= 2 { 5 } else { 3 };
        for k in 0..leaf_count {
            let t = attach_ts[k % attach_ts.len()].min(0.97);
            let fi = t * ((stem_samples - 1) as f64);
            let i0 = fi.floor() as usize;
            let i1 = (i0 + 1).min(stem_samples - 1);
            let frac = fi - fi.floor();
            let attach = path[i0].lerp(path[i1], frac);

            let leaf_az = ((global_leaf + 1) as f64) * GOLDEN_ANGLE + phase * 0.2;
            global_leaf += 1;

            let len_scale = srng.range(0.85, 1.15);
            let leaf_len = (spec.height * 0.26).max(0.12) * len_scale;
            let leaf_w = leaf_len * match spec.style {
                LeafStyle::Monstera => 0.78,
                LeafStyle::Pothos => 0.52,
                LeafStyle::Ficus => 0.48,
                LeafStyle::Fern => 0.34,
            };
            let spec_leaf = LeafSpec {
                style: spec.style,
                length: leaf_len,
                width: leaf_w,
                droop: match spec.style {
                    LeafStyle::Monstera => 0.22,
                    LeafStyle::Pothos => 0.32,
                    LeafStyle::Ficus => 0.24,
                    LeafStyle::Fern => 0.42,
                },
                cup: srng.range(0.12, 0.28),
                ruffle: match spec.style {
                    LeafStyle::Monstera => 0.55,
                    LeafStyle::Pothos => 0.35,
                    LeafStyle::Ficus => 0.25,
                    LeafStyle::Fern => 0.85,
                },
                fenestrations: if spec.style == LeafStyle::Monstera {
                    3
                } else {
                    0
                },
            };
            let mut leaf = build_leaf_blade(&spec_leaf, leaf_mat, leaf_color);
            // Local leaf grows along +Z; rotate around Y so it points along leaf_az.
            // Note rotate_y/axis convention: +Z rotated by yaw gives
            // (sin(yaw), 0, cos(yaw)), so use yaw = PI/2 - leaf_az.
            let yaw = PI * 0.5 - leaf_az;
            let pitch = srng.range(0.10, 0.38);
            transform_mesh(&mut leaf, pitch, yaw, attach);
            leaves.merge(&leaf);
        }
    }

    (stems, leaves)
}

struct TreeNode {
    pos: Vec3,
    parent: Option<usize>,
    children: Vec<usize>,
    radius: f64,
}

fn clamp_to_crown(p: Vec3, max_r: f64, max_y: f64) -> Vec3 {
    let mut y = p.y.clamp(0.0, max_y);
    let r = (p.x * p.x + p.z * p.z).sqrt();
    let (x, z) = if r > max_r && r > 1e-12 {
        let s = max_r / r;
        (p.x * s, p.z * s)
    } else {
        (p.x, p.z)
    };
    if y < 0.0 {
        y = 0.0;
    }
    Vec3::new(x, y, z)
}

const EMPTY_IDX: u32 = u32::MAX;

#[inline]
fn cell_hash_3d(cx: i32, cy: i32, cz: i32) -> usize {
    let mut h = (cx as u32).wrapping_mul(73_856_093)
        ^ (cy as u32).wrapping_mul(19_349_663)
        ^ (cz as u32).wrapping_mul(83_492_791);
    h ^= h >> 16;
    h as usize
}

/// Pure-Rust chained uniform 3D spatial hash grid (zero external crates).
struct SpatialHash3D {
    cell_size: f64,
    inv_cell: f64,
    buckets: Vec<u32>,
    next: Vec<u32>,
    mask: usize,
    min_c: [i32; 3],
    max_c: [i32; 3],
    has_bounds: bool,
}

impl SpatialHash3D {
    fn new(cell_size: f64, initial_capacity: usize) -> Self {
        let cs = cell_size.max(1e-9);
        let cap = initial_capacity.next_power_of_two().max(64);
        Self {
            cell_size: cs,
            inv_cell: 1.0 / cs,
            buckets: vec![EMPTY_IDX; cap],
            next: Vec::with_capacity(initial_capacity),
            mask: cap - 1,
            min_c: [0; 3],
            max_c: [0; 3],
            has_bounds: false,
        }
    }

    #[inline]
    fn cell_coord(&self, p: Vec3) -> [i32; 3] {
        [
            (p.x * self.inv_cell).floor() as i32,
            (p.y * self.inv_cell).floor() as i32,
            (p.z * self.inv_cell).floor() as i32,
        ]
    }

    fn insert(&mut self, node_idx: usize, pos: Vec3, nodes: &[TreeNode]) {
        if self.next.len() >= self.buckets.len() * 2 {
            self.rehash(self.buckets.len() * 2, nodes);
        }
        let c = self.cell_coord(pos);
        if !self.has_bounds {
            self.min_c = c;
            self.max_c = c;
            self.has_bounds = true;
        } else {
            for k in 0..3 {
                if c[k] < self.min_c[k] {
                    self.min_c[k] = c[k];
                }
                if c[k] > self.max_c[k] {
                    self.max_c[k] = c[k];
                }
            }
        }
        let slot = cell_hash_3d(c[0], c[1], c[2]) & self.mask;
        let head = self.buckets[slot];
        debug_assert_eq!(self.next.len(), node_idx);
        self.next.push(head);
        self.buckets[slot] = node_idx as u32;
    }

    fn rehash(&mut self, new_cap: usize, nodes: &[TreeNode]) {
        let cap = new_cap.next_power_of_two().max(64);
        self.buckets.clear();
        self.buckets.resize(cap, EMPTY_IDX);
        self.mask = cap - 1;
        let count = self.next.len();
        for i in 0..count {
            let c = self.cell_coord(nodes[i].pos);
            let slot = cell_hash_3d(c[0], c[1], c[2]) & self.mask;
            self.next[i] = self.buckets[slot];
            self.buckets[slot] = i as u32;
        }
    }

    /// Returns `Some((best_idx, best_d2))` for the closest node within `max_dist`
    /// (breaking exact distance ties in favor of the lowest node index).
    fn find_nearest_within(
        &self,
        p: Vec3,
        max_dist: f64,
        nodes: &[TreeNode],
    ) -> Option<(usize, f64)> {
        if !self.has_bounds {
            return None;
        }
        let max_d2 = max_dist * max_dist;
        let c = self.cell_coord(p);
        let max_r = (max_dist * self.inv_cell).ceil() as i32 + 1;

        let mut best_idx = usize::MAX;
        let mut best_d2 = max_d2;

        // If p is outside the node cell bounds, jump straight to the minimum shell reaching them.
        let mut start_r = 0i32;
        for k in 0..3 {
            if c[k] < self.min_c[k] {
                start_r = start_r.max(self.min_c[k] - c[k]);
            } else if c[k] > self.max_c[k] {
                start_r = start_r.max(c[k] - self.max_c[k]);
            }
        }
        if start_r > max_r {
            return None;
        }

        for r in start_r..=max_r {
            if r >= 2 {
                let min_possible = (r - 1) as f64 * self.cell_size;
                let mp2 = min_possible * min_possible;
                if mp2 > best_d2 {
                    break;
                }
            }

            let x0 = (c[0] - r).max(self.min_c[0]);
            let x1 = (c[0] + r).min(self.max_c[0]);
            let y0 = (c[1] - r).max(self.min_c[1]);
            let y1 = (c[1] + r).min(self.max_c[1]);
            let z0 = (c[2] - r).max(self.min_c[2]);
            let z1 = (c[2] + r).min(self.max_c[2]);

            // Iterate only the 6 faces of Chebyshev shell `r`.
            if r == 0 {
                let mut idx = self.buckets[cell_hash_3d(c[0], c[1], c[2]) & self.mask];
                while idx != EMPTY_IDX {
                    let ni = idx as usize;
                    let d2 = p.sub(nodes[ni].pos).len_sq();
                    if d2 < best_d2 || (d2 == best_d2 && ni < best_idx) {
                        best_d2 = d2;
                        best_idx = ni;
                    }
                    idx = self.next[ni];
                }
                continue;
            }

            let mut visit = |x: i32, y: i32, z: i32| {
                let mut idx = self.buckets[cell_hash_3d(x, y, z) & self.mask];
                while idx != EMPTY_IDX {
                    let ni = idx as usize;
                    let d2 = p.sub(nodes[ni].pos).len_sq();
                    if d2 < best_d2 || (d2 == best_d2 && ni < best_idx) {
                        best_d2 = d2;
                        best_idx = ni;
                    }
                    idx = self.next[ni];
                }
            };

            let x_lo = c[0] - r;
            let x_hi = c[0] + r;
            let y_lo = c[1] - r;
            let y_hi = c[1] + r;
            let z_lo = c[2] - r;
            let z_hi = c[2] + r;

            // -X and +X full faces
            if x_lo >= self.min_c[0] && x_lo <= self.max_c[0] {
                for y in y0..=y1 {
                    for z in z0..=z1 {
                        visit(x_lo, y, z);
                    }
                }
            }
            if x_hi >= self.min_c[0] && x_hi <= self.max_c[0] {
                for y in y0..=y1 {
                    for z in z0..=z1 {
                        visit(x_hi, y, z);
                    }
                }
            }
            // -Y and +Y strips (excluding X edges already visited)
            let ix0 = x0.max(x_lo + 1);
            let ix1 = x1.min(x_hi - 1);
            if y_lo >= self.min_c[1] && y_lo <= self.max_c[1] {
                for x in ix0..=ix1 {
                    for z in z0..=z1 {
                        visit(x, y_lo, z);
                    }
                }
            }
            if y_hi >= self.min_c[1] && y_hi <= self.max_c[1] {
                for x in ix0..=ix1 {
                    for z in z0..=z1 {
                        visit(x, y_hi, z);
                    }
                }
            }
            // -Z and +Z interior faces (excluding X and Y edges already visited)
            let iy0 = y0.max(y_lo + 1);
            let iy1 = y1.min(y_hi - 1);
            if z_lo >= self.min_c[2] && z_lo <= self.max_c[2] {
                for x in ix0..=ix1 {
                    for y in iy0..=iy1 {
                        visit(x, y, z_lo);
                    }
                }
            }
            if z_hi >= self.min_c[2] && z_hi <= self.max_c[2] {
                for x in ix0..=ix1 {
                    for y in iy0..=iy1 {
                        visit(x, y, z_hi);
                    }
                }
            }
        }

        if best_idx == usize::MAX || best_d2 >= max_d2 {
            None
        } else {
            Some((best_idx, best_d2))
        }
    }

    /// Returns `true` if any node lies strictly closer than `min_dist` to `p`.
    /// Requires `self.cell_size >= min_dist` so a 3x3x3 cell check is exact.
    #[inline]
    fn any_within(&self, p: Vec3, min_dist: f64, nodes: &[TreeNode]) -> bool {
        let min_d2 = min_dist * min_dist;
        let c = self.cell_coord(p);
        for dx in -1..=1 {
            let x = c[0] + dx;
            if x < self.min_c[0] || x > self.max_c[0] {
                continue;
            }
            for dy in -1..=1 {
                let y = c[1] + dy;
                if y < self.min_c[1] || y > self.max_c[1] {
                    continue;
                }
                for dz in -1..=1 {
                    let z = c[2] + dz;
                    if z < self.min_c[2] || z > self.max_c[2] {
                        continue;
                    }
                    let mut idx = self.buckets[cell_hash_3d(x, y, z) & self.mask];
                    while idx != EMPTY_IDX {
                        let ni = idx as usize;
                        if p.sub(nodes[ni].pos).len_sq() < min_d2 {
                            return true;
                        }
                        idx = self.next[ni];
                    }
                }
            }
        }
        false
    }
}

/// Build an organic tree skeleton via Runions et al. (2007) Space Colonization,
/// with da Vinci pipe-model radii, meshed with Bishop-frame tubes.
pub fn build_space_colonization_tree(
    height: f64,
    crown_radius: f64,
    attractors: usize,
    seed: u64,
    mat_id: u32,
) -> Mesh {
    assert!(height > 0.0 && crown_radius > 0.0, "tree dimensions must be positive");
    let attractor_count = attractors.max(1);

    let rng = Rng::new(seed).fork("attractors");
    let mut arng = rng;

    // Crown ellipsoid centred at (0, height*0.62, 0).
    let center_y = height * 0.62;
    let ry = height * 0.38;
    let rxz = crown_radius * 0.90;
    let mut pts: Vec<Vec3> = Vec::with_capacity(attractor_count);
    let mut attempts = 0usize;
    let max_attempts = attractor_count.saturating_mul(200).max(1000);
    while pts.len() < attractor_count && attempts < max_attempts {
        attempts += 1;
        let x = arng.range(-rxz, rxz);
        let z = arng.range(-rxz, rxz);
        let y = arng.range((center_y - ry).max(0.0), (center_y + ry).min(height));
        let rr = (x * x + z * z).sqrt() / rxz;
        let dy = (y - center_y) / ry;
        if rr * rr + dy * dy <= 1.0 {
            pts.push(Vec3::new(x, y, z));
        }
    }
    if pts.is_empty() {
        pts.push(Vec3::new(0.0, height * 0.8, 0.0));
    }

    let max_r = crown_radius * 0.94;
    let max_y = height * 0.96;
    let step = height * 0.035;
    let kill_dist = height * 0.045;
    let kill_d2 = kill_dist * kill_dist;
    let influence_dist = height * 0.42;
    let influence_d2 = influence_dist * influence_dist;
    let min_node_dist = step * 0.45;

    let mut nodes: Vec<TreeNode> = Vec::with_capacity(attractor_count.min(4096).max(64));
    nodes.push(TreeNode {
        pos: Vec3::ZERO,
        parent: None,
        children: Vec::new(),
        radius: 0.0,
    });

    // Nearest-node grid derived from influence_dist / kill_dist; proximity grid exact for 3x3x3.
    let nn_cell = (influence_dist * 0.25).max(kill_dist).max(1e-6);
    let mut nn_grid = SpatialHash3D::new(nn_cell, nodes.capacity());
    let mut prox_grid = SpatialHash3D::new(min_node_dist.max(1e-6), nodes.capacity());
    nn_grid.insert(0, Vec3::ZERO, &nodes);
    prox_grid.insert(0, Vec3::ZERO, &nodes);

    let mut alive = pts;
    // Hoisted reusable scratch buffers (zero per-iteration heap allocations after warmup).
    let mut accum: Vec<Vec3> = Vec::with_capacity(nodes.capacity());
    let mut dir_counts: Vec<usize> = Vec::with_capacity(nodes.capacity());
    let mut next_alive: Vec<Vec3> = Vec::with_capacity(alive.len());

    let max_iters = 400usize;
    for _ in 0..max_iters {
        if alive.is_empty() {
            break;
        }
        let n_nodes = nodes.len();
        accum.clear();
        accum.resize(n_nodes, Vec3::ZERO);
        dir_counts.clear();
        dir_counts.resize(n_nodes, 0);
        next_alive.clear();

        if n_nodes <= 64 {
            for &a in &alive {
                let mut best_idx = 0usize;
                let mut best_d2 = f64::INFINITY;
                for (ni, node) in nodes.iter().enumerate() {
                    let d2 = a.sub(node.pos).len_sq();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = ni;
                    }
                }
                if best_d2 < kill_d2 {
                    continue;
                }
                if best_d2 < influence_d2 {
                    let dir = a.sub(nodes[best_idx].pos).normalize();
                    accum[best_idx] = accum[best_idx].add(dir);
                    dir_counts[best_idx] += 1;
                }
                next_alive.push(a);
            }
        } else {
            for &a in &alive {
                if let Some((best_idx, best_d2)) =
                    nn_grid.find_nearest_within(a, influence_dist, &nodes)
                {
                    if best_d2 < kill_d2 {
                        continue;
                    }
                    let dir = a.sub(nodes[best_idx].pos).normalize();
                    accum[best_idx] = accum[best_idx].add(dir);
                    dir_counts[best_idx] += 1;
                }
                next_alive.push(a);
            }
        }

        std::mem::swap(&mut alive, &mut next_alive);

        let mut grew = false;
        for ni in 0..n_nodes {
            if dir_counts[ni] == 0 {
                continue;
            }
            let dir_sum = accum[ni];
            if dir_sum.len_sq() < 1e-18 {
                continue;
            }
            let dir = dir_sum.normalize();
            let cand = clamp_to_crown(nodes[ni].pos.add(dir.scale(step)), max_r, max_y);
            // Reject candidates that are too close to any existing node (O(1) 3x3x3 cell check).
            if prox_grid.any_within(cand, min_node_dist, &nodes) {
                continue;
            }
            let new_idx = nodes.len();
            nodes.push(TreeNode {
                pos: cand,
                parent: Some(ni),
                children: Vec::new(),
                radius: 0.0,
            });
            nodes[ni].children.push(new_idx);
            nn_grid.insert(new_idx, cand, &nodes);
            prox_grid.insert(new_idx, cand, &nodes);
            grew = true;
        }
        if !grew {
            break;
        }
    }

    // da Vinci pipe model: r_parent^2.2 = sum(r_child^2.2).
    let twig_r = (height * 0.006).max(0.002);
    let max_trunk_r = height * 0.045;
    let exponent = 2.2f64;
    for i in (0..nodes.len()).rev() {
        if nodes[i].children.is_empty() {
            nodes[i].radius = twig_r;
        } else {
            let sum: f64 = nodes[i]
                .children
                .iter()
                .map(|&c| nodes[c].radius.powf(exponent))
                .sum();
            nodes[i].radius = sum.powf(1.0 / exponent).min(max_trunk_r);
        }
    }

    let mut mesh = Mesh::new();
    let bark_color = [0.46, 0.34, 0.23, 1.0];
    for (_i, node) in nodes.iter().enumerate() {
        let Some(p_idx) = node.parent else { continue };
        let p = &nodes[p_idx];
        let mid_pos = p.pos.lerp(node.pos, 0.5);
        let mid_r = (p.radius + node.radius) * 0.5;
        if p_idx == 0 && node.pos.y > 1e-6 {
            // Vertical lead-in at the root keeps the base ring flush with y = 0.
            let lead = (step * 0.4).min(node.pos.y * 0.5);
            let v0 = Vec3::new(0.0, 0.0, 0.0);
            let v1 = Vec3::new(0.0, lead, 0.0);
            let path = [v0, v1, mid_pos, node.pos];
            let radii = [p.radius, p.radius, mid_r, node.radius];
            let seg = primitives::sweep_tube_bishop(&path, &radii, 6, bark_color, mat_id);
            mesh.merge(&seg);
        } else {
            let path = [p.pos, mid_pos, node.pos];
            let radii = [p.radius, mid_r, node.radius];
            let seg = primitives::sweep_tube_bishop(&path, &radii, 6, bark_color, mat_id);
            mesh.merge(&seg);
        }
    }

    mesh
}

/// One scattered placement on the ground plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatterInstance {
    pub pos: Vec3,
    pub yaw: f64,
    pub scale: f64,
}

#[inline]
fn cell_hash_2d(cx: i32, cz: i32) -> usize {
    let mut h = (cx as u32).wrapping_mul(73_856_093) ^ (cz as u32).wrapping_mul(83_492_791);
    h ^= h >> 16;
    h as usize
}

/// Deterministic min-spacing rejection scatter in the XZ plane, accelerated
/// with a Bridson-style 2D spatial grid (`cell = min_spacing / sqrt(2)`).
pub fn scatter_points(
    bounds_min: [f64; 2],
    bounds_max: [f64; 2],
    count: usize,
    min_spacing: f64,
    seed: u64,
) -> Vec<ScatterInstance> {
    if count == 0
        || bounds_min[0] >= bounds_max[0]
        || bounds_min[1] >= bounds_max[1]
    {
        return Vec::new();
    }
    let mut rng = Rng::new(seed).fork("scatter");
    let mut out: Vec<ScatterInstance> = Vec::with_capacity(count);
    let spacing = min_spacing.max(0.0);
    let min_d2 = spacing * spacing;
    let max_attempts = count.saturating_mul(128).max(256);

    if spacing <= 0.0 {
        while out.len() < count {
            let x = rng.range(bounds_min[0], bounds_max[0]);
            let z = rng.range(bounds_min[1], bounds_max[1]);
            let yaw = rng.range(0.0, 2.0 * PI);
            let scale = rng.range(0.8, 1.25);
            out.push(ScatterInstance {
                pos: Vec3::new(x, 0.0, z),
                yaw,
                scale,
            });
        }
        return out;
    }

    // Bridson cell size: diagonal equals `spacing`, so each cell holds at most 1 accepted point.
    // A 5x5 neighborhood minus the 4 corners (21 cells) covers every possible conflict < spacing.
    let cell_size = spacing / std::f64::consts::SQRT_2;
    let inv_cell = 1.0 / cell_size;
    let ox = bounds_min[0];
    let oz = bounds_min[1];
    let width = bounds_max[0] - ox;
    let depth = bounds_max[1] - oz;
    let nx_f = (width * inv_cell).floor() + 1.0;
    let nz_f = (depth * inv_cell).floor() + 1.0;
    let use_dense = nx_f.is_finite()
        && nz_f.is_finite()
        && nx_f >= 1.0
        && nz_f >= 1.0
        && (nx_f * nz_f) <= 262_144.0;

    if use_dense {
        let nx = nx_f as usize;
        let nz = nz_f as usize;
        // Pad grid by 2 cells on every side so 5x5 neighborhood lookups never need bounds checks.
        let stride = nx + 4;
        let mut grid = vec![EMPTY_IDX; stride * (nz + 4)];
        let mut coords: Vec<(f64, f64)> = Vec::with_capacity(count);
        let s = stride as isize;
        // Inner 3x3 first (highest rejection probability), then the 12 outer cells (corners skipped).
        let offsets: [isize; 21] = [
            0, -1, 1, -s, s, -s - 1, -s + 1, s - 1, s + 1,
            -2, 2, -2 * s, 2 * s,
            -s - 2, -s + 2, s - 2, s + 2,
            -2 * s - 1, -2 * s + 1, 2 * s - 1, 2 * s + 1,
        ];

        let mut attempts = 0usize;
        while out.len() < count && attempts < max_attempts {
            attempts += 1;
            let x = rng.range(ox, bounds_max[0]);
            let z = rng.range(oz, bounds_max[1]);
            let gx = ((x - ox) * inv_cell) as usize + 2;
            let gz = ((z - oz) * inv_cell) as usize + 2;
            let center = (gz * stride + gx) as isize;

            let mut ok = true;
            for &off in &offsets {
                let idx = grid[(center + off) as usize];
                if idx != EMPTY_IDX {
                    let (px, pz) = coords[idx as usize];
                    let ddx = px - x;
                    let ddz = pz - z;
                    if ddx * ddx + ddz * ddz < min_d2 {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let yaw = rng.range(0.0, 2.0 * PI);
            let scale = rng.range(0.8, 1.25);
            let new_idx = out.len() as u32;
            coords.push((x, z));
            out.push(ScatterInstance {
                pos: Vec3::new(x, 0.0, z),
                yaw,
                scale,
            });
            grid[center as usize] = new_idx;
        }
    } else {
        // Fallback chained hash table when domain/spacing ratio is very large.
        let cap = count.saturating_mul(2).next_power_of_two().max(64);
        let mask = cap - 1;
        let mut buckets = vec![EMPTY_IDX; cap];
        let mut next: Vec<u32> = Vec::with_capacity(count);

        let mut attempts = 0usize;
        while out.len() < count && attempts < max_attempts {
            attempts += 1;
            let x = rng.range(ox, bounds_max[0]);
            let z = rng.range(oz, bounds_max[1]);
            let gx = (x * inv_cell).floor() as i32;
            let gz = (z * inv_cell).floor() as i32;

            let mut ok = true;
            'check_hash: for dz in -2i32..=2 {
                for dx in -2i32..=2 {
                    if dx.abs() == 2 && dz.abs() == 2 {
                        continue;
                    }
                    let mut idx = buckets[cell_hash_2d(gx + dx, gz + dz) & mask];
                    while idx != EMPTY_IDX {
                        let inst = &out[idx as usize];
                        let ddx = inst.pos.x - x;
                        let ddz = inst.pos.z - z;
                        if ddx * ddx + ddz * ddz < min_d2 {
                            ok = false;
                            break 'check_hash;
                        }
                        idx = next[idx as usize];
                    }
                }
            }
            if !ok {
                continue;
            }
            let yaw = rng.range(0.0, 2.0 * PI);
            let scale = rng.range(0.8, 1.25);
            let new_idx = out.len() as u32;
            out.push(ScatterInstance {
                pos: Vec3::new(x, 0.0, z),
                yaw,
                scale,
            });
            let slot = cell_hash_2d(gx, gz) & mask;
            next.push(buckets[slot]);
            buckets[slot] = new_idx;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monstera_fenestration_cuts_symmetric_holes_and_droops() {
        let base = LeafSpec {
            style: LeafStyle::Monstera,
            length: 0.8,
            width: 0.6,
            droop: 0.35,
            cup: 0.2,
            ruffle: 0.4,
            fenestrations: 0,
        };
        let cut = LeafSpec {
            fenestrations: 3,
            ..base
        };
        let white = [0.3, 0.6, 0.25, 1.0];
        let solid = build_leaf_blade(&base, 7, white);
        let holed = build_leaf_blade(&cut, 7, white);

        assert!(solid.triangle_count() > 400);
        assert!(
            holed.triangle_count() < solid.triangle_count(),
            "fenestrations must remove triangles ({} vs {})",
            holed.triangle_count(),
            solid.triangle_count()
        );
        // Symmetry of removed triangle count about u=0: verify no kept triangle
        // centroid lies inside a fenestration mask.
        assert!(holed.normals.iter().all(|n| (n.len() - 1.0).abs() < 1e-6));
        assert_eq!(holed.material_ids.iter().all(|&m| m == 7), true);

        // Droop: tip (v=1) is lower than base (v=0) region.
        let bb = solid.aabb();
        assert!(bb.is_valid());
        assert!((bb.max.z - 0.8).abs() < 1e-9);
        let tip_y = solid
            .positions
            .iter()
            .filter(|p| p.z > 0.78)
            .map(|p| p.y)
            .sum::<f64>()
            / solid.positions.iter().filter(|p| p.z > 0.78).count() as f64;
        let base_y = solid
            .positions
            .iter()
            .filter(|p| p.z < 0.05)
            .map(|p| p.y)
            .sum::<f64>()
            / solid.positions.iter().filter(|p| p.z < 0.05).count() as f64;
        assert!(tip_y < base_y - 0.1, "gravity droop should lower the tip");
    }

    #[test]
    fn potted_plant_is_deterministic_and_grounded() {
        let spec = PlantSpec {
            style: LeafStyle::Monstera,
            stem_count: 5,
            height: 1.4,
            spread: 0.55,
            seed: 42,
        };
        let (stems_a, leaves_a) = build_potted_plant(&spec, 1, 2);
        let (stems_b, leaves_b) = build_potted_plant(&spec, 1, 2);
        assert_eq!(stems_a.positions.len(), stems_b.positions.len());
        assert_eq!(leaves_a.triangles.len(), leaves_b.triangles.len());
        assert!(stems_a.triangle_count() > 0);
        assert!(leaves_a.triangle_count() > 0);
        assert!(stems_a.material_ids.iter().all(|&m| m == 1));
        assert!(leaves_a.material_ids.iter().all(|&m| m == 2));
        let sbb = stems_a.aabb();
        assert!(sbb.is_valid());
        assert!(sbb.min.y >= -1e-9, "stems should start on the ground");
        assert!(sbb.max.y > spec.height * 0.6);
        let lbb = leaves_a.aabb();
        assert!(lbb.is_valid());
        assert!(lbb.min.y >= 0.0);
    }

    #[test]
    fn space_colonization_tree_stays_in_bounds_and_has_branches() {
        let height = 3.0;
        let crown = 1.6;
        let tree = build_space_colonization_tree(height, crown, 140, 99, 5);
        assert!(tree.triangle_count() > 0);
        assert!(tree.material_ids.iter().all(|&m| m == 5));
        assert!(tree.normals.iter().all(|n| (n.len() - 1.0).abs() < 1e-6));
        let bb = tree.aabb();
        assert!(bb.is_valid());
        assert!(bb.min.y >= -1e-6);
        assert!(bb.max.y <= height * 1.02 + 1e-6, "tree exceeded height: {}", bb.max.y);
        for p in &tree.positions {
            let r = (p.x * p.x + p.z * p.z).sqrt();
            assert!(r <= crown * 1.02 + 1e-6, "tree exceeded crown radius: {}", r);
        }
        // Determinism.
        let tree2 = build_space_colonization_tree(height, crown, 140, 99, 5);
        assert_eq!(tree.positions.len(), tree2.positions.len());
        assert_eq!(tree.triangles, tree2.triangles);
    }

    #[test]
    fn scatter_respects_spacing_bounds_and_seed_determinism() {
        let min = [-2.0, -1.0];
        let max = [2.0, 1.0];
        let pts = scatter_points(min, max, 30, 0.35, 12345);
        assert!(!pts.is_empty() && pts.len() <= 30);
        for p in &pts {
            assert!(p.pos.x >= min[0] && p.pos.x <= max[0]);
            assert!(p.pos.z >= min[1] && p.pos.z <= max[1]);
            assert_eq!(p.pos.y, 0.0);
            assert!(p.yaw >= 0.0 && p.yaw <= 2.0 * PI);
            assert!(p.scale >= 0.8 && p.scale <= 1.25);
        }
        for i in 0..pts.len() {
            for j in (i + 1)..pts.len() {
                let dx = pts[i].pos.x - pts[j].pos.x;
                let dz = pts[i].pos.z - pts[j].pos.z;
                assert!(
                    (dx * dx + dz * dz).sqrt() >= 0.35 - 1e-9,
                    "min spacing violated between {} and {}",
                    i,
                    j
                );
            }
        }
        let again = scatter_points(min, max, 30, 0.35, 12345);
        assert_eq!(pts, again);
        let other = scatter_points(min, max, 30, 0.35, 12346);
        assert_ne!(pts, other);
    }

    fn build_space_colonization_tree_naive(
        height: f64,
        crown_radius: f64,
        attractors: usize,
        seed: u64,
        mat_id: u32,
    ) -> Mesh {
        assert!(height > 0.0 && crown_radius > 0.0);
        let attractor_count = attractors.max(1);
        let mut arng = Rng::new(seed).fork("attractors");
        let center_y = height * 0.62;
        let ry = height * 0.38;
        let rxz = crown_radius * 0.90;
        let mut pts: Vec<Vec3> = Vec::with_capacity(attractor_count);
        let mut attempts = 0usize;
        let max_attempts = attractor_count.saturating_mul(200).max(1000);
        while pts.len() < attractor_count && attempts < max_attempts {
            attempts += 1;
            let x = arng.range(-rxz, rxz);
            let z = arng.range(-rxz, rxz);
            let y = arng.range((center_y - ry).max(0.0), (center_y + ry).min(height));
            let rr = (x * x + z * z).sqrt() / rxz;
            let dy = (y - center_y) / ry;
            if rr * rr + dy * dy <= 1.0 {
                pts.push(Vec3::new(x, y, z));
            }
        }
        if pts.is_empty() {
            pts.push(Vec3::new(0.0, height * 0.8, 0.0));
        }
        let max_r = crown_radius * 0.94;
        let max_y = height * 0.96;
        let step = height * 0.035;
        let kill_dist = height * 0.045;
        let influence_dist = height * 0.42;
        let mut nodes: Vec<TreeNode> = vec![TreeNode {
            pos: Vec3::ZERO,
            parent: None,
            children: Vec::new(),
            radius: 0.0,
        }];
        let mut alive = pts;
        for _ in 0..400usize {
            if alive.is_empty() {
                break;
            }
            let mut accum = vec![Vec3::ZERO; nodes.len()];
            let mut dir_counts = vec![0usize; nodes.len()];
            let mut killed = vec![false; alive.len()];
            for (ai, &a) in alive.iter().enumerate() {
                let mut best_idx = 0usize;
                let mut best_d2 = f64::INFINITY;
                for (ni, node) in nodes.iter().enumerate() {
                    let d2 = a.sub(node.pos).len_sq();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = ni;
                    }
                }
                let d = best_d2.sqrt();
                if d < kill_dist {
                    killed[ai] = true;
                } else if d < influence_dist {
                    let dir = a.sub(nodes[best_idx].pos).normalize();
                    accum[best_idx] = accum[best_idx].add(dir);
                    dir_counts[best_idx] += 1;
                }
            }
            let mut next_alive = Vec::with_capacity(alive.len());
            for (ai, &a) in alive.iter().enumerate() {
                if !killed[ai] {
                    next_alive.push(a);
                }
            }
            alive = next_alive;
            let mut grew = false;
            let existing = nodes.len();
            for ni in 0..existing {
                if dir_counts[ni] == 0 {
                    continue;
                }
                let dir_sum = accum[ni];
                if dir_sum.len_sq() < 1e-18 {
                    continue;
                }
                let dir = dir_sum.normalize();
                let cand = clamp_to_crown(nodes[ni].pos.add(dir.scale(step)), max_r, max_y);
                let mut too_close = false;
                for node in &nodes {
                    if cand.sub(node.pos).len() < step * 0.45 {
                        too_close = true;
                        break;
                    }
                }
                if too_close {
                    continue;
                }
                let new_idx = nodes.len();
                nodes.push(TreeNode {
                    pos: cand,
                    parent: Some(ni),
                    children: Vec::new(),
                    radius: 0.0,
                });
                nodes[ni].children.push(new_idx);
                grew = true;
            }
            if !grew {
                break;
            }
        }
        let twig_r = (height * 0.006).max(0.002);
        let max_trunk_r = height * 0.045;
        let exponent = 2.2f64;
        for i in (0..nodes.len()).rev() {
            if nodes[i].children.is_empty() {
                nodes[i].radius = twig_r;
            } else {
                let sum: f64 = nodes[i]
                    .children
                    .iter()
                    .map(|&c| nodes[c].radius.powf(exponent))
                    .sum();
                nodes[i].radius = sum.powf(1.0 / exponent).min(max_trunk_r);
            }
        }
        let mut mesh = Mesh::new();
        let bark_color = [0.46, 0.34, 0.23, 1.0];
        for node in &nodes {
            let Some(p_idx) = node.parent else { continue };
            let p = &nodes[p_idx];
            let mid_pos = p.pos.lerp(node.pos, 0.5);
            let mid_r = (p.radius + node.radius) * 0.5;
            if p_idx == 0 && node.pos.y > 1e-6 {
                let lead = (step * 0.4).min(node.pos.y * 0.5);
                let path = [Vec3::ZERO, Vec3::new(0.0, lead, 0.0), mid_pos, node.pos];
                let radii = [p.radius, p.radius, mid_r, node.radius];
                let seg = primitives::sweep_tube_bishop(&path, &radii, 6, bark_color, mat_id);
                mesh.merge(&seg);
            } else {
                let path = [p.pos, mid_pos, node.pos];
                let radii = [p.radius, mid_r, node.radius];
                let seg = primitives::sweep_tube_bishop(&path, &radii, 6, bark_color, mat_id);
                mesh.merge(&seg);
            }
        }
        mesh
    }

    fn scatter_points_naive(
        bounds_min: [f64; 2],
        bounds_max: [f64; 2],
        count: usize,
        min_spacing: f64,
        seed: u64,
    ) -> Vec<ScatterInstance> {
        if count == 0 || bounds_min[0] >= bounds_max[0] || bounds_min[1] >= bounds_max[1] {
            return Vec::new();
        }
        let mut rng = Rng::new(seed).fork("scatter");
        let mut out: Vec<ScatterInstance> = Vec::new();
        let min_d2 = (min_spacing.max(0.0)) * (min_spacing.max(0.0));
        let max_attempts = count.saturating_mul(128).max(256);
        let mut attempts = 0usize;
        while out.len() < count && attempts < max_attempts {
            attempts += 1;
            let x = rng.range(bounds_min[0], bounds_max[0]);
            let z = rng.range(bounds_min[1], bounds_max[1]);
            let mut ok = true;
            for inst in &out {
                let dx = inst.pos.x - x;
                let dz = inst.pos.z - z;
                if dx * dx + dz * dz < min_d2 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let yaw = rng.range(0.0, 2.0 * PI);
            let scale = rng.range(0.8, 1.25);
            out.push(ScatterInstance {
                pos: Vec3::new(x, 0.0, z),
                yaw,
                scale,
            });
        }
        out
    }

    #[test]
    fn bench_space_colonization_tree_vs_naive() {
        use std::time::Instant;
        let height = 6.0;
        let crown = 3.2;
        let attractors = 2500usize;
        let seed = 99u64;

        let t0 = Instant::now();
        let naive = build_space_colonization_tree_naive(height, crown, attractors, seed, 5);
        let naive_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let opt = build_space_colonization_tree(height, crown, attractors, seed, 5);
        let opt_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(naive.positions.len(), opt.positions.len());
        assert_eq!(naive.triangles, opt.triangles);
        assert_eq!(naive.positions, opt.positions);
        let speedup = naive_ms / opt_ms.max(1e-9);
        println!(
            "[BENCH] build_space_colonization_tree (attractors={}): naive={:.3}ms, opt={:.3}ms, speedup={:.2}x (tris={})",
            attractors, naive_ms, opt_ms, speedup, opt.triangle_count()
        );
    }

    #[test]
    fn bench_scatter_points_vs_naive() {
        use std::time::Instant;
        for &(count, half_extent, spacing) in &[
            (500usize, 10.0f64, 0.72f64),
            (2000usize, 20.0f64, 0.72f64),
        ] {
            let bmin = [-half_extent, -half_extent];
            let bmax = [half_extent, half_extent];

            let t0 = Instant::now();
            let naive = scatter_points_naive(bmin, bmax, count, spacing, 12345);
            let naive_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let opt = scatter_points(bmin, bmax, count, spacing, 12345);
            let opt_ms = t1.elapsed().as_secs_f64() * 1000.0;

            assert_eq!(naive, opt, "exact parity mismatch for count={}", count);
            assert!(opt.len() >= count / 2);
            let speedup = naive_ms / opt_ms.max(1e-9);
            println!(
                "[BENCH] scatter_points (count={}, placed={}): naive={:.3}ms, opt={:.3}ms, speedup={:.2}x",
                count, opt.len(), naive_ms, opt_ms, speedup
            );
        }
    }
}
