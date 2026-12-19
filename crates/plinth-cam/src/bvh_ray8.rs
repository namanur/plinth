//! 11D: Cache-Aligned 32-Byte LBVH + 8-Wide AVX2 Ray Packets.
//!
//! Pure Rust, edition 2021, `std` only, zero external crates.
//! Designed for `crates/plinth-cam/src/bvh_ray8.rs`.

#![allow(dead_code)]

/// Maximum number of triangles stored in a single BVH leaf node.
pub const LEAF_CAP: usize = 4;

/// Cache-aligned 32-byte linear BVH node.
///
/// - Internal node (`tri_count == 0`): children are stored contiguously at
///   `nodes[left_or_first]` and `nodes[left_or_first + 1]`.
/// - Leaf node (`tri_count > 0`): references triangles
///   `tris[left_or_first .. left_or_first + tri_count]`.
#[repr(C, align(32))]
#[derive(Debug, Copy, Clone)]
pub struct BvhNode32 {
    pub aabb_min: [f32; 3],
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

const _: () = assert!(core::mem::size_of::<BvhNode32>() == 32);

/// Precomputed triangle data for Möller–Trumbore ray-triangle intersection.
#[repr(C, align(32))]
#[derive(Debug, Copy, Clone)]
pub struct TriSoa {
    pub v0: [f32; 3],
    pub e1: [f32; 3],
    pub e2: [f32; 3],
    pub part_id: u32,
}

impl TriSoa {
    /// Constructs a `TriSoa` from three world-space vertices and a `part_id`.
    #[inline]
    pub fn from_vertices(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3], part_id: u32) -> Self {
        Self {
            v0,
            e1: [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]],
            e2: [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]],
            part_id,
        }
    }

    #[inline]
    fn aabb(&self) -> ([f32; 3], [f32; 3]) {
        let v1 = [
            self.v0[0] + self.e1[0],
            self.v0[1] + self.e1[1],
            self.v0[2] + self.e1[2],
        ];
        let v2 = [
            self.v0[0] + self.e2[0],
            self.v0[1] + self.e2[1],
            self.v0[2] + self.e2[2],
        ];
        let mn = [
            self.v0[0].min(v1[0]).min(v2[0]),
            self.v0[1].min(v1[1]).min(v2[1]),
            self.v0[2].min(v1[2]).min(v2[2]),
        ];
        let mx = [
            self.v0[0].max(v1[0]).max(v2[0]),
            self.v0[1].max(v1[1]).max(v2[1]),
            self.v0[2].max(v1[2]).max(v2[2]),
        ];
        (mn, mx)
    }

    #[inline]
    fn centroid(&self) -> [f32; 3] {
        let (mn, mx) = self.aabb();
        [
            0.5 * (mn[0] + mx[0]),
            0.5 * (mn[1] + mx[1]),
            0.5 * (mn[2] + mx[2]),
        ]
    }
}

/// Structure-of-Arrays 8-wide ray packet aligned for AVX2 loads.
#[repr(C, align(32))]
#[derive(Debug, Copy, Clone)]
pub struct RayPacket8 {
    pub ox: [f32; 8],
    pub oy: [f32; 8],
    pub oz: [f32; 8],
    pub dx: [f32; 8],
    pub dy: [f32; 8],
    pub dz: [f32; 8],
    pub t_max: [f32; 8],
}

impl Default for RayPacket8 {
    fn default() -> Self {
        Self {
            ox: [0.0; 8],
            oy: [0.0; 8],
            oz: [0.0; 8],
            dx: [0.0; 8],
            dy: [0.0; 8],
            dz: [1.0; 8],
            t_max: [0.0; 8],
        }
    }
}

/// Safe signed reciprocal avoiding `±inf` so `0.0 * inf` never leaks `NaN`.
#[inline(always)]
pub fn safe_inv_dir(d: f32) -> f32 {
    if d.abs() < 1e-30 {
        1e30_f32.copysign(d)
    } else {
        1.0 / d
    }
}

#[inline(always)]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn aabb_union(a: ([f32; 3], [f32; 3]), b: ([f32; 3], [f32; 3])) -> ([f32; 3], [f32; 3]) {
    (
        [a.0[0].min(b.0[0]), a.0[1].min(b.0[1]), a.0[2].min(b.0[2])],
        [a.1[0].max(b.1[0]), a.1[1].max(b.1[1]), a.1[2].max(b.1[2])],
    )
}

#[inline(always)]
fn aabb_surface_area(mn: [f32; 3], mx: [f32; 3]) -> f32 {
    let dx = (mx[0] - mn[0]).max(0.0);
    let dy = (mx[1] - mn[1]).max(0.0);
    let dz = (mx[2] - mn[2]).max(0.0);
    2.0 * (dx * dy + dy * dz + dz * dx)
}

const EMPTY_AABB: ([f32; 3], [f32; 3]) = (
    [f32::INFINITY, f32::INFINITY, f32::INFINITY],
    [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY],
);

const SAH_BINS: usize = 8;
const MT_EPS: f32 = 1e-7;
const RAY_T_MIN: f32 = 1e-5;

/// Linear BVH using 32-byte cache-aligned nodes with contiguous sibling pairs.
#[derive(Debug, Clone)]
pub struct Bvh32 {
    pub nodes: Vec<BvhNode32>,
    pub tris: Vec<TriSoa>,
}

struct BuildPrim {
    tri_idx: usize,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    centroid: [f32; 3],
}

impl Bvh32 {
    /// Builds a 32-byte linear BVH with `leaf_cap = 4` using binned SAH
    /// top-down splitting (with median fallback) and contiguous sibling pairs.
    pub fn build(tris_in: &[TriSoa]) -> Self {
        if tris_in.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris: Vec::new(),
            };
        }

        let mut prims: Vec<BuildPrim> = tris_in
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let (mn, mx) = t.aabb();
                let c = t.centroid();
                BuildPrim {
                    tri_idx: i,
                    aabb_min: mn,
                    aabb_max: mx,
                    centroid: c,
                }
            })
            .collect();

        let mut nodes = Vec::with_capacity(tris_in.len() * 2);
        // Root node always lives at index 0.
        nodes.push(BvhNode32 {
            aabb_min: [0.0; 3],
            left_or_first: 0,
            aabb_max: [0.0; 3],
            tri_count: 0,
        });

        let mut ordered_tris = Vec::with_capacity(tris_in.len());
        Self::build_recursive(&mut nodes, &mut prims, tris_in, &mut ordered_tris, 0);

        Self {
            nodes,
            tris: ordered_tris,
        }
    }

    fn build_recursive(
        nodes: &mut Vec<BvhNode32>,
        prims: &mut [BuildPrim],
        tris_in: &[TriSoa],
        ordered_tris: &mut Vec<TriSoa>,
        node_idx: usize,
    ) {
        let mut bounds = EMPTY_AABB;
        let mut cbounds = EMPTY_AABB;
        for p in prims.iter() {
            bounds = aabb_union(bounds, (p.aabb_min, p.aabb_max));
            cbounds = aabb_union(cbounds, (p.centroid, p.centroid));
        }

        let count = prims.len();
        if count <= LEAF_CAP {
            let first = ordered_tris.len() as u32;
            for p in prims.iter() {
                ordered_tris.push(tris_in[p.tri_idx]);
            }
            nodes[node_idx] = BvhNode32 {
                aabb_min: bounds.0,
                left_or_first: first,
                aabb_max: bounds.1,
                tri_count: count as u32,
            };
            return;
        }

        // Binned SAH split search over all 3 axes.
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;
        let mut found_split = false;

        for axis in 0..3 {
            let extent = cbounds.1[axis] - cbounds.0[axis];
            if extent <= 1e-7 {
                continue;
            }

            let mut bin_bounds = [EMPTY_AABB; SAH_BINS];
            let mut bin_counts = [0u32; SAH_BINS];
            let inv_extent = (SAH_BINS as f32) / extent;

            for p in prims.iter() {
                let mut b = ((p.centroid[axis] - cbounds.0[axis]) * inv_extent) as isize;
                if b < 0 {
                    b = 0;
                } else if b >= SAH_BINS as isize {
                    b = (SAH_BINS - 1) as isize;
                }
                let bi = b as usize;
                bin_counts[bi] += 1;
                bin_bounds[bi] = aabb_union(bin_bounds[bi], (p.aabb_min, p.aabb_max));
            }

            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_count = [0u32; SAH_BINS - 1];
            let mut acc_box = EMPTY_AABB;
            let mut acc_cnt = 0u32;
            for i in 0..(SAH_BINS - 1) {
                acc_cnt += bin_counts[i];
                if bin_counts[i] > 0 {
                    acc_box = aabb_union(acc_box, bin_bounds[i]);
                }
                left_count[i] = acc_cnt;
                left_area[i] = if acc_cnt > 0 {
                    aabb_surface_area(acc_box.0, acc_box.1)
                } else {
                    0.0
                };
            }

            acc_box = EMPTY_AABB;
            acc_cnt = 0;
            for i in (1..SAH_BINS).rev() {
                acc_cnt += bin_counts[i];
                if bin_counts[i] > 0 {
                    acc_box = aabb_union(acc_box, bin_bounds[i]);
                }
                let right_area = if acc_cnt > 0 {
                    aabb_surface_area(acc_box.0, acc_box.1)
                } else {
                    0.0
                };
                let lc = left_count[i - 1];
                if lc == 0 || acc_cnt == 0 {
                    continue;
                }
                let cost = (lc as f32) * left_area[i - 1] + (acc_cnt as f32) * right_area;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = cbounds.0[axis] + (i as f32) * (extent / (SAH_BINS as f32));
                    found_split = true;
                }
            }
        }

        let mut mid = 0usize;
        if found_split {
            let mut i = 0usize;
            let mut j = count;
            while i < j {
                if prims[i].centroid[best_axis] < best_split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    prims.swap(i, j);
                }
            }
            mid = i;
        }

        // Fallback to median split along longest centroid extent if SAH partition is degenerate.
        if mid == 0 || mid == count {
            let ext = [
                cbounds.1[0] - cbounds.0[0],
                cbounds.1[1] - cbounds.0[1],
                cbounds.1[2] - cbounds.0[2],
            ];
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            mid = count / 2;
            prims.select_nth_unstable_by(mid, |a, b| {
                a.centroid[axis]
                    .partial_cmp(&b.centroid[axis])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        // Allocate contiguous sibling pair (left, left + 1).
        let left_idx = nodes.len();
        nodes.push(BvhNode32 {
            aabb_min: [0.0; 3],
            left_or_first: 0,
            aabb_max: [0.0; 3],
            tri_count: 0,
        });
        nodes.push(BvhNode32 {
            aabb_min: [0.0; 3],
            left_or_first: 0,
            aabb_max: [0.0; 3],
            tri_count: 0,
        });

        nodes[node_idx] = BvhNode32 {
            aabb_min: bounds.0,
            left_or_first: left_idx as u32,
            aabb_max: bounds.1,
            tri_count: 0,
        };

        let (left_prims, right_prims) = prims.split_at_mut(mid);
        Self::build_recursive(nodes, left_prims, tris_in, ordered_tris, left_idx);
        Self::build_recursive(nodes, right_prims, tris_in, ordered_tris, left_idx + 1);
    }

    /// Single-ray any-hit traversal returning the occluder `part_id` if hit within `(1e-5, t_max)`.
    pub fn any_hit_single(&self, o: [f32; 3], d: [f32; 3], t_max: f32) -> Option<u32> {
        if self.nodes.is_empty() || t_max <= RAY_T_MIN {
            return None;
        }
        let inv_d = [safe_inv_dir(d[0]), safe_inv_dir(d[1]), safe_inv_dir(d[2])];
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !slab_hit_scalar(o, inv_d, t_max, node.aabb_min, node.aabb_max) {
                continue;
            }
            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for tri in &self.tris[first..end] {
                    if mt_hit_scalar(o, d, t_max, tri) {
                        return Some(tri.part_id);
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.left_or_first + 1;
                sp += 2;
            }
        }
        None
    }

    /// Scalar 8-ray packet any-hit test returning an 8-bit hit mask (bit `i` = ray `i` hit).
    pub fn any_hit_packet8_scalar(&self, packet: &RayPacket8) -> u8 {
        if self.nodes.is_empty() {
            return 0;
        }
        let mut inv_dx = [0.0f32; 8];
        let mut inv_dy = [0.0f32; 8];
        let mut inv_dz = [0.0f32; 8];
        let mut active_init = 0u8;
        for i in 0..8 {
            inv_dx[i] = safe_inv_dir(packet.dx[i]);
            inv_dy[i] = safe_inv_dir(packet.dy[i]);
            inv_dz[i] = safe_inv_dir(packet.dz[i]);
            if packet.t_max[i] > RAY_T_MIN {
                active_init |= 1u8 << i;
            }
        }
        if active_init == 0 {
            return 0;
        }

        let mut hit_mask = 0u8;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let mut node_mask = 0u8;
            let unhit = (!hit_mask) & active_init;
            if unhit == 0 {
                break;
            }

            for i in 0..8 {
                let bit = 1u8 << i;
                if (unhit & bit) == 0 {
                    continue;
                }
                let o = [packet.ox[i], packet.oy[i], packet.oz[i]];
                let inv_d = [inv_dx[i], inv_dy[i], inv_dz[i]];
                if slab_hit_scalar(o, inv_d, packet.t_max[i], node.aabb_min, node.aabb_max) {
                    node_mask |= bit;
                }
            }

            if node_mask == 0 {
                continue;
            }

            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for tri in &self.tris[first..end] {
                    let pending = node_mask & (!hit_mask);
                    if pending == 0 {
                        break;
                    }
                    for i in 0..8 {
                        let bit = 1u8 << i;
                        if (pending & bit) == 0 {
                            continue;
                        }
                        let o = [packet.ox[i], packet.oy[i], packet.oz[i]];
                        let d = [packet.dx[i], packet.dy[i], packet.dz[i]];
                        if mt_hit_scalar(o, d, packet.t_max[i], tri) {
                            hit_mask |= bit;
                        }
                    }
                }
                if (hit_mask & active_init) == active_init {
                    return hit_mask;
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.left_or_first + 1;
                sp += 2;
            }
        }

        hit_mask
    }

    /// 8-ray packet any-hit test with runtime AVX2 dispatch and scalar fallback.
    #[inline]
    pub fn any_hit_packet8(&self, packet: &RayPacket8) -> u8 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: `is_x86_feature_detected!("avx2")` verified CPU support.
                return unsafe { self.any_hit_packet8_avx2(packet) };
            }
        }
        self.any_hit_packet8_scalar(packet)
    }

    /// AVX2-accelerated 8-ray packet any-hit traversal.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports AVX2 (`is_x86_feature_detected!("avx2")`).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub unsafe fn any_hit_packet8_avx2(&self, packet: &RayPacket8) -> u8 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;

        if self.nodes.is_empty() {
            return 0;
        }

        let ox = _mm256_load_ps(packet.ox.as_ptr());
        let oy = _mm256_load_ps(packet.oy.as_ptr());
        let oz = _mm256_load_ps(packet.oz.as_ptr());
        let dx = _mm256_load_ps(packet.dx.as_ptr());
        let dy = _mm256_load_ps(packet.dy.as_ptr());
        let dz = _mm256_load_ps(packet.dz.as_ptr());
        let t_max = _mm256_load_ps(packet.t_max.as_ptr());

        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let tiny = _mm256_set1_ps(1e-30);
        let big = _mm256_set1_ps(1e30);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
        let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x8000_0000u32 as i32));
        let t_min = _mm256_set1_ps(RAY_T_MIN);
        let mt_eps = _mm256_set1_ps(MT_EPS);

        let safe_rcp = |d: __m256| -> __m256 {
            let abs_d = _mm256_and_ps(d, abs_mask);
            let is_tiny = _mm256_cmp_ps(abs_d, tiny, _CMP_LT_OQ);
            let sign_d = _mm256_and_ps(d, sign_mask);
            let fallback = _mm256_or_ps(big, sign_d);
            let inv = _mm256_div_ps(one, d);
            _mm256_blendv_ps(inv, fallback, is_tiny)
        };

        let inv_dx = safe_rcp(dx);
        let inv_dy = safe_rcp(dy);
        let inv_dz = safe_rcp(dz);

        let active_init = _mm256_movemask_ps(_mm256_cmp_ps(t_max, t_min, _CMP_GT_OQ)) as u8;
        if active_init == 0 {
            return 0;
        }

        let mut hit_mask = 0u8;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let unhit = (!hit_mask) & active_init;
            if unhit == 0 {
                break;
            }
            let node = self.nodes.get_unchecked(stack[sp] as usize);

            // Slab test using NaN-safe ordered comparison (_CMP_GE_OQ).
            let bmin_x = _mm256_set1_ps(node.aabb_min[0]);
            let bmax_x = _mm256_set1_ps(node.aabb_max[0]);
            let tx1 = _mm256_mul_ps(_mm256_sub_ps(bmin_x, ox), inv_dx);
            let tx2 = _mm256_mul_ps(_mm256_sub_ps(bmax_x, ox), inv_dx);
            let mut t_enter = _mm256_max_ps(zero, _mm256_min_ps(tx1, tx2));
            let mut t_exit = _mm256_min_ps(t_max, _mm256_max_ps(tx1, tx2));

            let bmin_y = _mm256_set1_ps(node.aabb_min[1]);
            let bmax_y = _mm256_set1_ps(node.aabb_max[1]);
            let ty1 = _mm256_mul_ps(_mm256_sub_ps(bmin_y, oy), inv_dy);
            let ty2 = _mm256_mul_ps(_mm256_sub_ps(bmax_y, oy), inv_dy);
            t_enter = _mm256_max_ps(t_enter, _mm256_min_ps(ty1, ty2));
            t_exit = _mm256_min_ps(t_exit, _mm256_max_ps(ty1, ty2));

            let bmin_z = _mm256_set1_ps(node.aabb_min[2]);
            let bmax_z = _mm256_set1_ps(node.aabb_max[2]);
            let tz1 = _mm256_mul_ps(_mm256_sub_ps(bmin_z, oz), inv_dz);
            let tz2 = _mm256_mul_ps(_mm256_sub_ps(bmax_z, oz), inv_dz);
            t_enter = _mm256_max_ps(t_enter, _mm256_min_ps(tz1, tz2));
            t_exit = _mm256_min_ps(t_exit, _mm256_max_ps(tz1, tz2));

            let slab_mask = _mm256_movemask_ps(_mm256_cmp_ps(t_exit, t_enter, _CMP_GE_OQ)) as u8;
            let node_mask = slab_mask & unhit;
            if node_mask == 0 {
                continue;
            }

            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for ti in first..end {
                    if (node_mask & (!hit_mask)) == 0 {
                        break;
                    }
                    let tri = self.tris.get_unchecked(ti);
                    let e1x = _mm256_set1_ps(tri.e1[0]);
                    let e1y = _mm256_set1_ps(tri.e1[1]);
                    let e1z = _mm256_set1_ps(tri.e1[2]);
                    let e2x = _mm256_set1_ps(tri.e2[0]);
                    let e2y = _mm256_set1_ps(tri.e2[1]);
                    let e2z = _mm256_set1_ps(tri.e2[2]);

                    // pvec = cross(d, e2)
                    let px = _mm256_sub_ps(_mm256_mul_ps(dy, e2z), _mm256_mul_ps(dz, e2y));
                    let py = _mm256_sub_ps(_mm256_mul_ps(dz, e2x), _mm256_mul_ps(dx, e2z));
                    let pz = _mm256_sub_ps(_mm256_mul_ps(dx, e2y), _mm256_mul_ps(dy, e2x));

                    // det = dot(e1, pvec)
                    let det = _mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(e1x, px), _mm256_mul_ps(e1y, py)),
                        _mm256_mul_ps(e1z, pz),
                    );
                    let valid_det = _mm256_cmp_ps(_mm256_and_ps(det, abs_mask), mt_eps, _CMP_GE_OQ);
                    let inv_det = _mm256_div_ps(one, det);

                    // tvec = o - v0
                    let tvx = _mm256_sub_ps(ox, _mm256_set1_ps(tri.v0[0]));
                    let tvy = _mm256_sub_ps(oy, _mm256_set1_ps(tri.v0[1]));
                    let tvz = _mm256_sub_ps(oz, _mm256_set1_ps(tri.v0[2]));

                    // u = dot(tvec, pvec) * inv_det
                    let u = _mm256_mul_ps(
                        _mm256_add_ps(
                            _mm256_add_ps(_mm256_mul_ps(tvx, px), _mm256_mul_ps(tvy, py)),
                            _mm256_mul_ps(tvz, pz),
                        ),
                        inv_det,
                    );

                    // qvec = cross(tvec, e1)
                    let qx = _mm256_sub_ps(_mm256_mul_ps(tvy, e1z), _mm256_mul_ps(tvz, e1y));
                    let qy = _mm256_sub_ps(_mm256_mul_ps(tvz, e1x), _mm256_mul_ps(tvx, e1z));
                    let qz = _mm256_sub_ps(_mm256_mul_ps(tvx, e1y), _mm256_mul_ps(tvy, e1x));

                    // v = dot(d, qvec) * inv_det
                    let v = _mm256_mul_ps(
                        _mm256_add_ps(
                            _mm256_add_ps(_mm256_mul_ps(dx, qx), _mm256_mul_ps(dy, qy)),
                            _mm256_mul_ps(dz, qz),
                        ),
                        inv_det,
                    );

                    // t = dot(e2, qvec) * inv_det
                    let t = _mm256_mul_ps(
                        _mm256_add_ps(
                            _mm256_add_ps(_mm256_mul_ps(e2x, qx), _mm256_mul_ps(e2y, qy)),
                            _mm256_mul_ps(e2z, qz),
                        ),
                        inv_det,
                    );

                    let m_u = _mm256_cmp_ps(u, zero, _CMP_GE_OQ);
                    let m_v = _mm256_cmp_ps(v, zero, _CMP_GE_OQ);
                    let m_uv = _mm256_cmp_ps(_mm256_add_ps(u, v), one, _CMP_LE_OQ);
                    let m_tmin = _mm256_cmp_ps(t, t_min, _CMP_GT_OQ);
                    let m_tmax = _mm256_cmp_ps(t, t_max, _CMP_LT_OQ);

                    let hit = _mm256_and_ps(
                        _mm256_and_ps(_mm256_and_ps(valid_det, m_u), _mm256_and_ps(m_v, m_uv)),
                        _mm256_and_ps(m_tmin, m_tmax),
                    );
                    let tri_mask = _mm256_movemask_ps(hit) as u8;
                    hit_mask |= tri_mask & node_mask;
                }
                if (hit_mask & active_init) == active_init {
                    return hit_mask;
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.left_or_first + 1;
                sp += 2;
            }
        }

        hit_mask
    }

    /// Batches anchor sightline checks 8-at-a-time into `RayPacket8`.
    ///
    /// Returns a `Vec<bool>` of the same length as `anchors`, where `true`
    /// means the sightline from `cam_pos` to `anchor` is **clear** (unoccluded)
    /// and `false` means it is occluded before reaching `dist - eps`.
    pub fn lint_anchor_sightlines_bvh(
        &self,
        cam_pos: [f32; 3],
        anchors: &[[f32; 3]],
        eps: f32,
    ) -> Vec<bool> {
        let mut results = Vec::with_capacity(anchors.len());
        let eps = eps.max(0.0);

        for chunk in anchors.chunks(8) {
            let mut pkt = RayPacket8 {
                ox: [cam_pos[0]; 8],
                oy: [cam_pos[1]; 8],
                oz: [cam_pos[2]; 8],
                dx: [0.0; 8],
                dy: [0.0; 8],
                dz: [1.0; 8],
                t_max: [0.0; 8],
            };

            for (lane, anchor) in chunk.iter().enumerate() {
                let vx = anchor[0] - cam_pos[0];
                let vy = anchor[1] - cam_pos[1];
                let vz = anchor[2] - cam_pos[2];
                let dist = (vx * vx + vy * vy + vz * vz).sqrt();
                if dist > eps {
                    let inv_dist = 1.0 / dist;
                    pkt.dx[lane] = vx * inv_dist;
                    pkt.dy[lane] = vy * inv_dist;
                    pkt.dz[lane] = vz * inv_dist;
                    pkt.t_max[lane] = (dist - eps).max(0.0);
                } else {
                    pkt.t_max[lane] = 0.0;
                }
            }

            let hit_mask = self.any_hit_packet8(&pkt);
            for lane in 0..chunk.len() {
                results.push((hit_mask & (1u8 << lane)) == 0);
            }
        }

        results
    }
}

#[inline(always)]
fn slab_hit_scalar(
    o: [f32; 3],
    inv_d: [f32; 3],
    t_max: f32,
    bmin: [f32; 3],
    bmax: [f32; 3],
) -> bool {
    let tx1 = (bmin[0] - o[0]) * inv_d[0];
    let tx2 = (bmax[0] - o[0]) * inv_d[0];
    let mut t_enter = tx1.min(tx2).max(0.0);
    let mut t_exit = tx1.max(tx2).min(t_max);

    let ty1 = (bmin[1] - o[1]) * inv_d[1];
    let ty2 = (bmax[1] - o[1]) * inv_d[1];
    t_enter = t_enter.max(ty1.min(ty2));
    t_exit = t_exit.min(ty1.max(ty2));

    let tz1 = (bmin[2] - o[2]) * inv_d[2];
    let tz2 = (bmax[2] - o[2]) * inv_d[2];
    t_enter = t_enter.max(tz1.min(tz2));
    t_exit = t_exit.min(tz1.max(tz2));

    t_exit >= t_enter
}

#[inline(always)]
fn mt_hit_scalar(o: [f32; 3], d: [f32; 3], t_max: f32, tri: &TriSoa) -> bool {
    let pvec = cross3(d, tri.e2);
    let det = dot3(tri.e1, pvec);
    if !(det.abs() >= MT_EPS) {
        return false;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(o, tri.v0);
    let u = dot3(tvec, pvec) * inv_det;
    let qvec = cross3(tvec, tri.e1);
    let v = dot3(d, qvec) * inv_det;
    let t = dot3(tri.e2, qvec) * inv_det;
    u >= 0.0 && v >= 0.0 && (u + v) <= 1.0 && t > RAY_T_MIN && t < t_max
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            // xorshift64*
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        }
        fn next_f32(&mut self) -> f32 {
            (self.next_u32() as f32) / (u32::MAX as f32)
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next_f32()
        }
    }

    fn make_scene_tris(count: usize, seed: u64) -> Vec<TriSoa> {
        let mut rng = Rng(seed);
        let mut tris = Vec::with_capacity(count);
        for i in 0..count {
            let cx = rng.range(-25.0, 25.0);
            let cy = rng.range(-25.0, 25.0);
            let cz = rng.range(-25.0, 25.0);
            let s = rng.range(0.3, 1.8);
            let v0 = [cx, cy, cz];
            let v1 = [cx + s, cy + rng.range(-0.5, 0.5), cz + rng.range(-0.4, 0.4)];
            let v2 = [cx + rng.range(-0.4, 0.4), cy + s, cz + rng.range(-0.4, 0.4)];
            tris.push(TriSoa::from_vertices(v0, v1, v2, i as u32));
        }
        tris
    }

    fn brute_force_any_hit(tris: &[TriSoa], o: [f32; 3], d: [f32; 3], t_max: f32) -> bool {
        if t_max <= RAY_T_MIN {
            return false;
        }
        tris.iter().any(|tri| mt_hit_scalar(o, d, t_max, tri))
    }

    #[test]
    fn node_size_and_safe_reciprocal() {
        assert_eq!(core::mem::size_of::<BvhNode32>(), 32);
        assert_eq!(core::mem::align_of::<BvhNode32>(), 32);
        assert!(safe_inv_dir(0.0).is_finite());
        assert_eq!(safe_inv_dir(0.0), 1e30);
        assert_eq!(safe_inv_dir(-0.0), -1e30);
        assert!(!safe_inv_dir(1e-35).is_nan());
        assert_eq!(safe_inv_dir(-1e-35), -1e30);
    }

    #[test]
    fn bvh_vs_brute_force_parity_and_axis_aligned_rays() {
        let tris = make_scene_tris(1200, 0xCAFE_BABE_1234_5678);
        let bvh = Bvh32::build(&tris);
        assert!(!bvh.nodes.is_empty());

        let mut rng = Rng(0xDEAD_BEEF_0001_0002);
        // 512 random rays
        for _ in 0..512 {
            let o = [
                rng.range(-30.0, 30.0),
                rng.range(-30.0, 30.0),
                rng.range(-30.0, 30.0),
            ];
            let mut d = [
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
            d = [d[0] / len, d[1] / len, d[2] / len];
            let t_max = rng.range(5.0, 60.0);

            let bf = brute_force_any_hit(&tris, o, d, t_max);
            let got = bvh.any_hit_single(o, d, t_max).is_some();
            assert_eq!(got, bf, "mismatch on random ray o={o:?} d={d:?}");
        }

        // Axis-aligned rays with exact +0.0 / -0.0 direction components (must not leak NaN)
        let axis_dirs = [
            [1.0, 0.0, 0.0],
            [-1.0, -0.0, 0.0],
            [0.0, 1.0, -0.0],
            [0.0, -1.0, 0.0],
            [-0.0, 0.0, 1.0],
            [0.0, -0.0, -1.0],
        ];
        for &d in &axis_dirs {
            for k in 0..16 {
                let offset = (k as f32 - 8.0) * 2.5;
                let o = [-30.0 * d[0] + offset * d[1], -30.0 * d[1] + offset * d[2], -30.0 * d[2] + offset * d[0]];
                let bf = brute_force_any_hit(&tris, o, d, 80.0);
                let got = bvh.any_hit_single(o, d, 80.0).is_some();
                assert_eq!(got, bf, "mismatch on axis-aligned ray o={o:?} d={d:?}");
            }
        }
    }

    #[test]
    fn avx2_vs_scalar_packet8_bit_exact_parity() {
        let tris = make_scene_tris(1024, 0x1337_C0DE_9999_AAAA);
        let bvh = Bvh32::build(&tris);
        let mut rng = Rng(0x7777_8888_9999_BBBB);

        for p_idx in 0..128 {
            let mut pkt = RayPacket8::default();
            for lane in 0..8 {
                pkt.ox[lane] = rng.range(-30.0, 30.0);
                pkt.oy[lane] = rng.range(-30.0, 30.0);
                pkt.oz[lane] = rng.range(-30.0, 30.0);
                if p_idx == 0 {
                    // Inject exact zero-component rays into packet 0.
                    let d = match lane % 6 {
                        0 => [1.0, 0.0, -0.0],
                        1 => [-1.0, -0.0, 0.0],
                        2 => [0.0, 1.0, 0.0],
                        3 => [-0.0, -1.0, 0.0],
                        4 => [0.0, 0.0, 1.0],
                        _ => [0.0, -0.0, -1.0],
                    };
                    pkt.dx[lane] = d[0];
                    pkt.dy[lane] = d[1];
                    pkt.dz[lane] = d[2];
                } else {
                    let d = [
                        rng.range(-1.0, 1.0),
                        rng.range(-1.0, 1.0),
                        rng.range(-1.0, 1.0),
                    ];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                    pkt.dx[lane] = d[0] / len;
                    pkt.dy[lane] = d[1] / len;
                    pkt.dz[lane] = d[2] / len;
                }
                pkt.t_max[lane] = if lane == 7 && p_idx % 3 == 0 {
                    0.0
                } else {
                    rng.range(5.0, 70.0)
                };
            }

            let scalar = bvh.any_hit_packet8_scalar(&pkt);
            let dispatched = bvh.any_hit_packet8(&pkt);
            assert_eq!(scalar, dispatched, "dispatched != scalar at packet {p_idx}");

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if is_x86_feature_detected!("avx2") {
                let avx2 = unsafe { bvh.any_hit_packet8_avx2(&pkt) };
                assert_eq!(scalar, avx2, "avx2 != scalar at packet {p_idx}");
            }

            // Cross-check against brute force.
            let mut bf_mask = 0u8;
            for lane in 0..8 {
                if brute_force_any_hit(
                    &tris,
                    [pkt.ox[lane], pkt.oy[lane], pkt.oz[lane]],
                    [pkt.dx[lane], pkt.dy[lane], pkt.dz[lane]],
                    pkt.t_max[lane],
                ) {
                    bf_mask |= 1u8 << lane;
                }
            }
            assert_eq!(scalar, bf_mask, "bvh != brute force at packet {p_idx}");
        }
    }

    #[test]
    fn lint_sightlines_and_speedup_benchmark() {
        let tris = make_scene_tris(2048, 0x51A7_11EA_0000_0042);
        let bvh = Bvh32::build(&tris);
        let cam_pos = [0.0, 2.0, -40.0];

        let mut rng = Rng(0x2222_3333_4444_5555);
        let anchors: Vec<[f32; 3]> = (0..512)
            .map(|_| {
                [
                    rng.range(-20.0, 20.0),
                    rng.range(-20.0, 20.0),
                    rng.range(-20.0, 20.0),
                ]
            })
            .collect();

        let t0 = Instant::now();
        let vis = bvh.lint_anchor_sightlines_bvh(cam_pos, &anchors, 1e-3);
        let bvh_time = t0.elapsed();

        let t1 = Instant::now();
        let mut bf_vis = Vec::with_capacity(anchors.len());
        for a in &anchors {
            let v = sub3(*a, cam_pos);
            let dist = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if dist <= 1e-3 {
                bf_vis.push(true);
            } else {
                let d = [v[0] / dist, v[1] / dist, v[2] / dist];
                bf_vis.push(!brute_force_any_hit(&tris, cam_pos, d, dist - 1e-3));
            }
        }
        let bf_time = t1.elapsed();

        assert_eq!(vis, bf_vis);
        let speedup = bf_time.as_secs_f64() / bvh_time.as_secs_f64().max(1e-9);
        println!(
            "[bvh_ray8 bench] 2048 tris, 512 rays: brute_force={:?}, bvh_ray8={:?}, speedup={:.2}x",
            bf_time, bvh_time, speedup
        );
        assert!(speedup > 1.0, "expected BVH to be faster than brute force");
    }
}
