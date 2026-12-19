//! 11E: Reversed-Z Infinite Far Plane Projection.
//! 11F: Order-2 Spherical Harmonics (SH L2) + 64x64 UNORM16 GGX Split-Sum BRDF LUT.
//!
//! Pure Rust, edition 2021, `std` only, zero external crates.
//! Designed for `crates/plinth-render/src/revz_ibl.rs`.

#![allow(dead_code)]

use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// 11E: Reversed-Z Infinite Far Plane
// ---------------------------------------------------------------------------

/// Depth buffer clear value for reversed-Z (0.0 represents infinity).
pub const REVZ_CLEAR: f32 = 0.0;

/// Maps positive view-space depth `view_z` to reversed-Z `[0.0, 1.0]`.
///
/// Returns `1.0` at or inside the near plane (`view_z <= near`), decaying as
/// `near / view_z` toward `0.0` at infinity.
#[inline(always)]
pub fn revz_depth(view_z: f32, near: f32) -> f32 {
    if !(near > 0.0) || !(view_z > near) {
        return 1.0;
    }
    (near / view_z).clamp(0.0, 1.0)
}

/// Depth test predicate for reversed-Z (`GREATER`).
#[inline(always)]
pub fn revz_passes(new_z: f32, cur_z: f32) -> bool {
    new_z > cur_z
}

/// Hierarchical-Z conservative rejection predicate for reversed-Z.
///
/// Returns `true` when the primitive's closest (maximum) reversed-Z depth
/// cannot beat the tile's farthest (minimum) visible depth.
#[inline(always)]
pub fn revz_hiz_reject(prim_max_z: f32, tile_min_z: f32) -> bool {
    prim_max_z <= tile_min_z
}

/// Column-major right-handed infinite perspective matrix with reversed-Z depth.
///
/// Maps camera-space `z = -near` to NDC `z = 1.0` and `z -> -inf` to NDC `z = 0.0`.
pub fn revz_infinite_perspective(vfov_rad: f32, aspect: f32, near: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (0.5 * vfov_rad).tan();
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, near, 0.0],
    ]
}

// ---------------------------------------------------------------------------
// 11F: Order-2 Spherical Harmonics (SH L2)
// ---------------------------------------------------------------------------

// Orthonormal real SH basis constants on the unit sphere.
const SH_C0: f32 = 0.282_094_8; // 1 / (2 * sqrt(pi))
const SH_C1: f32 = 0.488_602_52; // sqrt(3 / (4 * pi))
const SH_C2_0: f32 = 1.092_548_4; // sqrt(15 / (4 * pi))
const SH_C2_1: f32 = 0.315_391_57; // sqrt(5 / (16 * pi))
const SH_C2_2: f32 = 0.546_274_24; // sqrt(15 / (16 * pi))

// Ramamoorthi & Hanrahan (2001) clamped-cosine convolution factors divided by pi
// so that `eval(n)` returns normalized diffuse irradiance `E(n) / pi`
// (uniform unit sky evaluates directly to `[1.0, 1.0, 1.0]`).
const RH_A0: f32 = 1.0;
const RH_A1: f32 = 2.0 / 3.0;
const RH_A2: f32 = 1.0 / 4.0;

/// Pre-convolved Order-2 Spherical Harmonics (9 RGB coefficients).
#[repr(C, align(32))]
#[derive(Debug, Copy, Clone)]
pub struct ShL2 {
    pub coeffs: [[f32; 3]; 9],
}

const _: () = assert!(core::mem::size_of::<[[f32; 3]; 9]>() == 108);
const _: () = assert!(core::mem::size_of::<ShL2>() == 128);

#[inline(always)]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-8 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline(always)]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn sh_basis(n: [f32; 3]) -> [f32; 9] {
    let [x, y, z] = n;
    [
        SH_C0,
        SH_C1 * y,
        SH_C1 * z,
        SH_C1 * x,
        SH_C2_0 * x * y,
        SH_C2_0 * y * z,
        SH_C2_1 * (3.0 * z * z - 1.0),
        SH_C2_0 * x * z,
        SH_C2_2 * (x * x - y * y),
    ]
}

impl ShL2 {
    /// Projects an analytical sky gradient (zenith + horizon + muted ground bounce)
    /// and a directional sun lobe into pre-convolved Ramamoorthi & Hanrahan (2001)
    /// irradiance SH L2 coefficients.
    pub fn from_sky_sun(
        sky_top: [f32; 3],
        sky_horizon: [f32; 3],
        sun_dir: [f32; 3],
        sun_color: [f32; 3],
    ) -> Self {
        let mut coeffs = [[0.0f32; 3]; 9];
        let band_scale = [
            RH_A0, RH_A1, RH_A1, RH_A1, RH_A2, RH_A2, RH_A2, RH_A2, RH_A2,
        ];

        // Integrate analytical sky dome using a deterministic Fibonacci sphere.
        const SAMPLES: usize = 1024;
        let golden_angle = PI * (3.0 - 5.0_f32.sqrt());
        let dw = (4.0 * PI) / (SAMPLES as f32);

        for i in 0..SAMPLES {
            let y = 1.0 - (2.0 * (i as f32 + 0.5)) / (SAMPLES as f32);
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * (i as f32);
            let dir = [r * theta.cos(), y, r * theta.sin()];

            let rad = if y >= 0.0 {
                // Smooth horizon-to-zenith sky gradient.
                let t = y.powf(0.6);
                [
                    sky_horizon[0] + (sky_top[0] - sky_horizon[0]) * t,
                    sky_horizon[1] + (sky_top[1] - sky_horizon[1]) * t,
                    sky_horizon[2] + (sky_top[2] - sky_horizon[2]) * t,
                ]
            } else {
                // Muted ground bounce derived from horizon color.
                let g = 0.25 + 0.15 * (1.0 + y);
                [sky_horizon[0] * g, sky_horizon[1] * g, sky_horizon[2] * g]
            };

            let basis = sh_basis(dir);
            for k in 0..9 {
                let w = basis[k] * dw;
                coeffs[k][0] += rad[0] * w;
                coeffs[k][1] += rad[1] * w;
                coeffs[k][2] += rad[2] * w;
            }
        }

        // Add directional sun delta-lobe projected onto SH L2.
        let sdir = normalize3(sun_dir);
        let sbasis = sh_basis(sdir);
        for k in 0..9 {
            let w = sbasis[k];
            coeffs[k][0] += sun_color[0] * w;
            coeffs[k][1] += sun_color[1] * w;
            coeffs[k][2] += sun_color[2] * w;
        }

        // Pre-convolve with Ramamoorthi & Hanrahan (2001) kernel factors.
        for k in 0..9 {
            let s = band_scale[k];
            coeffs[k][0] *= s;
            coeffs[k][1] *= s;
            coeffs[k][2] *= s;
        }

        Self { coeffs }
    }

    /// Evaluates pre-convolved SH L2 irradiance for a single unit normal (27 FMAs),
    /// clamped with `max(0.0)` against ringing.
    #[inline]
    pub fn eval_scalar(&self, n: [f32; 3]) -> [f32; 3] {
        let b = sh_basis(n);
        let mut r = 0.0f32;
        let mut g = 0.0f32;
        let mut bl = 0.0f32;
        for k in 0..9 {
            let bk = b[k];
            r += self.coeffs[k][0] * bk;
            g += self.coeffs[k][1] * bk;
            bl += self.coeffs[k][2] * bk;
        }
        [r.max(0.0), g.max(0.0), bl.max(0.0)]
    }

    /// Evaluates SH L2 irradiance for 8 normals in parallel with runtime AVX2
    /// dispatch and scalar fallback.
    #[inline]
    pub fn eval_avx2_8(
        &self,
        nx: &[f32; 8],
        ny: &[f32; 8],
        nz: &[f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: `is_x86_feature_detected!("avx2")` verified CPU support.
                return unsafe { self.eval_avx2_8_impl(nx, ny, nz) };
            }
        }
        self.eval_scalar_8(nx, ny, nz)
    }

    #[inline]
    fn eval_scalar_8(
        &self,
        nx: &[f32; 8],
        ny: &[f32; 8],
        nz: &[f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        let mut or = [0.0f32; 8];
        let mut og = [0.0f32; 8];
        let mut ob = [0.0f32; 8];
        for i in 0..8 {
            let c = self.eval_scalar([nx[i], ny[i], nz[i]]);
            or[i] = c[0];
            og[i] = c[1];
            ob[i] = c[2];
        }
        (or, og, ob)
    }

    /// AVX2 implementation of 8-wide SH L2 evaluation.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports AVX2.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub unsafe fn eval_avx2_8_impl(
        &self,
        nx: &[f32; 8],
        ny: &[f32; 8],
        nz: &[f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;

        let x = _mm256_loadu_ps(nx.as_ptr());
        let y = _mm256_loadu_ps(ny.as_ptr());
        let z = _mm256_loadu_ps(nz.as_ptr());

        let c0 = _mm256_set1_ps(SH_C0);
        let c1 = _mm256_set1_ps(SH_C1);
        let c2_0 = _mm256_set1_ps(SH_C2_0);
        let c2_1 = _mm256_set1_ps(SH_C2_1);
        let c2_2 = _mm256_set1_ps(SH_C2_2);
        let three = _mm256_set1_ps(3.0);
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();

        let xx = _mm256_mul_ps(x, x);
        let yy = _mm256_mul_ps(y, y);
        let zz = _mm256_mul_ps(z, z);

        let basis = [
            c0,
            _mm256_mul_ps(c1, y),
            _mm256_mul_ps(c1, z),
            _mm256_mul_ps(c1, x),
            _mm256_mul_ps(c2_0, _mm256_mul_ps(x, y)),
            _mm256_mul_ps(c2_0, _mm256_mul_ps(y, z)),
            _mm256_mul_ps(c2_1, _mm256_sub_ps(_mm256_mul_ps(three, zz), one)),
            _mm256_mul_ps(c2_0, _mm256_mul_ps(x, z)),
            _mm256_mul_ps(c2_2, _mm256_sub_ps(xx, yy)),
        ];

        let mut rr = zero;
        let mut gg = zero;
        let mut bb = zero;
        for k in 0..9 {
            let bk = basis[k];
            rr = _mm256_add_ps(rr, _mm256_mul_ps(_mm256_set1_ps(self.coeffs[k][0]), bk));
            gg = _mm256_add_ps(gg, _mm256_mul_ps(_mm256_set1_ps(self.coeffs[k][1]), bk));
            bb = _mm256_add_ps(bb, _mm256_mul_ps(_mm256_set1_ps(self.coeffs[k][2]), bk));
        }

        rr = _mm256_max_ps(rr, zero);
        gg = _mm256_max_ps(gg, zero);
        bb = _mm256_max_ps(bb, zero);

        let mut or = [0.0f32; 8];
        let mut og = [0.0f32; 8];
        let mut ob = [0.0f32; 8];
        _mm256_storeu_ps(or.as_mut_ptr(), rr);
        _mm256_storeu_ps(og.as_mut_ptr(), gg);
        _mm256_storeu_ps(ob.as_mut_ptr(), bb);
        (or, og, ob)
    }
}

// ---------------------------------------------------------------------------
// 11F: 64x64 UNORM16 GGX Split-Sum BRDF LUT (Karis 2013)
// ---------------------------------------------------------------------------

/// LUT resolution per axis (`64 x 64 = 4096` texels).
pub const GGX_LUT_DIM: usize = 64;

/// 64×64 `UNORM16` GGX split-sum BRDF integration lookup table (16 KiB).
#[derive(Clone)]
pub struct GgxBrdfLut {
    pub table: Box<[[u16; 2]; 4096]>,
}

const _: () = assert!(core::mem::size_of::<[[u16; 2]; 4096]>() == 16_384);

#[inline(always)]
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = (bits << 16) | (bits >> 16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    (bits as f32) * 2.328_306_4e-10 // / 2^32
}

#[inline(always)]
fn hammersley(i: u32, n: u32) -> (f32, f32) {
    ((i as f32) / (n as f32), radical_inverse_vdc(i))
}

#[inline(always)]
fn importance_sample_ggx(xi_x: f32, xi_y: f32, roughness: f32) -> [f32; 3] {
    let a = roughness * roughness;
    let a2 = a * a;
    let phi = 2.0 * PI * xi_x;
    let cos_theta = ((1.0 - xi_y) / (1.0 + (a2 - 1.0) * xi_y)).max(0.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    [phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta]
}

#[inline(always)]
fn geometry_schlick_ggx_ibl(n_dot_v: f32, roughness: f32) -> f32 {
    let a = roughness;
    let k = (a * a) * 0.5;
    n_dot_v / (n_dot_v * (1.0 - k) + k)
}

#[inline(always)]
fn geometry_smith_ibl(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    geometry_schlick_ggx_ibl(n_dot_v, roughness) * geometry_schlick_ggx_ibl(n_dot_l, roughness)
}

fn integrate_brdf(n_dot_v: f32, roughness: f32) -> (f32, f32) {
    let n_dot_v = n_dot_v.clamp(1e-4, 1.0);
    let roughness = roughness.clamp(0.02, 1.0);
    let v = [(1.0 - n_dot_v * n_dot_v).max(0.0).sqrt(), 0.0, n_dot_v];

    let mut a = 0.0f32;
    let mut b = 0.0f32;
    const SAMPLE_COUNT: u32 = 256;

    for i in 0..SAMPLE_COUNT {
        let (xi_x, xi_y) = hammersley(i, SAMPLE_COUNT);
        let h = importance_sample_ggx(xi_x, xi_y, roughness);
        let v_dot_h = dot3(v, h).max(0.0);
        let l = [
            2.0 * v_dot_h * h[0] - v[0],
            2.0 * v_dot_h * h[1] - v[1],
            2.0 * v_dot_h * h[2] - v[2],
        ];
        let n_dot_l = l[2].max(0.0);
        let n_dot_h = h[2].max(0.0);

        if n_dot_l > 0.0 && n_dot_h > 0.0 {
            let g = geometry_smith_ibl(n_dot_v, n_dot_l, roughness);
            let g_vis = (g * v_dot_h) / (n_dot_h * n_dot_v).max(1e-6);
            let fc = (1.0 - v_dot_h).powi(5);
            a += (1.0 - fc) * g_vis;
            b += fc * g_vis;
        }
    }

    let inv = 1.0 / (SAMPLE_COUNT as f32);
    ((a * inv).clamp(0.0, 1.0), (b * inv).clamp(0.0, 1.0))
}

#[inline(always)]
fn to_unorm16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

#[inline(always)]
fn from_unorm16(v: u16) -> f32 {
    (v as f32) * (1.0 / 65535.0)
}

impl GgxBrdfLut {
    /// Bakes the 64×64 `UNORM16` GGX split-sum BRDF LUT deterministically
    /// using Karis (2013) Hammersley importance sampling.
    pub fn bake() -> Self {
        let mut table = Box::new([[0u16; 2]; 4096]);
        for y in 0..GGX_LUT_DIM {
            let roughness = (y as f32 + 0.5) / (GGX_LUT_DIM as f32);
            for x in 0..GGX_LUT_DIM {
                let n_dot_v = (x as f32 + 0.5) / (GGX_LUT_DIM as f32);
                let (a, b) = integrate_brdf(n_dot_v, roughness);
                table[y * GGX_LUT_DIM + x] = [to_unorm16(a), to_unorm16(b)];
            }
        }
        Self { table }
    }

    /// Bilinearly samples the `(A, B)` split-sum BRDF factors.
    #[inline]
    pub fn sample(&self, n_dot_v: f32, roughness: f32) -> [f32; 2] {
        let max_idx = (GGX_LUT_DIM - 1) as f32;
        let fx = n_dot_v.clamp(0.0, 1.0) * max_idx;
        let fy = roughness.clamp(0.0, 1.0) * max_idx;

        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(GGX_LUT_DIM - 1);
        let y1 = (y0 + 1).min(GGX_LUT_DIM - 1);

        let tx = fx - (x0 as f32);
        let ty = fy - (y0 as f32);

        let t00 = self.table[y0 * GGX_LUT_DIM + x0];
        let t10 = self.table[y0 * GGX_LUT_DIM + x1];
        let t01 = self.table[y1 * GGX_LUT_DIM + x0];
        let t11 = self.table[y1 * GGX_LUT_DIM + x1];

        let mut out = [0.0f32; 2];
        for c in 0..2 {
            let v00 = from_unorm16(t00[c]);
            let v10 = from_unorm16(t10[c]);
            let v01 = from_unorm16(t01[c]);
            let v11 = from_unorm16(t11[c]);
            let top = v00 + (v10 - v00) * tx;
            let bot = v01 + (v11 - v01) * tx;
            out[c] = top + (bot - top) * ty;
        }
        out
    }
}

/// Evaluates split-sum IBL PBR shading (diffuse SH L2 + specular GGX LUT).
#[allow(clippy::too_many_arguments)]
pub fn shade_pbr_ibl(
    n: [f32; 3],
    v: [f32; 3],
    albedo: [f32; 3],
    metallic: f32,
    roughness: f32,
    sh: &ShL2,
    lut: &GgxBrdfLut,
    prefiltered_env: [f32; 3],
) -> [f32; 3] {
    let n = normalize3(n);
    let v = normalize3(v);
    let n_dot_v = dot3(n, v).clamp(0.0, 1.0);
    let m = metallic.clamp(0.0, 1.0);
    let r = roughness.clamp(0.0, 1.0);

    let f0 = [
        0.04 + (albedo[0] - 0.04) * m,
        0.04 + (albedo[1] - 0.04) * m,
        0.04 + (albedo[2] - 0.04) * m,
    ];

    let fresnel_pow = (1.0 - n_dot_v).powi(5);
    let k_s = [
        f0[0] + ((1.0 - r).max(f0[0]) - f0[0]) * fresnel_pow,
        f0[1] + ((1.0 - r).max(f0[1]) - f0[1]) * fresnel_pow,
        f0[2] + ((1.0 - r).max(f0[2]) - f0[2]) * fresnel_pow,
    ];

    let irradiance = sh.eval_scalar(n);
    let brdf = lut.sample(n_dot_v, r);

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let k_d = (1.0 - k_s[c]).max(0.0) * (1.0 - m);
        let diffuse = k_d * albedo[c] * irradiance[c];
        let specular = prefiltered_env[c] * (f0[c] * brdf[0] + brdf[1]);
        out[c] = (diffuse + specular).max(0.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_depth(view_z: f32, near: f32, far: f32) -> f32 {
        // Standard [0, 1] perspective mapping: z_ndc = far * (z - near) / (z * (far - near))
        (far * (view_z - near)) / (view_z * (far - near))
    }

    fn depth_ulp_step(f: impl Fn(f32) -> f32, d: f32) -> f32 {
        // Exact IEEE 754 f32 spacing around `z = f(d)` mapped back to view-space meters:
        // Δz_view = ulp(z_ndc) / |dz_ndc / dd|
        let z = f(d);
        let z_ulp = (f32::from_bits(z.to_bits() + 1) - z).abs();
        let eps = d * 1e-4;
        let dz_dd = ((f(d + eps) - f(d - eps)) / (2.0 * eps)).abs();
        z_ulp / dz_dd
    }

    #[test]
    fn revz_basics_and_precision_gain() {
        let near = 0.01_f32;
        let far = 1000.0_f32;

        assert_eq!(REVZ_CLEAR, 0.0);
        assert_eq!(revz_depth(near, near), 1.0);
        assert_eq!(revz_depth(0.005, near), 1.0);
        assert!(revz_passes(0.8, 0.5));
        assert!(!revz_passes(0.5, 0.8));
        assert!(revz_hiz_reject(0.2, 0.3));
        assert!(revz_hiz_reject(0.3, 0.3));
        assert!(!revz_hiz_reject(0.4, 0.3));

        // Verify matrix projection matches revz_depth.
        let m = revz_infinite_perspective(60.0_f32.to_radians(), 16.0 / 9.0, near);
        for &d in &[near, 1.0, 10.0, 100.0, 500.0] {
            let clip_z = m[2][2] * (-d) + m[3][2];
            let clip_w = m[2][3] * (-d) + m[3][3];
            let ndc_z = clip_z / clip_w;
            assert!((ndc_z - revz_depth(d, near)).abs() < 1e-6);
        }

        // Precision gain over standard [0,1] perspective depth.
        let mut gains = Vec::new();
        for &d in &[10.0_f32, 100.0, 500.0] {
            let std_step = depth_ulp_step(|z| standard_depth(z, near, far), d);
            let rev_step = depth_ulp_step(|z| revz_depth(z, near), d);
            let gain = std_step / rev_step;
            println!(
                "[revz precision] near={near}m far={far}m d={d:5.0}m: std_ulp={std_step:.6e}m, revz_ulp={rev_step:.6e}m, gain={gain:.1}x"
            );
            gains.push(gain);
        }
        assert!(gains[0] > 100.0, "expected >100x finer at 10m, got {}", gains[0]);
        assert!(
            gains[2] > 10_000.0,
            "expected >10,000x finer at 500m, got {}",
            gains[2]
        );
    }

    #[test]
    fn sh_l2_non_negativity_and_avx2_parity() {
        assert_eq!(core::mem::size_of::<ShL2>(), 128);
        let sh = ShL2::from_sky_sun(
            [0.2, 0.45, 0.9],
            [0.7, 0.78, 0.88],
            [0.4, 0.8, 0.3],
            [3.0, 2.7, 2.2],
        );

        let nx = [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.577_350_3, -0.577_350_3];
        let ny = [0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.577_350_3, 0.577_350_3];
        let nz = [0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.577_350_3, -0.577_350_3];

        let (ar, ag, ab) = sh.eval_avx2_8(&nx, &ny, &nz);
        for i in 0..8 {
            let s = sh.eval_scalar([nx[i], ny[i], nz[i]]);
            assert!(s[0] >= 0.0 && s[1] >= 0.0 && s[2] >= 0.0);
            assert!(s[0].is_finite() && s[1].is_finite() && s[2].is_finite());
            assert!((ar[i] - s[0]).abs() < 1e-5);
            assert!((ag[i] - s[1]).abs() < 1e-5);
            assert!((ab[i] - s[2]).abs() < 1e-5);
        }

        // Uniform sky with no sun should integrate to ~[1, 1, 1] overhead (slightly lower near bottom due to ground bounce).
        let sky = ShL2::from_sky_sun([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0; 3]);
        let up = sky.eval_scalar([0.0, 1.0, 0.0]);
        assert!(up[0] > 0.7 && up[0] < 1.1, "unexpected overhead irradiance: {up:?}");
    }

    #[test]
    fn ggx_lut_size_energy_conservation_and_pbr_shading() {
        let lut = GgxBrdfLut::bake();
        assert_eq!(core::mem::size_of_val(&*lut.table), 16_384);

        // Verify all texels are finite, non-NaN, and energy-conserving (A + B <= 1.05).
        let mut max_sum = 0.0f32;
        for y in 0..GGX_LUT_DIM {
            let r = (y as f32 + 0.5) / (GGX_LUT_DIM as f32);
            for x in 0..GGX_LUT_DIM {
                let nv = (x as f32 + 0.5) / (GGX_LUT_DIM as f32);
                let [a, b] = lut.sample(nv, r);
                assert!(a.is_finite() && b.is_finite());
                assert!(a >= 0.0 && b >= 0.0);
                let sum = a + b;
                if sum > max_sum {
                    max_sum = sum;
                }
                assert!(
                    sum <= 1.05,
                    "energy conservation violated at (nv={nv}, r={r}): A={a}, B={b}, sum={sum}"
                );
            }
        }
        println!("[ggx_lut] size=16384B, max(A+B)={max_sum:.4}");

        let sh = ShL2::from_sky_sun(
            [0.25, 0.5, 1.0],
            [0.6, 0.7, 0.85],
            [0.3, 0.9, 0.2],
            [2.0, 1.9, 1.6],
        );
        let shaded = shade_pbr_ibl(
            [0.0, 1.0, 0.0],
            [0.0, 0.8, 0.6],
            [0.8, 0.3, 0.2],
            0.2,
            0.4,
            &sh,
            &lut,
            [0.5, 0.55, 0.6],
        );
        for c in shaded {
            assert!(c.is_finite() && c >= 0.0);
        }
    }
}
