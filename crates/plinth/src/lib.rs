//! `plinth` — Pure-Rust, zero-external-crate headless 3D virtual-set and
//! parametric architectural CAD engine library facade.
//!
//! Exposes the core workspace crates (`plinth_arch`, `plinth_cam`, `plinth_render`,
//! `plinth_mcp`, `plinth_core`, `plinth_strokes`, `plinth_lint`, `plinth_botany`,
//! `plinth_actor`, `plinth_vehicle`) as a single dependency for downstream engines
//! such as Canvas Engine (`canvas-3d`).

pub use plinth_actor;
pub use plinth_arch;
pub use plinth_botany;
pub use plinth_cam;
pub use plinth_core;
pub use plinth_lint;
pub use plinth_mcp;
pub use plinth_render;
pub use plinth_render::visbuf_avx2::{
    count_occluded_tiles, is_tile_occluded, OpaqueTileMask, RenderMode, VisFramebuffer, VisTri,
};
pub use plinth_strokes;
pub use plinth_vehicle;

#[cfg(test)]
mod tests {
    use core::mem::size_of;

    #[test]
    fn facade_exports_all_core_modules_and_cache_line_invariants() {
        assert_eq!(size_of::<crate::plinth_arch::instancing_arena::InstanceTrs>(), 40);
        assert_eq!(size_of::<crate::plinth_arch::instancing_arena::InstanceTrsSnorm16>(), 32);
        assert_eq!(size_of::<crate::plinth_arch::instancing_arena::DirectedEdge>(), 8);
        assert_eq!(size_of::<crate::plinth_cam::bvh_ray8::BvhNode32>(), 32);
        assert_eq!(size_of::<crate::plinth_render::revz_ibl::ShL2>(), 128);
        assert_eq!(size_of::<crate::plinth_render::visbuf_avx2::MaskedHiZTile>(), 96);
        assert_eq!(size_of::<crate::plinth_mcp::dag::TlasEntry>(), 48);
        let _lut = crate::plinth_render::revz_ibl::GgxBrdfLut::bake();
    }
}
