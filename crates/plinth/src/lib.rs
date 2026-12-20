//! `plinth` — Pure-Rust, zero-external-crate headless 3D virtual-set and
//! parametric architectural CAD engine library facade.
//!
//! Exposes the core workspace crates (`plinth_arch`, `plinth_cam`, `plinth_render`,
//! `plinth_core`, `plinth_strokes`, `plinth_lint`, `plinth_botany`)
//! as a single dependency for downstream engines such as Canvas Engine (`canvas-core`).

pub use plinth_arch;
pub use plinth_botany;
pub use plinth_cam;
pub use plinth_core;
pub use plinth_core::primitives::{annulus, capsule, cylinder_grounded, sphere, sweep_tube_bishop, torus};
pub use plinth_core::scene_spec::{
    load_scene_spec, ParsedSceneSpec, SceneDiagnostic, SceneGroup, WorldBbox,
};
pub use plinth_lint;
pub use plinth_render;
pub use plinth_render::visbuf_avx2::{
    aces_tonemap, clip_and_project_tri, clip_and_project_tri_into, count_occluded_tiles,
    is_tile_occluded, BillboardParticle, CameraProj, ForwardBlend, ForwardTri, OpaqueTileMask,
    RenderMode, SceneLighting, ScreenPoint, VisFramebuffer, VisTri,
};
pub use plinth_strokes;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_exports_workspace_crates_and_all_render_modes() {
        let modes = [
            RenderMode::LitPbr,
            RenderMode::ClayDirector,
            RenderMode::CadWireframe,
            RenderMode::FreestyleInk,
        ];
        assert_eq!(modes.len(), 4);
        assert_eq!(count_occluded_tiles(&[0u64; 32], 4, 4), 0);
        assert!(!is_tile_occluded(&[0u64; 32], 0));

        let _ = core::any::type_name::<plinth_core::Scene>();
        let _ = core::any::type_name::<plinth_arch::BuildingSpec>();
        let _ = core::any::type_name::<plinth_botany::PlantSpec>();
        let _ = core::any::type_name::<plinth_strokes::StrokeConfig>();
        let _ = core::any::type_name::<plinth_cam::ShotSpec>();
        let _ = core::any::type_name::<plinth_lint::ReceiptStatus>();
        let _ = plinth_core::glb::read_scene_glb;
        let _ = plinth_core::plinthbin::read_scene_plinthbin;
        let _ = plinth_core::plinthbin::write_scene_plinthbin;
        let _ = plinth_core::sub3;
        let _ = plinth_core::dot3;
        let _ = plinth_core::cross3;
        let _ = plinth_core::normalize3;
        let _ = plinth_lint::audit_scene;
        let _ = clip_and_project_tri;
        let _ = core::any::type_name::<VisFramebuffer>();
        let _ = core::any::type_name::<VisTri>();
        let _ = core::any::type_name::<OpaqueTileMask>();
    }
}
