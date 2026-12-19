# Plinth v0.2 — Virtual-Set, Cinema Camera & Unix Primitives Spec

## Unix 1970s Design Primitives
1. **Small Composable Tools & Streams:** Every crate is pure-`std` Rust with zero external dependencies. CLI subcommands emit deterministic JSON/GLB and use atomic temp-file + `std::fs::rename` writes so viewers/recorders never see partial files.
2. **Standard Exit Codes:** `0` = success & audit `Holds`; `2` = structural or camera-occlusion lint `Violated`; `1` = I/O or usage error.
3. **Zero-Disk Frame Piping:** The Three.js viewport exposes `window.__plinthStep(frame, fps)` (inspired by `webgl2video`) so external capture scripts pipe raw RGBA frames directly into `ffmpeg -f rawvideo -i -` over a Unix pipe without writing thousands of PNGs to disk.

---

## Worker 1 Contract: `crates/plinth-arch/src/lib.rs`
Inspired by `hec-ovi/glb-buildings-skill` (floor-band sections + integer facade cell grids with zero-overlap ownership):

Exports:
- `pub enum CellFeature { SolidWall, Window { recess: f64 }, Door { recess: f64 }, Balcony { depth: f64 } }`
- `pub struct FacadeGrid { pub cols: usize, pub rows: usize, pub cell_w: f64, pub cell_h: f64, pub cells: Vec<CellFeature> }`
  - `pub fn new(cols: usize, rows: usize, cell_w: f64, cell_h: f64) -> Self`
  - `pub fn place(&mut self, col: usize, row: usize, w: usize, h: usize, feat: CellFeature) -> Result<(), String>`
    - Refuses overlaps at the door: returns `Err` naming the colliding cell if any cell in `[col..col+w, row..row+h]` is not `SolidWall`, or if out of bounds.
- `pub struct FloorBand { pub name: String, pub floors: usize, pub floor_height: f64, pub facade: FacadeGrid, pub wall_hex: u32, pub trim_hex: u32 }`
- `pub struct BuildingSpec { pub name: String, pub origin: Vec3, pub width: f64, pub depth: f64, pub bands: Vec<FloorBand>, pub parapet_height: f64 }`
- `pub struct Anchor { pub name: String, pub kind: String, pub pos: Vec3, pub forward: Vec3 }`
  - Semantic affordances emitted automatically (`WalkSurface`, `DoorPivot`, `RoofTerrace`, `StreetCorner`).
- `pub fn build_building(spec: &BuildingSpec, scene: &mut Scene) -> Vec<Anchor>`
  - Generates each floor band cleanly stacked with real recessed window/door openings (frame + recessed glass/door panel + exterior wall segments, zero Z-fighting), balcony slabs + side rails, roof parapet, and emits `DoorPivot` + `RoofTerrace` anchors.
- `pub struct StreetSpec { pub name: String, pub start: Vec3, pub end: Vec3, pub road_width: f64, pub sidewalk_width: f64, pub curb_height: f64, pub lamp_spacing: f64 }`
- `pub fn build_street(spec: &StreetSpec, scene: &mut Scene) -> Vec<Anchor>`
  - Builds road asphalt slab, raised left/right concrete sidewalks, curbs, crosswalk stripes, and evenly spaced streetlamps, emitting `WalkSurface` and `StreetCorner` anchors.
- `pub fn anchors_to_json(anchors: &[Anchor]) -> String`
- Unit tests (at least 4):
  1. `facade_grid_refuses_overlapping_features`
  2. `building_stacks_floor_bands_and_emits_anchors`
  3. `window_cutout_creates_recessed_geometry_without_nan`
  4. `street_emits_walkable_sidewalks_and_lamps`

---

## Worker 2 Contract: `crates/plinth-cam/src/lib.rs`
Inspired by `nytimes/three-story-controls` (`CameraRig` verbs) + `threejs-camera-dolly` (dual-spline camera + `lookAt` paths):

Exports:
- `pub enum Easing { Linear, EaseInOut, SmoothStep }`
- `pub enum RigVerb { Establishing, Dolly, Truck, Crane, Orbit, Tracking }`
- `pub struct LookRig { pub preset: String, pub sun_azimuth_deg: f64, pub sun_elevation_deg: f64, pub exposure: f64, pub fog_density: f64, pub sky_hex: u32, pub sun_hex: u32 }`
- `pub struct ShotSpec { pub name: String, pub rig: RigVerb, pub lens_mm: f64, pub duration_sec: f64, pub easing: Easing, pub cam_path: Vec<Vec3>, pub look_path: Vec<Vec3>, pub handheld_amp: f64 }`
- `pub struct ShotSample { pub pos: Vec3, pub look_at: Vec3, pub fov_deg: f64 }`
- `pub fn lens_mm_to_vfov_deg(lens_mm: f64) -> f64` (full-frame 24mm vertical sensor height: `2 * atan(12.0 / lens_mm)` in degrees).
- `pub fn sample_shot(shot: &ShotSpec, t_norm: f64) -> ShotSample`
  - Evaluates eased Catmull-Rom / piecewise-cubic interpolation along both `cam_path` and `look_path` cleanly for `t_norm in [0.0, 1.0]`.
- `pub struct CameraLintIssue { pub shot: String, pub t: f64, pub part: String, pub message: String }`
- `pub fn lint_shot_clearances(shot: &ShotSpec, scene: &Scene, samples: usize, min_clearance: f64) -> Vec<CameraLintIssue>`
  - Samples the shot at `samples` points and checks if the camera position enters any `Solid`/`Wall`/`Roof` AABB inflated by `min_clearance`, or if the line-of-sight segment from `pos` to `look_at` is blocked by an opaque `Wall`/`Solid` AABB before reaching `look_at`.
- `pub fn shot_list_to_json(look_rig: &LookRig, shots: &[ShotSpec]) -> String`
  - Pure-std JSON serializer outputting `{"version":1,"look_rig":{...},"shots":[...]}` ready for `viewer/index.html`.
- Unit tests (at least 4):
  1. `lens_mm_conversion_matches_35mm_full_frame`
  2. `sample_shot_interpolates_endpoints_and_midpoint`
  3. `camera_lint_catches_wall_clipping_and_occlusion`
  4. `shot_list_json_is_well_formed`
