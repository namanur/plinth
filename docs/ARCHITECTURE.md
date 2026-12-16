# Plinth — TigerStyle Architecture Specification

Plinth is a clean-room, MIT-licensed, zero-dependency pure-Rust 3D engine built for LLM-driven rooms, organic botany, Blender Freestyle-grade ink strokes, and deterministic structural QA—targeting Three.js WebGL2/WebGPU on lightweight Linux laptops (8 GB RAM).

## Core Invariants
1. **Canonical Coordinate System:** Right-handed **Y-up, meters** (native glTF 2.0 & Three.js; zero axis flipping).
2. **Zero External Crate Bloat:** All workspace crates (`plinth-core`, `plinth-botany`, `plinth-strokes`, `plinth-lint`, `plinth-cli`) use Rust `std` only.
3. **Determinism:** Every stochastic generator takes an explicit `u64` seed via `plinth_core::Rng` with `.fork(label)` isolation.
4. **Fail-Closed Verification:** Every scene build emits machine-readable structural lint findings (`FLUSH_FACES`, `FLOATING_PART`, `GROUND_DIP`) and a `ReceiptStatus` (`Holds`, `Stale`, `Violated`).

## Crate Contracts

### 1. `plinth-core` (Foundation — Already Implemented)
Provides `Vec3`, `Aabb`, `orient2d`, `orient3d`, `Rng`, `Color` (with `Color::mix_oklab`), `Material`, `PartRole`, `Mesh` (with `apply_stylized_shade`), `Scene`, `primitives::{box_grounded, cylinder_grounded, sphere, sweep_tube_bishop}`, and binary `.glb` export.

### 2. `plinth-botany` (Worker 1 Contract)
Exports:
- `pub enum LeafStyle { Monstera, Pothos, Ficus, Fern }`
- `pub struct LeafSpec { pub style: LeafStyle, pub length: f64, pub width: f64, pub droop: f64, pub cup: f64, pub ruffle: f64, pub fenestrations: usize }`
- `pub fn build_leaf_blade(spec: &LeafSpec, mat_id: u32, base_color: [f32; 4]) -> Mesh`
  - Structured `(u, v)` UV-grid Bezier blade with longitudinal gravity droop (`-v^2`), transverse midrib V-cupping (`|u|^1.4`), and edge ruffle (`u^2 * sin(...)`).
  - For `LeafStyle::Monstera`, carve `spec.fenestrations` symmetrical teardrop cutouts in 2D `(u, v)` space by skipping/trimming triangles inside elliptical fenestration masks *before* 3D camber deformation.
- `pub struct PlantSpec { pub style: LeafStyle, pub stem_count: usize, pub height: f64, pub spread: f64, pub seed: u64 }`
- `pub fn build_potted_plant(spec: &PlantSpec, stem_mat: u32, leaf_mat: u32) -> (Mesh, Mesh)`
  - Returns `(stems_mesh, leaves_mesh)` using golden-angle phyllotaxis (`137.508 deg`), phototropism (upward `+Y` bias), and `primitives::sweep_tube_bishop` (twist-free stems).
- `pub fn build_space_colonization_tree(height: f64, crown_radius: f64, attractors: usize, seed: u64, mat_id: u32) -> Mesh`
  - Runions et al. (2007) Space Colonization skeleton + da Vinci pipe-model radii (`r_parent^2.2 = sum(r_child^2.2)`), meshed with Bishop-frame tubes.
- `pub struct ScatterInstance { pub pos: Vec3, pub yaw: f64, pub scale: f64 }`
- `pub fn scatter_points(bounds_min: [f64; 2], bounds_max: [f64; 2], count: usize, min_spacing: f64, seed: u64) -> Vec<ScatterInstance>`
- Unit tests covering Monstera fenestration, Space Colonization tree bounds, and scatter spacing invariants.

### 3. `plinth-strokes` (Worker 2 Contract)
Exports:
- `pub enum StrokeKind { Crease, Boundary, MaterialSeam }`
- `pub struct StrokePolyline { pub part: String, pub kind: StrokeKind, pub points: Vec<Vec3>, pub arc_t: Vec<f32> }`
- `pub struct StrokeConfig { pub crease_angle_deg: f64, pub include_boundaries: bool, pub include_material_seams: bool, pub max_chain_turn_deg: f64 }`
- `pub fn extract_scene_strokes(scene: &Scene, cfg: &StrokeConfig) -> Vec<StrokePolyline>`
  - Extracts dihedral crease edges, boundary edges, and material-ID seam edges.
  - Greedily chains connected segments of the same `(part, kind)` by smallest turning angle (`<= max_chain_turn_deg`) into continuous polylines and computes normalized arc-length `arc_t` in `[0.0, 1.0]` for screen-space tapered brush rendering.
- `pub fn strokes_to_json(polylines: &[StrokePolyline]) -> String`
  - Pure-std JSON serializer outputting `{"version":1,"polylines":[{"part":...,"kind":"crease"|"boundary"|"seam","points":[[x,y,z],...],"t":[0.0,...,1.0]}]}`.
- Unit tests verifying box crease chaining, normalized `arc_t` endpoints (`0.0` to `1.0`), and valid JSON output.

### 4. `plinth-lint` (Worker 3 Contract)
Exports:
- `pub enum LintCode { FlushFaces, FloatingPart, GroundDip, Interpenetration }`
- `pub struct LintIssue { pub code: LintCode, pub part_a: String, pub part_b: Option<String>, pub message: String, pub nudge: Option<Vec3> }`
- `pub enum ReceiptStatus { Holds, Stale, Violated }`
- `pub struct AuditReceipt { pub scene_hash: String, pub status: ReceiptStatus, pub issues: Vec<LintIssue>, pub part_count: usize, pub triangle_count: usize }`
- `pub fn audit_scene(scene: &Scene) -> AuditReceipt`
  - Computes deterministic 64-bit FNV-1a hex `scene_hash` (`p_<12hex>`).
  - Checks `GROUND_DIP` (`min.y < -0.002` on non-floor parts).
  - Checks `FLOATING_PART` (non-roof, non-wall, non-floor parts with `min.y > 0.01` that have no supporting part within `0.015` m underneath their XZ footprint).
  - Checks `FLUSH_FACES` (coplanar triangle pairs between distinct parts within `0.001` m normal offset with overlapping 2D projections, returning a `0.002` m `nudge` vector).
  - Returns `ReceiptStatus::Holds` if zero issues, else `ReceiptStatus::Violated`.
- `pub fn receipt_to_json(r: &AuditReceipt) -> String`
- `pub struct ProgramStore` (in-memory + optional dir-backed content-addressed revision store):
  - `pub fn hash_source(src: &str) -> String` (`p_<12hex>`)
  - `pub fn anchored_edit(src: &str, old_str: &str, new_str: &str) -> Result<(String, String), String>` (atomic exact-match edit returning `(new_ref, new_source)`, failing if anchor is missing or ambiguous).
- Unit tests verifying `FLUSH_FACES` detection + nudge vector, `FLOATING_PART`, `GROUND_DIP`, clean room `Holds`, and atomic `anchored_edit`.

### 5. `viewer/index.html` + `scripts/dag_runner.py` (Worker 4 Contract)
- `viewer/index.html`: Self-contained Three.js (ES module CDN) WebGL2 NPR viewer supporting drag-and-drop or auto-loading `./demo_room.glb` + `./demo_strokes.json` with 4 modes:
  1. `PBR Studio` (clean sunlit architectural preview)
  2. `CAD Wireframe` (blueprint grid + crisp edge overlay)
  3. `Freestyle Ink` (single-pass WebGL2 MRT depth+normal Roberts Cross outlines + UV hand-drawn ink wobble + screen-space variable-width tapered brush quads from chained `demo_strokes.json` `t` values)
  4. `Spider-Verse Halftone` (shadow-band Ben-Day halftone dots + analytic zero-VRAM cross-hatching + bold ink contours)
  - Plus `Hide Roof / Interior Cutaway` toggle (hides any glTF node with `userData.role === "Roof"` or name containing `roof`/`ceiling`).
- `scripts/dag_runner.py`: ~150 LOC zero-dependency Python 3 Kahn-DAG + SHA-256 early-cutoff cache runner composing `plinth` with optional permissive binaries (`hullyeah`, `bonedry`, `jolteon`, `clipen`).
