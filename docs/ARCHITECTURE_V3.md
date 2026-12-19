# Plinth v0.3 — Mechanical Vehicle, Articulated Actor & Chrome-less CPU Renderer Spec

All crates use ONLY Rust `std` and `plinth_core` (plus `plinth_cam` for `plinth-render`). Zero external crates. Canonical right-handed Y-up meters.

---

## Worker 1 Contract: `crates/plinth-vehicle/src/lib.rs` (11th-Gen Honda Civic Sedan)
Build an accurate, recognizable 11th-generation Honda Civic Sedan (2024–2026) in Sonic Gray Pearl (`0x7C8B96`), facing `+Z` in local space, centered at `X = 0`, wheels resting cleanly at `Y = 0`:
- Exact dimensions:
  - Length `4.694 m` (`Z in [-2.347, +2.347]`), Width `1.802 m` (`X in [-0.901, +0.901]`), Height `1.415 m`.
  - Wheelbase `2.735 m`: Front axle `Z = +1.418`, Rear axle `Z = -1.317`, Track `X = ±0.7685` (F), `±0.7825` (R).
  - Tire outer diameter `0.645 m` (`R = 0.3226`), width `0.235 m`, hub at `Y = 0.3226`.
  - Driver door (LHD `+X` side): hinge at `(+0.865, 0.60, +0.96)`, spans `Z: -0.12 .. +0.96`, swings outward around `+Y` by `door_angle_deg` (`0.0..=65.0`).
  - Driver seat H-point `(+0.36, 0.52, -0.05)`, steering wheel center `(+0.36, 0.84, +0.46)` Ø `0.365 m`.
- Exports:
  - `pub struct CivicState { pub position: Vec3, pub yaw_rad: f64, pub wheel_spin_rad: f64, pub driver_door_deg: f64, pub headlights_on: bool, pub paint_hex: u32 }`
  - `pub fn build_honda_civic(state: &CivicState, scene: &mut Scene)`
    - Sculpted multi-station lofted lower chassis + hood + fenders + fastback C-pillar + ducktail trunk (leaving an open driver-door doorway cavity on `+X` `Z: -0.12..+0.96` so the interior is visible when the door swings open!).
    - Recessed black upper grille slot + wide lower trapezoid intake + chrome H-emblem accent.
    - L-shaped LED headlights (brighter warm-white when `headlights_on = true`) + wide boomerang red taillights.
    - Tinted windshield, rear glass, right-side windows, and rear-left window.
    - Hinged driver door panel + door window frame + door-mounted side mirror + handle rotated cleanly around `(+0.865, 0.60, +0.96)` by `-driver_door_deg` (swinging outward toward `+X`!).
    - Detailed interior cabin: floorpan, contoured driver & passenger bucket seats, center console, flat dashboard with honeycomb vent strip, freestanding center tablet screen, steering column + torus-style steering wheel.
    - 4 detailed wheels (rubber tire cylinder + 5-spoke matte-black alloy rim + brake disc) rotated by `wheel_spin_rad` around local `X`.
    - All parts transformed by `state.yaw_rad` around `Y` and translated by `state.position`.
- Include 3 unit tests: `civic_dimensions_match_blueprint`, `driver_door_swings_outward`, `wheel_spin_preserves_ground_contact`.

---

## Worker 2 Contract: `crates/plinth-actor/src/lib.rs` (Articulated Realistic Humanoid)
Build an anatomically proportioned 1.76m adult male character matching our reference turnaround (charcoal bomber jacket `0x363A3F`, white inner tee `0xF0EFEA`, dark indigo jeans `0x24334A`, white sneakers `0xECECE8`, warm skin `0xC68E68`, dark short hair `0x1B1816`):
- Exports:
  - `pub struct ActorPose { pub root_pos: Vec3, pub yaw_rad: f64, pub hip_height: f64, pub torso_pitch: f64, pub head_yaw: f64, pub head_pitch: f64, pub l_hip_pitch: f64, pub r_hip_pitch: f64, pub l_knee_bend: f64, pub r_knee_bend: f64, pub l_shoulder_pitch: f64, pub r_shoulder_pitch: f64, pub l_shoulder_roll: f64, pub r_shoulder_roll: f64, pub l_elbow_bend: f64, pub r_elbow_bend: f64 }`
  - `pub fn walk_pose(root_pos: Vec3, yaw_rad: f64, phase_rad: f64, stride_amp: f64) -> ActorPose`
    - Natural bipedal walk cycle: opposite arm/leg swing, trailing knee bend, subtle hip bob.
  - `pub fn reach_door_pose(root_pos: Vec3, yaw_rad: f64, reach_t: f64) -> ActorPose`
    - Right arm reaches forward/outward to grab the car door handle (`reach_t in [0,1]`).
  - `pub fn seated_driver_pose(seat_hpoint: Vec3, yaw_rad: f64, hands_on_wheel: f64) -> ActorPose`
    - Hips bent ~90 deg, knees bent ~85 deg resting on floorpan, arms raised forward gripping steering wheel.
  - `pub fn lerp_pose(a: &ActorPose, b: &ActorPose, t: f64) -> ActorPose`
  - `pub fn build_actor(name: &str, pose: &ActorPose, scene: &mut Scene)`
    - Smooth sculpted multi-segment limbs using `primitives::sweep_tube_bishop` and `primitives::sphere` (not boxy Minecraft blocks!): tapered thighs, calves, sneakers with soles, sculpted pelvis, tapered bomber-jacket torso with collar & white V-chest tee stripe, upper arms, forearms, hands, neck, sculpted oval head with jaw/nose/ears/eyes/short hair cap.
- Include 3 unit tests: `actor_standing_height_is_realistic`, `walk_pose_swings_opposite_limbs`, `seated_pose_places_hips_at_seat_hpoint`.

---

## Worker 3 Contract: `crates/plinth-render/src/lib.rs` (Chrome-less Pure-Rust CPU PBR Rasterizer)
Build a fast, zero-dependency, Chrome-less CPU 3D renderer that outputs RGB24 frames (ready to pipe directly to `ffmpeg -f rawvideo -pix_fmt rgb24`):
- Exports:
  - `pub struct RenderConfig { pub width: usize, pub height: usize, pub sun_dir: Vec3, pub sky_top: [f32; 3], pub sky_horizon: [f32; 3], pub sun_color: [f32; 3], pub exposure: f32 }`
  - `pub struct Framebuffer { pub width: usize, pub height: usize, pub rgb: Vec<u8> }`
  - `pub fn render_scene_frame(scene: &Scene, cam_pos: Vec3, look_at: Vec3, vfov_deg: f64, cfg: &RenderConfig) -> Framebuffer`
    - Renders gradient sky backdrop (horizon to zenith) + subtle sun glow.
    - Projects every triangle of every `ScenePart` using right-handed Y-up perspective camera (`near = 0.15`, `far = 200.0`), with near-plane clipping (1-vertex or 2-vertex clip against `z_cam <= -near`) so close walls/doors never glitch or invert!
    - Backface culling (respecting `material.double_sided`).
    - Edge-function barycentric rasterizer with `f32` Z-buffer, interpolating world normal & `COLOR_0`.
    - Blinn-Phong / PBR-inspired shading: hemisphere ambient (`sky_top`/`ground`), directional sun diffuse, Fresnel-boosted specular highlight (controlled by `material.roughness` & `material.metallic` so the Honda Civic's Sonic Gray Pearl paint and windows gleam realistically!), subtle distance atmospheric fog toward `sky_horizon`, and ACES Filmic tone mapping + sRGB gamma encoding.
    - Pure-std, fast inner loop (no heap allocations per triangle).
  - `pub fn write_ppm(fb: &Framebuffer, path: &std::path::Path) -> std::io::Result<()>` (for instant QA inspection).
- Include 3 unit tests: `renders_non_empty_box_with_shading`, `near_plane_clipping_prevents_panic`, `zbuffer_occludes_far_surface`.
