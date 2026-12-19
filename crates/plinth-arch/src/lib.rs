//! Parametric floor-band architecture, integer-cell facade grids with real
//! recessed openings, streets, and semantic affordance anchors.
//! Pure Rust `std` + `plinth_core`.

pub mod instancing_arena;

use plinth_core::{primitives, Color, Material, Mesh, PartRole, Scene, Vec3};
use std::fmt::Write as _;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellFeature {
    SolidWall,
    Window { recess: f64 },
    Door { recess: f64 },
    Balcony { depth: f64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct FacadeGrid {
    pub cols: usize,
    pub rows: usize,
    pub cell_w: f64,
    pub cell_h: f64,
    pub cells: Vec<CellFeature>,
}

impl FacadeGrid {
    pub fn new(cols: usize, rows: usize, cell_w: f64, cell_h: f64) -> Self {
        Self {
            cols,
            rows,
            cell_w,
            cell_h,
            cells: vec![CellFeature::SolidWall; cols.saturating_mul(rows)],
        }
    }

    pub fn place(
        &mut self,
        col: usize,
        row: usize,
        w: usize,
        h: usize,
        feat: CellFeature,
    ) -> Result<(), String> {
        if self.cols == 0 || self.rows == 0 {
            return Err(format!(
                "facade grid is empty ({}x{}); cannot place feature at (col={}, row={})",
                self.cols, self.rows, col, row
            ));
        }
        if w == 0 || h == 0 {
            return Err(format!(
                "feature placement at (col={}, row={}) has zero extent ({}x{})",
                col, row, w, h
            ));
        }
        let end_col = col
            .checked_add(w)
            .ok_or_else(|| format!("placement at col={} with width={} overflows", col, w))?;
        let end_row = row
            .checked_add(h)
            .ok_or_else(|| format!("placement at row={} with height={} overflows", row, h))?;
        if end_col > self.cols || end_row > self.rows {
            return Err(format!(
                "placement out of bounds: cols [{}..{}) / rows [{}..{}) exceeds grid {}x{}",
                col, end_col, row, end_row, self.cols, self.rows
            ));
        }
        if self.cells.len() != self.cols * self.rows {
            return Err(format!(
                "facade grid cell buffer length {} does not match {}x{}",
                self.cells.len(),
                self.cols,
                self.rows
            ));
        }
        for cy in row..end_row {
            for cx in col..end_col {
                let idx = cy * self.cols + cx;
                if !matches!(self.cells[idx], CellFeature::SolidWall) {
                    return Err(format!(
                        "overlap at facade cell (col={}, row={}): cell already occupied by {:?}",
                        cx, cy, self.cells[idx]
                    ));
                }
            }
        }
        for cy in row..end_row {
            for cx in col..end_col {
                self.cells[cy * self.cols + cx] = feat;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FloorBand {
    pub name: String,
    pub floors: usize,
    pub floor_height: f64,
    pub facade: FacadeGrid,
    pub wall_hex: u32,
    pub trim_hex: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BuildingSpec {
    pub name: String,
    pub origin: Vec3,
    pub width: f64,
    pub depth: f64,
    pub bands: Vec<FloorBand>,
    pub parapet_height: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Anchor {
    pub name: String,
    pub kind: String,
    pub pos: Vec3,
    pub forward: Vec3,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StreetSpec {
    pub name: String,
    pub start: Vec3,
    pub end: Vec3,
    pub road_width: f64,
    pub sidewalk_width: f64,
    pub curb_height: f64,
    pub lamp_spacing: f64,
}

fn finite(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

fn push_face(mesh: &mut Mesh, a: Vec3, b: Vec3, c: Vec3, d: Vec3, normal: Vec3, mat_id: u32) {
    let base = mesh.vertex_count() as u32;
    for p in [a, b, c, d] {
        mesh.push_vertex(p, normal, Color::WHITE.rgba);
    }
    mesh.push_triangle(base, base + 1, base + 2, mat_id);
    mesh.push_triangle(base, base + 2, base + 3, mat_id);
}

fn push_box_axes(
    mesh: &mut Mesh,
    center: Vec3,
    half_x: f64,
    half_y: f64,
    half_z: f64,
    ax: Vec3,
    ay: Vec3,
    az: Vec3,
    mat_id: u32,
) {
    if half_x <= 1e-9 || half_y <= 1e-9 || half_z <= 1e-9 {
        return;
    }
    let p = |sx: f64, sy: f64, sz: f64| -> Vec3 {
        center
            .add(ax.scale(sx * half_x))
            .add(ay.scale(sy * half_y))
            .add(az.scale(sz * half_z))
    };
    push_face(
        mesh,
        p(-1.0, 1.0, 1.0),
        p(1.0, 1.0, 1.0),
        p(1.0, 1.0, -1.0),
        p(-1.0, 1.0, -1.0),
        ay,
        mat_id,
    );
    push_face(
        mesh,
        p(-1.0, -1.0, -1.0),
        p(1.0, -1.0, -1.0),
        p(1.0, -1.0, 1.0),
        p(-1.0, -1.0, 1.0),
        ay.scale(-1.0),
        mat_id,
    );
    push_face(
        mesh,
        p(-1.0, -1.0, 1.0),
        p(1.0, -1.0, 1.0),
        p(1.0, 1.0, 1.0),
        p(-1.0, 1.0, 1.0),
        az,
        mat_id,
    );
    push_face(
        mesh,
        p(1.0, -1.0, -1.0),
        p(-1.0, -1.0, -1.0),
        p(-1.0, 1.0, -1.0),
        p(1.0, 1.0, -1.0),
        az.scale(-1.0),
        mat_id,
    );
    push_face(
        mesh,
        p(1.0, -1.0, 1.0),
        p(1.0, -1.0, -1.0),
        p(1.0, 1.0, -1.0),
        p(1.0, 1.0, 1.0),
        ax,
        mat_id,
    );
    push_face(
        mesh,
        p(-1.0, -1.0, -1.0),
        p(-1.0, -1.0, 1.0),
        p(-1.0, 1.0, 1.0),
        p(-1.0, 1.0, -1.0),
        ax.scale(-1.0),
        mat_id,
    );
}

fn push_aabb(mesh: &mut Mesh, min: Vec3, max: Vec3, mat_id: u32) {
    let size = max.sub(min);
    if size.x <= 1e-9 || size.y <= 1e-9 || size.z <= 1e-9 {
        return;
    }
    let center = min.add(max).scale(0.5);
    push_box_axes(
        mesh,
        center,
        size.x * 0.5,
        size.y * 0.5,
        size.z * 0.5,
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        mat_id,
    );
}

#[derive(Clone, Copy)]
struct FacadeSide {
    u_origin: Vec3,
    u_axis: Vec3,
    out_axis: Vec3,
    length: f64,
    is_front: bool,
}

impl FacadeSide {
    fn point(&self, u: f64, y: f64, out: f64) -> Vec3 {
        self.u_origin
            .add(self.u_axis.scale(u))
            .add(Vec3::Y.scale(y))
            .add(self.out_axis.scale(out))
    }
}

fn push_local_box(
    mesh: &mut Mesh,
    side: &FacadeSide,
    u0: f64,
    u1: f64,
    y0: f64,
    y1: f64,
    out0: f64,
    out1: f64,
    mat_id: u32,
) {
    let (ua, ub) = if u0 <= u1 { (u0, u1) } else { (u1, u0) };
    let (ya, yb) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
    let (oa, ob) = if out0 <= out1 { (out0, out1) } else { (out1, out0) };
    if ub - ua <= 1e-7 || yb - ya <= 1e-7 || ob - oa <= 1e-7 {
        return;
    }
    let mut min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &u in &[ua, ub] {
        for &y in &[ya, yb] {
            for &o in &[oa, ob] {
                let p = side.point(u, y, o);
                min = min.min(p);
                max = max.max(p);
            }
        }
    }
    push_aabb(mesh, min, max, mat_id);
}

fn add_wall_with_opening(
    wall_mesh: &mut Mesh,
    side: &FacadeSide,
    u_cell0: f64,
    u_cell1: f64,
    y_cell0: f64,
    y_cell1: f64,
    opening: Option<(f64, f64, f64, f64)>,
    wall_t: f64,
) {
    let Some((u0, u1, y0, y1)) = opening else {
        push_local_box(
            wall_mesh, side, u_cell0, u_cell1, y_cell0, y_cell1, -wall_t, 0.0, 0,
        );
        return;
    };
    let u0 = u0.clamp(u_cell0, u_cell1);
    let u1 = u1.clamp(u_cell0, u_cell1);
    let y0 = y0.clamp(y_cell0, y_cell1);
    let y1 = y1.clamp(y_cell0, y_cell1);
    push_local_box(
        wall_mesh, side, u_cell0, u0, y_cell0, y_cell1, -wall_t, 0.0, 0,
    );
    push_local_box(
        wall_mesh, side, u1, u_cell1, y_cell0, y_cell1, -wall_t, 0.0, 0,
    );
    push_local_box(
        wall_mesh, side, u0, u1, y_cell0, y0, -wall_t, 0.0, 0,
    );
    push_local_box(
        wall_mesh, side, u0, u1, y1, y_cell1, -wall_t, 0.0, 0,
    );
}

fn add_opening_frame_and_panel(
    trim_mesh: &mut Mesh,
    panel_mesh: &mut Mesh,
    side: &FacadeSide,
    u0: f64,
    u1: f64,
    y0: f64,
    y1: f64,
    recess: f64,
    wall_t: f64,
) {
    let open_w = u1 - u0;
    let open_h = y1 - y0;
    if open_w <= 1e-4 || open_h <= 1e-4 {
        return;
    }
    let fw = (open_w.min(open_h) * 0.12).clamp(0.02, 0.06);
    let fw = fw.min(open_w * 0.25).min(open_h * 0.25);
    let fd = wall_t.min(0.12).max(0.035);
    let protrude = 0.015;

    push_local_box(
        trim_mesh, side, u0, u0 + fw, y0, y1, -fd, protrude, 0,
    );
    push_local_box(
        trim_mesh, side, u1 - fw, u1, y0, y1, -fd, protrude, 0,
    );
    push_local_box(
        trim_mesh, side, u0 + fw, u1 - fw, y0, y0 + fw, -fd, protrude, 0,
    );
    push_local_box(
        trim_mesh, side, u0 + fw, u1 - fw, y1 - fw, y1, -fd, protrude, 0,
    );

    let r = finite(recess, 0.12).max(0.02);
    let pt = 0.025;
    push_local_box(
        panel_mesh,
        side,
        u0 + fw,
        u1 - fw,
        y0 + fw,
        y1 - fw,
        -r - pt,
        -r,
        0,
    );
}

pub fn build_building(spec: &BuildingSpec, scene: &mut Scene) -> Vec<Anchor> {
    let mut anchors: Vec<Anchor> = Vec::new();
    let ox = finite(spec.origin.x, 0.0);
    let oy = finite(spec.origin.y, 0.0);
    let oz = finite(spec.origin.z, 0.0);
    let origin = Vec3::new(ox, oy, oz);
    let width = finite(spec.width, 1.0).max(0.2);
    let depth = finite(spec.depth, 1.0).max(0.2);
    let hw = width * 0.5;
    let hd = depth * 0.5;
    let wall_t = (width.min(depth) * 0.06)
        .clamp(0.08, 0.30)
        .min(width * 0.2)
        .min(depth * 0.2)
        .max(0.02);
    let side_len = (depth - 2.0 * wall_t).max(0.1);

    let sides = [
        FacadeSide {
            u_origin: Vec3::new(ox - hw, 0.0, oz + hd),
            u_axis: Vec3::X,
            out_axis: Vec3::Z,
            length: width,
            is_front: true,
        },
        FacadeSide {
            u_origin: Vec3::new(ox - hw, 0.0, oz - hd),
            u_axis: Vec3::X,
            out_axis: Vec3::new(0.0, 0.0, -1.0),
            length: width,
            is_front: false,
        },
        FacadeSide {
            u_origin: Vec3::new(ox + hw, 0.0, oz - hd + wall_t),
            u_axis: Vec3::Z,
            out_axis: Vec3::X,
            length: side_len,
            is_front: false,
        },
        FacadeSide {
            u_origin: Vec3::new(ox - hw, 0.0, oz - hd + wall_t),
            u_axis: Vec3::Z,
            out_axis: Vec3::new(-1.0, 0.0, 0.0),
            length: side_len,
            is_front: false,
        },
    ];

    let mut current_y = oy;
    let mut door_anchors: Vec<(String, Vec3, Vec3)> = Vec::new();

    for band in &spec.bands {
        let floors = band.floors;
        let floor_h = finite(band.floor_height, 0.0).max(0.0);
        if floors == 0 || floor_h <= 1e-6 {
            continue;
        }
        let mut wall_mesh = Mesh::new();
        let mut trim_mesh = Mesh::new();
        let mut glass_mesh = Mesh::new();
        let mut door_mesh = Mesh::new();
        let mut balcony_mesh = Mesh::new();

        let grid = &band.facade;
        let cols = grid.cols;
        let rows = grid.rows;

        for floor_idx in 0..floors {
            let floor_base = current_y + (floor_idx as f64) * floor_h;
            for side in &sides {
                if cols == 0 || rows == 0 || grid.cells.len() != cols * rows {
                    push_local_box(
                        &mut wall_mesh,
                        side,
                        0.0,
                        side.length,
                        floor_base,
                        floor_base + floor_h,
                        -wall_t,
                        0.0,
                        0,
                    );
                    continue;
                }
                let cw = side.length / (cols as f64);
                let ch = floor_h / (rows as f64);
                for row in 0..rows {
                    for col in 0..cols {
                        let feat = grid.cells[row * cols + col];
                        let u_cell0 = (col as f64) * cw;
                        let u_cell1 = ((col + 1) as f64) * cw;
                        let y_cell0 = floor_base + (row as f64) * ch;
                        let y_cell1 = floor_base + ((row + 1) as f64) * ch;

                        match feat {
                            CellFeature::SolidWall => {
                                push_local_box(
                                    &mut wall_mesh,
                                    side,
                                    u_cell0,
                                    u_cell1,
                                    y_cell0,
                                    y_cell1,
                                    -wall_t,
                                    0.0,
                                    0,
                                );
                            }
                            CellFeature::Window { recess } => {
                                let mx = cw * 0.18;
                                let my = ch * 0.18;
                                let u0 = u_cell0 + mx;
                                let u1 = u_cell1 - mx;
                                let y0 = y_cell0 + my;
                                let y1 = y_cell1 - my;
                                add_wall_with_opening(
                                    &mut wall_mesh,
                                    side,
                                    u_cell0,
                                    u_cell1,
                                    y_cell0,
                                    y_cell1,
                                    Some((u0, u1, y0, y1)),
                                    wall_t,
                                );
                                add_opening_frame_and_panel(
                                    &mut trim_mesh,
                                    &mut glass_mesh,
                                    side,
                                    u0,
                                    u1,
                                    y0,
                                    y1,
                                    recess,
                                    wall_t,
                                );
                            }
                            CellFeature::Door { recess } => {
                                let mx = cw * 0.20;
                                let u0 = u_cell0 + mx;
                                let u1 = u_cell1 - mx;
                                let y0 = y_cell0;
                                let y1 = y_cell1 - ch * 0.12;
                                add_wall_with_opening(
                                    &mut wall_mesh,
                                    side,
                                    u_cell0,
                                    u_cell1,
                                    y_cell0,
                                    y_cell1,
                                    Some((u0, u1, y0, y1)),
                                    wall_t,
                                );
                                add_opening_frame_and_panel(
                                    &mut trim_mesh,
                                    &mut door_mesh,
                                    side,
                                    u0,
                                    u1,
                                    y0,
                                    y1,
                                    recess,
                                    wall_t,
                                );
                                if side.is_front && floor_idx == 0 {
                                    let p = side.point((u_cell0 + u_cell1) * 0.5, y_cell0, 0.0);
                                    let name = format!(
                                        "{}_{}_door_{}",
                                        spec.name,
                                        band.name,
                                        door_anchors.len()
                                    );
                                    door_anchors.push((name, p, side.out_axis));
                                }
                            }
                            CellFeature::Balcony { depth: bdepth } => {
                                let mx = cw * 0.20;
                                let u0 = u_cell0 + mx;
                                let u1 = u_cell1 - mx;
                                let y0 = y_cell0;
                                let y1 = y_cell1 - ch * 0.12;
                                add_wall_with_opening(
                                    &mut wall_mesh,
                                    side,
                                    u_cell0,
                                    u_cell1,
                                    y_cell0,
                                    y_cell1,
                                    Some((u0, u1, y0, y1)),
                                    wall_t,
                                );
                                add_opening_frame_and_panel(
                                    &mut trim_mesh,
                                    &mut glass_mesh,
                                    side,
                                    u0,
                                    u1,
                                    y0,
                                    y1,
                                    0.12,
                                    wall_t,
                                );
                                let d = finite(bdepth, 0.0).max(0.0);
                                if d > 1e-3 {
                                    let su0 = u_cell0 + cw * 0.06;
                                    let su1 = u_cell1 - cw * 0.06;
                                    let slab_t = 0.14;
                                    let slab_top = y_cell0 + 0.04;
                                    let slab_bottom = slab_top - slab_t;
                                    push_local_box(
                                        &mut balcony_mesh,
                                        side,
                                        su0,
                                        su1,
                                        slab_bottom,
                                        slab_top,
                                        0.0,
                                        d,
                                        0,
                                    );
                                    let rail_h = 0.95;
                                    let rail_t = 0.05;
                                    let rail_base = slab_top;
                                    let rail_top = slab_top + rail_h;
                                    push_local_box(
                                        &mut trim_mesh,
                                        side,
                                        su0,
                                        su0 + rail_t,
                                        rail_base,
                                        rail_top,
                                        0.0,
                                        d,
                                        0,
                                    );
                                    push_local_box(
                                        &mut trim_mesh,
                                        side,
                                        su1 - rail_t,
                                        su1,
                                        rail_base,
                                        rail_top,
                                        0.0,
                                        d,
                                        0,
                                    );
                                    push_local_box(
                                        &mut trim_mesh,
                                        side,
                                        su0 + rail_t,
                                        su1 - rail_t,
                                        rail_base,
                                        rail_top,
                                        (d - rail_t).max(0.0),
                                        d,
                                        0,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        let band_h = (floors as f64) * floor_h;
        current_y += band_h;

        if !wall_mesh.positions.is_empty() {
            wall_mesh.apply_stylized_shade(0.04, 0.06, 0.08);
            scene.add_part(
                format!("{}_{}_walls", spec.name, band.name),
                PartRole::Wall,
                wall_mesh,
                Material::matte(format!("{}_wall", band.name), band.wall_hex, 0.86),
            );
        }
        if !trim_mesh.positions.is_empty() {
            trim_mesh.apply_stylized_shade(0.05, 0.08, 0.06);
            scene.add_part(
                format!("{}_{}_trim", spec.name, band.name),
                PartRole::Wall,
                trim_mesh,
                Material::matte(format!("{}_trim", band.name), band.trim_hex, 0.65),
            );
        }
        if !glass_mesh.positions.is_empty() {
            let base = Color::from_hex(0x6FA8C4).rgba;
            let glass_mat = Material {
                name: "facade_glass".into(),
                base_color: [base[0], base[1], base[2], 0.58],
                roughness: 0.08,
                metallic: 0.15,
                double_sided: true,
            };
            scene.add_part(
                format!("{}_{}_glass", spec.name, band.name),
                PartRole::Wall,
                glass_mesh,
                glass_mat,
            );
        }
        if !door_mesh.positions.is_empty() {
            door_mesh.apply_stylized_shade(0.04, 0.08, 0.10);
            scene.add_part(
                format!("{}_{}_doors", spec.name, band.name),
                PartRole::Wall,
                door_mesh,
                Material::matte("door_wood", 0x5A3A29, 0.62),
            );
        }
        if !balcony_mesh.positions.is_empty() {
            balcony_mesh.apply_stylized_shade(0.05, 0.08, 0.06);
            scene.add_part(
                format!("{}_{}_balconies", spec.name, band.name),
                PartRole::Wall,
                balcony_mesh,
                Material::matte("balcony_concrete", 0xC9C3B6, 0.80),
            );
        }
    }

    let top_y = current_y;
    let roof_t = 0.16;
    let roof_top = top_y + roof_t;
    let mut roof_mesh = Mesh::new();
    push_aabb(
        &mut roof_mesh,
        Vec3::new(ox - hw, top_y, oz - hd),
        Vec3::new(ox + hw, roof_top, oz + hd),
        0,
    );
    let parapet_h = finite(spec.parapet_height, 0.0).max(0.0);
    if parapet_h > 1e-4 {
        let pt = (width.min(depth) * 0.025).clamp(0.10, 0.22);
        let py0 = roof_top;
        let py1 = roof_top + parapet_h;
        push_aabb(
            &mut roof_mesh,
            Vec3::new(ox - hw, py0, oz + hd - pt),
            Vec3::new(ox + hw, py1, oz + hd),
            0,
        );
        push_aabb(
            &mut roof_mesh,
            Vec3::new(ox - hw, py0, oz - hd),
            Vec3::new(ox + hw, py1, oz - hd + pt),
            0,
        );
        let z_in0 = oz - hd + pt;
        let z_in1 = oz + hd - pt;
        if z_in1 - z_in0 > 1e-4 {
            push_aabb(
                &mut roof_mesh,
                Vec3::new(ox + hw - pt, py0, z_in0),
                Vec3::new(ox + hw, py1, z_in1),
                0,
            );
            push_aabb(
                &mut roof_mesh,
                Vec3::new(ox - hw, py0, z_in0),
                Vec3::new(ox - hw + pt, py1, z_in1),
                0,
            );
        }
    }
    if !roof_mesh.positions.is_empty() {
        roof_mesh.apply_stylized_shade(0.05, 0.08, 0.08);
        scene.add_part(
            format!("{}_roof_parapet", spec.name),
            PartRole::Roof,
            roof_mesh,
            Material::matte("roof_concrete", 0x8C8B86, 0.88),
        );
    }

    if door_anchors.is_empty() {
        anchors.push(Anchor {
            name: format!("{}_door_pivot", spec.name),
            kind: "DoorPivot".into(),
            pos: Vec3::new(ox, oy, oz + hd),
            forward: Vec3::Z,
        });
    } else {
        for (name, pos, forward) in door_anchors {
            anchors.push(Anchor {
                name,
                kind: "DoorPivot".into(),
                pos,
                forward,
            });
        }
    }
    anchors.push(Anchor {
        name: format!("{}_roof_terrace", spec.name),
        kind: "RoofTerrace".into(),
        pos: Vec3::new(ox, roof_top, oz),
        forward: Vec3::Y,
    });
    let _ = origin;
    anchors
}

fn street_box(
    mesh: &mut Mesh,
    start: Vec3,
    dir: Vec3,
    right: Vec3,
    s0: f64,
    s1: f64,
    t0: f64,
    t1: f64,
    y0: f64,
    y1: f64,
) {
    let (sa, sb) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
    let (ta, tb) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
    let (ya, yb) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
    if sb - sa <= 1e-9 || tb - ta <= 1e-9 || yb - ya <= 1e-9 {
        return;
    }
    let s_center = (sa + sb) * 0.5;
    let t_center = (ta + tb) * 0.5;
    let y_center = (ya + yb) * 0.5;
    let center = start
        .add(dir.scale(s_center))
        .add(right.scale(t_center))
        .add(Vec3::Y.scale(y_center));
    push_box_axes(
        mesh,
        center,
        (tb - ta) * 0.5,
        (yb - ya) * 0.5,
        (sb - sa) * 0.5,
        right,
        Vec3::Y,
        dir,
        0,
    );
}

pub fn build_street(spec: &StreetSpec, scene: &mut Scene) -> Vec<Anchor> {
    let mut anchors = Vec::new();
    let start = Vec3::new(
        finite(spec.start.x, 0.0),
        finite(spec.start.y, 0.0),
        finite(spec.start.z, 0.0),
    );
    let end = Vec3::new(
        finite(spec.end.x, 0.0),
        finite(spec.end.y, 0.0),
        finite(spec.end.z, 0.0),
    );
    let dx = end.x - start.x;
    let dz = end.z - start.z;
    let len = (dx * dx + dz * dz).sqrt();
    if !len.is_finite() || len <= 1e-6 {
        return anchors;
    }
    let dir = Vec3::new(dx / len, 0.0, dz / len);
    let right = Vec3::new(dir.z, 0.0, -dir.x);
    let ground_y = start.y;
    let road_w = finite(spec.road_width, 6.0).max(0.2);
    let side_w = finite(spec.sidewalk_width, 1.5).max(0.05);
    let curb_h = finite(spec.curb_height, 0.15).max(0.0);
    let road_t = 0.15;
    let curb_w = 0.15_f64.min(side_w * 0.35).max(0.05);

    let mut road_mesh = Mesh::new();
    street_box(
        &mut road_mesh,
        start,
        dir,
        right,
        0.0,
        len,
        -road_w * 0.5,
        road_w * 0.5,
        ground_y - road_t,
        ground_y,
    );
    if !road_mesh.positions.is_empty() {
        road_mesh.apply_stylized_shade(0.03, 0.05, 0.04);
        scene.add_part(
            format!("{}_road_asphalt", spec.name),
            PartRole::Floor,
            road_mesh,
            Material::matte("asphalt", 0x2B2F33, 0.93),
        );
    }

    for (label, sign) in [("left", 1.0_f64), ("right", -1.0_f64)] {
        let sidewalk_inner = road_w * 0.5 + curb_w;
        let sidewalk_outer = sidewalk_inner + side_w;
        let mut sw_mesh = Mesh::new();
        street_box(
            &mut sw_mesh,
            start,
            dir,
            right,
            0.0,
            len,
            sign * sidewalk_inner,
            sign * sidewalk_outer,
            ground_y - road_t,
            ground_y + curb_h,
        );
        if !sw_mesh.positions.is_empty() {
            sw_mesh.apply_stylized_shade(0.04, 0.06, 0.05);
            scene.add_part(
                format!("{}_{}_sidewalk", spec.name, label),
                PartRole::Floor,
                sw_mesh,
                Material::matte("concrete_sidewalk", 0xB8B4AA, 0.88),
            );
        }

        let mut curb_mesh = Mesh::new();
        street_box(
            &mut curb_mesh,
            start,
            dir,
            right,
            0.0,
            len,
            sign * road_w * 0.5,
            sign * sidewalk_inner,
            ground_y - road_t,
            ground_y + curb_h + 0.015,
        );
        if !curb_mesh.positions.is_empty() {
            curb_mesh.apply_stylized_shade(0.04, 0.07, 0.05);
            scene.add_part(
                format!("{}_{}_curb", spec.name, label),
                PartRole::Floor,
                curb_mesh,
                Material::matte("concrete_curb", 0x8F8C84, 0.85),
            );
        }

        let mid_s = len * 0.5;
        let mid_t = sign * (sidewalk_inner + side_w * 0.5);
        let mid = start
            .add(dir.scale(mid_s))
            .add(right.scale(mid_t))
            .add(Vec3::Y.scale(ground_y + curb_h));
        anchors.push(Anchor {
            name: format!("{}_{}_walk_surface", spec.name, label),
            kind: "WalkSurface".into(),
            pos: mid,
            forward: dir,
        });
    }

    let corner_outer = road_w * 0.5 + curb_w + side_w;
    for (label, sign) in [("left", 1.0_f64), ("right", -1.0_f64)] {
        for (end_label, s) in [("start", 0.0_f64), ("end", len)] {
            let p = start
                .add(dir.scale(s))
                .add(right.scale(sign * corner_outer))
                .add(Vec3::Y.scale(ground_y + curb_h));
            anchors.push(Anchor {
                name: format!("{}_{}_{}_corner", spec.name, label, end_label),
                kind: "StreetCorner".into(),
                pos: p,
                forward: dir,
            });
        }
    }

    let mut cross_mesh = Mesh::new();
    let n_stripes = ((road_w / 0.9).floor() as usize).max(1);
    let stripe_w = (road_w / (n_stripes as f64)) * 0.55;
    let cw_len = (2.2_f64).min(len * 0.35).max(0.2_f64.min(len * 0.2));
    let mut spans: Vec<(f64, f64)> = Vec::new();
    let first_s0 = (0.5_f64).min(len * 0.05);
    if first_s0 + cw_len <= len * 0.45 {
        spans.push((first_s0, first_s0 + cw_len));
    } else {
        spans.push((0.0, cw_len.min(len)));
    }
    let second_s0 = len - cw_len - first_s0;
    if second_s0 > spans[0].1 + cw_len * 0.25 {
        spans.push((second_s0, second_s0 + cw_len));
    }
    for (s0, s1) in spans {
        for k in 0..n_stripes {
            let center_t = -road_w * 0.5
                + (k as f64 + 0.5) * (road_w / (n_stripes as f64));
            street_box(
                &mut cross_mesh,
                start,
                dir,
                right,
                s0,
                s1,
                center_t - stripe_w * 0.5,
                center_t + stripe_w * 0.5,
                ground_y + 0.004,
                ground_y + 0.014,
            );
        }
    }
    if !cross_mesh.positions.is_empty() {
        scene.add_part(
            format!("{}_crosswalk", spec.name),
            PartRole::Floor,
            cross_mesh,
            Material::matte("crosswalk_paint", 0xEDEAE0, 0.78),
        );
    }

    let spacing = if spec.lamp_spacing.is_finite() && spec.lamp_spacing > 0.1 {
        spec.lamp_spacing
    } else {
        8.0
    };
    let n_intervals = (len / spacing).floor() as usize;
    let lamp_stations: Vec<f64> = if n_intervals == 0 {
        vec![len * 0.5]
    } else {
        (0..=n_intervals)
            .map(|i| (i as f64) * spacing)
            .filter(|s| *s <= len + 1e-9)
            .collect()
    };
    let lamp_side_t = road_w * 0.5 + curb_w + side_w * 0.5;
    for (idx, s) in lamp_stations.iter().enumerate() {
        let base = start
            .add(dir.scale(*s))
            .add(right.scale(lamp_side_t))
            .add(Vec3::Y.scale(ground_y + curb_h));
        let mut lamp_mesh = Mesh::new();
        let mut base_part = primitives::cylinder_grounded(0.16, 0.12, 0.32, 10, 0);
        base_part.translate(base);
        lamp_mesh.merge(&base_part);
        let pole_h = 4.25;
        let mut pole = primitives::cylinder_grounded(0.07, 0.05, pole_h, 8, 0);
        pole.translate(base);
        lamp_mesh.merge(&pole);

        let toward_road = right.scale(-1.0);
        let arm_center = base
            .add(Vec3::Y.scale(pole_h - 0.16))
            .add(toward_road.scale(0.45));
        push_box_axes(
            &mut lamp_mesh,
            arm_center,
            0.5,
            0.05,
            0.05,
            right,
            Vec3::Y,
            dir,
            0,
        );
        let head_center = base
            .add(Vec3::Y.scale(pole_h - 0.22))
            .add(toward_road.scale(0.9));
        push_box_axes(
            &mut lamp_mesh,
            head_center,
            0.26,
            0.09,
            0.17,
            right,
            Vec3::Y,
            dir,
            0,
        );
        scene.add_part(
            format!("{}_{}_streetlamp_{}", spec.name, "lamp", idx),
            PartRole::Prop,
            lamp_mesh,
            Material::metal("streetlamp_metal", 0x262B2E, 0.42),
        );
    }

    anchors
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn json_num(v: f64) -> String {
    if !v.is_finite() {
        return "0.0".into();
    }
    let v = if v.abs() < 1e-12 { 0.0 } else { v };
    format!("{:.6}", v)
}

pub fn anchors_to_json(anchors: &[Anchor]) -> String {
    let mut out = String::new();
    out.push_str("{\"version\":1,\"anchors\":[");
    for (i, a) in anchors.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"kind\":\"{}\",\"pos\":[{},{},{}],\"forward\":[{},{},{}]}}",
            json_escape(&a.name),
            json_escape(&a.kind),
            json_num(a.pos.x),
            json_num(a.pos.y),
            json_num(a.pos.z),
            json_num(a.forward.x),
            json_num(a.forward.y),
            json_num(a.forward.z),
        );
    }
    out.push_str("]}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_grid(cols: usize, rows: usize) -> FacadeGrid {
        FacadeGrid::new(cols, rows, 2.0, 3.0)
    }

    #[test]
    fn facade_grid_refuses_overlapping_features() {
        let mut grid = simple_grid(4, 3);
        assert_eq!(grid.cells.len(), 12);
        assert!(grid.cells.iter().all(|c| matches!(c, CellFeature::SolidWall)));
        grid.place(1, 1, 2, 1, CellFeature::Window { recess: 0.15 })
            .unwrap();
        assert!(matches!(
            grid.cells[1 * 4 + 1],
            CellFeature::Window { recess } if (recess - 0.15).abs() < 1e-9
        ));
        assert!(matches!(
            grid.cells[1 * 4 + 2],
            CellFeature::Window { recess } if (recess - 0.15).abs() < 1e-9
        ));

        let err = grid
            .place(2, 1, 1, 1, CellFeature::Door { recess: 0.2 })
            .unwrap_err();
        assert!(err.contains("col=2"), "err was {}", err);
        assert!(err.contains("row=1"), "err was {}", err);

        let err_oob = grid
            .place(3, 0, 2, 1, CellFeature::Window { recess: 0.1 })
            .unwrap_err();
        assert!(err_oob.to_lowercase().contains("out of bounds"));

        grid.place(0, 0, 1, 1, CellFeature::Door { recess: 0.2 })
            .unwrap();
        grid.place(3, 2, 1, 1, CellFeature::Balcony { depth: 1.0 })
            .unwrap();
    }

    #[test]
    fn building_stacks_floor_bands_and_emits_anchors() {
        let mut lower = FacadeGrid::new(4, 1, 2.5, 3.2);
        lower
            .place(1, 0, 1, 1, CellFeature::Door { recess: 0.2 })
            .unwrap();
        lower
            .place(2, 0, 1, 1, CellFeature::Window { recess: 0.18 })
            .unwrap();
        let mut upper = FacadeGrid::new(4, 1, 2.5, 3.0);
        upper
            .place(0, 0, 1, 1, CellFeature::Balcony { depth: 1.1 })
            .unwrap();
        upper
            .place(3, 0, 1, 1, CellFeature::Window { recess: 0.16 })
            .unwrap();

        let spec = BuildingSpec {
            name: "hero".into(),
            origin: Vec3::new(1.0, 0.0, -2.0),
            width: 10.0,
            depth: 8.0,
            bands: vec![
                FloorBand {
                    name: "base".into(),
                    floors: 2,
                    floor_height: 3.2,
                    facade: lower,
                    wall_hex: 0xD9CDBA,
                    trim_hex: 0x4A4A48,
                },
                FloorBand {
                    name: "top".into(),
                    floors: 1,
                    floor_height: 3.0,
                    facade: upper,
                    wall_hex: 0xC2B9A8,
                    trim_hex: 0x353535,
                },
            ],
            parapet_height: 1.0,
        };

        let mut scene = Scene::new();
        let anchors = build_building(&spec, &mut scene);
        assert!(!scene.parts.is_empty());
        assert!(scene.total_triangles() > 100);
        assert!(anchors.iter().any(|a| a.kind == "DoorPivot"));
        assert!(anchors.iter().any(|a| a.kind == "RoofTerrace"));

        let mut max_y = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        for part in &scene.parts {
            let bb = part.mesh.aabb();
            assert!(bb.is_valid());
            max_y = max_y.max(bb.max.y);
            min_y = min_y.min(bb.min.y);
            for p in &part.mesh.positions {
                assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
            }
        }
        assert!(min_y >= -1e-6);
        assert!(max_y >= 2.0 * 3.2 + 3.0 + 0.9);
        let roof = anchors
            .iter()
            .find(|a| a.kind == "RoofTerrace")
            .unwrap();
        assert!((roof.pos.y - (2.0 * 3.2 + 3.0 + 0.16)).abs() < 1e-6);
    }

    #[test]
    fn window_cutout_creates_recessed_geometry_without_nan() {
        let mut grid = FacadeGrid::new(3, 1, 2.0, 3.0);
        grid.place(1, 0, 1, 1, CellFeature::Window { recess: 0.22 })
            .unwrap();
        let spec = BuildingSpec {
            name: "cutout".into(),
            origin: Vec3::ZERO,
            width: 6.0,
            depth: 5.0,
            bands: vec![FloorBand {
                name: "floor".into(),
                floors: 1,
                floor_height: 3.0,
                facade: grid,
                wall_hex: 0xE0D8CC,
                trim_hex: 0x333333,
            }],
            parapet_height: 0.5,
        };
        let mut scene = Scene::new();
        let _ = build_building(&spec, &mut scene);
        let mut saw_glass = false;
        let mut saw_frame = false;
        for part in &scene.parts {
            for p in &part.mesh.positions {
                assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
            }
            if part.name.contains("glass") {
                saw_glass = true;
                let bb = part.mesh.aabb();
                assert!(
                    bb.max.z < spec.depth * 0.5 - 0.1,
                    "glass should sit inside the front wall recess: max.z={}",
                    bb.max.z
                );
            }
            if part.name.contains("trim") {
                saw_frame = true;
            }
        }
        assert!(saw_glass, "expected recessed glass geometry");
        assert!(saw_frame, "expected window frame geometry");
        let json = anchors_to_json(&build_building(&spec, &mut Scene::new()));
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"kind\":\"DoorPivot\""));
        assert!(json.contains("\"kind\":\"RoofTerrace\""));
    }

    #[test]
    fn street_emits_walkable_sidewalks_and_lamps() {
        let spec = StreetSpec {
            name: "main".into(),
            start: Vec3::new(0.0, 0.0, 0.0),
            end: Vec3::new(24.0, 0.0, 0.0),
            road_width: 7.0,
            sidewalk_width: 2.0,
            curb_height: 0.16,
            lamp_spacing: 6.0,
        };
        let mut scene = Scene::new();
        let anchors = build_street(&spec, &mut scene);
        assert!(anchors.iter().any(|a| a.kind == "WalkSurface"));
        assert!(anchors.iter().any(|a| a.kind == "StreetCorner"));
        let has_left = scene
            .parts
            .iter()
            .any(|p| p.name.contains("sidewalk") && p.name.contains("left"));
        let has_right = scene
            .parts
            .iter()
            .any(|p| p.name.contains("sidewalk") && p.name.contains("right"));
        assert!(has_left && has_right);
        let lamp_count = scene
            .parts
            .iter()
            .filter(|p| p.name.contains("streetlamp"))
            .count();
        assert!(lamp_count >= 4, "expected evenly spaced lamps, got {}", lamp_count);
        assert!(scene.parts.iter().any(|p| p.name.contains("crosswalk")));
        assert!(scene.parts.iter().any(|p| p.name.contains("curb")));

        for part in &scene.parts {
            let bb = part.mesh.aabb();
            assert!(bb.is_valid());
            for p in &part.mesh.positions {
                assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
            }
        }
        let json = anchors_to_json(&anchors);
        assert!(json.contains("\"kind\":\"WalkSurface\""));
        assert!(json.contains("\"kind\":\"StreetCorner\""));
    }
}
