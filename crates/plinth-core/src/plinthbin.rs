//! Safe, zero-dependency, zero-`unsafe`, alignment-agnostic `.plinthbin` scene container.
//!
//! Header (32 bytes, little-endian):
//! - `magic`:       `[u8; 8]` = `*b"PLINTH01"`
//! - `version`:     `u32` = `1`
//! - `part_count`:  `u32`
//! - `total_verts`: `u32`
//! - `total_tris`:  `u32`
//! - `checksum`:    `u64` (FNV-1a 64-bit over payload bytes after header)

use crate::{fnv1a_64_bytes, Material, Mesh, PartRole, Scene, ScenePart, Vec3, FNV1A_64_OFFSET};

const MAGIC: [u8; 8] = *b"PLINTH01";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 32;
pub const MAX_PARTS: usize = 65_536;
pub const MAX_VERTS: usize = 16_777_216;
pub const MAX_TRIS: usize = 16_777_216;
const MAX_NAME_BYTES: usize = 65_536;

fn role_to_u8(r: PartRole) -> u8 {
    match r {
        PartRole::Solid => 0,
        PartRole::Floor => 1,
        PartRole::Wall => 2,
        PartRole::Roof => 3,
        PartRole::Prop => 4,
        PartRole::Foliage => 5,
    }
}

fn role_from_u8(v: u8) -> Result<PartRole, String> {
    match v {
        0 => Ok(PartRole::Solid),
        1 => Ok(PartRole::Floor),
        2 => Ok(PartRole::Wall),
        3 => Ok(PartRole::Roof),
        4 => Ok(PartRole::Prop),
        5 => Ok(PartRole::Foliage),
        _ => Err(format!("invalid PartRole tag: {v}")),
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("plinthbin offset overflow")?;
        if end > self.buf.len() {
            return Err("plinthbin unexpected EOF".into());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.read_u32()?))
    }
}

/// Serializes a `Scene` into the `.plinthbin` little-endian binary format.
pub fn write_scene_plinthbin(scene: &Scene) -> Vec<u8> {
    assert!(scene.parts.len() <= MAX_PARTS, "part count exceeds MAX_PARTS");
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut payload_cap = 0usize;
    for p in &scene.parts {
        let vc = p.mesh.positions.len();
        let tc = p.mesh.triangles.len();
        assert_eq!(p.mesh.normals.len(), vc, "normals length must match positions");
        assert_eq!(p.mesh.colors.len(), vc, "colors length must match positions");
        assert!(p.name.len() <= MAX_NAME_BYTES, "part name exceeds MAX_NAME_BYTES");
        total_verts = total_verts.checked_add(vc).expect("vertex count overflow");
        total_tris = total_tris.checked_add(tc).expect("triangle count overflow");
        payload_cap += 4 + p.name.len() + 4 + 16 + 8 + 8 + vc * 40 + tc * 12;
    }
    assert!(total_verts <= MAX_VERTS, "total_verts exceeds MAX_VERTS");
    assert!(total_tris <= MAX_TRIS, "total_tris exceeds MAX_TRIS");

    let mut out = Vec::with_capacity(HEADER_LEN + payload_cap);
    out.resize(HEADER_LEN, 0);
    for p in &scene.parts {
        let vc = p.mesh.positions.len();
        let tc = p.mesh.triangles.len();
        out.extend_from_slice(&(p.name.len() as u32).to_le_bytes());
        out.extend_from_slice(p.name.as_bytes());
        out.push(role_to_u8(p.role));
        out.push(u8::from(p.material.double_sided));
        out.extend_from_slice(&0u16.to_le_bytes());
        for &c in &p.material.base_color {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(&p.material.metallic.to_le_bytes());
        out.extend_from_slice(&p.material.roughness.to_le_bytes());
        out.extend_from_slice(&(vc as u32).to_le_bytes());
        out.extend_from_slice(&(tc as u32).to_le_bytes());
        let mut vbuf = [0u8; 40];
        for i in 0..vc {
            let pos = p.mesh.positions[i].to_f32_array();
            let nrm = p.mesh.normals[i].to_f32_array();
            let col = p.mesh.colors[i];
            vbuf[0..4].copy_from_slice(&pos[0].to_le_bytes());
            vbuf[4..8].copy_from_slice(&pos[1].to_le_bytes());
            vbuf[8..12].copy_from_slice(&pos[2].to_le_bytes());
            vbuf[12..16].copy_from_slice(&nrm[0].to_le_bytes());
            vbuf[16..20].copy_from_slice(&nrm[1].to_le_bytes());
            vbuf[20..24].copy_from_slice(&nrm[2].to_le_bytes());
            vbuf[24..28].copy_from_slice(&col[0].to_le_bytes());
            vbuf[28..32].copy_from_slice(&col[1].to_le_bytes());
            vbuf[32..36].copy_from_slice(&col[2].to_le_bytes());
            vbuf[36..40].copy_from_slice(&col[3].to_le_bytes());
            out.extend_from_slice(&vbuf);
        }
        let mut tbuf = [0u8; 12];
        for &[a, b, c] in &p.mesh.triangles {
            assert!((a as usize) < vc && (b as usize) < vc && (c as usize) < vc);
            tbuf[0..4].copy_from_slice(&a.to_le_bytes());
            tbuf[4..8].copy_from_slice(&b.to_le_bytes());
            tbuf[8..12].copy_from_slice(&c.to_le_bytes());
            out.extend_from_slice(&tbuf);
        }
    }

    let checksum = fnv1a_64_bytes(FNV1A_64_OFFSET, &out[HEADER_LEN..]);
    out[0..8].copy_from_slice(&MAGIC);
    out[8..12].copy_from_slice(&VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&(scene.parts.len() as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(total_verts as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(total_tris as u32).to_le_bytes());
    out[24..32].copy_from_slice(&checksum.to_le_bytes());
    out
}

/// Deserializes and validates a `.plinthbin` buffer into a `Scene`.
pub fn read_scene_plinthbin(bytes: &[u8]) -> Result<Scene, String> {
    let mut r = Reader { buf: bytes, pos: 0 };
    if r.take(8)? != MAGIC {
        return Err("invalid plinthbin magic".into());
    }
    let version = r.read_u32()?;
    if version != VERSION {
        return Err(format!("unsupported plinthbin version: {version}"));
    }
    let part_count = r.read_u32()? as usize;
    let total_verts = r.read_u32()? as usize;
    let total_tris = r.read_u32()? as usize;
    let expected_checksum = r.read_u64()?;
    if part_count > MAX_PARTS || total_verts > MAX_VERTS || total_tris > MAX_TRIS {
        return Err("plinthbin header counts exceed upper bounds".into());
    }

    let actual_checksum = fnv1a_64_bytes(FNV1A_64_OFFSET, &bytes[HEADER_LEN..]);
    if actual_checksum != expected_checksum {
        return Err(format!(
            "plinthbin checksum mismatch: expected {expected_checksum:#018x}, got {actual_checksum:#018x}"
        ));
    }

    let mut parts = Vec::with_capacity(part_count.min(4096));
    let mut sum_verts = 0usize;
    let mut sum_tris = 0usize;
    for _ in 0..part_count {
        let name_len = r.read_u32()? as usize;
        if name_len > MAX_NAME_BYTES {
            return Err("part name exceeds MAX_NAME_BYTES".into());
        }
        let name = std::str::from_utf8(r.take(name_len)?)
            .map_err(|_| "invalid UTF-8 part name".to_string())?
            .to_owned();
        let role = role_from_u8(r.read_u8()?)?;
        let double_sided = match r.read_u8()? {
            0 => false,
            1 => true,
            v => return Err(format!("invalid double_sided byte: {v}")),
        };
        if r.read_u16()? != 0 {
            return Err("non-zero plinthbin padding".into());
        }
        let base_color = [r.read_f32()?, r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let metallic = r.read_f32()?;
        let roughness = r.read_f32()?;
        let vc = r.read_u32()? as usize;
        let tc = r.read_u32()? as usize;
        sum_verts = sum_verts.checked_add(vc).ok_or("vertex sum overflow")?;
        sum_tris = sum_tris.checked_add(tc).ok_or("triangle sum overflow")?;
        if sum_verts > total_verts || sum_tris > total_tris {
            return Err("plinthbin part counts exceed header totals".into());
        }
        let v_bytes = vc.checked_mul(40).ok_or("vertex byte size overflow")?;
        let t_bytes = tc.checked_mul(12).ok_or("triangle byte size overflow")?;
        let rem = bytes.len() - r.pos;
        if v_bytes.checked_add(t_bytes).ok_or("part byte size overflow")? > rem {
            return Err("plinthbin part payload truncated".into());
        }

        let mut mesh = Mesh {
            positions: Vec::with_capacity(vc),
            normals: Vec::with_capacity(vc),
            colors: Vec::with_capacity(vc),
            triangles: Vec::with_capacity(tc),
            material_ids: vec![0u32; tc],
        };
        let v_slice = r.take(v_bytes)?;
        for ch in v_slice.chunks_exact(40) {
            let f = |off: usize| f32::from_le_bytes(ch[off..off + 4].try_into().unwrap());
            mesh.positions.push(Vec3::new(f(0) as f64, f(4) as f64, f(8) as f64));
            mesh.normals.push(Vec3::new(f(12) as f64, f(16) as f64, f(20) as f64));
            mesh.colors.push([f(24), f(28), f(32), f(36)]);
        }
        let vc_u32 = vc as u32;
        let t_slice = r.take(t_bytes)?;
        for ch in t_slice.chunks_exact(12) {
            let a = u32::from_le_bytes(ch[0..4].try_into().unwrap());
            let b = u32::from_le_bytes(ch[4..8].try_into().unwrap());
            let c = u32::from_le_bytes(ch[8..12].try_into().unwrap());
            if a >= vc_u32 || b >= vc_u32 || c >= vc_u32 {
                return Err("plinthbin triangle index out of range".into());
            }
            mesh.triangles.push([a, b, c]);
        }

        let material = Material {
            name: name.clone(),
            base_color,
            roughness,
            metallic,
            emissive: [0.0; 3],
            opacity: 1.0,
            double_sided,
        };
        parts.push(ScenePart {
            name,
            role,
            mesh,
            material,
        });
    }
    if sum_verts != total_verts || sum_tris != total_tris || r.pos != bytes.len() {
        return Err("plinthbin length or count mismatch".into());
    }
    Ok(Scene { parts })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn plinthbin_round_trip_and_tamper_rejection() {
        let mut scene = Scene::new();
        let mut box_m = primitives::box_grounded(2.0, 3.0, 1.5, 0);
        box_m.colors[0] = [0.25, 0.5, 0.75, 1.0];
        scene.add_part("tower", PartRole::Wall, box_m, Material::metal("steel", 0xAABBCC, 0.3));
        let mut leaf_m = primitives::box_grounded(0.5, 0.5, 0.5, 0);
        leaf_m.translate(Vec3::new(4.0, 1.0, -2.0));
        scene.add_part("canopy", PartRole::Foliage, leaf_m, Material::foliage("leaf", 0x228833));

        let bytes = write_scene_plinthbin(&scene);
        assert_eq!(&bytes[0..8], &MAGIC);
        let decoded = read_scene_plinthbin(&bytes).expect("round-trip decode");
        assert_eq!(decoded.parts.len(), 2);
        assert_eq!(decoded.parts[0].name, "tower");
        assert_eq!(decoded.parts[0].role, PartRole::Wall);
        assert_eq!(decoded.parts[0].material.metallic, 0.85);
        assert!(!decoded.parts[0].material.double_sided);
        assert_eq!(decoded.parts[0].mesh.colors[0], [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(decoded.parts[1].role, PartRole::Foliage);
        assert!(decoded.parts[1].material.double_sided);
        assert_eq!(decoded.total_vertices(), scene.total_vertices());
        assert_eq!(decoded.total_triangles(), scene.total_triangles());

        // Tampered payload byte must fail checksum verification.
        let mut bad = bytes.clone();
        bad[HEADER_LEN + 5] ^= 0x01;
        assert!(read_scene_plinthbin(&bad).is_err());

        // Bad magic rejected.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(read_scene_plinthbin(&bad_magic).is_err());

        // Trailing byte rejected (even with valid checksum).
        let mut trailing = bytes;
        trailing.push(0);
        let new_ck = fnv1a_64_bytes(FNV1A_64_OFFSET, &trailing[HEADER_LEN..]);
        trailing[24..32].copy_from_slice(&new_ck.to_le_bytes());
        assert!(read_scene_plinthbin(&trailing).is_err());
    }
}
