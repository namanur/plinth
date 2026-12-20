//! Pure-std binary glTF 2.0 (.glb) exporter for Plinth scenes.

use crate::Scene;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

fn pad4(buf: &mut Vec<u8>, byte: u8) {
    while buf.len() % 4 != 0 {
        buf.push(byte);
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

pub fn write_scene_glb(scene: &Scene, path: &Path) -> io::Result<()> {
    let mut est_bin = 0usize;
    for part in &scene.parts {
        let m = &part.mesh;
        if !m.positions.is_empty() && !m.triangles.is_empty() {
            est_bin += m.positions.len() * 12
                + m.normals.len() * 12
                + m.colors.len() * 16
                + m.triangles.len() * 12
                + 16;
        }
    }
    let mut bin: Vec<u8> = Vec::with_capacity(est_bin);
    let n_parts = scene.parts.len();
    let mut buffer_views: Vec<String> = Vec::with_capacity(n_parts * 4);
    let mut accessors: Vec<String> = Vec::with_capacity(n_parts * 4);
    let mut materials: Vec<String> = Vec::with_capacity(n_parts);
    let mut meshes: Vec<String> = Vec::with_capacity(n_parts);
    let mut nodes: Vec<String> = Vec::with_capacity(n_parts);
    let mut root_node_indices: Vec<usize> = Vec::with_capacity(n_parts);

    for (part_idx, part) in scene.parts.iter().enumerate() {
        let m = &part.mesh;
        if m.positions.is_empty() || m.triangles.is_empty() {
            continue;
        }

        // Material
        let mat_idx = materials.len();
        let bc = part.material.base_color;
        materials.push(format!(
            "{{\"name\":\"{}\",\"doubleSided\":{},\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{:.5},{:.5},{:.5},{:.5}],\"metallicFactor\":{:.4},\"roughnessFactor\":{:.4}}}}}",
            escape_json(&part.material.name),
            part.material.double_sided,
            bc[0], bc[1], bc[2], bc[3],
            part.material.metallic,
            part.material.roughness
        ));

        // 1. Positions
        pad4(&mut bin, 0);
        let pos_offset = bin.len();
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for p in &m.positions {
            let a = p.to_f32_array();
            for k in 0..3 {
                min_p[k] = min_p[k].min(a[k]);
                max_p[k] = max_p[k].max(a[k]);
                bin.extend_from_slice(&a[k].to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_offset;
        let pos_bv = buffer_views.len();
        buffer_views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}}",
            pos_offset, pos_len
        ));
        let pos_acc = accessors.len();
        accessors.push(format!(
            "{{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[{:.6},{:.6},{:.6}],\"max\":[{:.6},{:.6},{:.6}]}}",
            pos_bv, m.positions.len(), min_p[0], min_p[1], min_p[2], max_p[0], max_p[1], max_p[2]
        ));

        // 2. Normals
        pad4(&mut bin, 0);
        let nrm_offset = bin.len();
        for n in &m.normals {
            let a = n.to_f32_array();
            for k in 0..3 {
                bin.extend_from_slice(&a[k].to_le_bytes());
            }
        }
        let nrm_len = bin.len() - nrm_offset;
        let nrm_bv = buffer_views.len();
        buffer_views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}}",
            nrm_offset, nrm_len
        ));
        let nrm_acc = accessors.len();
        accessors.push(format!(
            "{{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}}",
            nrm_bv, m.normals.len()
        ));

        // 3. Vertex Colors (COLOR_0)
        pad4(&mut bin, 0);
        let col_offset = bin.len();
        for c in &m.colors {
            for k in 0..4 {
                bin.extend_from_slice(&c[k].to_le_bytes());
            }
        }
        let col_len = bin.len() - col_offset;
        let col_bv = buffer_views.len();
        buffer_views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}}",
            col_offset, col_len
        ));
        let col_acc = accessors.len();
        accessors.push(format!(
            "{{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC4\"}}",
            col_bv, m.colors.len()
        ));

        // 4. Indices (u32)
        pad4(&mut bin, 0);
        let idx_offset = bin.len();
        for tri in &m.triangles {
            for &idx in tri {
                bin.extend_from_slice(&idx.to_le_bytes());
            }
        }
        let idx_len = bin.len() - idx_offset;
        let idx_bv = buffer_views.len();
        buffer_views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34963}}",
            idx_offset, idx_len
        ));
        let idx_acc = accessors.len();
        accessors.push(format!(
            "{{\"bufferView\":{},\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
            idx_bv,
            m.triangles.len() * 3
        ));

        let mesh_idx = meshes.len();
        meshes.push(format!(
            "{{\"name\":\"{}_mesh\",\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"COLOR_0\":{}}},\"indices\":{},\"material\":{}}}]}}",
            escape_json(&part.name),
            pos_acc,
            nrm_acc,
            col_acc,
            idx_acc,
            mat_idx
        ));

        let node_idx = nodes.len();
        let role_str = format!("{:?}", part.role);
        nodes.push(format!(
            "{{\"name\":\"{}\",\"mesh\":{},\"extras\":{{\"role\":\"{}\",\"partIndex\":{}}}}}",
            escape_json(&part.name),
            mesh_idx,
            role_str,
            part_idx
        ));
        root_node_indices.push(node_idx);
    }

    pad4(&mut bin, 0);
    let root_nodes_str = root_node_indices
        .iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");

    let json_str = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"Plinth 0.1.0\"}},\"scene\":0,\"scenes\":[{{\"name\":\"PlinthScene\",\"nodes\":[{}]}}],\"nodes\":[{}],\"meshes\":[{}],\"materials\":[{}],\"accessors\":[{}],\"bufferViews\":[{}],\"buffers\":[{{\"byteLength\":{}}}]}}",
        root_nodes_str,
        nodes.join(","),
        meshes.join(","),
        materials.join(","),
        accessors.join(","),
        buffer_views.join(","),
        bin.len()
    );

    let mut json_bytes = json_str.into_bytes();
    pad4(&mut json_bytes, b' ');

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut file = File::create(path)?;
    // GLB header
    file.write_all(&0x46546C67u32.to_le_bytes())?; // "glTF"
    file.write_all(&2u32.to_le_bytes())?; // version 2
    file.write_all(&(total_len as u32).to_le_bytes())?;
    // JSON chunk
    file.write_all(&(json_bytes.len() as u32).to_le_bytes())?;
    file.write_all(&0x4E4F534Au32.to_le_bytes())?; // "JSON"
    file.write_all(&json_bytes)?;
    // BIN chunk
    file.write_all(&(bin.len() as u32).to_le_bytes())?;
    file.write_all(&0x004E4942u32.to_le_bytes())?; // "BIN\0"
    file.write_all(&bin)?;
    Ok(())
}
