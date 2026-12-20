//! Pure-std binary glTF 2.0 (.glb) exporter and importer for Plinth scenes.

use crate::{push_json_str, Material, Mesh, PartRole, Scene, ScenePart, Vec3};
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const GLB_CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"
const MAX_JSON_DEPTH: usize = 64;
const MAX_JSON_ELEMENTS: usize = 4_000_000;
const MAX_NODE_VISITS: usize = 1_000_000;
const MAX_PARTS: usize = 65_536;
const MAX_VERTS: usize = 16_777_216;
const MAX_TRIS: usize = 16_777_216;

fn pad4(buf: &mut Vec<u8>, byte: u8) {
    while buf.len() % 4 != 0 {
        buf.push(byte);
    }
}

fn json_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    push_json_str(&mut out, s);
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
            "{{\"name\":{},\"doubleSided\":{},\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{:.5},{:.5},{:.5},{:.5}],\"metallicFactor\":{:.4},\"roughnessFactor\":{:.4}}}}}",
            json_quoted(&part.material.name),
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
            "{{\"name\":{},\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"COLOR_0\":{}}},\"indices\":{},\"material\":{}}}]}}",
            json_quoted(&format!("{}_mesh", part.name)),
            pos_acc,
            nrm_acc,
            col_acc,
            idx_acc,
            mat_idx
        ));

        let node_idx = nodes.len();
        let role_str = format!("{:?}", part.role);
        nodes.push(format!(
            "{{\"name\":{},\"mesh\":{},\"extras\":{{\"role\":\"{}\",\"partIndex\":{}}}}}",
            json_quoted(&part.name),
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

// ---------------------------------------------------------------------------
// Zero-dependency, zero-unsafe binary glTF 2.0 (.glb) reader
// ---------------------------------------------------------------------------

pub(crate) enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub(crate) fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub(crate) fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            JsonVal::Obj(entries) => Some(entries),
            _ => None,
        }
    }
    pub(crate) fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v),
            _ => None,
        }
    }
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }
    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }
    pub(crate) fn as_usize(&self) -> Option<usize> {
        let n = self.as_f64()?;
        if n < 0.0 || n.fract() != 0.0 || n > (usize::MAX as f64) {
            return None;
        }
        Some(n as usize)
    }
}

pub(crate) fn parse_json(src: &[u8]) -> Result<JsonVal, String> {
    let mut parser = JsonParser {
        src,
        pos: 0,
        remaining_elements: MAX_JSON_ELEMENTS,
    };
    let val = parser.parse_val(0)?;
    parser.skip_ws();
    if parser.pos != src.len() {
        return Err(format!("JSON trailing bytes at {}", parser.pos));
    }
    Ok(val)
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
    remaining_elements: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), String> {
        if self.peek() == Some(b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("JSON expected '{}' at byte {}", b as char, self.pos))
        }
    }

    fn parse_val(&mut self, depth: usize) -> Result<JsonVal, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".into());
        }
        if self.remaining_elements == 0 {
            return Err("JSON element limit exceeded".into());
        }
        self.remaining_elements -= 1;
        self.skip_ws();
        match self.peek().ok_or("JSON unexpected EOF")? {
            b'{' => {
                self.pos += 1;
                let mut entries = Vec::new();
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                loop {
                    self.skip_ws();
                    let key = self.parse_str()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    let val = self.parse_val(depth + 1)?;
                    entries.push((key, val));
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(JsonVal::Obj(entries));
                        }
                        _ => return Err("JSON expected ',' or '}'".into()),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                loop {
                    items.push(self.parse_val(depth + 1)?);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(JsonVal::Arr(items));
                        }
                        _ => return Err("JSON expected ',' or ']'".into()),
                    }
                }
            }
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => self.parse_lit(b"true", JsonVal::Bool(true)),
            b'f' => self.parse_lit(b"false", JsonVal::Bool(false)),
            b'n' => self.parse_lit(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => Ok(JsonVal::Num(self.parse_num()?)),
            c => Err(format!("JSON unexpected byte {c:#x} at {}", self.pos)),
        }
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        let end = self.pos.checked_add(lit.len()).ok_or("JSON EOF")?;
        if self.src.get(self.pos..end) == Some(lit) {
            self.pos = end;
            Ok(val)
        } else {
            Err("JSON invalid literal".into())
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let end = self.pos.checked_add(4).ok_or("JSON short \\u escape")?;
        let s = self
            .src
            .get(self.pos..end)
            .ok_or("JSON short \\u escape")?;
        let hex = std::str::from_utf8(s).map_err(|_| "JSON invalid \\u escape")?;
        self.pos = end;
        u16::from_str_radix(hex, 16).map_err(|_| "JSON invalid \\u hex".into())
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.src.get(self.pos).ok_or("JSON truncated escape")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&u1) {
                            if self.src.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("JSON unpaired high surrogate".into());
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err("JSON invalid low surrogate".into());
                            }
                            let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            char::from_u32(cp).ok_or("JSON invalid codepoint")?
                        } else {
                            char::from_u32(u1 as u32).ok_or("JSON invalid codepoint")?
                        };
                        out.push(ch);
                    }
                    _ => return Err("JSON unknown escape".into()),
                }
            } else if b < 0x80 {
                if b < 0x20 {
                    return Err("JSON unescaped control character".into());
                }
                out.push(b as char);
                self.pos += 1;
            } else {
                let start = self.pos;
                while self.pos < self.src.len() && self.src[self.pos] >= 0x80 {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| "JSON invalid UTF-8")?;
                out.push_str(s);
            }
        }
        Err("JSON unterminated string".into())
    }

    fn parse_num(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|_| "JSON bad num")?;
        let n = s.parse::<f64>().map_err(|_| format!("JSON invalid number: {s}"))?;
        if !n.is_finite() {
            return Err("JSON non-finite number".into());
        }
        Ok(n)
    }
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let end = off.checked_add(4).ok_or("GLB offset overflow")?;
    let b = buf.get(off..end).ok_or("GLB unexpected EOF")?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let end = off.checked_add(2).ok_or("GLB offset overflow")?;
    let b = buf.get(off..end).ok_or("GLB unexpected EOF")?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_f32_le(buf: &[u8], off: usize) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32_le(buf, off)?))
}

struct AccessorView<'a> {
    start: usize,
    stride: usize,
    count: usize,
    comp_type: u32,
    ty: &'a str,
}

fn open_accessor<'a>(
    root: &'a JsonVal,
    bin_len: usize,
    acc_idx: usize,
) -> Result<AccessorView<'a>, String> {
    let acc = root
        .get("accessors")
        .and_then(|v| v.as_arr())
        .and_then(|a| a.get(acc_idx))
        .ok_or_else(|| format!("missing accessor {acc_idx}"))?;
    if acc.get("sparse").is_some() {
        return Err("sparse glTF accessors are unsupported".into());
    }
    let bv_idx = acc
        .get("bufferView")
        .and_then(JsonVal::as_usize)
        .ok_or("accessor missing bufferView")?;
    let bv = root
        .get("bufferViews")
        .and_then(|v| v.as_arr())
        .and_then(|a| a.get(bv_idx))
        .ok_or_else(|| format!("missing bufferView {bv_idx}"))?;
    if bv.get("buffer").and_then(JsonVal::as_usize).unwrap_or(0) != 0 {
        return Err("GLB bufferView references non-zero buffer".into());
    }
    let comp_type = acc
        .get("componentType")
        .and_then(JsonVal::as_usize)
        .ok_or("accessor missing componentType")? as u32;
    let ty = acc.get("type").and_then(JsonVal::as_str).ok_or("accessor missing type")?;
    let count = acc.get("count").and_then(JsonVal::as_usize).ok_or("accessor missing count")?;
    let elem_bytes = match (comp_type, ty) {
        (5121, "SCALAR") => 1usize,
        (5123, "SCALAR") => 2,
        (5125, "SCALAR") => 4,
        (5126, "VEC3") => 12,
        (5126, "VEC4") => 16,
        (5121, "VEC3") => 3,
        (5121, "VEC4") => 4,
        (5123, "VEC3") => 6,
        (5123, "VEC4") => 8,
        _ => return Err(format!("unsupported accessor format: {comp_type} {ty}")),
    };
    let bv_off = bv.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
    let bv_len = bv
        .get("byteLength")
        .and_then(JsonVal::as_usize)
        .ok_or("bufferView missing byteLength")?;
    let bv_end = bv_off.checked_add(bv_len).ok_or("bufferView offset overflow")?;
    if bv_end > bin_len {
        return Err("bufferView extends past BIN chunk".into());
    }
    let acc_off = acc.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
    let stride = bv.get("byteStride").and_then(JsonVal::as_usize).unwrap_or(elem_bytes);
    if stride < elem_bytes {
        return Err("bufferView byteStride smaller than element size".into());
    }
    if count > 0 {
        let last_off = acc_off
            .checked_add((count - 1).checked_mul(stride).ok_or("accessor span overflow")?)
            .and_then(|o| o.checked_add(elem_bytes))
            .ok_or("accessor span overflow")?;
        if last_off > bv_len {
            return Err("accessor extends past bufferView".into());
        }
    }
    let start = bv_off.checked_add(acc_off).ok_or("accessor start overflow")?;
    Ok(AccessorView {
        start,
        stride,
        count,
        comp_type,
        ty,
    })
}

fn mat4_identity() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn mat4_mul(a: [f64; 16], b: [f64; 16]) -> [f64; 16] {
    let mut out = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum();
        }
    }
    out
}

fn node_local_mat4(node: &JsonVal) -> Result<[f64; 16], String> {
    if let Some(arr) = node.get("matrix").and_then(JsonVal::as_arr) {
        if arr.len() != 16 {
            return Err("node matrix must have 16 elements".into());
        }
        let mut m = [0.0; 16];
        for i in 0..16 {
            m[i] = arr[i].as_f64().ok_or("invalid node matrix element")?;
        }
        return Ok(m);
    }
    let t = match node.get("translation").and_then(JsonVal::as_arr) {
        Some(a) if a.len() == 3 => [
            a[0].as_f64().ok_or("bad tx")?,
            a[1].as_f64().ok_or("bad ty")?,
            a[2].as_f64().ok_or("bad tz")?,
        ],
        Some(_) => return Err("node translation must have 3 elements".into()),
        None => [0.0, 0.0, 0.0],
    };
    let s = match node.get("scale").and_then(JsonVal::as_arr) {
        Some(a) if a.len() == 3 => [
            a[0].as_f64().ok_or("bad sx")?,
            a[1].as_f64().ok_or("bad sy")?,
            a[2].as_f64().ok_or("bad sz")?,
        ],
        Some(_) => return Err("node scale must have 3 elements".into()),
        None => [1.0, 1.0, 1.0],
    };
    let [qx, qy, qz, qw] = match node.get("rotation").and_then(JsonVal::as_arr) {
        Some(a) if a.len() == 4 => [
            a[0].as_f64().ok_or("bad qx")?,
            a[1].as_f64().ok_or("bad qy")?,
            a[2].as_f64().ok_or("bad qz")?,
            a[3].as_f64().ok_or("bad qw")?,
        ],
        Some(_) => return Err("node rotation must have 4 elements".into()),
        None => [0.0, 0.0, 0.0, 1.0],
    };
    let (xx, yy, zz) = (qx * qx, qy * qy, qz * qz);
    let (xy, xz, yz) = (qx * qy, qx * qz, qy * qz);
    let (wx, wy, wz) = (qw * qx, qw * qy, qw * qz);
    Ok([
        (1.0 - 2.0 * (yy + zz)) * s[0],
        (2.0 * (xy + wz)) * s[0],
        (2.0 * (xz - wy)) * s[0],
        0.0,
        (2.0 * (xy - wz)) * s[1],
        (1.0 - 2.0 * (xx + zz)) * s[1],
        (2.0 * (yz + wx)) * s[1],
        0.0,
        (2.0 * (xz + wy)) * s[2],
        (2.0 * (yz - wx)) * s[2],
        (1.0 - 2.0 * (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ])
}

fn transform_pos(m: &[f64; 16], p: Vec3) -> Vec3 {
    Vec3::new(
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
    )
}

fn transform_nrm(m: &[f64; 16], n: Vec3) -> Vec3 {
    // Cofactor (adjugate-transpose) of upper 3x3 handles non-uniform scale cleanly.
    let c00 = m[5] * m[10] - m[9] * m[6];
    let c01 = -(m[1] * m[10] - m[9] * m[2]);
    let c02 = m[1] * m[6] - m[5] * m[2];
    let c10 = -(m[4] * m[10] - m[8] * m[6]);
    let c11 = m[0] * m[10] - m[8] * m[2];
    let c12 = -(m[0] * m[6] - m[4] * m[2]);
    let c20 = m[4] * m[9] - m[8] * m[5];
    let c21 = -(m[0] * m[9] - m[8] * m[1]);
    let c22 = m[0] * m[5] - m[4] * m[1];
    Vec3::new(
        c00 * n.x + c10 * n.y + c20 * n.z,
        c01 * n.x + c11 * n.y + c21 * n.z,
        c02 * n.x + c12 * n.y + c22 * n.z,
    )
    .normalize()
}

fn parse_role(node: &JsonVal) -> PartRole {
    match node
        .get("extras")
        .and_then(|e| e.get("role"))
        .and_then(JsonVal::as_str)
    {
        Some("Floor") => PartRole::Floor,
        Some("Wall") => PartRole::Wall,
        Some("Roof") => PartRole::Roof,
        Some("Prop") => PartRole::Prop,
        Some("Foliage") => PartRole::Foliage,
        _ => PartRole::Solid,
    }
}

fn parse_material(root: &JsonVal, mat_idx: Option<usize>, fallback_name: &str) -> Material {
    let mat = mat_idx.and_then(|i| {
        root.get("materials")
            .and_then(JsonVal::as_arr)
            .and_then(|a| a.get(i))
    });
    let Some(m) = mat else {
        return Material::matte(fallback_name, 0xCCCCCC, 0.7);
    };
    let name = m.get("name").and_then(JsonVal::as_str).unwrap_or(fallback_name);
    let double_sided = m.get("doubleSided").and_then(JsonVal::as_bool).unwrap_or(false);
    let pbr = m.get("pbrMetallicRoughness");
    let mut base_color = [1.0f32; 4];
    if let Some(arr) = pbr
        .and_then(|p| p.get("baseColorFactor"))
        .and_then(JsonVal::as_arr)
    {
        if arr.len() == 4 {
            for k in 0..4 {
                base_color[k] = arr[k].as_f64().unwrap_or(1.0) as f32;
            }
        }
    }
    let metallic = pbr
        .and_then(|p| p.get("metallicFactor"))
        .and_then(JsonVal::as_f64)
        .unwrap_or(1.0) as f32;
    let roughness = pbr
        .and_then(|p| p.get("roughnessFactor"))
        .and_then(JsonVal::as_f64)
        .unwrap_or(1.0) as f32;
    Material {
        name: name.to_owned(),
        base_color,
        roughness: roughness.clamp(0.04, 1.0),
        metallic: metallic.clamp(0.0, 1.0),
        emissive: [0.0; 3],
        opacity: 1.0,
        double_sided,
    }
}

fn emit_mesh_node(
    root: &JsonVal,
    bin: &[u8],
    mesh_idx: usize,
    base_name: &str,
    role: PartRole,
    world: &[f64; 16],
    scene: &mut Scene,
    totals: &mut (usize, usize),
) -> Result<(), String> {
    let mesh_val = root
        .get("meshes")
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.get(mesh_idx))
        .ok_or_else(|| format!("missing mesh {mesh_idx}"))?;
    let prims = mesh_val
        .get("primitives")
        .and_then(JsonVal::as_arr)
        .ok_or("mesh missing primitives")?;
    let is_id = *world == mat4_identity();

    for (pi, prim) in prims.iter().enumerate() {
        if scene.parts.len() >= MAX_PARTS {
            return Err("GLB part count exceeds MAX_PARTS".into());
        }
        if let Some(mode) = prim.get("mode").and_then(JsonVal::as_usize) {
            if mode != 4 {
                return Err(format!("unsupported glTF primitive mode: {mode}"));
            }
        }
        let attrs = prim.get("attributes").ok_or("primitive missing attributes")?;
        let pos_acc = attrs
            .get("POSITION")
            .and_then(JsonVal::as_usize)
            .ok_or("primitive missing POSITION")?;
        let pos_view = open_accessor(root, bin.len(), pos_acc)?;
        if pos_view.comp_type != 5126 || pos_view.ty != "VEC3" {
            return Err("POSITION must be f32 VEC3".into());
        }
        let vc = pos_view.count;
        totals.0 = totals.0.checked_add(vc).ok_or("vertex count overflow")?;
        if totals.0 > MAX_VERTS {
            return Err("GLB vertex count exceeds MAX_VERTS".into());
        }
        let mut positions = Vec::with_capacity(vc);
        for i in 0..vc {
            let off = pos_view.start + i * pos_view.stride;
            let p = Vec3::new(
                read_f32_le(bin, off)? as f64,
                read_f32_le(bin, off + 4)? as f64,
                read_f32_le(bin, off + 8)? as f64,
            );
            positions.push(if is_id { p } else { transform_pos(world, p) });
        }

        let nrm_view = if let Some(nrm_acc) = attrs.get("NORMAL").and_then(JsonVal::as_usize) {
            let nv = open_accessor(root, bin.len(), nrm_acc)?;
            if nv.comp_type != 5126 || nv.ty != "VEC3" || nv.count != vc {
                return Err("NORMAL must be f32 VEC3 matching POSITION count".into());
            }
            Some(nv)
        } else {
            None
        };
        let has_normals = nrm_view.is_some();
        let mut normals = if let Some(nv) = nrm_view {
            let mut out = Vec::with_capacity(vc);
            for i in 0..vc {
                let off = nv.start + i * nv.stride;
                let n = Vec3::new(
                    read_f32_le(bin, off)? as f64,
                    read_f32_le(bin, off + 4)? as f64,
                    read_f32_le(bin, off + 8)? as f64,
                );
                out.push(if is_id { n } else { transform_nrm(world, n) });
            }
            out
        } else {
            Vec::new()
        };

        let colors = if let Some(col_acc) = attrs.get("COLOR_0").and_then(JsonVal::as_usize) {
            let cv = open_accessor(root, bin.len(), col_acc)?;
            if cv.count != vc {
                return Err("COLOR_0 count mismatch".into());
            }
            let mut out = Vec::with_capacity(vc);
            for i in 0..vc {
                let off = cv.start + i * cv.stride;
                let c = match (cv.comp_type, cv.ty) {
                    (5126, "VEC4") => [
                        read_f32_le(bin, off)?,
                        read_f32_le(bin, off + 4)?,
                        read_f32_le(bin, off + 8)?,
                        read_f32_le(bin, off + 12)?,
                    ],
                    (5126, "VEC3") => [
                        read_f32_le(bin, off)?,
                        read_f32_le(bin, off + 4)?,
                        read_f32_le(bin, off + 8)?,
                        1.0,
                    ],
                    (5121, "VEC4") => [
                        bin[off] as f32 / 255.0,
                        bin[off + 1] as f32 / 255.0,
                        bin[off + 2] as f32 / 255.0,
                        bin[off + 3] as f32 / 255.0,
                    ],
                    (5121, "VEC3") => [
                        bin[off] as f32 / 255.0,
                        bin[off + 1] as f32 / 255.0,
                        bin[off + 2] as f32 / 255.0,
                        1.0,
                    ],
                    (5123, "VEC4") => [
                        read_u16_le(bin, off)? as f32 / 65535.0,
                        read_u16_le(bin, off + 2)? as f32 / 65535.0,
                        read_u16_le(bin, off + 4)? as f32 / 65535.0,
                        read_u16_le(bin, off + 6)? as f32 / 65535.0,
                    ],
                    (5123, "VEC3") => [
                        read_u16_le(bin, off)? as f32 / 65535.0,
                        read_u16_le(bin, off + 2)? as f32 / 65535.0,
                        read_u16_le(bin, off + 4)? as f32 / 65535.0,
                        1.0,
                    ],
                    _ => return Err("unsupported COLOR_0 format".into()),
                };
                out.push(c);
            }
            out
        } else {
            vec![[1.0f32; 4]; vc]
        };

        let triangles = if let Some(idx_acc) = prim.get("indices").and_then(JsonVal::as_usize) {
            let iv = open_accessor(root, bin.len(), idx_acc)?;
            if iv.ty != "SCALAR" || iv.count % 3 != 0 {
                return Err("indices must be SCALAR with count divisible by 3".into());
            }
            let tc = iv.count / 3;
            totals.1 = totals.1.checked_add(tc).ok_or("triangle count overflow")?;
            if totals.1 > MAX_TRIS {
                return Err("GLB triangle count exceeds MAX_TRIS".into());
            }
            let mut out = Vec::with_capacity(tc);
            let read_idx = |i: usize| -> Result<u32, String> {
                let off = iv.start + i * iv.stride;
                let idx = match iv.comp_type {
                    5121 => bin[off] as u32,
                    5123 => read_u16_le(bin, off)? as u32,
                    5125 => read_u32_le(bin, off)?,
                    _ => return Err("unsupported index componentType".into()),
                };
                if idx as usize >= vc {
                    return Err("GLB triangle index out of range".into());
                }
                Ok(idx)
            };
            for t in 0..tc {
                out.push([read_idx(t * 3)?, read_idx(t * 3 + 1)?, read_idx(t * 3 + 2)?]);
            }
            out
        } else {
            if vc % 3 != 0 {
                return Err("unindexed triangle POSITION count not divisible by 3".into());
            }
            let tc = vc / 3;
            totals.1 = totals.1.checked_add(tc).ok_or("triangle count overflow")?;
            if totals.1 > MAX_TRIS {
                return Err("GLB triangle count exceeds MAX_TRIS".into());
            }
            (0..tc)
                .map(|t| [(t * 3) as u32, (t * 3 + 1) as u32, (t * 3 + 2) as u32])
                .collect()
        };

        let tc = triangles.len();
        let mut mesh = Mesh {
            positions,
            normals: std::mem::take(&mut normals),
            colors,
            triangles,
            material_ids: vec![0u32; tc],
        };
        if !has_normals {
            mesh.recompute_normals();
        }
        let part_name = if prims.len() == 1 {
            base_name.to_owned()
        } else {
            format!("{base_name}_p{pi}")
        };
        let mat = parse_material(root, prim.get("material").and_then(JsonVal::as_usize), &part_name);
        scene.parts.push(ScenePart {
            name: part_name,
            role,
            mesh,
            material: mat,
        });
    }
    Ok(())
}

fn walk_node(
    root: &JsonVal,
    bin: &[u8],
    node_idx: usize,
    parent_world: &[f64; 16],
    depth: usize,
    visits: &mut usize,
    scene: &mut Scene,
    totals: &mut (usize, usize),
) -> Result<(), String> {
    if depth > MAX_JSON_DEPTH {
        return Err("GLB node hierarchy depth exceeded".into());
    }
    *visits += 1;
    if *visits > MAX_NODE_VISITS {
        return Err("GLB node visit limit exceeded".into());
    }
    let node = root
        .get("nodes")
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.get(node_idx))
        .ok_or_else(|| format!("missing node {node_idx}"))?;
    let world = mat4_mul(*parent_world, node_local_mat4(node)?);
    if let Some(mesh_idx) = node.get("mesh").and_then(JsonVal::as_usize) {
        let fallback = format!("part_{node_idx}");
        let name = node.get("name").and_then(JsonVal::as_str).unwrap_or(&fallback);
        emit_mesh_node(root, bin, mesh_idx, name, parse_role(node), &world, scene, totals)?;
    }
    if let Some(children) = node.get("children").and_then(JsonVal::as_arr) {
        for ch in children {
            let ci = ch.as_usize().ok_or("invalid child node index")?;
            walk_node(root, bin, ci, &world, depth + 1, visits, scene, totals)?;
        }
    }
    Ok(())
}

/// Parses a binary glTF 2.0 (`.glb`) buffer into a `Scene` with zero external crates.
pub fn read_scene_glb(bytes: &[u8]) -> Result<Scene, String> {
    if bytes.len() < 12 {
        return Err("GLB shorter than 12-byte header".into());
    }
    if read_u32_le(bytes, 0)? != GLB_MAGIC {
        return Err("invalid GLB magic".into());
    }
    let version = read_u32_le(bytes, 4)?;
    if version != 2 {
        return Err(format!("unsupported GLB version: {version}"));
    }
    let total_len = read_u32_le(bytes, 8)? as usize;
    if total_len < 12 || total_len > bytes.len() {
        return Err("invalid GLB declared length".into());
    }

    let mut off = 12usize;
    let mut json_bytes: Option<&[u8]> = None;
    let mut bin_bytes: &[u8] = &[];
    while off < total_len {
        let hdr_end = off.checked_add(8).ok_or("GLB chunk header overflow")?;
        if hdr_end > total_len {
            return Err("GLB truncated chunk header".into());
        }
        let chunk_len = read_u32_le(bytes, off)? as usize;
        let chunk_type = read_u32_le(bytes, off + 4)?;
        let data_end = hdr_end.checked_add(chunk_len).ok_or("GLB chunk length overflow")?;
        if data_end > total_len {
            return Err("GLB truncated chunk body".into());
        }
        let body = &bytes[hdr_end..data_end];
        if chunk_type == GLB_CHUNK_JSON && json_bytes.is_none() {
            json_bytes = Some(body);
        } else if chunk_type == GLB_CHUNK_BIN && bin_bytes.is_empty() {
            bin_bytes = body;
        }
        off = data_end;
    }

    let json_slice = json_bytes.ok_or("GLB missing JSON chunk")?;
    let mut parser = JsonParser {
        src: json_slice,
        pos: 0,
        remaining_elements: MAX_JSON_ELEMENTS,
    };
    let root = parser.parse_val(0)?;
    parser.skip_ws();
    if parser.pos != json_slice.len() {
        return Err("GLB JSON chunk has trailing data".into());
    }

    let mut scene = Scene::new();
    let mut totals = (0usize, 0usize);
    let mut visits = 0usize;
    let id = mat4_identity();
    if let Some(scenes) = root.get("scenes").and_then(JsonVal::as_arr) {
        if !scenes.is_empty() {
            let si = root.get("scene").and_then(JsonVal::as_usize).unwrap_or(0);
            let sc = scenes.get(si).ok_or("GLB active scene index out of range")?;
            if let Some(nodes) = sc.get("nodes").and_then(JsonVal::as_arr) {
                for n in nodes {
                    let ni = n.as_usize().ok_or("invalid scene node index")?;
                    walk_node(&root, bin_bytes, ni, &id, 0, &mut visits, &mut scene, &mut totals)?;
                }
            }
            return Ok(scene);
        }
    }
    if let Some(nodes) = root.get("nodes").and_then(JsonVal::as_arr) {
        for ni in 0..nodes.len() {
            walk_node(&root, bin_bytes, ni, &id, 0, &mut visits, &mut scene, &mut totals)?;
        }
    } else if let Some(meshes) = root.get("meshes").and_then(JsonVal::as_arr) {
        for mi in 0..meshes.len() {
            emit_mesh_node(
                &root,
                bin_bytes,
                mi,
                &format!("mesh_{mi}"),
                PartRole::Solid,
                &id,
                &mut scene,
                &mut totals,
            )?;
        }
    }
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn glb_round_trip_and_bounds_rejection() {
        let mut scene = Scene::new();
        let mut m = primitives::box_grounded(2.0, 1.5, 3.0, 0);
        m.colors[0] = [0.2, 0.4, 0.8, 1.0];
        scene.add_part("wall_a", PartRole::Wall, m, Material::matte("plaster", 0xDDEEFF, 0.6));
        scene.add_part(
            "leaf_b",
            PartRole::Foliage,
            primitives::box_grounded(0.5, 0.5, 0.5, 0),
            Material::foliage("leaf", 0x33AA44),
        );

        let tmp = std::env::temp_dir().join(format!("plinth_glb_rt_{}.glb", std::process::id()));
        write_scene_glb(&scene, &tmp).expect("write_scene_glb");
        let bytes = std::fs::read(&tmp).expect("read tmp glb");
        let _ = std::fs::remove_file(&tmp);

        let decoded = read_scene_glb(&bytes).expect("read_scene_glb");
        assert_eq!(decoded.parts.len(), 2);
        assert_eq!(decoded.parts[0].name, "wall_a");
        assert_eq!(decoded.parts[0].role, PartRole::Wall);
        assert_eq!(decoded.parts[0].mesh.colors[0], [0.2, 0.4, 0.8, 1.0]);
        assert!((decoded.parts[0].material.roughness - 0.6).abs() < 1e-4);
        assert_eq!(decoded.parts[1].role, PartRole::Foliage);
        assert!(decoded.parts[1].material.double_sided);
        assert_eq!(decoded.total_vertices(), scene.total_vertices());
        assert_eq!(decoded.total_triangles(), scene.total_triangles());

        // Reject bad magic / truncated header.
        assert!(read_scene_glb(b"nope").is_err());
        let mut bad = bytes;
        bad[0] = b'X';
        assert!(read_scene_glb(&bad).is_err());
    }

    #[test]
    fn glb_u16_indices_missing_normals_and_translation() {
        let mut bin = Vec::new();
        for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        pad4(&mut bin, 0);
        let json = br#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"tri","mesh":0,"translation":[2.0,3.0,-1.0]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}]}"#;
        let mut json_padded = json.to_vec();
        pad4(&mut json_padded, b' ');
        let total = 12 + 8 + json_padded.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_padded.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(&json_padded);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
        glb.extend_from_slice(&bin);

        let scene = read_scene_glb(&glb).expect("parse minimal glb");
        assert_eq!(scene.parts.len(), 1);
        assert_eq!(scene.parts[0].mesh.positions[0], Vec3::new(2.0, 3.0, -1.0));
        assert_eq!(scene.parts[0].mesh.normals.len(), 3);
        assert!((scene.parts[0].mesh.normals[0].z - 1.0).abs() < 1e-6);
        assert_eq!(scene.parts[0].mesh.colors[0], [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn glb_rejects_exponential_dag_nodes() {
        let mut nodes = String::from("[");
        for i in 0..40 {
            if i > 0 { nodes.push(','); }
            if i < 39 {
                nodes.push_str(&format!(r#"{{"children":[{},{}]}}"#, i + 1, i + 1));
            } else {
                nodes.push_str("{}");
            }
        }
        nodes.push(']');
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":{nodes}}}"#
        );
        let mut jb = json.into_bytes();
        while jb.len() % 4 != 0 { jb.push(b' '); }
        let total = 12 + 8 + jb.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(&jb);
        let err = match read_scene_glb(&glb) {
            Err(e) => e,
            Ok(_) => panic!("expected exponential DAG to be rejected"),
        };
        assert!(err.contains("visit limit"), "unexpected error: {err}");
    }

    #[test]
    fn glb_rejects_excessive_json_elements() {
        let mut parser = JsonParser {
            src: b"[0,1,2,3,4,5]",
            pos: 0,
            remaining_elements: 4,
        };
        let err = match parser.parse_val(0) {
            Err(e) => e,
            Ok(_) => panic!("expected excessive JSON elements to be rejected"),
        };
        assert!(err.contains("element limit"), "unexpected error: {err}");
    }
}
