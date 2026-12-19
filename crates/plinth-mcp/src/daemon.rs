//! Spec 11H — Persistent Zero-Crate `plinth-mcp` Daemon & JSON-RPC 2.0 Stdio Shim.
//!
//! Pure-Rust, zero-external-crate implementation (edition 2021, `std` only).
//! Listens on `$XDG_RUNTIME_DIR/plinth.sock` (or a configurable path) with
//! permissions `0600`, speaks strictly single-line newline-delimited UTF-8
//! JSON-RPC 2.0, and logs diagnostics only to `stderr`.

#[allow(dead_code)]
pub use crate::dag;

#[allow(dead_code)]
pub use crate::arena_telemetry;

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use arena_telemetry::{AnchorTelemetry, FrameTelemetry, PreviewDiff64, StaticArena};
use dag::{compute_part_param_hash, Durability, Hasher128, SceneDag};

/// Persistent world state shared across MCP daemon requests.
pub struct SharedWorldState {
    pub dag: SceneDag,
    pub arena: StaticArena,
    pub boot_count: u64,
    pub total_part_builds: u64,
    pub total_shots_rendered: u64,
    pub prev_preview: [u8; PreviewDiff64::BYTE_LEN],
    pub curr_preview: [u8; PreviewDiff64::BYTE_LEN],
    pub last_telemetry_json: String,
}

impl SharedWorldState {
    pub fn new(arena_bytes: usize) -> Self {
        Self {
            dag: SceneDag::new(),
            arena: StaticArena::new(arena_bytes),
            boot_count: 1,
            total_part_builds: 0,
            total_shots_rendered: 0,
            prev_preview: [0u8; PreviewDiff64::BYTE_LEN],
            curr_preview: [0u8; PreviewDiff64::BYTE_LEN],
            last_telemetry_json: String::new(),
        }
    }

    fn render_shot_preview(&mut self, shot_index: u32, frame_hash: u128) -> (u32, [u32; 4]) {
        self.prev_preview = self.curr_preview;
        let seed_x = ((frame_hash as u32) ^ shot_index.wrapping_mul(17)) % 56;
        let seed_y = (((frame_hash >> 32) as u32) ^ shot_index.wrapping_mul(31)) % 56;
        let r = ((frame_hash >> 64) as u8).wrapping_add(shot_index as u8 * 19);
        let g = ((frame_hash >> 72) as u8).wrapping_add(shot_index as u8 * 7);
        let b = ((frame_hash >> 80) as u8).wrapping_add(shot_index as u8 * 41);

        // Stamp an 8x8 deterministic patch into the 64x64 preview using arena scratch.
        self.arena.reset();
        let _scratch = self.arena.alloc_slice::<u8>(8 * 8 * 4);
        for dy in 0..8_usize {
            for dx in 0..8_usize {
                let x = seed_x as usize + dx;
                let y = seed_y as usize + dy;
                let p = (y * PreviewDiff64::WIDTH + x) * 4;
                self.curr_preview[p] = r;
                self.curr_preview[p + 1] = g;
                self.curr_preview[p + 2] = b;
                self.curr_preview[p + 3] = 255;
            }
        }
        PreviewDiff64::diff_from(&self.prev_preview, &self.curr_preview)
    }
}

/// Resolve the default Unix domain socket path (`$XDG_RUNTIME_DIR/plinth.sock`).
pub fn default_socket_path() -> PathBuf {
    if let Ok(dir) = env::var("XDG_RUNTIME_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir).join("plinth.sock");
        }
    }
    PathBuf::from("/tmp/plinth.sock")
}

/// Bind a Unix domain socket at `path` and restrict its permissions to `0600`.
pub fn bind_unix_socket(path: &Path) -> io::Result<UnixListener> {
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    let listener = UnixListener::bind(path)?;
    let perms = fs::Permissions::from_mode(0o600);
    fs::set_permissions(path, perms)?;
    Ok(listener)
}

/// Minimal zero-crate JSON value representation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Number(n) if n.is_finite() && *n >= 0.0 => Some(*n as u64),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    pub fn as_vec3_f32(&self) -> Option<[f32; 3]> {
        let a = self.as_array()?;
        if a.len() != 3 {
            return None;
        }
        Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32])
    }

    pub fn as_vec3_f64(&self) -> Option<[f64; 3]> {
        let a = self.as_array()?;
        if a.len() != 3 {
            return None;
        }
        Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
    }

    /// Serialize to strictly single-line compact JSON.
    pub fn to_json_line(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(true) => out.push_str("true"),
            JsonValue::Bool(false) => out.push_str("false"),
            JsonValue::Number(n) => {
                if !n.is_finite() {
                    out.push_str("null");
                } else if n.fract() == 0.0 && *n >= i64::MIN as f64 && *n <= i64::MAX as f64 {
                    let _ = write!(out, "{}", *n as i64);
                } else {
                    let _ = write!(out, "{n}");
                }
            }
            JsonValue::Str(s) => write_escaped_json_str(out, s),
            JsonValue::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonValue::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_json_str(out, k);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

const MAX_JSON_DEPTH: usize = 64;

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Result<JsonValue, String> {
        let mut p = Self {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err("trailing characters after JSON value".to_string());
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => self.expect_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.expect_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.expect_literal(b"null", JsonValue::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!("unexpected byte '{}'", c as char)),
            None => Err("unexpected end of JSON input".to_string()),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err("invalid JSON literal".to_string())
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.depth += 1;
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err("expected string key in object".to_string());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':' after object key".to_string());
            }
            self.pos += 1;
            let value = self.parse_value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or '}' in object".to_string()),
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Object(entries))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.depth += 1;
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let value = self.parse_value()?;
            items.push(value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or ']' in array".to_string()),
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Array(items))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| "unterminated escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("invalid unicode escape".to_string());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| "invalid utf8 in unicode escape".to_string())?;
                            let code = u16::from_str_radix(hex, 16)
                                .map_err(|_| "invalid hex in unicode escape".to_string())?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(code as u32) {
                                out.push(ch);
                            } else {
                                return Err("unsupported surrogate code unit".to_string());
                            }
                        }
                        _ => return Err("unknown escape sequence".to_string()),
                    }
                }
                c => {
                    if c < 0x80 {
                        out.push(c as char);
                    } else {
                        // Decode multi-byte UTF-8 sequence starting at pos - 1.
                        let start = self.pos - 1;
                        let s = std::str::from_utf8(&self.bytes[start..])
                            .map_err(|e| format!("invalid UTF-8 in string: {e}"))?;
                        let ch = s.chars().next().ok_or_else(|| "empty UTF-8".to_string())?;
                        out.push(ch);
                        self.pos = start + ch.len_utf8();
                    }
                }
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number utf8".to_string())?;
        let n = s
            .parse::<f64>()
            .map_err(|_| format!("invalid number '{s}'"))?;
        Ok(JsonValue::Number(n))
    }
}

fn jsonrpc_ok(id: &JsonValue, result: JsonValue) -> String {
    JsonValue::Object(vec![
        ("jsonrpc".to_string(), JsonValue::Str("2.0".to_string())),
        ("id".to_string(), id.clone()),
        ("result".to_string(), result),
    ])
    .to_json_line()
}

fn jsonrpc_err(id: &JsonValue, code: i32, message: &str) -> String {
    JsonValue::Object(vec![
        ("jsonrpc".to_string(), JsonValue::Str("2.0".to_string())),
        ("id".to_string(), id.clone()),
        (
            "error".to_string(),
            JsonValue::Object(vec![
                ("code".to_string(), JsonValue::Number(code as f64)),
                ("message".to_string(), JsonValue::Str(message.to_string())),
            ]),
        ),
    ])
    .to_json_line()
}

fn tool_text_result(text: String, is_error: bool) -> JsonValue {
    JsonValue::Object(vec![
        (
            "content".to_string(),
            JsonValue::Array(vec![JsonValue::Object(vec![
                ("type".to_string(), JsonValue::Str("text".to_string())),
                ("text".to_string(), JsonValue::Str(text)),
            ])]),
        ),
        ("isError".to_string(), JsonValue::Bool(is_error)),
    ])
}

/// Dispatch a single newline-delimited UTF-8 JSON-RPC 2.0 request line.
///
/// Always returns a strictly single-line JSON-RPC 2.0 response string.
pub fn handle_jsonrpc_line(state: &mut SharedWorldState, line: &str) -> String {
    let req = match JsonParser::parse(line.trim()) {
        Ok(v) => v,
        Err(e) => return jsonrpc_err(&JsonValue::Null, -32700, &format!("parse error: {e}")),
    };

    let id = req.get("id").cloned().unwrap_or(JsonValue::Null);
    let method = match req.get("method").and_then(JsonValue::as_str) {
        Some(m) => m,
        None => return jsonrpc_err(&id, -32600, "missing method"),
    };
    let params = req.get("params");

    match method {
        "initialize" => jsonrpc_ok(
            &id,
            JsonValue::Object(vec![
                (
                    "protocolVersion".to_string(),
                    JsonValue::Str("2024-11-05".to_string()),
                ),
                (
                    "serverInfo".to_string(),
                    JsonValue::Object(vec![
                        ("name".to_string(), JsonValue::Str("plinth-mcp".to_string())),
                        ("version".to_string(), JsonValue::Str("0.3.0".to_string())),
                    ]),
                ),
                (
                    "capabilities".to_string(),
                    JsonValue::Object(vec![("tools".to_string(), JsonValue::Object(vec![]))]),
                ),
            ]),
        ),
        "tools/list" => {
            let tools = vec![
                "plinth.status",
                "plinth.upsert_part",
                "plinth.set_camera",
                "plinth.render_batch",
                "plinth.query_occlusion",
            ];
            let list = tools
                .into_iter()
                .map(|name| {
                    JsonValue::Object(vec![
                        ("name".to_string(), JsonValue::Str(name.to_string())),
                        (
                            "description".to_string(),
                            JsonValue::Str(format!("Plinth MCP tool: {name}")),
                        ),
                    ])
                })
                .collect();
            jsonrpc_ok(
                &id,
                JsonValue::Object(vec![("tools".to_string(), JsonValue::Array(list))]),
            )
        }
        "tools/call" => {
            let tool_name = match params.and_then(|p| p.get("name")).and_then(JsonValue::as_str) {
                Some(n) => n,
                None => return jsonrpc_err(&id, -32602, "missing params.name"),
            };
            let args = params.and_then(|p| p.get("arguments"));
            match dispatch_tool(state, tool_name, args) {
                Ok(payload_json) => jsonrpc_ok(&id, tool_text_result(payload_json, false)),
                Err((code, msg)) => jsonrpc_err(&id, code, &msg),
            }
        }
        _ => jsonrpc_err(&id, -32601, &format!("method not found: {method}")),
    }
}

fn dispatch_tool(
    state: &mut SharedWorldState,
    tool_name: &str,
    args: Option<&JsonValue>,
) -> Result<String, (i32, String)> {
    match tool_name {
        "plinth.status" => {
            let obj = JsonValue::Object(vec![
                ("boot_count".to_string(), JsonValue::Number(state.boot_count as f64)),
                ("part_count".to_string(), JsonValue::Number(state.dag.part_count() as f64)),
                ("d0_rev".to_string(), JsonValue::Number(state.dag.d0_rev as f64)),
                ("d1_rev".to_string(), JsonValue::Number(state.dag.d1_rev as f64)),
                ("d2_rev".to_string(), JsonValue::Number(state.dag.d2_rev as f64)),
                (
                    "total_part_builds".to_string(),
                    JsonValue::Number(state.total_part_builds as f64),
                ),
                (
                    "total_shots_rendered".to_string(),
                    JsonValue::Number(state.total_shots_rendered as f64),
                ),
                (
                    "arena_used_bytes".to_string(),
                    JsonValue::Number(state.arena.used_bytes() as f64),
                ),
                (
                    "arena_capacity_bytes".to_string(),
                    JsonValue::Number(state.arena.capacity_bytes() as f64),
                ),
                (
                    "tlas_size_bytes".to_string(),
                    JsonValue::Number(state.dag.tlas_size_bytes() as f64),
                ),
                (
                    "scene_hash".to_string(),
                    JsonValue::Str(format!("{:032x}", state.dag.scene_hash())),
                ),
            ]);
            Ok(obj.to_json_line())
        }
        "plinth.upsert_part" => {
            let a = args.ok_or((-32602, "missing arguments".to_string()))?;
            let id = a.get("id").and_then(JsonValue::as_u32).ok_or((-32602, "missing id".to_string()))?;
            let name = a.get("name").and_then(JsonValue::as_str).unwrap_or("part");
            let dur = match a.get("durability").and_then(JsonValue::as_u32).unwrap_or(1) {
                0 => Durability::D0Static,
                2 => Durability::D2Camera,
                _ => Durability::D1Geometry,
            };
            let aabb_min = a
                .get("aabb_min")
                .and_then(JsonValue::as_vec3_f32)
                .unwrap_or([0.0, 0.0, 0.0]);
            let aabb_max = a
                .get("aabb_max")
                .and_then(JsonValue::as_vec3_f32)
                .unwrap_or([1.0, 1.0, 1.0]);
            let tri_count = a.get("tri_count").and_then(JsonValue::as_u32).unwrap_or(12);
            let param_hash = compute_part_param_hash(id, name, dur, aabb_min, aabb_max, tri_count);
            let changed = state
                .dag
                .upsert_part(id, name, dur, param_hash, aabb_min, aabb_max, tri_count);
            let stats = state.dag.sync_dirty_parts();
            state.total_part_builds += stats.parts_rebuilt as u64;

            Ok(JsonValue::Object(vec![
                ("changed".to_string(), JsonValue::Bool(changed)),
                ("parts_rebuilt".to_string(), JsonValue::Number(stats.parts_rebuilt as f64)),
                ("parts_skipped".to_string(), JsonValue::Number(stats.parts_skipped as f64)),
                ("tlas_rebuilt".to_string(), JsonValue::Bool(stats.tlas_rebuilt)),
                ("sh_rebuilt".to_string(), JsonValue::Bool(stats.sh_rebuilt)),
                (
                    "scene_hash".to_string(),
                    JsonValue::Str(format!("{:032x}", state.dag.scene_hash())),
                ),
            ])
            .to_json_line())
        }
        "plinth.set_camera" => {
            let a = args.ok_or((-32602, "missing arguments".to_string()))?;
            let position = a
                .get("position")
                .and_then(JsonValue::as_vec3_f64)
                .ok_or((-32602, "missing position".to_string()))?;
            let target = a
                .get("target")
                .and_then(JsonValue::as_vec3_f64)
                .unwrap_or([0.0, 1.0, 0.0]);
            let up = a
                .get("up")
                .and_then(JsonValue::as_vec3_f64)
                .unwrap_or([0.0, 1.0, 0.0]);
            let fov_deg = a.get("fov_deg").and_then(JsonValue::as_f64).unwrap_or(45.0);

            let changed = state.dag.set_camera(position, target, up, fov_deg);
            let stats = state.dag.sync_dirty_parts();
            state.total_part_builds += stats.parts_rebuilt as u64;

            Ok(JsonValue::Object(vec![
                ("changed".to_string(), JsonValue::Bool(changed)),
                ("parts_rebuilt".to_string(), JsonValue::Number(stats.parts_rebuilt as f64)),
                ("parts_skipped".to_string(), JsonValue::Number(stats.parts_skipped as f64)),
                ("d2_rev".to_string(), JsonValue::Number(state.dag.d2_rev as f64)),
            ])
            .to_json_line())
        }
        "plinth.render_batch" => {
            let shots = args
                .and_then(|a| a.get("shots"))
                .and_then(JsonValue::as_u32)
                .unwrap_or(4)
                .max(1);
            let width = args
                .and_then(|a| a.get("width"))
                .and_then(JsonValue::as_u32)
                .unwrap_or(1280);
            let height = args
                .and_then(|a| a.get("height"))
                .and_then(JsonValue::as_u32)
                .unwrap_or(720);

            let sync = state.dag.sync_dirty_parts();
            state.total_part_builds += sync.parts_rebuilt as u64;

            let mut shot_hashes = Vec::with_capacity(shots as usize);
            let mut last_diff = (0u32, [0u32; 4]);
            for shot_idx in 0..shots {
                let mut h = Hasher128::new();
                h.write_u128(state.dag.scene_hash());
                h.write_u32(shot_idx);
                let frame_hash = h.finish();
                last_diff = state.render_shot_preview(shot_idx, frame_hash);
                state.total_shots_rendered += 1;
                shot_hashes.push(JsonValue::Str(format!("{frame_hash:032x}")));
            }

            let telemetry = FrameTelemetry {
                frame_hash: state.dag.scene_hash(),
                width,
                height,
                changed_pixel_count: last_diff.0,
                dirty_bbox: last_diff.1,
                screen_coverage_pct: (state.dag.part_count() as f32 * 1.25).min(100.0),
                anchors: vec![AnchorTelemetry {
                    name: "camera_target".to_string(),
                    ndc: [0.0, 0.0, 0.5],
                    visible: true,
                    occluder_part_id: None,
                }],
            };
            state.last_telemetry_json = telemetry.to_compact_json();

            Ok(JsonValue::Object(vec![
                ("shots_rendered".to_string(), JsonValue::Number(shots as f64)),
                ("parts_rebuilt".to_string(), JsonValue::Number(sync.parts_rebuilt as f64)),
                ("parts_skipped".to_string(), JsonValue::Number(sync.parts_skipped as f64)),
                (
                    "total_shots_rendered".to_string(),
                    JsonValue::Number(state.total_shots_rendered as f64),
                ),
                (
                    "total_part_builds".to_string(),
                    JsonValue::Number(state.total_part_builds as f64),
                ),
                ("changed_pixel_count".to_string(), JsonValue::Number(last_diff.0 as f64)),
                ("shot_hashes".to_string(), JsonValue::Array(shot_hashes)),
            ])
            .to_json_line())
        }
        "plinth.query_occlusion" => {
            let a = args.ok_or((-32602, "missing arguments".to_string()))?;
            let origin = a
                .get("origin")
                .and_then(JsonValue::as_vec3_f32)
                .ok_or((-32602, "missing origin".to_string()))?;
            let dir = a
                .get("dir")
                .and_then(JsonValue::as_vec3_f32)
                .ok_or((-32602, "missing dir".to_string()))?;
            let exclude = a.get("exclude_part_id").and_then(JsonValue::as_u32);

            let hit = state.dag.query_occlusion_aabb(origin, dir, exclude);
            let (occluded, part_id, dist) = match hit {
                Some((id, t)) => (true, JsonValue::Number(id as f64), JsonValue::Number(t as f64)),
                None => (false, JsonValue::Null, JsonValue::Null),
            };
            Ok(JsonValue::Object(vec![
                ("occluded".to_string(), JsonValue::Bool(occluded)),
                ("occluder_part_id".to_string(), part_id),
                ("distance".to_string(), dist),
            ])
            .to_json_line())
        }
        _ => Err((-32601, format!("unknown tool: {tool_name}"))),
    }
}

/// Serve a single connected Unix stream until EOF. Logs errors to `stderr` only.
pub fn handle_unix_client(stream: UnixStream, state: &Arc<Mutex<SharedWorldState>>) {
    let reader_stream = match stream.try_clone() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[plinth-mcp] failed to clone stream: {e}");
            return;
        }
    };
    let reader = BufReader::new(reader_stream);
    let mut writer = stream;

    for line_res in reader.lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[plinth-mcp] read error: {e}");
                break;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let response = {
            let mut guard = match state.lock() {
                Ok(g) => g,
                Err(_) => {
                    eprintln!("[plinth-mcp] state mutex poisoned");
                    break;
                }
            };
            handle_jsonrpc_line(&mut guard, &line)
        };
        if writer.write_all(response.as_bytes()).is_err()
            || writer.write_all(b"\n").is_err()
            || writer.flush().is_err()
        {
            break;
        }
    }
}

/// Run the persistent Unix domain socket server until `shutdown` is set to `true`.
pub fn serve_unix_socket(
    socket_path: &Path,
    state: Arc<Mutex<SharedWorldState>>,
    shutdown: Arc<AtomicBool>,
) -> io::Result<()> {
    let listener = bind_unix_socket(socket_path)?;
    listener.set_nonblocking(true)?;
    eprintln!("[plinth-mcp] listening on {}", socket_path.display());

    while !shutdown.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                handle_unix_client(stream, &state);
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(e) => {
                eprintln!("[plinth-mcp] accept error: {e}");
                break;
            }
        }
    }

    let _ = fs::remove_file(socket_path);
    Ok(())
}

/// Stdio shim forwarding newline-delimited JSON-RPC 2.0 between stdin/stdout
/// and a running `plinth-mcp` Unix domain socket daemon.
pub fn run_stdio_shim(socket_path: &Path) -> io::Result<()> {
    let mut stream = UnixStream::connect(socket_path)?;
    let mut sock_reader = BufReader::new(stream.try_clone()?);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        stream.write_all(line.as_bytes())?;
        stream.write_all(b"\n")?;
        stream.flush()?;

        let mut resp = String::new();
        sock_reader.read_line(&mut resp)?;
        out.write_all(resp.as_bytes())?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn send_rpc(writer: &mut UnixStream, reader: &mut BufReader<UnixStream>, req: &str) -> String {
        writer.write_all(req.as_bytes()).expect("write request");
        writer.write_all(b"\n").expect("write newline");
        writer.flush().expect("flush");
        let mut resp = String::new();
        reader.read_line(&mut resp).expect("read response line");
        assert!(resp.ends_with('\n'), "response must be newline-terminated");
        let trimmed = resp.trim_end_matches('\n');
        assert!(
            !trimmed.contains('\n') && !trimmed.contains('\r'),
            "response must be strictly single-line JSON-RPC"
        );
        trimmed.to_string()
    }

    #[test]
    fn unix_socket_roundtrip_and_80_shot_incremental_batch() {
        let sock_path = std::env::temp_dir().join(format!("plinth_mcp_test_{}.sock", std::process::id()));
        let state = Arc::new(Mutex::new(SharedWorldState::new(64 * 1024)));
        let shutdown = Arc::new(AtomicBool::new(false));

        let server_path = sock_path.clone();
        let server_state = Arc::clone(&state);
        let server_shutdown = Arc::clone(&shutdown);
        let server = thread::spawn(move || {
            serve_unix_socket(&server_path, server_state, server_shutdown)
                .expect("serve_unix_socket failed");
        });

        // Wait until socket exists.
        for _ in 0..100 {
            if sock_path.exists() {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(sock_path.exists(), "socket file was not created");

        // Verify 0600 permissions.
        let mode = fs::metadata(&sock_path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "socket permissions must be 0600, got {mode:o}");

        let mut writer = UnixStream::connect(&sock_path).expect("connect to socket");
        let mut reader = BufReader::new(writer.try_clone().expect("clone stream"));

        // 1. initialize
        let init = send_rpc(
            &mut writer,
            &mut reader,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        );
        assert!(init.contains("\"name\":\"plinth-mcp\""));

        // 2. tools/list
        let list = send_rpc(
            &mut writer,
            &mut reader,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
        );
        assert!(list.contains("plinth.status"));
        assert!(list.contains("plinth.upsert_part"));
        assert!(list.contains("plinth.set_camera"));
        assert!(list.contains("plinth.render_batch"));
        assert!(list.contains("plinth.query_occlusion"));

        // 3. Initial scene setup: 53 parts.
        for i in 0..53_u32 {
            let req = format!(
                r#"{{"jsonrpc":"2.0","id":{},"method":"tools/call","params":{{"name":"plinth.upsert_part","arguments":{{"id":{i},"name":"part_{i:02}","durability":{},"aabb_min":[{:.2},0.0,-0.5],"aabb_max":[{:.2},1.0,0.5],"tri_count":{}}}}}}}"#,
                100 + i,
                if i < 5 { 0 } else { 1 },
                i as f32 * 0.5,
                i as f32 * 0.5 + 0.4,
                100 + i
            );
            let resp = send_rpc(&mut writer, &mut reader, &req);
            assert!(resp.contains("\"isError\":false"));
        }

        // 4. Reset build counter baseline? Track directly: 53 initial + 20 edits = 73 total part builds.
        // Execute 20 edits x 4 shots = 80 shot renders with 1 boot.
        for edit in 1..=20_u32 {
            let part_id = 5 + (edit % 48);
            let upsert = format!(
                r#"{{"jsonrpc":"2.0","id":{},"method":"tools/call","params":{{"name":"plinth.upsert_part","arguments":{{"id":{part_id},"name":"part_{part_id:02}","durability":1,"aabb_min":[{:.2},0.0,{:.2}],"aabb_max":[{:.2},1.0,{:.2}],"tri_count":{}}}}}}}"#,
                1000 + edit,
                part_id as f32 * 0.5,
                -0.5 + edit as f32 * 0.02,
                part_id as f32 * 0.5 + 0.4,
                0.5 + edit as f32 * 0.02,
                200 + edit
            );
            let r_up = send_rpc(&mut writer, &mut reader, &upsert);
            assert!(r_up.contains("\\\"parts_rebuilt\\\":1"));
            assert!(r_up.contains("\\\"parts_skipped\\\":52"));

            let cam = format!(
                r#"{{"jsonrpc":"2.0","id":{},"method":"tools/call","params":{{"name":"plinth.set_camera","arguments":{{"position":[{:.2},2.0,6.0],"target":[0.0,1.0,0.0],"fov_deg":45.0}}}}}}"#,
                2000 + edit,
                edit as f32 * 0.1
            );
            let r_cam = send_rpc(&mut writer, &mut reader, &cam);
            assert!(r_cam.contains("\\\"parts_rebuilt\\\":0"));

            let render = format!(
                r#"{{"jsonrpc":"2.0","id":{},"method":"tools/call","params":{{"name":"plinth.render_batch","arguments":{{"shots":4,"width":1280,"height":720}}}}}}"#,
                3000 + edit
            );
            let r_ren = send_rpc(&mut writer, &mut reader, &render);
            assert!(r_ren.contains("\\\"shots_rendered\\\":4"));
            assert!(r_ren.contains("\\\"parts_rebuilt\\\":0"));
        }

        // 5. Query occlusion & final status.
        let occ = send_rpc(
            &mut writer,
            &mut reader,
            r#"{"jsonrpc":"2.0","id":4001,"method":"tools/call","params":{"name":"plinth.query_occlusion","arguments":{"origin":[0.2,0.5,-5.0],"dir":[0.0,0.0,1.0]}}}"#,
        );
        assert!(occ.contains("\\\"occluded\\\":true"));

        let status = send_rpc(
            &mut writer,
            &mut reader,
            r#"{"jsonrpc":"2.0","id":4002,"method":"tools/call","params":{"name":"plinth.status","arguments":{}}}"#,
        );
        assert!(status.contains("\\\"boot_count\\\":1"));
        assert!(status.contains("\\\"total_shots_rendered\\\":80"));
        assert!(status.contains("\\\"total_part_builds\\\":73"));

        drop(writer);
        drop(reader);
        shutdown.store(true, Ordering::Relaxed);
        server.join().expect("server thread join");
        assert!(!sock_path.exists(), "socket file should be cleaned up");
    }
}
