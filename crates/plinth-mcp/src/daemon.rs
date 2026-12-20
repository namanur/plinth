//! Persistent Unix-socket JSON-RPC 2.0 revision daemon (zero external crates).
// shortcut: minimal Unix-socket JSON-RPC 2.0 revision daemon; add real render/query RPCs when wired to plinth-render

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::dag::{Durability, SceneDag};

pub struct McpDaemonState {
    pub dag: SceneDag,
    pub requests_handled: u64,
}

impl McpDaemonState {
    pub fn new() -> Self {
        Self {
            dag: SceneDag::new(),
            requests_handled: 0,
        }
    }
}

impl Default for McpDaemonState {
    fn default() -> Self {
        Self::new()
    }
}

pub fn default_socket_path() -> PathBuf {
    if let Ok(dir) = env::var("XDG_RUNTIME_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir).join("plinth.sock");
        }
    }
    PathBuf::from("/tmp/plinth.sock")
}

pub fn bind_unix_socket(path: &Path) -> io::Result<UnixListener> {
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    let listener = UnixListener::bind(path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok(listener)
}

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

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            JsonValue::Number(n)
                if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n <= u32::MAX as f64 =>
            {
                Some(*n as u32)
            }
            _ => None,
        }
    }

    pub fn as_vec3_f64(&self) -> Option<[f64; 3]> {
        let JsonValue::Array(a) = self else {
            return None;
        };
        if a.len() != 3 {
            return None;
        }
        Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
    }

    pub fn to_json_line(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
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
        let mut p = Self { bytes: input.as_bytes(), pos: 0, depth: 0 };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err("trailing characters".to_string());
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        if self.depth >= MAX_JSON_DEPTH {
            return Err("nesting depth exceeded".to_string());
        }
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => self.expect_lit(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!("unexpected byte '{}'", c as char)),
            None => Err("unexpected EOF".to_string()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err("invalid literal".to_string())
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.depth += 1;
        self.pos += 1;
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
                return Err("expected string key".to_string());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':'".to_string());
            }
            self.pos += 1;
            entries.push((key, self.parse_value()?));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or '}'".to_string()),
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Object(entries))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.depth += 1;
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or ']'".to_string()),
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Array(items))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos).ok_or("unterminated escape")?;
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
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .and_then(|s| std::str::from_utf8(s).ok())
                                .ok_or("invalid unicode escape")?;
                            let code = u16::from_str_radix(hex, 16)
                                .map_err(|_| "invalid hex escape".to_string())?;
                            self.pos += 4;
                            let ch = char::from_u32(code as u32).ok_or("unsupported surrogate")?;
                            out.push(ch);
                        }
                        _ => return Err("unknown escape".to_string()),
                    }
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|e| format!("invalid UTF-8: {e}"))?;
                    let ch = s.chars().next().ok_or("empty UTF-8")?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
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
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number utf8".to_string())?;
        s.parse::<f64>()
            .map(JsonValue::Number)
            .map_err(|_| format!("invalid number '{s}'"))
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

fn revision_payload(state: &McpDaemonState) -> JsonValue {
    JsonValue::Object(vec![
        ("d0_rev".to_string(), JsonValue::Number(state.dag.d0_rev as f64)),
        ("d1_rev".to_string(), JsonValue::Number(state.dag.d1_rev as f64)),
        ("d2_rev".to_string(), JsonValue::Number(state.dag.d2_rev as f64)),
        ("global_revision".to_string(), JsonValue::Number(state.dag.global_revision as f64)),
        ("part_count".to_string(), JsonValue::Number(state.dag.parts.len() as f64)),
        ("requests_handled".to_string(), JsonValue::Number(state.requests_handled as f64)),
        ("camera_hash".to_string(), JsonValue::Str(format!("{:032x}", state.dag.camera_hash))),
        ("scene_hash".to_string(), JsonValue::Str(format!("{:032x}", state.dag.scene_hash))),
    ])
}

pub fn handle_json_rpc_line(state: &mut McpDaemonState, line: &str) -> String {
    state.requests_handled = state.requests_handled.wrapping_add(1);
    let req = match JsonParser::parse(line.trim()) {
        Ok(v) => v,
        Err(e) => return jsonrpc_err(&JsonValue::Null, -32700, &format!("parse error: {e}")),
    };
    let id = req.get("id").cloned().unwrap_or(JsonValue::Null);
    let Some(method) = req.get("method").and_then(JsonValue::as_str) else {
        return jsonrpc_err(&id, -32600, "missing method");
    };
    let params = req.get("params");

    match method {
        "ping" => jsonrpc_ok(
            &id,
            JsonValue::Object(vec![
                ("pong".to_string(), JsonValue::Bool(true)),
                ("requests_handled".to_string(), JsonValue::Number(state.requests_handled as f64)),
            ]),
        ),
        "get_revision" => jsonrpc_ok(&id, revision_payload(state)),
        "upsert_part" => {
            let Some(p) = params else {
                return jsonrpc_err(&id, -32602, "missing params");
            };
            let Some(part_id) = p.get("id").and_then(JsonValue::as_u32) else {
                return jsonrpc_err(&id, -32602, "missing params.id");
            };
            let name = p.get("name").and_then(JsonValue::as_str).unwrap_or("part");
            let durability = match p.get("durability").and_then(JsonValue::as_u32).unwrap_or(1) {
                0 => Durability::D0Static,
                2 => Durability::D2Camera,
                _ => Durability::D1Geometry,
            };
            let as_f32_3 = |k: &str, def: [f32; 3]| {
                p.get(k)
                    .and_then(JsonValue::as_vec3_f64)
                    .map_or(def, |v| [v[0] as f32, v[1] as f32, v[2] as f32])
            };
            let aabb_min = as_f32_3("aabb_min", [0.0; 3]);
            let aabb_max = as_f32_3("aabb_max", [1.0; 3]);
            let tri_count = p.get("tri_count").and_then(JsonValue::as_u32).unwrap_or(0);
            let changed = state
                .dag
                .upsert_part(part_id, name, durability, aabb_min, aabb_max, tri_count);
            jsonrpc_ok(
                &id,
                JsonValue::Object(vec![
                    ("changed".to_string(), JsonValue::Bool(changed)),
                    ("global_revision".to_string(), JsonValue::Number(state.dag.global_revision as f64)),
                    ("d0_rev".to_string(), JsonValue::Number(state.dag.d0_rev as f64)),
                    ("d1_rev".to_string(), JsonValue::Number(state.dag.d1_rev as f64)),
                    ("scene_hash".to_string(), JsonValue::Str(format!("{:032x}", state.dag.scene_hash))),
                ]),
            )
        }
        "set_camera" => {
            let Some(p) = params else {
                return jsonrpc_err(&id, -32602, "missing params");
            };
            let Some(position) = p.get("position").and_then(JsonValue::as_vec3_f64) else {
                return jsonrpc_err(&id, -32602, "missing params.position");
            };
            let target = p.get("target").and_then(JsonValue::as_vec3_f64).unwrap_or([0.0, 1.0, 0.0]);
            let up = p.get("up").and_then(JsonValue::as_vec3_f64).unwrap_or([0.0, 1.0, 0.0]);
            let fov_deg = p.get("fov_deg").and_then(JsonValue::as_f64).unwrap_or(45.0);
            let changed = state.dag.set_camera(position, target, up, fov_deg);
            jsonrpc_ok(
                &id,
                JsonValue::Object(vec![
                    ("changed".to_string(), JsonValue::Bool(changed)),
                    ("d2_rev".to_string(), JsonValue::Number(state.dag.d2_rev as f64)),
                    ("global_revision".to_string(), JsonValue::Number(state.dag.global_revision as f64)),
                    ("camera_hash".to_string(), JsonValue::Str(format!("{:032x}", state.dag.camera_hash))),
                    ("scene_hash".to_string(), JsonValue::Str(format!("{:032x}", state.dag.scene_hash))),
                ]),
            )
        }
        _ => jsonrpc_err(&id, -32601, &format!("method not found: {method}")),
    }
}

pub fn serve_connection(stream: UnixStream, state: Arc<Mutex<McpDaemonState>>) {
    let Ok(reader_stream) = stream.try_clone() else {
        return;
    };
    let reader = BufReader::new(reader_stream);
    let mut writer = stream;

    for line_res in reader.lines() {
        let Ok(line) = line_res else {
            break;
        };
        if line.trim().is_empty() {
            continue;
        }
        let response = {
            let Ok(mut guard) = state.lock() else {
                break;
            };
            handle_json_rpc_line(&mut guard, &line)
        };
        if writer.write_all(response.as_bytes()).is_err()
            || writer.write_all(b"\n").is_err()
            || writer.flush().is_err()
        {
            break;
        }
    }
}
