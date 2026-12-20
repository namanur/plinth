//! Plinth MCP: minimal zero-crate incremental scene revision tracker (`dag`)
//! and persistent Unix-socket JSON-RPC 2.0 daemon (`daemon`).

pub mod daemon;
pub mod dag;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;
    use std::sync::{Arc, Mutex};
    use std::thread;

    use crate::daemon::{
        bind_unix_socket, default_socket_path, handle_json_rpc_line, serve_connection,
        McpDaemonState,
    };
    use crate::dag::{
        compute_camera_hash, compute_part_param_hash, quantize_dmm_i32, Durability, SceneDag,
    };

    #[test]
    fn dag_revision_tracking_is_order_independent_and_quantized() {
        let mut a = SceneDag::new();
        let mut b = SceneDag::new();

        assert!(a.upsert_part(2, "wall", Durability::D1Geometry, [0.0, 0.0, 0.0], [2.0, 3.0, 0.2], 24));
        assert!(a.upsert_part(1, "floor", Durability::D0Static, [-5.0, -0.1, -5.0], [5.0, 0.0, 5.0], 12));
        // Duplicate upsert is a no-op.
        assert!(!a.upsert_part(1, "floor", Durability::D0Static, [-5.0, -0.1, -5.0], [5.0, 0.0, 5.0], 12));

        assert!(b.upsert_part(1, "floor", Durability::D0Static, [-5.0, -0.1, -5.0], [5.0, 0.0, 5.0], 12));
        assert!(b.upsert_part(2, "wall", Durability::D1Geometry, [0.0, 0.0, 0.0], [2.0, 3.0, 0.2], 24));

        assert_eq!(a.scene_hash, b.scene_hash);
        assert_eq!((a.d0_rev, a.d1_rev, a.d2_rev, a.global_revision), (1, 1, 0, 2));

        // Sub-0.05 mm camera jitter quantizes identically.
        assert!(!a.set_camera([0.00004, 2.0, 6.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 45.0));
        assert!(a.set_camera([0.5, 2.0, 6.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 45.0));
        assert_eq!((a.d0_rev, a.d1_rev, a.d2_rev, a.global_revision), (1, 1, 1, 3));

        assert!(a.remove_part(2));
        assert!(!a.remove_part(2));
        assert_eq!((a.d0_rev, a.d1_rev, a.d2_rev, a.global_revision), (1, 2, 1, 4));
        assert_eq!(a.parts.len(), 1);

        assert_eq!(quantize_dmm_i32(f64::NAN), 0);
        assert_ne!(
            compute_part_param_hash(1, "a", Durability::D0Static, [0.0; 3], [1.0; 3], 12),
            compute_part_param_hash(1, "b", Durability::D0Static, [0.0; 3], [1.0; 3], 12),
        );
        assert_eq!(
            compute_camera_hash([1.0, 2.0, 3.0], [0.0; 3], [0.0, 1.0, 0.0], 45.0),
            compute_camera_hash([1.00004, 2.0, 3.0], [0.0; 3], [0.0, 1.0, 0.0], 45.0),
        );
    }

    #[test]
    fn unix_socket_json_rpc_roundtrip_and_errors() {
        assert!(default_socket_path().ends_with("plinth.sock"));
        let sock_path = std::env::temp_dir().join(format!("plinth_mcp_test_{}.sock", std::process::id()));
        let listener = bind_unix_socket(&sock_path).expect("bind unix socket");
        let mode = fs::metadata(&sock_path).expect("metadata").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let state = Arc::new(Mutex::new(McpDaemonState::new()));
        let server_state = Arc::clone(&state);
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept client");
            serve_connection(stream, server_state);
        });

        let mut writer = UnixStream::connect(&sock_path).expect("connect");
        let mut reader = BufReader::new(writer.try_clone().expect("clone"));
        let send = |w: &mut UnixStream, r: &mut BufReader<UnixStream>, req: &str| {
            w.write_all(req.as_bytes()).expect("write");
            w.write_all(b"\n").expect("nl");
            w.flush().expect("flush");
            let mut resp = String::new();
            r.read_line(&mut resp).expect("read");
            assert!(resp.ends_with('\n'));
            let trimmed = resp.trim_end_matches('\n');
            assert!(!trimmed.contains('\n') && !trimmed.contains('\r'));
            trimmed.to_string()
        };

        let ping = send(&mut writer, &mut reader, r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#);
        assert!(ping.contains(r#""pong":true"#));

        let upsert = send(
            &mut writer,
            &mut reader,
            r#"{"jsonrpc":"2.0","id":2,"method":"upsert_part","params":{"id":7,"name":"arch\"1","durability":1,"aabb_min":[0,0,0],"aabb_max":[1,2,3],"tri_count":12}}"#,
        );
        assert!(upsert.contains(r#""changed":true"#));
        assert!(upsert.contains(r#""d1_rev":1"#));

        let cam = send(
            &mut writer,
            &mut reader,
            r#"{"jsonrpc":"2.0","id":3,"method":"set_camera","params":{"position":[1,2,5],"target":[0,1,0],"fov_deg":50}}"#,
        );
        assert!(cam.contains(r#""changed":true"#));
        assert!(cam.contains(r#""d2_rev":1"#));

        let rev = send(&mut writer, &mut reader, r#"{"jsonrpc":"2.0","id":4,"method":"get_revision"}"#);
        assert!(rev.contains(r#""global_revision":2"#));
        assert!(rev.contains(r#""part_count":1"#));
        assert!(rev.contains(r#""requests_handled":4"#));

        drop(writer);
        drop(reader);
        server.join().expect("join server");
        let _ = fs::remove_file(&sock_path);

        let mut local = McpDaemonState::new();
        assert!(handle_json_rpc_line(&mut local, "{bad").contains("-32700"));
        assert!(handle_json_rpc_line(&mut local, r#"{"jsonrpc":"2.0","id":9,"method":"nope"}"#)
            .contains("-32601"));
    }
}
