//! Plinth MCP: zero-crate Merkle-hashed incremental scene DAG (Spec 11G),
//! persistent Unix-socket JSON-RPC 2.0 daemon (Spec 11H), and TigerStyle
//! static arena + compact telemetry / 64x64 `/dev/shm` preview diffs (Spec 11I).

pub mod arena_telemetry;
pub mod daemon;
pub mod dag;
