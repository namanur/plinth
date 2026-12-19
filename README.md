<p align="center">
  <img src="assets/plinth-icon.png" width="220" alt="Plinth 3D Engine Icon" />
</p>

<h1 align="center">PLINTH</h1>

<p align="center">
  <strong>Headless, low-RAM, pure-Rust 3D virtual-set engine for LLMs — build cities, rooms, plants, and characters from references, stage cameras, and record shots for Three.js &amp; filmmaking.</strong>
</p>

<p align="center">
  <code>MIT Licensed</code> · <code>Zero External Crates</code> · <code>Right-Handed Y-Up Meters</code> · <code>8 GB RAM Friendly</code>
</p>

---

## Why Plinth Exists

Blender is powerful, but it is a heavy GUI suite built for human mouse clicks—not for LLM agents generating a full city block or interior virtual set from a drawing, placing characters inside it, moving cameras, and recording takes on an 8 GB RAM machine.

**Plinth** is a clean-room, **MIT-licensed pure-`std` Rust workspace** designed as a lightweight, headless 3D workspace drop-in for LLMs. It compiles to a **401 KB** native binary in ~3 seconds and outputs standard `.glb` scenes, chained Freestyle/blueprint edge strokes, and fail-closed spatial QA receipts so LLMs never ship floating props or z-fighting walls.

## Workspace Architecture

```text
plinth/
├── assets/plinth-icon.png         # Plinth repository emblem
├── docs/ARCHITECTURE.md           # TigerStyle crate contracts & invariants
├── crates/
│   ├── plinth-core/               # f64 Mesh, OKLab shading, Bishop-frame sweeps, binary glTF 2.0 (.glb) exporter
│   ├── plinth-botany/             # Parallel Transport stems, phyllotaxis, UV-grid Bezier leaves, Space Colonization trees, scatter
│   ├── plinth-strokes/            # Dihedral creases, boundaries, material-ID seams, greedy polyline chaining, JSON export
│   ├── plinth-lint/               # Structural QA (FLUSH_FACES + nudge vector, FLOATING_PART, GROUND_DIP), fail-closed receipts, programRef store
│   └── plinth-cli/                # `plinth` CLI (`plinth demo-room`, `plinth version`)
├── viewer/index.html              # Three.js Virtual-Set Viewport (Lit PBR, Clay Studio, CAD Wireframe, Freestyle Ink + Roof Cutaway)
└── scripts/dag_runner.py          # Zero-dependency Kahn-DAG + SHA-256 early-cutoff cache runner composing `plinth` with permissive binaries (hullyeah, bonedry, jolteon, clipen)
```

## Roadmap: Headless Virtual Set & Movie Pipeline

- **v0.1 (Shipped):** Pure-Rust geometry kernel, `.glb` exporter, procedural botany, chained Freestyle strokes, fail-closed spatial linter (`FLUSH_FACES` / `FLOATING_PART` / `GROUND_DIP`), Kahn-DAG runner, and Three.js viewport.
- **v0.2 (Next — Virtual Set & Camera Rig):**
  - Declarative scene DSL (`plinth-scene`) for city blocks, architecture, interiors, and named anchors.
  - Camera rail & shot-list engine (keyframed dolly/pan/orbit, focal length, 16:9 / 9:16 framing, deterministic frame capture).
  - Character rigging & animation handoff (via `bonedry` / glTF skeletal clips) + physics/collision settling (via `hullyeah` / `phyz`).
  - `plinth-mcp` stdio server for direct LLM virtual-set construction and live shot iteration.

## Quick Start

```bash
# Run all 15 workspace unit tests (zero external crates, compiles in <1s)
cargo test --workspace

# Generate the demo virtual set (GLB + chained strokes + fail-closed audit receipt)
cargo run --release -p plinth-cli -- demo-room viewer

# Preview in the Three.js virtual-set viewport
python3 -m http.server 8080 -d viewer
# Open http://localhost:8080
```

## License

MIT © 2026 Naman Urwar. Built clean-room with zero GPL dependencies.
