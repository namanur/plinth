<p align="center">
  <img src="assets/plinth-icon.png" width="220" alt="Plinth 3D Engine Icon" />
</p>

<h1 align="center">PLINTH</h1>

<p align="center">
  <strong>Lightweight, zero-dependency, pure-Rust 3D geometry, botanical modeling, Freestyle ink strokes, and fail-closed structural QA for LLMs &amp; Three.js.</strong>
</p>

<p align="center">
  <code>MIT Licensed</code> · <code>Zero External Crates</code> · <code>Right-Handed Y-Up Meters</code> · <code>8 GB RAM Friendly</code>
</p>

---

## Why Plinth Exists

Blender is incredible, but it is a 300+ MB GUI suite built for human mouse clicks—not for 10–20 LLM agents iterating on rooms, plants, and stylized Three.js scenes on an 8 GB RAM Linux laptop.

**Plinth** distills the highest-leverage ideas from modern headless 3D engines (`vcad`, `KILN`, `instruktlabs/kiln`, `wrong.systems`, and `manifold`) into a clean-room, **MIT-licensed pure-`std` Rust workspace** that compiles in under 2 seconds and outputs native `.glb` + chained ink stroke JSON + fail-closed spatial audit receipts.

## Workspace Architecture

```text
plinth/
├── assets/plinth-icon.png         # Neo-Brutalist Risograph emblem
├── docs/ARCHITECTURE.md           # TigerStyle crate contracts & invariants
├── crates/
│   ├── plinth-core/               # f64 Mesh, OKLab color mixing, baked cavity/top/under shade, Bishop-frame sweeps, binary glTF 2.0 (.glb) exporter
│   ├── plinth-botany/             # Parallel Transport stems, golden-angle phyllotaxis, UV-grid Bezier leaves, 2D Monstera fenestration, Space Colonization + da Vinci pipe model, rule-based scatter
│   ├── plinth-strokes/            # Dihedral creases, boundaries, material-ID seams, greedy polyline chaining with normalized arc_t in [0,1], JSON export
│   ├── plinth-lint/               # Structural QA (FLUSH_FACES + nudge vector, FLOATING_PART, GROUND_DIP), Holds/Stale/Violated receipts, content-addressed programRef store
│   └── plinth-cli/                # `plinth` CLI (`plinth demo-room`, `plinth version`)
├── viewer/index.html              # WebGL2 Three.js NPR Viewer (PBR Studio, CAD Wireframe, Freestyle Ink + Roberts Cross + UV wobble + brush quads, Spider-Verse Ben-Day Halftone)
└── scripts/dag_runner.py          # Zero-dependency Kahn-DAG + SHA-256 early-cutoff cache runner composing `plinth` with permissive binaries (hullyeah, bonedry, jolteon, clipen)
```

## Quick Start

```bash
# Run all 15 workspace unit tests (zero external crates, compiles in <1s)
cargo test --workspace

# Generate the demo sunlit studio room (GLB + chained Freestyle strokes + audit receipt)
cargo run --release -p plinth-cli -- demo-room viewer

# Preview in the Three.js WebGL2 NPR viewer
python3 -m http.server 8080 -d viewer
# Open http://localhost:8080
```

## Composing External Permissive Engines (DAG Runner)

Instead of turning Plinth into a monolith, `scripts/dag_runner.py` composes `plinth` with permissive MIT/Apache-2.0 binaries (`hullyeah` for UV packing/CoACD hulls/ORM baking, `bonedry` for XPBD cloth & wind sway, `jolteon` for mathematical render oracles, `clipen` for 2D vector→3D extrusions) using topological Kahn waves and SHA-256 early-cutoff caching:

```bash
python3 scripts/dag_runner.py --self-test
```

## License

MIT © 2026 Naman Urwar. Built clean-room with zero GPL dependencies.
