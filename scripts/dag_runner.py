#!/usr/bin/env python3
"""Zero-dependency Kahn-DAG + SHA-256 early-cutoff cache runner for plinth."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MISSING = "<missing>"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    p = Path(path)
    if not p.is_file():
        return MISSING
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def as_list(value):
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def normalize_cmd(cmd):
    return shlex.join([str(x) for x in cmd]) if isinstance(cmd, (list, tuple)) else str(cmd or "")


def load_spec(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data.get("goals", data.get("nodes", data)) if isinstance(data, dict) else data
    if isinstance(raw, dict):
        goals = {name: dict(node, name=name) for name, node in raw.items()}
    elif isinstance(raw, list):
        goals = {node["name"]: dict(node) for node in raw}
    else:
        raise ValueError("spec must define goals as an object or list")
    for name, node in goals.items():
        node["inputs"] = as_list(node.get("inputs"))
        node["outputs"] = as_list(node.get("outputs"))
        node["deps"] = as_list(node.get("deps"))
        for dep in node["deps"]:
            if dep not in goals:
                raise ValueError(f"goal {name!r} depends on unknown goal {dep!r}")
    return goals


def kahn_waves(goals):
    indegree = {name: len(set(node["deps"])) for name, node in goals.items()}
    children = {name: [] for name in goals}
    for name, node in goals.items():
        for dep in set(node["deps"]):
            children[dep].append(name)
    ready = sorted(name for name, deg in indegree.items() if deg == 0)
    waves, seen = [], 0
    while ready:
        waves.append(ready)
        seen += len(ready)
        nxt = []
        for name in ready:
            for child in sorted(children[name]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    nxt.append(child)
        ready = sorted(nxt)
    if seen != len(goals):
        raise ValueError("dependency cycle detected in pipeline spec")
    return waves


def load_cache(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data.get("nodes", {}) if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(path, nodes):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "nodes": nodes}, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def node_key(node, base, results):
    parts = ["cmd:" + normalize_cmd(node.get("cmd")), "fallback:" + normalize_cmd(node.get("fallback_cmd"))]
    for rel in node["inputs"]:
        parts.append(f"in:{rel}:{sha256_file(Path(base) / rel)}")
    for dep in sorted(set(node["deps"])):
        parts.append(f"dep:{dep}:{results.get(dep, MISSING)}")
    return sha256_bytes("\n".join(parts).encode("utf-8"))


def outputs_valid(node, entry, base):
    if not entry or entry.get("key") != node["_key"]:
        return False
    saved = entry.get("outputs", {})
    for rel in node["outputs"]:
        if sha256_file(Path(base) / rel) != saved.get(rel, MISSING):
            return False
    return True


def execute_node(node, base):
    cmd = normalize_cmd(node.get("cmd"))
    fallback = normalize_cmd(node.get("fallback_cmd"))
    proc = subprocess.run(cmd, shell=True, cwd=base, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0 and fallback:
        proc = subprocess.run(fallback, shell=True, cwd=base, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"goal {node['name']!r} failed (rc={proc.returncode}):\n{proc.stdout}")
    outs = {rel: sha256_file(Path(base) / rel) for rel in node["outputs"]}
    digest = sha256_bytes(json.dumps(outs, sort_keys=True).encode("utf-8"))
    return {"key": node["_key"], "outputs": outs, "digest": digest, "stdout": proc.stdout}


def run_pipeline(spec_path, base_dir=None, dry_run=False, quiet=False):
    base = Path(base_dir or os.getcwd()).resolve()
    goals = load_spec(spec_path)
    waves = kahn_waves(goals)
    if dry_run:
        for i, wave in enumerate(waves, 1):
            print(f"[dry-run] wave {i}: {', '.join(wave)}")
        return {"waves": waves, "hits": 0, "misses": 0, "dry_run": True}
    cache_path = base / ".plinth" / "cache.json"
    cache = load_cache(cache_path)
    results, stats = {}, {"waves": waves, "hits": 0, "misses": 0, "dry_run": False}
    for i, wave in enumerate(waves, 1):
        if not quiet:
            print(f"[wave {i}] {', '.join(wave)}")
        for name in wave:
            goals[name]["_key"] = node_key(goals[name], base, results)
        tasks, hits = [], {}
        for name in wave:
            node = goals[name]
            entry = cache.get(name)
            if outputs_valid(node, entry, base):
                hits[name] = entry
            else:
                tasks.append(node)
        if hits:
            for name, entry in hits.items():
                results[name] = entry["digest"]
                stats["hits"] += 1
                if not quiet:
                    print(f"  [hit] {name}")
        if tasks:
            workers = min(8, len(tasks))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {name: pool.submit(execute_node, goals[name], base) for name in wave if name not in hits}
                for name, fut in futures.items():
                    out = fut.result()
                    cache[name] = {"key": out["key"], "outputs": out["outputs"], "digest": out["digest"]}
                    results[name] = out["digest"]
                    stats["misses"] += 1
                    if not quiet:
                        print(f"  [run] {name}")
    save_cache(cache_path, cache)
    return stats


def self_test():
    py = shlex.quote(sys.executable)

    def cmd(code):
        return f"{py} -c {shlex.quote(code)}"
    with tempfile.TemporaryDirectory() as td:
        log = "log.txt"
        spec = {
            "goals": {
                "gen": {"cmd": cmd("open('a.txt','w').write('alpha'); open('log.txt','a').write('gen\\n')"), "outputs": ["a.txt"]},
                "mid": {"cmd": cmd("open('b.txt','w').write(open('a.txt').read()+'mid'); open('log.txt','a').write('mid\\n')"), "deps": ["gen"], "outputs": ["b.txt"]},
                "side": {"cmd": cmd("open('d.txt','w').write(open('a.txt').read()+'side'); open('log.txt','a').write('side\\n')"), "deps": ["gen"], "outputs": ["d.txt"]},
                "last": {"cmd": cmd("open('c.txt','w').write(open('b.txt').read()+'last'); open('log.txt','a').write('last\\n')"), "deps": ["mid", "side"], "outputs": ["c.txt"]},
            }
        }
        spec_path = Path(td) / "pipeline.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        first = run_pipeline(spec_path, base_dir=td, quiet=True)
        assert first["misses"] == 4 and first["hits"] == 0, first
        lines = (Path(td) / log).read_text().splitlines()
        assert lines[0] == "gen" and lines[-1] == "last", lines
        assert set(lines[1:3]) == {"mid", "side"}, lines
        second = run_pipeline(spec_path, base_dir=td, quiet=True)
        assert second["hits"] == 4 and second["misses"] == 0, second
        assert (Path(td) / log).read_text().splitlines() == lines
        assert (Path(td) / "c.txt").read_text() == "alphamidlast"
    print("self-test OK: DAG order, cache miss then hit, outputs intact")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kahn-DAG + SHA-256 early-cutoff cache runner")
    parser.add_argument("--spec", default="pipeline.json", help="path to JSON pipeline spec")
    parser.add_argument("--dry-run", action="store_true", help="print topological waves without executing")
    parser.add_argument("--self-test", action="store_true", help="run internal unit test")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    stats = run_pipeline(args.spec, dry_run=args.dry_run)
    if not args.dry_run:
        print(f"done: {stats['hits']} hit(s), {stats['misses']} run(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
