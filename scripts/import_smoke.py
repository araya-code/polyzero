"""M2 step 9: engine import smoke test (Blender part; report-only).

python scripts/import_smoke.py [--gen] [--count N] [--out DIR]

For each program (default: the 7 examples; with --gen also 1 seed per registered generator kind):
export glb + stage manifest with polyzero.blender.run.compile_program into an output folder under out/, re-import
each glb into headless Blender (blender -b --python scripts/import_smoke_worker.py, as parity_worker.py) and compare:
node names and parent hierarchy, per-node world pivot against manifest pivot, total triangles against manifest tris,
whole-model bounding box against the kernel build's. Prints one line per program and a total; exit 1 on any fail.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polyzero import gen, ir  # noqa: E402
from polyzero.blender import manifest as M  # noqa: E402
from polyzero.blender import run  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.kernel import build  # noqa: E402

EXAMPLES = ("barrel", "crate", "street_lamp", "sword", "table", "watchtower", "well")
WORKER = Path(__file__).with_name("import_smoke_worker.py")
TOL = 1e-4


def kernel_bbox(source, cfg):
    """[[min x,y,z], [max x,y,z]] of the kernel build, world PolyIR axes (Z up, metres)."""
    parts = build(M.canonical_program(source, cfg), cfg)
    verts = np.concatenate([p.mesh.verts for p in parts], axis=0)
    return [verts.min(axis=0).tolist(), verts.max(axis=0).tolist()]


def compare(manifest, got, bbox, tol=TOL):
    """First difference between the manifest + kernel bbox and a re-imported glb, or None when they match."""
    if "error" in got:
        return f"import error: {got['error']}"
    expected = {n["name"]: n for n in manifest["nodes"]}
    names = set(got["nodes"])
    if names != set(expected):
        missing = sorted(set(expected) - names)
        extra = sorted(names - set(expected))
        return f"node names differ: missing {missing[:4]}, extra {extra[:4]}"
    for name in sorted(expected):
        node, seen = expected[name], got["nodes"][name]
        if (seen.get("parent") or None) != (node["parent"] or None):
            return f"{name}: parent {seen.get('parent')!r} != {node['parent']!r}"
        p = np.asarray(seen["pivot"], dtype=float)
        q = np.asarray(node["pivot"], dtype=float)
        if p.shape != q.shape or not np.all(np.isfinite(p)):
            return f"{name}: pivot {seen['pivot']} has shape {p.shape}"
        diff = np.abs(p - q)
        if diff.max() > tol:
            return f"{name}: pivot {p.tolist()} != {q.tolist()} (max diff {diff.max():.2e} m)"
    if got["tris"] != manifest["tris"]:
        return f"tris {got['tris']} != {manifest['tris']}"
    a = np.asarray(got["bbox"], dtype=float)
    b = np.asarray(bbox, dtype=float)
    if a.shape != (2, 3) or b.shape != (2, 3) or not np.all(np.isfinite(a)):
        return f"bbox shape {a.shape} (kernel {b.shape})"
    diff = np.abs(a - b)
    if diff.max() > tol:
        i = np.unravel_index(int(np.argmax(diff)), diff.shape)
        return (f"bbox[{i[0]},{i[1]}] {a[i[0], i[1]]:.6f} != {b[i[0], i[1]]:.6f}"
                f" (max diff {diff.max():.2e} m)")
    return None


def specs_for(gen_flag, out_dir, cfg):
    """[{"name", "source"}] for the examples and, with gen_flag, one seed per registered generator kind."""
    specs = [{"name": name, "source": ROOT / "examples" / f"{name}.yaml"} for name in EXAMPLES]
    if gen_flag:
        registry = gen.registry()
        for kind in sorted(registry):
            program = gen.generate(kind, registry[kind].BUDGETS[0], "plain", 0, cfg)
            name = f"gen_{kind}"
            source = out_dir / f"{name}.json"
            ir.save(program, source)
            specs.append({"name": name, "source": source})
    return specs


def run_import_smoke(specs, out_dir, cfg=None):
    """Export, re-import and compare every program. Returns [(name, first difference or None)]."""
    cfg = load_config() if cfg is None else cfg
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results, entries = {}, []
    for spec in specs:
        name = spec["name"]
        try:
            bbox = kernel_bbox(spec["source"], cfg)
            glb = out_dir / f"{name}.glb"
            run.compile_program(spec["source"], [glb], cfg)
            manifest = json.loads(M.path_for(glb).read_text(encoding="utf-8"))
            entries.append((name, manifest, bbox, glb))
        except Exception as e:
            results[name] = "export failed: " + " ".join(str(e).split())[:200]
    if entries:
        job = {"glbs": [str(glb) for _, _, _, glb in entries]}
        with tempfile.TemporaryDirectory() as folder:
            job_path, out_path = Path(folder) / "job.json", Path(folder) / "out.json"
            job_path.write_text(json.dumps(job), encoding="utf-8")
            try:
                run.run_blender(WORKER, [job_path, out_path], cfg)
                imported = json.loads(out_path.read_text(encoding="utf-8"))
            except Exception as e:
                imported = [{"error": "worker failed: " + " ".join(str(e).split())[:200]}] * len(entries)
        if len(imported) != len(entries):
            imported = [{"error": f"worker returned {len(imported)} results"}] * len(entries)
        for (name, manifest, bbox, _), got in zip(entries, imported):
            results[name] = compare(manifest, got, bbox)
    return [(spec["name"], results.get(spec["name"])) for spec in specs]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python scripts/import_smoke.py")
    parser.add_argument("--gen", action="store_true",
                        help="also export and check 1 seed of every registered generator kind")
    parser.add_argument("--count", type=int, default=None, help="only the first N programs")
    parser.add_argument("--out", default=None, help="output folder under out/ (default out/import_smoke)")
    args = parser.parse_args(argv)
    cfg = load_config()
    out_dir = (Path(args.out) if args.out else ROOT / "out" / "import_smoke").resolve()
    blocked = (ROOT / "targets").resolve()
    if out_dir == blocked or blocked in out_dir.parents:
        raise SystemExit("refusing to write under targets/")
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = specs_for(args.gen, out_dir, cfg)
    if args.count is not None:
        specs = specs[:args.count]
    results = run_import_smoke(specs, out_dir, cfg)
    failed = 0
    for name, bad in results:
        if bad is None:
            print(f"{name}: PASS")
        else:
            failed += 1
            print(f"{name}: FAIL {bad}")
    print(f"total: {len(results) - failed}/{len(results)} PASS, {failed} FAIL")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
