"""H2, the M2 held-out set (M2 plan, advisor 13 Dec): 48 props, 12 per family (4 tier 1 + 8 tier 2; budgets 5 tiny /
5 small / 2 medium), written blind by a fresh subagent, frozen before any generator code. Used only for the H2
baseline (frozen M1.8 builder) and the one M2 gate run. Main Claude reads only aggregate numbers."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from polyzero import ir
from polyzero.bench import heldout

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "targets" / "h2"
FAMILIES = ("medieval_fantasy", "buildings_structures", "nature", "scifi_vehicles")
META = ("difficulty.yaml", "families.yaml", "features.json")


def _props(folder):
    return sorted(p for p in folder.glob("[0-9a-z]*.yaml") if p.stem not in ("difficulty", "families"))


def _manifest_ok(folder):
    listed = dict(line.split()[::-1] for line in (folder / "MANIFEST.sha256").read_text().splitlines())
    return all(hashlib.sha256((folder / n).read_bytes()).hexdigest() == h for n, h in listed.items())


def test_the_whole_union_gallery_is_frozen():
    """The 45 and H1 are part of H2's identification gallery (R3): their manifests must hold too."""
    assert _manifest_ok(ROOT / "targets" / "m1v2") and _manifest_ok(ROOT / "targets" / "h1")
    names = [p.stem for f in ("m1v2", "h1", "h2") for p in _props(ROOT / "targets" / f)]
    assert len(names) == len(set(names)) == 125


def test_tris_within_budget():
    """R4: the kernel does not enforce budget tri ranges, so the set checks its own (D06)."""
    from polyzero.bench.target_features import features
    from polyzero.config import load_config
    cfg = load_config()
    bad = []
    for path in _props(DIR):
        prog = ir.load(path)
        lo, hi = cfg["budget_tiers"][prog.budget]["tris"]
        n = features(prog, cfg)["tris"]
        if not lo <= n <= hi:
            bad.append((path.stem, prog.budget, n))
    assert bad == []


def test_manifest_matches_files():
    listed = dict(line.split()[::-1] for line in (DIR / "MANIFEST.sha256").read_text().splitlines())
    files = [p.name for p in _props(DIR)] + list(META)
    assert len(files) == 51 and sorted(listed) == sorted(files)
    for name in files:
        assert hashlib.sha256((DIR / name).read_bytes()).hexdigest() == listed[name], f"{name} changed after the freeze"


def test_mix_per_family():
    tier = yaml.safe_load((DIR / "difficulty.yaml").read_text())
    fam = yaml.safe_load((DIR / "families.yaml").read_text())
    names = {p.stem for p in _props(DIR)}
    assert set(tier) == set(fam) == names and len(names) == 48
    assert Counter(fam.values()) == {f: 12 for f in FAMILIES}
    for f in FAMILIES:
        mine = [n for n in names if fam[n] == f]
        assert Counter(tier[n] for n in mine) == {1: 4, 2: 8}, f
        assert Counter(ir.load(DIR / f"{n}.yaml").budget for n in mine) == {"tiny": 5, "small": 5, "medium": 2}, f


def _style(folder):
    prims, kinds, bad = set(), set(), []
    for path in _props(folder):
        for part in ir.load(path).parts:
            for op in part.ops:
                kinds.add(op.kind)
                if op.kind == "prim":
                    prims.add(op.params["type"])
                if op.kind == "array" and op.params["mode"] == "radial" and op.params["axis"] != "z":
                    bad.append(f"{path.stem}/{part.name}: radial array about {op.params['axis']}")
    return prims, kinds, bad


def test_style_within_the_45_and_the_7():
    """Only prims and op kinds the 45 or the 7 use; radial arrays about z. Parents are allowed (the 7 use them)."""
    prims, kinds, bad = _style(DIR)
    ref = [_style(ROOT / "targets" / "m1v2"), _style(ROOT / "examples")]
    assert bad == []
    assert prims <= ref[0][0] | ref[1][0] and kinds <= ref[0][1] | ref[1][1]


def test_set_is_ready_and_matches_its_frozen_quota_table():
    rows, table, ok = heldout.main(["--folder", "targets/h2", "--extra", "targets/h1", "--quotas", "quotas_h2"])
    assert ok
    frozen = json.loads((DIR / "features.json").read_text())
    assert frozen["ready"] and frozen["quota_table"] == json.loads(json.dumps(table))
