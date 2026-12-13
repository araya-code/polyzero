"""D44(11) acceptance (advisor, 13 Dec): a reference rebuilt on C1b (staged by ref_build --dest) against the committed
one at a git ref. Read-only.  python scripts/ref_compare.py out/ref_cpu16_stage [--at m1.8-gate] [--path docs/m1_8/ref_cpu16]
(i) every new row has snap_ties; rows with snap_ties == 0: progs SHA256 line and iou, evals, parts, failures, budget
    identical to the old reference (up to its first tie the old run followed the same path);
(ii) rows with snap_ties > 0 may differ: each is recorded (dIoU, evals, parts, same_prog); a change of reach, identified
    or below_floor stops for the advisor + Arjun; 20_tank s0 must reproduce the old IoU (the proof);
(iii) meta.cross_os recomputed with the D44(8) bounds: ok; (iv) bar.txt says REFERENCE OK;
guard: max lifted tier 1+2 wall <= 400 s. Exit 1 on any failure. (Seed independence, (v), is a separate rerun.)"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("iou", "evals", "parts", "failures", "budget")
WALL_GUARD = 400.0


def show(at, path):
    return subprocess.run(["git", "show", f"{at}:{path}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def rows(text):
    return {(r["name"], r["seed"]): r for r in map(json.loads, filter(str.strip, text.splitlines()))}


def bar_section(text):
    return text.split("D40(1) cap evidence")[0]


def _sums(text):
    return {line.split("progs/")[1].strip(): line.split()[0] for line in text.splitlines() if "progs/" in line}


def compare(new_dir, at, path):
    new_dir = Path(new_dir)
    out = []
    ra, rb = rows(show(at, f"{path}/rows.jsonl")), rows((new_dir / "rows.jsonl").read_text())
    sa, sb = _sums(show(at, f"{path}/SHA256SUMS")), _sums((new_dir / "SHA256SUMS").read_text())
    file = lambda k: f"{k[0]}_s{k[1]}.yaml"  # noqa: E731
    missing = sorted(f"{k[0]} s{k[1]}" for k, r in rb.items() if "snap_ties" not in r)
    out.append((set(ra) == set(rb) and len(rb) == 66 and not missing,
                f"(i) {len(rb)} rows (old {len(ra)}), all with snap_ties; missing {missing[:6]}"))
    calm = [k for k in rb if not rb[k].get("snap_ties")]
    diff = {f"{k[0]} s{k[1]}": [f for f in FIELDS if ra.get(k, {}).get(f) != rb[k].get(f)]
            + (["prog"] if sa.get(file(k)) != sb.get(file(k)) else []) for k in calm}
    diff = {k: v for k, v in diff.items() if v}
    out.append((not diff, f"(i) {len(calm)} rows without ties identical (fields {FIELDS} + prog); differ {diff}"))
    tied, moved = [], []
    for k in sorted(k for k in rb if rb[k].get("snap_ties")):
        a, b = ra.get(k, {}), rb[k]
        rec = {"row": f"{k[0]} s{k[1]}", "ties": b["snap_ties"], "dIoU": round(b["iou"] - a.get("iou", 0), 4),
               "evals": [a.get("evals"), b["evals"]], "parts": [a.get("parts"), b["parts"]],
               "same_prog": sa.get(file(k)) == sb.get(file(k))}
        tied.append(rec)
        if any(a.get(f) != b.get(f) for f in ("reach", "identified", "below_floor")):
            moved.append(rec["row"])
    out.append((not moved, f"(ii) {len(tied)} rows with ties {tied}; reach/identified/below_floor changed {moved}"))
    tank = ("20_tank", 0)
    out.append((tank in rb and rb[tank]["iou"] == ra.get(tank, {}).get("iou"),
                f"(ii) 20_tank s0 reproduces the old IoU: {ra.get(tank, {}).get('iou')} -> {rb.get(tank, {}).get('iou')}"))
    xb = json.loads((new_dir / "meta.json").read_text()).get("cross_os") or {}
    out.append((bool(xb.get("ok")), f"(iii) meta.cross_os ok (D44(8) bounds): {xb.get('ok')}, "
                                    f"identical {xb.get('n_identical')}/{xb.get('n_cmp')}"))
    out.append(("REFERENCE OK" in (new_dir / "bar.txt").read_text(), "(iv) bar.txt: REFERENCE OK"))
    walls = {f"{r['name']} s{r['seed']}": r["wall"] for r in rb.values() if r.get("tier") in (1, 2)}
    top = max(walls.items(), key=lambda kv: kv[1]) if walls else (None, 0)
    out.append((top[1] <= WALL_GUARD, f"guard: max lifted t1+2 wall {top} <= {WALL_GUARD} s"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("--at", default="m1.8-gate")
    ap.add_argument("--path", default="docs/m1_8/ref_cpu16")
    a = ap.parse_args()
    res = compare(a.new, a.at, a.path)
    for ok, text in res:
        print(("  ok    " if ok else "  FAIL  ") + text)
    good = all(ok for ok, _ in res)
    print("REBUILD ACCEPTED (D44(11))" if good else "STOP: Arjun + advisor (D44(11))")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
