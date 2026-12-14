"""D52 STOP C re-measure verdict (advisor 15 Dec, Q4 item 6): reads the pre-registered selection from one stopc2 run
directory mechanically and maps it to the band table. Committed BEFORE the run.

Selection (as D50 / report.md): kind prefix_head, dtype fp32_shared, views 4, grid 4, beam 8, children (K) 16;
value = e2e_valued_per_s_at_k; per (parts tokens, trunk) the WORSE of well / watchtower.
Bars: 10 % share = 595/s; 20 % share pass bar = 328/s (298 + 10 % margin).
Outcome (D52, from p48 = M2 without Large; Large needs the same trunk to pass at p96):
  some trunk >= 595 at p48 -> PASS at 10 %: train the largest trunk >= 595 (p96 pass reported for Large);
  else some trunk >= 328 at p48 -> the 20 % share applies, no further leaf round: the largest trunk >= 328;
  else -> nano5, FAIL recorded, gate (b) decides at step 8.
Rows: chosen (the ARM's build + mask, Rust raster if kept), python (numpy + torch raster, report), and the derived
numpy + Rust-raster row (report; the 9(v) contingency, D52 amendment (O2 control arm) (viii)):
  e2e' = 1 / (1/e2e_chosen - build_s_chosen + build_s_numpy), build_s_numpy = (new_ms_per_child +
  mask.mask_ms_per_child) / 1e3 from leaf_masked.json (exact: build_s enters the leaf additively).
Report-only row added after the run (advisor 15 Dec, R12 contingency for the Rust raster; the verdict field is
unchanged): derived_arm_torch_raster = the python row with the chosen arm's build, 1 / (1/e2e_python - build_s_python +
build_s_chosen).
Refuses a run whose log says void, or whose rows do not carry the expected arm.
"""
import argparse
import json
import sys
from pathlib import Path

BAR10, BAR20 = 595.0, 328.0
TRUNKS = ("nano5", "nano10", "nano15")
MODELS = ("well", "watchtower")


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def select(rs):
    """{(trunk, model): (e2e, build_s)} from the pre-registered prefix_head rows."""
    out = {}
    for r in rs:
        if (r.get("kind") == "prefix_head" and r["dtype"] == "fp32_shared" and r["views"] == 4 and r["grid"] == 4
                and r["beam"] == 8 and r["children"] == 16):
            key = (r["preset"], r["example"])
            if key in out:
                sys.exit(f"duplicate selected row {key}")
            out[key] = (r["e2e_valued_per_s_at_k"], r["build_s"])
    missing = [(t, m) for t in TRUNKS for m in MODELS if (t, m) not in out]
    if missing:
        sys.exit(f"missing selected rows {missing}")
    return out


def worse(sel):
    return {t: min(sel[(t, m)][0] for m in MODELS) for t in TRUNKS}


def outcome(p48, p96):
    pass10 = [t for t in TRUNKS if p48[t] >= BAR10]
    if pass10:
        t = pass10[-1]
        return {"band": ">= 595 (10 % share PASS)", "trunk": t, "large_p96_pass": p96[t] >= BAR10}
    pass20 = [t for t in TRUNKS if p48[t] >= BAR20]
    if pass20:
        t = pass20[-1]
        return {"band": "328-595 (20 % share, no further leaf round)", "trunk": t, "large_p96_pass": p96[t] >= BAR20}
    return {"band": "< 328 (FAIL recorded; gate (b) decides at step 8)", "trunk": "nano5", "large_p96_pass": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="out/stopc2")
    ap.add_argument("--arm", required=True, choices=["rust", "scalar", "python"])
    ap.add_argument("--out", default=None, help="write the verdict JSON here (default DIR/verdict.json)")
    a = ap.parse_args()
    d = Path(a.dir)
    log = (d / "stopc2.log").read_text()
    if "VOID" in log:
        sys.exit("the run is void (stopc2.log): its numbers are never read")
    if "done " not in log:
        sys.exit("the run did not finish")
    lb = json.loads((d / "leaf_masked.json").read_text())
    numpy_build = {m: (lb[m]["new_ms_per_child"] + lb[m]["mask"]["mask_ms_per_child"]) / 1e3 for m in MODELS}
    report = {"arm": a.arm, "bars": {"10%": BAR10, "20%": BAR20}, "rows": {}}
    for row in ("chosen", "python", "derived_numpy_rust_raster", "derived_arm_torch_raster"):
        per_p = {}
        for p in (48, 96):
            src = "python" if row in ("python", "derived_arm_torch_raster") else "chosen"
            rs = rows(d / f"spike_{src}_p{p}.jsonl")
            want = "python" if src == "python" else a.arm
            arms = {r.get("leaf_arm") for r in rs if r.get("kind") == "prefix_head"}
            if arms != {want}:
                sys.exit(f"spike_{src}_p{p}: leaf_arm {arms}, expected {want}")
            sel = select(rs)
            if row == "derived_numpy_rust_raster":
                sel = {k: (round(1 / (1 / v - b + numpy_build[k[1]]), 1), numpy_build[k[1]]) for k, (v, b) in sel.items()}
            if row == "derived_arm_torch_raster":  # advisor 15 Dec (R12, report only): the Rust-raster contingency =
                # the python row (numpy build + torch raster) with the chosen arm's build: 1/(1/e2e_py - b_py + b_arm)
                arm_b = {k: b for k, (_, b) in select(rows(d / f"spike_chosen_p{p}.jsonl")).items()}
                sel = {k: (round(1 / (1 / v - b + arm_b[k]), 1), arm_b[k]) for k, (v, b) in sel.items()}
            per_p[p] = {"per_model": {f"{t}/{m}": sel[(t, m)][0] for t in TRUNKS for m in MODELS}, "worse": worse(sel)}
        per_p["outcome"] = outcome(per_p[48]["worse"], per_p[96]["worse"])
        report["rows"][row] = per_p
    report["verdict"] = report["rows"]["chosen"]["outcome"]
    out = Path(a.out) if a.out else d / "verdict.json"
    out.write_text(json.dumps(report, indent=1))
    for row, v in report["rows"].items():
        print(row, "p48", v[48]["worse"], "p96", v[96]["worse"], "->", v["outcome"])
    print("VERDICT (chosen row):", report["verdict"])


if __name__ == "__main__":
    main()
