"""D52 O2 keep run 2 verdict (o2_log section 4; advisor 15 Dec Q2), committed BEFORE run 2.

Per model: unit = arm_ms_per_child + mask.arm_mask_ms_per_child, median of the 3 reps per arm; numpy = median over
the Rust processes of new_ms_per_child + mask.mask_ms_per_child (as run 1's .552 / 1.754). Void if any rep has
not_identical, arm_not_identical or arm_wmax_not_identical != 0. Valid only if, per model, with D = run-1 median -
run-2 median: D(Rust) >= 0, |D(control) - D(Rust)| <= max(.03, .03 x run-1 control) and |D(numpy) - D(Rust)| <= the
same. Kept only if valid and control / Rust >= 2.0 on BOTH models. Run 1 = docs/m2/o2/run1.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("well", "watchtower")


def medians(d):
    out, void = {}, []
    for m in MODELS:
        reps = {a: [json.loads((d / f"keep_{a}_{i}.json").read_text())[m] for i in (1, 2, 3)] for a in ("rust", "scalar")}
        for a, rs in reps.items():
            for i, r in enumerate(rs, 1):
                bad = r["not_identical"] or r["arm"]["arm_not_identical"] or r["mask"]["arm_wmax_not_identical"]
                if bad:
                    void.append(f"{m} {a} rep {i}")
        unit = {a: statistics.median(r["arm"]["arm_ms_per_child"] + r["mask"]["arm_mask_ms_per_child"] for r in rs)
                for a, rs in reps.items()}
        unit["numpy"] = statistics.median(r["new_ms_per_child"] + r["mask"]["mask_ms_per_child"] for r in reps["rust"])
        out[m] = unit
    return out, void


def main():
    run2 = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/m2/o2/run2"
    one, void1 = medians(ROOT / "docs/m2/o2/run1")
    two, void2 = medians(run2)
    assert not void1
    report = {"run1": one, "run2": two, "void": void2, "models": {}}
    valid, kept = not void2, not void2
    for m in MODELS:
        d = {a: one[m][a] - two[m][a] for a in ("rust", "scalar", "numpy")}
        tol = max(0.03, 0.03 * one[m]["scalar"])
        ok = d["rust"] >= 0 and abs(d["scalar"] - d["rust"]) <= tol and abs(d["numpy"] - d["rust"]) <= tol
        ratio = two[m]["scalar"] / two[m]["rust"]
        report["models"][m] = {"delta": d, "tolerance": tol, "arm_neutral": ok, "ratio": ratio, "ratio_ok": ratio >= 2.0}
        valid &= ok
        kept &= ratio >= 2.0
    report["valid"] = valid
    report["kept"] = valid and kept
    (run2 / "verdict.json").write_text(json.dumps(report, indent=1))
    for m, v in report["models"].items():
        print(m, "run2 rust %.3f control %.3f numpy %.3f" % (two[m]["rust"], two[m]["scalar"], two[m]["numpy"]),
              "ratio %.2f" % v["ratio"], "D", {k: round(x, 3) for k, x in v["delta"].items()}, "neutral", v["arm_neutral"])
    print("VALID" if valid else "VOID/INVALID", "| Rust op layer", "KEPT" if report["kept"] else "NOT KEPT")


if __name__ == "__main__":
    main()
