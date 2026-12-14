"""D42(7) + D43 + D44 pre-gate run driver. Gate machine = native Linux (D44: the Ryzen 9 5950X PC booted into Linux,
not WSL), gate device = CPU with the GPU hidden, GATE_THREADS threads (D43 amendment 1); every step runs on that host.

  gate host, idle:  <venv>/bin/python scripts/pregate.py --idle "yes: <note>" --steps gate45 examples_gate rebuild3
  then, idle:       <venv>/bin/python scripts/pregate.py --idle "yes: <note>" --steps examples_cpu4 cpu4_slow6 check
  options: [--out out/m18_pregate2] [--tag m1.8-gate-2] [--device cpu|gpu] (gpu = report-only runs, never the gate)

Steps (each skips or resumes when its output is already complete; re-running after a crash continues):
  gate45         the 45 s0 + Blender export (m1_gate --set m1v2 --export --resume)
  examples_gate  the 7 examples s0-2, programs saved
  rebuild3       D43 3(c): pregate_common.rebuild3_names rebuilt with --lift-clocks
  examples_cpu4  3(b2): the 7 examples CPU-4 s0, real caps, programs saved
  cpu4_slow6     rule 7: CPU-4 rerun of the 6 slowest gate45 props, real caps (needs all 45 rows)
  check          scripts/pregate_check.py (exit 1 = NOT READY)
D44: 3(b1) (cross-OS) is the reference's meta.cross_os (scripts/ref_build.py --cross), and (T) compares a CPU-4
mismatch with the reference program (the gate host's CPU-16 clocks-lifted build), so there are no WSL steps.
CPU-4 steps never run at the same time as gate steps. Never touches H1.
"""
import os
import sys

GATE_THREADS = 16  # D43 amendment 1: thread test on the dish (8 t 487 s, 16 t 504 s, 32 t 601 s, byte-identical)
DEVICE = "gpu" if "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1:][:1] == ["gpu"] else "cpu"
HIDE_GPU = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
if DEVICE == "cpu":  # hide the GPU before anything can import torch
    os.environ.update(HIDE_GPU)

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the checkout this script lives in, not the venv's editable install (D43 checkpoint A)
import polyzero  # noqa: E402

from pregate_common import TRIGGER_S, first_three, over_trigger, rebuild3_names  # noqa: E402

STEPS = ["gate45", "examples_gate", "rebuild3", "examples_cpu4", "cpu4_slow6", "check"]
GATE_STEPS = {"gate45", "examples_gate", "rebuild3"}
CPU4_STEPS = {"examples_cpu4", "cpu4_slow6"}


def gate_host():
    """D44: native Linux, not WSL (WSL kernels carry 'microsoft' in the release)."""
    return platform.system() == "Linux" and "microsoft" not in platform.release().lower()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def make_header(a, threads):
    import torch
    from polyzero.bench.m1_gate import machine
    m = machine()
    tags = git("tag", "--points-at", "HEAD").split()
    return (f"# pregate {git('rev-parse', 'HEAD')} tag={a.tag if a.tag in tags else '-'} "
            f"dirty={bool(git('status', '--porcelain', '--untracked-files=no'))} host={platform.platform()} "
            f"device={DEVICE} threads={threads} cuda={torch.cuda.is_available()} torch={torch.__version__} "
            f"load={'/'.join(f'{x:.2f}' for x in os.getloadavg())} cpu={m['cpu']} gpu={m['gpu']} "
            f"hip={m['hip'] if DEVICE == 'gpu' else 'n/a'} blender={m['blender']} py={sys.executable} "
            f"polyzero={polyzero.__file__} hashseed=0 idle={a.idle}\n")  # D44(11): every step runs with PYTHONHASHSEED=0


def run(cmd, log, head, env_extra=None, append=False):
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONPATH=str(ROOT), PYTHONHASHSEED="0",  # D44(11)
               **(env_extra or {}))
    print(">>", " ".join(cmd), "|", log, flush=True)
    with open(log, "a" if append else "w", encoding="utf-8") as f:
        f.write(head)
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
            f.flush()
        if p.wait():
            raise SystemExit(f"step failed ({p.returncode}): {' '.join(cmd)}")


def done(log):
    return log.exists() and any(l.startswith("GATE") for l in log.read_text(encoding="utf-8", errors="replace").splitlines())


def gate_rows(out):
    rows = {}
    path = out / "gate_s0" / "results.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["name"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/m18_pregate2")
    ap.add_argument("--steps", nargs="+", required=True, choices=STEPS)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu", help="cpu = the gate device (D43 amendment 1)")
    ap.add_argument("--threads", type=int, default=GATE_THREADS, help="gate-step threads (cpu: must be GATE_THREADS)")
    ap.add_argument("--tag", default="m1.8-gate-2", help="the frozen tag HEAD must carry (D39(4), D43)")
    ap.add_argument("--ref", default="docs/m1_8/ref_cpu16", help="the reference (gate45 order, D44(8))")
    ap.add_argument("--idle", help="D43(4) load note agreed with Arjun, e.g. 'yes' or 'no: Unity open'")
    a = ap.parse_args()
    if Path(polyzero.__file__).resolve().parents[1] != ROOT:
        raise SystemExit(f"refusing: polyzero imports from {polyzero.__file__}, not this checkout {ROOT}")
    if (GATE_STEPS | CPU4_STEPS) & set(a.steps) and not gate_host():
        raise SystemExit(f"refusing: timing steps run on the native Linux gate host (D44), not {platform.platform()}")
    gate = GATE_STEPS & set(a.steps)
    if gate and a.device == "cpu" and a.threads != GATE_THREADS:
        raise SystemExit(f"refusing: the gate device runs {GATE_THREADS} threads (D43 amendment 1), not {a.threads}")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if (GATE_STEPS | CPU4_STEPS) & set(a.steps):
        if not a.idle:
            raise SystemExit("refusing: timing steps need --idle '<note>' (D43(4))")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise SystemExit("refusing: dirty tree (freeze and tag the code first)")
        if a.tag not in git("tag", "--points-at", "HEAD").split():
            raise SystemExit(f"refusing: HEAD does not carry tag {a.tag}")
    import torch
    if DEVICE == "cpu" and torch.cuda.is_available():
        raise SystemExit("refusing: device cpu but torch still sees a GPU")
    if DEVICE == "gpu" and gate and not torch.cuda.is_available():
        raise SystemExit("refusing: device gpu but torch sees no GPU")
    head = make_header(a, a.threads if gate else 4)
    print(head, end="", flush=True)
    py = sys.executable
    gate_env = {"OMP_NUM_THREADS": str(a.threads)}
    cpu4_env = {**HIDE_GPU, "OMP_NUM_THREADS": "4"}
    if "gate45" in a.steps:  # export preflight: fail now, not per prop hours later
        from polyzero.blender.run import blender_path
        from polyzero.config import load_config
        b = Path(blender_path(load_config()))
        if not b.exists():
            raise SystemExit(f"refusing: Blender not found at {b} (set POLYZERO_BLENDER)")
    for step in a.steps:
        print(f"== {step}", flush=True)
        if step == "gate45":  # D44(8) Ruling 3: the 3 slowest t1+2 props first, stop at once over the 450 s trigger
            ref_rows = [json.loads(l) for l in (ROOT / a.ref / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            first = first_three(ref_rows)
            base = [py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--out", f"{a.out}/gate_s0", "--export", "--resume",
                    "--threads", str(a.threads)]
            run(base + ["--names", *first], out / "gate_s0.log", head, gate_env, append=True)
            over = over_trigger(gate_rows(out), first)
            if over:
                raise SystemExit(f"D42(7) trigger: {over} > {TRIGGER_S} s. Stop (one attempt, the row stands). "
                                 "Arjun's fallback (D44(8)): behaviour-identical speed fix + full 66-row rebuild, byte for byte")
            run(base, out / "gate_s0.log", head, gate_env, append=True)
        elif step == "examples_gate" and not done(out / "examples_gate_s012.log"):
            run([py, "-m", "polyzero.bench.build_examples", "--seeds", "0", "1", "2", "--threads", str(a.threads),
                 "--save", f"{a.out}/examples_gate"], out / "examples_gate_s012.log", head, gate_env)
        elif step == "rebuild3":
            rows = gate_rows(out)
            if len(rows) != 45:
                raise SystemExit(f"rebuild3 needs all 45 gate45 rows ({len(rows)})")
            run([py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--names", *rebuild3_names(rows), "--lift-clocks",
                 "--resume", "--threads", str(a.threads), "--out", f"{a.out}/rebuild3"], out / "rebuild3.log", head, gate_env,
                append=True)
        elif step == "examples_cpu4" and not done(out / "examples_cpu4_s0.log"):
            run([py, "-m", "polyzero.bench.build_examples", "--seeds", "0", "--threads", "4",
                 "--save", f"{a.out}/examples_cpu4"], out / "examples_cpu4_s0.log", head, cpu4_env)
        elif step == "cpu4_slow6":
            rows = gate_rows(out)
            if len(rows) != 45:
                raise SystemExit(f"cpu4_slow6 needs all 45 gate45 rows ({len(rows)}): a partial run gives the wrong 6")
            slow = sorted(rows, key=lambda n: -rows[n]["seconds"])[:6]
            run([py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--names", *slow, "--threads", "4",
                 "--out", f"{a.out}/cpu4_slow6", "--resume"], out / "cpu4_slow6.log", head, cpu4_env, append=True)
        elif step == "check":
            r = subprocess.run([py, str(ROOT / "scripts" / "pregate_check.py"), a.out, "--tag", a.tag], cwd=ROOT,
                               env=dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(ROOT)),
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(r.stdout + r.stderr, end="")
            (out / "check.txt").write_text(head + r.stdout + r.stderr, encoding="utf-8")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
