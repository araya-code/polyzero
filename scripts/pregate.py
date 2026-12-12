"""D42(7) + D43 pre-gate run driver (cross-platform; the gate machine is the Windows GPU PC, D43).

  python scripts/pregate.py --idle "yes: <note>" [--out out/m18_pregate] [--tag m1.8-gate] [--steps ...] [--threads 16]

Steps (each skips or resumes when its output is already complete; re-running after a crash continues):
  gpu45          the 45 GPU s0 + Blender export (m1_gate --set m1v2 --export --resume)       [Windows GPU, idle]
  examples_gpu   the 7 examples GPU s0-2, programs saved                                       [Windows GPU, idle]
  rebuild3       D43 3(c): slowest t1+2 prop, 43_burger and the fastest tier-1 prop rebuilt with --lift-clocks;
                 programs must be byte-identical to gpu45's                                    [Windows GPU, idle]
  examples_cpu4  the 7 examples CPU-4 s0, programs saved                                       [WSL, idle box]
  cpu4_slow6     CPU-4 rerun of the 6 slowest gpu45 props with the real caps (needs all 45 rows) [WSL, idle box]
  check          scripts/pregate_check.py (exit 1 = NOT READY)
Split host (D43 plan step 7): after the Windows steps, copy OUT/gpu_s0/{results.jsonl,results.json,progs/}, OUT/*.log
and OUT/examples_gpu/ into the WSL worktree's OUT, run the WSL steps there, then copy their outputs back; check.txt
records the sha256 of every input it read. Never touches H1 (targets/h1, out/h1*).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["gpu45", "examples_gpu", "rebuild3", "examples_cpu4", "cpu4_slow6", "check"]
TIMING = {"gpu45", "examples_gpu", "rebuild3", "examples_cpu4", "cpu4_slow6"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def header(a):
    import polyzero
    return (f"# pregate {git('rev-parse', 'HEAD')} tag={git('describe', '--tags', '--exact-match') or '-'} "
            f"dirty={bool(git('status', '--porcelain', '--untracked-files=no'))} host={platform.platform()} "
            f"py={sys.executable} polyzero={polyzero.__file__} idle={a.idle}\n")


def run(cmd, log, a, env_extra=None, append=False):
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", **(env_extra or {}))
    print(">>", " ".join(cmd), "|", log, flush=True)
    with open(log, "a" if append else "w", encoding="utf-8") as f:
        f.write(header(a))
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


def gpu_rows(out):
    rows = {}
    path = out / "gpu_s0" / "results.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["name"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/m18_pregate")
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--threads", type=int, default=16, help="torch/OMP threads for the GPU steps")
    ap.add_argument("--tag", default="m1.8-gate", help="the frozen tag HEAD must be exactly on (D39(4), D43)")
    ap.add_argument("--idle", help="D43(4) load note from Arjun for timing steps, e.g. 'yes' or 'no: game open'")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    timing = TIMING & set(a.steps)
    if timing:
        if not a.idle:
            raise SystemExit("refusing: timing steps need --idle '<note>' (D43(4))")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise SystemExit("refusing: dirty tree (freeze and tag the code first)")
        if git("describe", "--tags", "--exact-match") != a.tag:
            raise SystemExit(f"refusing: HEAD is not exactly on tag {a.tag}")
    print(header(a), end="", flush=True)
    py = sys.executable
    gpu_env = {"OMP_NUM_THREADS": str(a.threads)}
    cpu_env = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}
    if {"gpu45", "examples_gpu", "rebuild3"} & set(a.steps):
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("refusing: GPU steps need torch.cuda (ROCm) available")
        print("gpu", torch.cuda.get_device_name(0), flush=True)
    if "gpu45" in a.steps:  # export preflight: fail now, not per prop hours later
        from polyzero.blender.run import blender_path
        from polyzero.config import load_config
        b = Path(blender_path(load_config()))
        if not b.exists():
            raise SystemExit(f"refusing: Blender not found at {b} (set POLYZERO_BLENDER)")
        print("blender", b, flush=True)
    for step in a.steps:
        print(f"== {step}", flush=True)
        if step == "gpu45":
            run([py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--out", f"{a.out}/gpu_s0", "--export", "--resume",
                 "--threads", str(a.threads)], out / "gpu_s0.log", a, gpu_env, append=True)
        elif step == "examples_gpu" and not done(out / "examples_gpu_s012.log"):
            run([py, "-m", "polyzero.bench.build_examples", "--seeds", "0", "1", "2", "--threads", str(a.threads),
                 "--save", f"{a.out}/examples_gpu"], out / "examples_gpu_s012.log", a, gpu_env)
        elif step == "rebuild3":
            rows = gpu_rows(out)
            if len(rows) != 45:
                raise SystemExit(f"rebuild3 needs all 45 gpu45 rows ({len(rows)})")
            t12 = [n for n in rows if rows[n]["tier"] <= 2]
            t1 = [n for n in rows if rows[n]["tier"] == 1]
            names = list(dict.fromkeys([max(t12, key=lambda n: rows[n]["seconds"]), "43_burger",
                                        min(t1, key=lambda n: rows[n]["seconds"])]))
            run([py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--names", *names, "--lift-clocks", "--resume",
                 "--threads", str(a.threads), "--out", f"{a.out}/rebuild3"], out / "rebuild3.log", a, gpu_env, append=True)
        elif step == "examples_cpu4" and not done(out / "examples_cpu4_s0.log"):
            run([py, "-m", "polyzero.bench.build_examples", "--seeds", "0", "--threads", "4",
                 "--save", f"{a.out}/examples_cpu4"], out / "examples_cpu4_s0.log", a, cpu_env)
        elif step == "cpu4_slow6":
            rows = gpu_rows(out)
            if len(rows) != 45:
                raise SystemExit(f"cpu4_slow6 needs all 45 gpu45 rows ({len(rows)}): a partial run gives the wrong 6")
            slow = sorted(rows, key=lambda n: -rows[n]["seconds"])[:6]
            run([py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--names", *slow, "--threads", "4",
                 "--out", f"{a.out}/cpu4_slow6", "--resume"], out / "cpu4_slow6.log", a, cpu_env, append=True)
        elif step == "check":
            r = subprocess.run([py, "scripts/pregate_check.py", a.out, "--tag", a.tag], cwd=ROOT,
                               env=dict(os.environ, PYTHONUTF8="1"))
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
