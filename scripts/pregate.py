"""D42(7) + D43 pre-gate run driver. The gate machine is the Windows GPU PC; CPU-4 steps run in WSL (D43(7)).

  Windows (GPU, idle):  .venv-rocm\\Scripts\\python scripts\\pregate.py --idle "yes: <note>" --steps gpu45 examples_gpu rebuild3
  WSL (CPU-4, idle):    PYTHONPATH=. <venv>/bin/python scripts/pregate.py --idle "yes: <note>" --steps examples_cpu4 cpu4_slow6
  anywhere:             python scripts/pregate.py --steps check
  options: [--out out/m18_pregate] [--tag m1.8-gate] [--threads 16]

Steps (each skips or resumes when its output is already complete; re-running after a crash continues):
  gpu45          the 45 GPU s0 + Blender export (m1_gate --set m1v2 --export --resume)            [Windows only]
  examples_gpu   the 7 examples GPU s0-2, programs saved                                            [Windows only]
  rebuild3       D43 3(c): pregate_common.rebuild3_names rebuilt with --lift-clocks                 [Windows only]
  examples_cpu4  the 7 examples CPU-4 s0, programs saved                                            [not Windows]
  cpu4_slow6     CPU-4 rerun of the 6 slowest gpu45 props with the real caps (needs all 45 rows)    [not Windows]
  check          scripts/pregate_check.py (exit 1 = NOT READY)
Split host (D43 plan step 7): after the Windows steps copy OUT/gpu_s0/{results.jsonl,results.json,progs/}, OUT/*.log,
OUT/examples_gpu/ and OUT/rebuild3/ into the WSL tag worktree's OUT, run the WSL steps there, copy their outputs back
(OUT/examples_cpu4*, OUT/cpu4_slow6*), then check; check.txt lists the sha256 of every input. Never touches H1.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the checkout this script lives in, not the venv's editable install (D43 checkpoint A)
import polyzero  # noqa: E402

from pregate_common import rebuild3_names  # noqa: E402

STEPS = ["gpu45", "examples_gpu", "rebuild3", "examples_cpu4", "cpu4_slow6", "check"]
GPU_STEPS = {"gpu45", "examples_gpu", "rebuild3"}
CPU_STEPS = {"examples_cpu4", "cpu4_slow6"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def make_header(a):
    from polyzero.bench.m1_gate import machine
    m = machine()
    tags = git("tag", "--points-at", "HEAD").split()
    return (f"# pregate {git('rev-parse', 'HEAD')} tag={a.tag if a.tag in tags else '-'} "
            f"dirty={bool(git('status', '--porcelain', '--untracked-files=no'))} host={platform.platform()} "
            f"cpu={m['cpu']} gpu={m['gpu']} hip={m['hip']} blender={m['blender']} py={sys.executable} "
            f"polyzero={polyzero.__file__} idle={a.idle}\n")


def run(cmd, log, head, env_extra=None, append=False):
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONPATH=str(ROOT), **(env_extra or {}))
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
    ap.add_argument("--steps", nargs="+", required=True, choices=STEPS)
    ap.add_argument("--threads", type=int, default=16, help="torch/OMP threads for the GPU steps")
    ap.add_argument("--tag", default="m1.8-gate", help="the frozen tag HEAD must carry (D39(4), D43)")
    ap.add_argument("--idle", help="D43(4) load note agreed with Arjun, e.g. 'yes' or 'no: Unity open'")
    a = ap.parse_args()
    if Path(polyzero.__file__).resolve().parents[1] != ROOT:
        raise SystemExit(f"refusing: polyzero imports from {polyzero.__file__}, not this checkout {ROOT}")
    windows = platform.system() == "Windows"
    if windows and CPU_STEPS & set(a.steps):
        raise SystemExit("refusing: CPU-4 steps run in WSL, not on Windows (D43(7))")
    if not windows and GPU_STEPS & set(a.steps):
        raise SystemExit("refusing: GPU steps run on the Windows gate machine (D43(1))")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if (GPU_STEPS | CPU_STEPS) & set(a.steps):
        if not a.idle:
            raise SystemExit("refusing: timing steps need --idle '<note>' (D43(4))")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise SystemExit("refusing: dirty tree (freeze and tag the code first)")
        if a.tag not in git("tag", "--points-at", "HEAD").split():
            raise SystemExit(f"refusing: HEAD does not carry tag {a.tag}")
    head = make_header(a)
    print(head, end="", flush=True)
    py = sys.executable
    gpu_env = {"OMP_NUM_THREADS": str(a.threads)}
    cpu_env = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}
    if GPU_STEPS & set(a.steps):
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("refusing: GPU steps need torch.cuda (ROCm) available")
    if "gpu45" in a.steps:  # export preflight: fail now, not per prop hours later
        from polyzero.blender.run import blender_path
        from polyzero.config import load_config
        b = Path(blender_path(load_config()))
        if not b.exists():
            raise SystemExit(f"refusing: Blender not found at {b} (set POLYZERO_BLENDER)")
    for step in a.steps:
        print(f"== {step}", flush=True)
        if step == "gpu45":
            run([py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--out", f"{a.out}/gpu_s0", "--export", "--resume",
                 "--threads", str(a.threads)], out / "gpu_s0.log", head, gpu_env, append=True)
        elif step == "examples_gpu" and not done(out / "examples_gpu_s012.log"):
            run([py, "-m", "polyzero.bench.build_examples", "--seeds", "0", "1", "2", "--threads", str(a.threads),
                 "--save", f"{a.out}/examples_gpu"], out / "examples_gpu_s012.log", head, gpu_env)
        elif step == "rebuild3":
            rows = gpu_rows(out)
            if len(rows) != 45:
                raise SystemExit(f"rebuild3 needs all 45 gpu45 rows ({len(rows)})")
            run([py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--names", *rebuild3_names(rows), "--lift-clocks",
                 "--resume", "--threads", str(a.threads), "--out", f"{a.out}/rebuild3"], out / "rebuild3.log", head, gpu_env,
                append=True)
        elif step == "examples_cpu4" and not done(out / "examples_cpu4_s0.log"):
            run([py, "-m", "polyzero.bench.build_examples", "--seeds", "0", "--threads", "4",
                 "--save", f"{a.out}/examples_cpu4"], out / "examples_cpu4_s0.log", head, cpu_env)
        elif step == "cpu4_slow6":
            rows = gpu_rows(out)
            if len(rows) != 45:
                raise SystemExit(f"cpu4_slow6 needs all 45 gpu45 rows ({len(rows)}): a partial run gives the wrong 6")
            slow = sorted(rows, key=lambda n: -rows[n]["seconds"])[:6]
            run([py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--names", *slow, "--threads", "4",
                 "--out", f"{a.out}/cpu4_slow6", "--resume"], out / "cpu4_slow6.log", head, cpu_env, append=True)
        elif step == "check":
            r = subprocess.run([py, str(ROOT / "scripts" / "pregate_check.py"), a.out, "--tag", a.tag], cwd=ROOT,
                               env=dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(ROOT)),
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(r.stdout + r.stderr, end="")
            (out / "check.txt").write_text(head + r.stdout + r.stderr, encoding="utf-8")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
