"""D42(7) + D43 pre-gate run driver. Gate machine = this Windows PC, gate device = Windows CPU with the GPU hidden,
GATE_THREADS threads (D43 amendment 1); CPU-4 steps run in WSL (D43(7)).

  Windows (gate device, idle):  .venv-rocm\\Scripts\\python scripts\\pregate.py --idle "yes: <note>" --steps gate45 examples_gate rebuild3
  WSL (CPU-4, idle):            PYTHONPATH=. <venv>/bin/python scripts/pregate.py --idle "yes: <note>" --steps examples_cpu4 cpu4_slow6
  anywhere:                     python scripts/pregate.py --steps check
  options: [--out out/m18_pregate] [--tag m1.8-gate] [--device cpu|gpu] (gpu = report-only runs, never the gate)

Steps (each skips or resumes when its output is already complete; re-running after a crash continues):
  gate45         the 45 s0 + Blender export (m1_gate --set m1v2 --export --resume)                [Windows only]
  examples_gate  the 7 examples s0-2, programs saved                                              [Windows only]
  rebuild3       D43 3(c): pregate_common.rebuild3_names rebuilt with --lift-clocks               [Windows only]
  examples_cpu4  3(b2): the 7 examples CPU-4 s0, real caps, programs saved                        [not Windows]
  cpu4_slow6     rule 7: CPU-4 rerun of the 6 slowest gate45 props, real caps (needs all 45 rows)  [not Windows]
  examples_wsl16 3(b1): the 7 examples s0 on WSL CPU-16, clocks lifted (scripts/lifted_build.py)    [not Windows]
  t_diag         (T): WSL CPU-16 clocks-lifted rebuild of every slow-6 prop whose CPU-4 row differs  [not Windows]
  check          scripts/pregate_check.py (exit 1 = NOT READY)
Split host (D43 plan step 7): after the Windows steps copy OUT/gate_s0/{results.jsonl,results.json,progs/}, OUT/*.log,
OUT/examples_gate/ and OUT/rebuild3/ into the WSL tag worktree's OUT, run the WSL steps there, copy their outputs back
(OUT/examples_cpu4*, OUT/cpu4_slow6*), then check; check.txt lists the sha256 of every input. Never touches H1.
"""
import os
import sys

GATE_THREADS = 16  # D43 amendment 1: thread test on the dish (8 t 487 s, 16 t 504 s, 32 t 601 s, byte-identical)
DEVICE = "gpu" if "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1:][:1] == ["gpu"] else "cpu"
if DEVICE == "cpu":  # hide the GPU before anything can import torch (cmd cannot set an empty variable: -1)
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = "-1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the checkout this script lives in, not the venv's editable install (D43 checkpoint A)
import polyzero  # noqa: E402

from pregate_common import rebuild3_names  # noqa: E402

STEPS = ["gate45", "examples_gate", "rebuild3", "examples_cpu4", "cpu4_slow6", "examples_wsl16", "t_diag", "check"]
GATE_STEPS = {"gate45", "examples_gate", "rebuild3"}
CPU4_STEPS = {"examples_cpu4", "cpu4_slow6"}
WSL16_STEPS = {"examples_wsl16", "t_diag"}
WSL_STEPS = CPU4_STEPS | WSL16_STEPS


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def make_header(a, threads):
    import torch
    from polyzero.bench.m1_gate import machine
    m = machine()
    tags = git("tag", "--points-at", "HEAD").split()
    return (f"# pregate {git('rev-parse', 'HEAD')} tag={a.tag if a.tag in tags else '-'} "
            f"dirty={bool(git('status', '--porcelain', '--untracked-files=no'))} host={platform.platform()} "
            f"device={DEVICE} threads={threads} cuda={torch.cuda.is_available()} cpu={m['cpu']} gpu={m['gpu']} "
            f"hip={m['hip'] if DEVICE == 'gpu' else 'n/a'} blender={m['blender']} py={sys.executable} "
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
    ap.add_argument("--out", default="out/m18_pregate")
    ap.add_argument("--steps", nargs="+", required=True, choices=STEPS)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu", help="cpu = the gate device (D43 amendment 1)")
    ap.add_argument("--threads", type=int, default=GATE_THREADS, help="gate-step threads (cpu: must be GATE_THREADS)")
    ap.add_argument("--tag", default="m1.8-gate", help="the frozen tag HEAD must carry (D39(4), D43)")
    ap.add_argument("--idle", help="D43(4) load note agreed with Arjun, e.g. 'yes' or 'no: Unity open'")
    a = ap.parse_args()
    if Path(polyzero.__file__).resolve().parents[1] != ROOT:
        raise SystemExit(f"refusing: polyzero imports from {polyzero.__file__}, not this checkout {ROOT}")
    windows = platform.system() == "Windows"
    if windows and WSL_STEPS & set(a.steps):
        raise SystemExit("refusing: CPU-4 and WSL CPU-16 steps run in WSL, not on Windows (D43(7), amendment 2)")
    if not windows and GATE_STEPS & set(a.steps):
        raise SystemExit("refusing: gate steps run on the Windows gate machine (D43(1))")
    gate = GATE_STEPS & set(a.steps)
    if gate and a.device == "cpu" and a.threads != GATE_THREADS:
        raise SystemExit(f"refusing: the gate device runs {GATE_THREADS} threads (D43 amendment 1), not {a.threads}")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if (GATE_STEPS | WSL_STEPS) & set(a.steps):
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
    head16 = make_header(a, GATE_THREADS) if WSL16_STEPS & set(a.steps) else head
    print(head, end="", flush=True)
    py = sys.executable
    gate_env = {"OMP_NUM_THREADS": str(a.threads)}
    cpu4_env = {"CUDA_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "4"}
    cpu16_env = {"CUDA_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": str(GATE_THREADS)}
    if "gate45" in a.steps:  # export preflight: fail now, not per prop hours later
        from polyzero.blender.run import blender_path
        from polyzero.config import load_config
        b = Path(blender_path(load_config()))
        if not b.exists():
            raise SystemExit(f"refusing: Blender not found at {b} (set POLYZERO_BLENDER)")
    for step in a.steps:
        print(f"== {step}", flush=True)
        if step == "gate45":
            run([py, "-m", "polyzero.bench.m1_gate", "--set", "m1v2", "--out", f"{a.out}/gate_s0", "--export", "--resume",
                 "--threads", str(a.threads)], out / "gate_s0.log", head, gate_env, append=True)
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
        elif step == "examples_wsl16":
            run([py, str(ROOT / "scripts" / "lifted_build.py"), "--set", "examples", "--seeds", "0", "--threads",
                 str(GATE_THREADS), "--out", f"{a.out}/examples_wsl16"], out / "examples_wsl16.log", head16, cpu16_env,
                append=True)
        elif step == "t_diag":
            rows, slow = gate_rows(out), {}
            path = out / "cpu4_slow6" / "results.jsonl"
            for line in (path.read_text(encoding="utf-8").splitlines() if path.exists() else []):
                if line.strip():
                    r = json.loads(line)
                    slow[r["name"]] = r
            names = [n for n, r in slow.items() if not r["clock"] and n in rows and (
                r["reach"] != rows[n]["reach"] or r["identified"] != rows[n]["identified"]
                or abs(r["iou"] - rows[n]["iou"]) > 0.005 + 1e-9)]
            print("t_diag props:", names or "none", flush=True)
            if names:
                run([py, str(ROOT / "scripts" / "lifted_build.py"), "--set", "m1v2", "--seeds", "0", "--threads",
                     str(GATE_THREADS), "--out", f"{a.out}/t_diag", *names], out / "t_diag.log", head16, cpu16_env, append=True)
        elif step == "check":
            r = subprocess.run([py, str(ROOT / "scripts" / "pregate_check.py"), a.out, "--tag", a.tag], cwd=ROOT,
                               env=dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(ROOT)),
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(r.stdout + r.stderr, end="")
            (out / "check.txt").write_text(head + r.stdout + r.stderr, encoding="utf-8")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
