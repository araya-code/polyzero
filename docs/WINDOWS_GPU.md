# Windows 11 with the AMD GPU (RX 9060 XT) — setup and first run (12 Dec 2026)

Report only. No code changed. Branch `wip/windows-gpu` (from `main` 16cfd6d, M1.7).
Gate and decision runs still go on **native Linux** (HANDOFF rule); Windows numbers are not gate times.

## Setup (Windows clone `C:\Users\Arjun\polyzero`)

- Driver: AMD Adrenalin, 32.0.32029.2010 (18 Nov 2026).
- Separate venv so the CPU `.venv` stays as a fallback:
  ```powershell
  py -3.12 -m venv .venv-rocm
  .venv-rocm\Scripts\python -m pip install --upgrade pip
  .venv-rocm\Scripts\python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]==2.15.0+rocm10.2.0"
  .venv-rocm\Scripts\python -m pip install --no-deps -e .
  .venv-rocm\Scripts\python -m pip install numpy pyyaml "cma>=4,<5" pytest
  ```
  AMD's official Windows wheels (win_amd64, cp312); no HIP SDK needed. ~1 GB download.
- Check: `torch 2.15.0+rocm10.2.0`, `cuda True`, HIP 7.17.26434, device `AMD Radeon RX 9060 XT`.
  The code needs no change: ROCm torch answers `torch.cuda.*` and `render/raster.device()` picks it.
- `.venv-rocm/` is not in `.gitignore`; it was added to `.git/info/exclude` locally (m1_gate refuses a dirty tree).
- Old clone line endings: after pulling `.gitattributes`, 110 files were still CRLF in the work tree;
  deleting them and `git checkout -- <files>` gave LF (0 CRLF left).

## Run (PC idle, code = main 16cfd6d)

```powershell
$env:OMP_NUM_THREADS = "16"
.venv-rocm\Scripts\python -m polyzero.bench.build_examples --seeds 0 --threads 16 --save out\win_gpu
```

```
# python 3.12.10  torch 2.15.0+rocm10.2.0 threads 16 cuda True  Windows-11-10.0.26300-SP0
barrel       s0 IoU 0.972 PASS parts  2 faces   28 evals  3284/4000  162.0s
crate        s0 IoU 0.998 PASS parts  4 faces   24 evals  2740/4000   95.4s
street_lamp  s0 IoU 0.886 PASS parts  9 faces   68 evals  2880/4000  142.8s
sword        s0 IoU 0.976 PASS parts  6 faces   38 evals  2763/4000  105.7s
table        s0 IoU 0.980 PASS parts  8 faces   54 evals  2591/4000  129.3s  merges ['mirror']
watchtower   s0 IoU 0.965 PASS parts  8 faces   88 evals  4222/15000 209.6s
well         s0 IoU 0.896 PASS parts 14 faces  112 evals  4293/8000  354.3s  pruned 4
quality (not gated): 5/7 >= 0.90, 5/7 >= 0.95
GATE 7/7 pass (IoU >= T = 0.85 and every full gate)
```

- No FAIL, no CLOCK, no BELOW-FLOOR. street_lamp .886 and well .896 equal the Linux M1.7 re-check
  (IMPLEMENTATION, M1.7 code entry), so results match Linux.
- Total 1199 s (~20 min) for the 7.

## Speed comparison (crate s0)

| Where | Wall | Evals | ms/eval |
|---|---|---|---|
| Windows + GPU, 16 threads (this run, M1.7 code) | 95.4 s | 2740 | ~35 |
| Windows CPU only, 4 threads (WINDOWS_REPORT, M1.6 code) | 131.5 s | 2436 | ~54 |
| Linux CPU only, 4 threads (WINDOWS_RUN reference, M1.6 code) | ~80 s | 2436 | ~33 |

- Windows + GPU ≈ 1.5× faster per eval than Windows CPU, about equal to Linux CPU-4; slowest example
  (well 354 s) ≈ the Linux CPU-4 max of the M1.7 re-check (333 s).
- Native Linux + GPU stays the fastest (sword refine 49 s GPU vs 100 s CPU on Linux, D29 note).
  Likely cause: per-launch GPU overhead on Windows with many small kernels — not measured.
- Load matters: the same crate build took 196–310 s while ~16 WSL jobs of another session filled all 32 threads.

## Use

- Windows quick checks: `.venv-rocm`, `--threads 16`, PC idle.
- Heavy runs, gates, timing claims: native Linux.
