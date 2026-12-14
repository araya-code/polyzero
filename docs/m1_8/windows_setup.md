# D43 gate machine: Windows GPU PC — setup record (13 Dec 2026)

Frozen from the pre-gate through the H1 verdict (D43(1)): no driver, Windows feature, pip or Blender updates.

| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26300 (build 26300) |
| CPU | AMD Ryzen 9 5950X 16-Core |
| GPU | AMD Radeon RX 9060 XT, Adrenalin driver 32.0.32029.2010 |
| Power plan | High performance (already active); sleep and hibernate on AC = never (already set) |
| Clone | `C:\Users\Arjun\polyzero`, branch `wip/m1.8` (b43f43d at setup), editable install into `.venv-rocm` |
| Python / torch | 3.12.10, torch 2.15.0+rocm10.2.0 (AMD Windows wheels), HIP 7.17.26434, `torch.cuda` True |
| Libraries | numpy 2.5.5, cma 4.6.0, PyYAML 6.0.4 — the same versions as the WSL venv (Python 3.14.4, torch 2.15.0+cpu) |
| Blender | 4.5.17 LTS Windows zip (hash 2f5ec98689b8), sha256 282b9bfc…803d checked against download.blender.org; `C:\Users\Arjun\tools\blender-4.5.17-windows-x64\blender.exe`; user env `POLYZERO_BLENDER` set (setx) |
| pip freeze | `out/d43/pip_freeze.txt` in the Windows clone (27 lines) |

Checks done (13 Dec):
- `git ls-files --eol`: no CRLF files in the work tree.
- `manifest_ok`: `targets/m1v2` True, `targets/h1` True (hash check only; no H1 file opened).
- Windows pytest (`.venv-rocm`, 16 threads, Blender set): 498 passed, 1 skipped, 1 xfailed (15.9 min); the skip is
  `test_blender_python_gives_same_hash` (Linux path default) — with `POLYZERO_BLENDER_PY` = the Windows Blender
  python.exe it passes. So 499 + 1 xfail, the same as WSL.

Still needed from Arjun (admin, D43(4)): Windows Update paused, Adrenalin overlay/recording off,
and an agreed idle window (no Unity/Blender/games/GPU apps, no WSL jobs) for the timing runs.
At setup time the PC had the Unity editor (3 processes) and a Blender session open, near-idle (CPU 4 %, GPU 3D 0 %).
