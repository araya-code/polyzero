# Task import_smoke (M2 plan step 9: engine import smoke test, Blender part; report-only)

Every exported .glb has a stage manifest <stem>.stage.json (polyzero/blender/manifest.py, read its docstring; export in
polyzero/blender/run.py). Write scripts/import_smoke.py + tests/test_import_smoke.py:
1. For N programs (default: the 7 examples, plus 1 seed per registered generator kind with --gen), export glb + manifest
   with the existing run.py path into an output folder under out/ (never under targets/).
2. Re-import each glb into Blender headless (blender -b --python <a small worker script>, as polyzero/blender/parity_worker.py
   does) and compare with the manifest: node names and parent hierarchy equal; per node the world pivot (manifest
   pivot_glb, glTF Y-up axes, after Blender's own import conversion back to Z-up: compare with manifest pivot) within 1e-4 m;
   total triangle count equal to manifest tris; bounding box of the whole model equal to the kernel build's within 1e-4 m
   (scale, units "m", up axis right).
3. Print one line per program (PASS or the first difference) and a total; exit 1 if any fails.
Test: one example end to end (skip when Blender is absent, as tests/test_blender.py does), and a unit test of the compare
function that FAILS on a swapped axis and on a wrong parent (mutation check).
Rules: read AGENTS.md hard rules. No new dependencies. Never open targets/h1 or targets/h2. Do not change existing files
except adding these new ones. No git commit/merge/push/stash. Python /home/arjun/polyzero/.venv/bin/python, PYTHONHASHSEED=0,
GPU hidden, pytest under timeout 1200. At most 2 processes.
Report (last message, <= 20 lines): files, how to run, test results, results on the 7.
