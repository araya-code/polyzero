# Task: gen_contamination memory fix (exact, R2)

20 Dec 17:40-19:27: `--refs seen --workers 14` on 119,674 programs reached 21.8 GB RSS in the parent (RAM 30 GB, 2 GB free)
after 1 h 47 min and was stopped by the senior (no output). Cause: run() keeps every program's item
{soup, views, sil (unpacked bool orbit x res x res), packed, hash}; the unpacked `sil` dominates, and pickling it from the
workers makes the parent the bottleneck (workers at ~63 % CPU).
Do: program items keep only {packed, hash} (+ whatever stage B needs, cheaply); stage B gets a program's sil exactly,
either by np.unpackbits of `packed` (prove identical to the old sil: same shape, dtype, values) or by re-rendering only
the programs in `pairs` (also in the worker pool). Refs may keep their full items. Workers return only the small item.
Outputs must stay BYTE-IDENTICAL (seen JSON, held --drop/--sealed, printed lines) for old vs new and workers 1 vs N:
extend tests/test_contam_workers.py; mutation-check. Add `flush=True` to the progress log lines (the 20 Dec run showed
nothing for 1 h 47 min). Measure peak RSS and programs/s on 5,000 programs (`/usr/bin/time -v`), 1 vs 8 workers.
Rules as in AGENTS.md; never open targets/h1, targets/h2; no new dependencies. No commits, no push.
