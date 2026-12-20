# Dataset v0 candidates: result and D59 codec check (20 Dec 17:40 IST, Opus)

Run: `build_dataset_v0.py candidates --judge-raster native --judge-hidden native --workers 8`, code 6fed2ef (= the code
files at f4874a1/1bf63f5; pinned worktree /home/arjun/polyzero-dsrun, branch wip/dataset-v0-run), out/dataset_v0,
00:23 -> 17:39, wall 62,159 s. candidates_sha256 167107e0e2db871a..., canaries_sha256 ac32cdf83bec90c8...
(full values in out/dataset_v0/candidates_meta.json).

- Rows 124,055: train 115,674 ok + 4,311 not ok; held_out 4,000 ok + 70 not ok. Shortfall cells: 0. Shell-flagged: 14.
- Not-ok reasons: shell_filter 3,625; error 323 (GenError 315, IRError 8); gate 306; duplicate_in_cell 87;
  codec:width_mask 40 (all market_stall).
- **D59 rule: codec:{encode, decode, table, legality, build, gate} = 0 -> PASS.** Excluded and reported (R13):
  codec:width_mask 40 (market_stall 40), codec:residual 0.
- xcheck_counts: hash 3,962, near_limit 2,813, none 117,280.

Next: `--refs seen` contamination on the 119,674 ok programs (out/contam_v0/programs_ok.jsonl, sha256 19449ba5ed5314a1...)
-> Arjun's held run -> topup / final from the pinned worktree.
