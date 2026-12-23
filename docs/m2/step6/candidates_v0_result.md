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

## `--refs seen` contamination (20 Dec 19:56 -> 20:27, code c54299e, --workers 14, peak parent RSS ~1-2 GB)
First attempt (17:40, before contam_memory) stopped by the senior at 21.8 GB RSS, no output.
- 119,674 programs x 52 refs; stage A sent 5,895 pairs to the exact stage. **Dropped 1,926 (1.61 %), all by IoU >= .80, none by hash.**
- By kind: potion_bottle 623, cottage 600 (~25 % of its programs), treasure_chest 268, cactus 181, throne 92, cauldron 80,
  tree_stump 45, gazebo 10, stone_gateway 8, rock_cluster 7, bush 7, pine_tree 5; the rest <= 4 or 0.
- Nearest refs: m1v2/25_cottage 600, m1v2/30_potion_bottle 385, examples/crate 234, m1v2/43_burger 207, m1v2/42_snowman 166.
- Drop list: out/contam_v0/seen_drop.jsonl (1,926 rows); seen.json kept. topup refills cells from the seed stream.

## D60 sealed driver rehearsals (21 Dec, Opus; scratch copies, fake held folders, real targets never used)
- **Rehearsal B** (light fake held: 2 programs): every stage PASS in 2,413 s (S3 held pass 1 = 2,403 s on 122,072 ids at 14 workers).
  Fake drops 90; topup pass 1 had 0 new rows (the cells had surplus), loop stopped at pass 1. Checks I1-I7 PASS,
  `final programs 92793 short_cells 2` (the 2 known short cells), release + sha lines printed. stdout: all 42 lines match the allowlist.
- **Rehearsal A** (heavy fake held: whole cells of 4 kinds): S3 2,530 s; loop pass 1 new_ok 3,770 / held 2,801, pass 2 new_ok 2,850 /
  held 2,276 (~1 h per pass). Shows the multi-pass loop works; it converges because topup stops at 5 x quota per cell.
- Expected real run: ~45 min for S3, plus ~1 h per topup pass that has new rows (unknown count; at most 40 passes).
- **D60a (21-22 Dec):** after the max-pass fix, rehearsal B2 PASS (`loop stop converged`, programs sha identical to B). Rehearsal A'
  (heavy fake held, `--max-passes 2`, out/rehearsal_d60 after a reboot wiped /tmp): S3 2,298 s, 2 passes, `loop stop max_passes`, I4 shadow
  check PASS, I1-I7 PASS, `final programs 90356 short_cells 24`, release published, stdout all allowlisted. Scratch deleted. Driver cleared for Arjun's run.

- **D60b (23 Dec 23:07): rehearsal B3 PASS** after the h1 families.yaml fix (e9b9642; state re-pinned 86604e2). Fake h1 = 1 prop +
  difficulty.yaml + features.json, NO families.yaml; fake h2 as in B; real updated pre_held_state.json. S3 1,800 s, `loop stop converged`,
  I1-I7 PASS, `final programs 92793 short_cells 2`, programs sha e3743ac6... = B/B2. Stdout allowlisted. Scratch deleted.
