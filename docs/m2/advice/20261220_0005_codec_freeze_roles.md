FINAL (Opus advisor, xhigh, 20 Dec 00:05 IST) - answer to docs/m2/advice/q_codec_freeze_roles.md
1. D54 confirmed: W256, size 256 log bins over [0.0009, 1.0]·D, translate 2048 (64 x 32) over [-1, 1]·D, pose_frame world.
2. Roles: option B (not C: plumbing edits actions.py/samples.py, which are in build_dataset_v0 _code_shas and in the freeze row).
   Cut: >= 3 train kinds (1-2 kinds = a kind label shortcut).
3. BLOCKER: ARRAY.angle classes [360.0] make F.flatten raise on every other radial angle -> rows silently dropped as codec:table.
   Full set from the generators: gazebo 60/90/240/270; stone_gateway 51.4286/60/65.4545 (arches) and 20/22.5/24 (lintels).
Freeze changes, the Codex task, the dataset codec checks, the D59 row and the conditions before `candidates`:
see docs/m2/tasks/codec_freeze.md (copied verbatim from the ruling).
Not blocking but due before STOP D / any beam run: role never splits the beam (argmax in topk_tokens, its log-prob out of the
ranking); role out of any NLL on the 45 + 7 and regression sets (all `other` there).

## Follow-up (FINAL, 20 Dec ~00:40): codec:table equality restated; see docs/m2/tasks/codec_freeze.md "Amendment".
