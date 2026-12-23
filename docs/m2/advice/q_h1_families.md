# Question: real sealed run failed at S3 (23 Dec ~22:29) — targets/h1 has no families.yaml

## Evidence (no held content read; Arjun ran a filter that prints only traceback code lines + the exception class)
out/ops/sealed_run.log: S0, S1, S2 done; `FAILED at S3: CalledProcessError`. Nothing published (no out/dataset_v0/final).
Arjun's filtered traceback of held_1.log: gen_contamination.py lines 342 -> 309 -> 158 -> pathlib read_text -> FileNotFoundError.
Line 158: `fams = yaml.safe_load(fam_file.read_text())` with fam_file = Path(folder) / "families.yaml" for every --folders entry.
tests/test_h1.py (read as code, never run): targets/h1 holds exactly 34 files = 32 props + difficulty.yaml + features.json, i.e. NO
families.yaml by design; tests/test_h2.py lists families.yaml in targets/h2's META. Rehearsals used fake folders that both had one.
Family labels from families.yaml are used ONLY as the key of the sealed histogram `nearest_hist_by_held_family`
(f"{folder}:{family}"); drops, per_kind counts and printed lines do not use them.
Same code on fake folders, 200 programs: rc 0 (checked tonight).

## Constraint
scripts/dataset_v0_sealed.py pins gen_contamination.py by sha256 in docs/m2/step6/pre_held_state.json (contamination_code: commit c54299e,
sha 4fc50338...). Seen mode (used for seen drops in out/contam_v0 and in the topup loop) never reads families.yaml, so its behaviour is unchanged.

## Proposal
1. load_refs: in held mode, a folder without families.yaml gets family None for its props (label "h1:None" in the sealed histogram); a
   families.yaml that exists is read as now. 2-line change. 2. Test (tests/test_contam_workers.py): held CLI on a folder without families.yaml
   runs and is byte-identical in drop/per_kind to the same folder with one; fails on the old code (mutation-checked). 3. Update
   pre_held_state.json contamination_code {commit, sha256} to the fix commit; nothing else in the state changes. 4. Re-run rehearsal B
   (fake folders, one without families.yaml) on scratch before Arjun re-runs; delete the failed out/sealed/dataset_v0 (Arjun does it:
   `rm -rf out/sealed/dataset_v0`, plus out/dataset_v0/final if it exists) before the rerun.
Alternatives: Arjun adds a families.yaml to targets/h1 (breaks test_h1's 34-file check and changes a held folder: rejected), or pass only
targets/h2 (drops h1 from contamination: rejected).
Is this allowed under D60 / R1 (a fix after a failed held attempt that printed nothing but stage lines)? Any other step needed?
