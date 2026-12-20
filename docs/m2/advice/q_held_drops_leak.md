# Question: held-out drops -> topup / final leak path (20 Dec 22:50, Opus senior)

State: candidates done (D59 PASS). Seen contamination + topup loop CONVERGED tonight (13 passes, pinned worktree
/home/arjun/polyzero-dsrun): 2,762 seen drops; 2 cells short at the 5 x quota cap: cottage/medium/plain 126/185 (the m1v2
cottage ref), crystal_cluster/small/varied 433/463. Drop files: out/contam_v0/seen_drop*.jsonl.
Next by design: Arjun runs `gen_contamination --refs held` (prints family counts only; writes held_drop.jsonl unseen),
then topup refills cells short after held drops, then contamination on the new rows, then `final`.

Problem: after held drops are applied, several artefacts reveal WHICH generated programs resemble a held prop, i.e. a
per-kind / per-seed signal about H1/H2 content (R7, D45):
 (a) topup prints `topup <cell> need N rows M` per cell and writes topup.jsonl / topup_programs.jsonl (new seeds per cell);
 (b) `final` programs.jsonl / manifest: per-cell counts and seed gaps (a dropped seed is missing in the seed order);
 (c) shortfall records per cell.
An agent could render a gap seed to see roughly what a held prop looks like.

Options:
 A. Accept: agents simply never inspect gaps/topup after held drops (rule only). Cheap, weak.
 B. Sealed pipeline: one script Arjun runs (held contamination -> topup -> seen + held contamination on new rows, loop
    until stable -> final), all output to a sealed folder, printing only family-level totals + sha256s; agents consume
    programs.jsonl only through training loaders; topup/final logs and drop files never opened by agents. Seed gaps are
    still visible in programs.jsonl (inherent).
 C. B + mask the gaps: final picks per cell the first quota non-dropped rows, then the training store keeps no seed/id
    fields an agent would list (ids hashed); manifest gives per-family counts only.
 D. Held-contaminated generated programs are instead dropped from ALL cells' seed streams by a deterministic rule
    independent of held content (impossible: the set is defined by held content).
Recommendation: B now (Arjun runs one script tomorrow; a worker writes it tonight from my spec), with a rule that agents never
list ids of the final set against the seed streams; C only if you judge the seed-gap channel material.
Also: is the two-pass topup (seen drops first, held later) acceptable given `final` keeps the first quota non-dropped rows
per cell in seed order (same selection as one pass with all drops)?
