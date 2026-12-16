# Task fix_samples_labels: the training inputs and value labels must show the right thing

Read docs/m2/step7_bughunt.md first. Files: polyzero/model/samples.py, value_data.py, decode_v1.py, scripts/value_labels.py, their
tests; another caller only when it has the same fault. Never change: actions.py, legality.py, width_mask.py, the kernel, the Judge, any
frozen STOP C script or token_field_hist output (the D50 measurement keeps its own sibling rule).

1. **Part order (5).** samples.program_samples encodes, decodes, then encodes `dec` again with a newly computed order, while the features
   follow dec.parts. Make one helper (samples.expert_tokens -> tokens, dec) that passes `order=[p.name for p in dec.parts]` to the second
   encode, and use it in every place that makes expert tokens (value_labels too; grep for a decode that is encoded again). Assert that
   the k-th PART token belongs to dec.parts[k]. Repro: a crate with two equal lids at x = +-0.2, one translation split over two transforms.
2. **Canvas cache (4).** decode_v1.prefix_inputs keys its cache by the number of committed parts. Key it by the content of the committed
   prefix (the tokens up to the last POSE), so that no caller can mix lineages. Check every other cache in the chain with the same question.
3. **Rule-B cap (9).** D52 amendment O1 (docs/DECISIONS.md) says: decoded width = min(decoded, cap). In decode_v1 a chosen width bin k gets
   residual min(clipped residual, width_mask.max_residual(...)), before the token is stored, scored or built, in greedy and in the
   beam. Follow O1 for an op or selector without a legal bin. Two beam candidates with equal tokens after this count once (the better
   score stays). With no cap active every output is byte-identical to the old one.
4. **Lost children (15).** When the whole perturbed program cannot be converted, convert the child alone (the prefix to t, closed in the
   smallest legal way) to get its table token; the row keeps label 0 and its sibling. Only a child that cannot be shown itself is excluded
   and counted. On rows where both ways work, the sibling token must be equal: report any difference.
5. **Illegal children (16).** A sibling that the decoder's own masks would never offer at t (token type, fields, rule-B widths, early POSE /
   END) is not a label: exclude it, count it as `illegal`, and keep drawing inside the existing limit of tries.
6. **Canaries (17).** A --dataset run of value_labels does canary_check in both directions before and after (as the trainer does, R5);
   a miss makes the output void (marked in its meta, exit code not 0). Smoke stays possible, marked as smoke.

Proof: first write each test and show that it fails on the old code. Then compare old and new code on every pilot cell (kind x budget x
preset), seeds 0-2: samples byte-identical except where item 1 applies (list those); value children differ only where items 2, 4, 5
apply: for each changed canvas, a fresh uncached render must equal the new one. Counts in the report.
Keep the command lines of the scripts working: scripts/ops/rehearse_step7.py (another task) calls them.
Check: the hidden-GPU pytest of AGENTS.md on every test file that imports a changed module.
