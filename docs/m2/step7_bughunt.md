# Step-7 chain: bug hunt (GPT-6.3-Astra xhigh, 16 Dec, commit ddd739d) and rulings (Opus, FINAL)

**No real step-7 run and no dataset `final` before every item marked FIX is merged.** A practice run is allowed.
Numbers are the hunt's. The senior read the code of 1-9, 12, 13, 15 and 20: confirmed. The rest is proven by the hunt's repros; each
fix task reproduces its items first (a test that fails on the old code).

| # | bug | task |
|---|---|---|
| 1, 2, 3, 19 | stop_d.py: an incomplete test split can pass, any checkpoint or dataset is accepted, a second look is possible, rounding before the bar, a verdict for void runs | fix_gate_data |
| 6, 7, 8 | build_dataset_v0.py: not checked with the frozen codec, RasterMismatch swallowed, D49(2) shell filter (> .90) missing | fix_gate_data |
| 18, 14 (reader) | input guards; eval_step7 accepts an untrained value head | fix_gate_data |
| 4, 5 | value children see another sibling's canvas; tokens and features in different part orders | fix_samples_labels |
| 9 | rule-B cap (D52 O1) missing in the decoder | fix_samples_labels |
| 15, 16, 17 (labels) | valid children dropped, illegal children labelled, no canary check around the labels | fix_samples_labels |
| 10, 11, 12, 13, 14 (writer), 17 (trainer), 20, 21 | trainers: resume, atomic checkpoints, empty validation, scaling subset, positions lost, Spearman ties, weight decay of value_q | fix_trainers |

Rulings on the suspicions:
- **Frozen histogram contains programs of later test / validation seeds: kept (D50).** It holds marginal field counts of
  four pilot kinds and is used only to draw random siblings for value labels. It carries no program. To be said in the registration row.
- **Near copies across splits** (plain chest seeds 0 / 36: .94 orbit IoU): exact-hash de-duplication stays the rule; no bar or
  split changes. Before STOP D the registration must add a report-only table: every test program's highest orbit IoU to a train program
  of its kind and budget, and the test mean per band (< .80, .80-.90, .90-.95, > .95). So we see how much is memory.
- **Checkpoint selection** runs in fp32 (autocast off) on the training device: the model is used in fp32.
- **Registration row** (S, cadence, selection, scaling subsets, STOP D, value-label definition): Opus writes it after these fixes.
