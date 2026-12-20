# PolyZero — approach log

Every approach we try, with its numbers and verdict, so we learn where the next step should go (D41, Arjun's rule: when an approach is not helping, switch; when stuck, ask the advisor for several different approaches). Newest last within each milestone. "Start IoU" = the decomposition's first program before any search (the 7 tuning examples); gate numbers are full builds.

Verdicts: **kept** (in the builder), **dropped** (tried, made things worse or did nothing), **rejected** (decided against before building), **open** (still being measured).

## M1.8 — builder structure

| # | Approach | Result | Verdict |
|---|---|---|---|
| A1 | All-slab z cut, coarsened to fit the part cap (M1.6/M1.7 builder) | Advisor's root cause: big bodies merged (cake tiers, snowman spheres), open frames left as one part | dropped (replaced by A2) |
| A2 | Binary best-first cuts: one cut at a time, most wrong voxels removed per extra piece | 6 candidate cuts per axis lost the well (start .810); 12 (= try all) fixed it. Neck candidates added for round bodies; the 2-stacked-spheres case still cuts at the wrong height (strict xfail) | kept |
| A3 | Oriented prims: PCA rods/discs as tilted cyl/cone/box in `fit()` | Axis exact, radius +0.3–0.9 voxel. Table s1 fell to .935 (< floor .95): a tilted cyl beat the rail's box by .008 | kept, with A4 |
| A4 | Orientation margin: a tilted fit must beat the axis-aligned one by .03 voxel IoU | Table back to .980–.982; 7 examples 21/21, CPU-4 = GPU | kept |
| A5 | Guarded thin split for tilted thin parts | Not needed: 1.5–2.4-voxel tilted rods already come back as tilted cyls (axis error <= 0.1°) | rejected (no need) |
| A6 | Part economy as a Judge term | Advisor: as a Judge term it acts as a de-facto 6-part cap | rejected (builder-only prune planned instead) |
| A7 | Colour regions as the only start nodes | Start IoU better on barrel .945→.967, sword .826→.867, watchtower .900→.927; worse on table .947→.845, street lamp .783→.720 (colour regions are not prim-shaped: rails + legs spend the part cap on poor fits) | dropped (replaced by A10) |
| A8 | Colour vote needs >= 2 views | Worse: merged the crate's skids into the lid, grew a hoop region on the barrel | dropped |
| A9 | 1-voxel opening per colour (remove colour slivers) | Removed the street lamp's small coloured part; barrel still kept clumps | dropped |
| A9b | Region size threshold relative to the hull (0.5% of hull voxels) | Clean regions on all 7 (barrel wood + 2 hoops, crate body + lid + 2 skids); advisor: the threshold should count seen voxels (0.5% of hull voxels is above the 0.003 small-colour floor) | replaced by A13 |
| A10 | Build both starts (plain and colour regions); the Judge keeps the fitter | Start IoU never below plain: table .947, lamp .783 keep plain; barrel, sword, watchtower take colour. Advisor review: the choice used total fitness, so the crate won on palette alone (6 parts vs 4) | changed (A11–A13) |
| A11 | Interior fill by ray agreement (advisor): along each axis, nearest surface colours before and after must agree | The old nearest-surface fill grew the crate lid into a 40k-voxel pyramid (true lid ~8k); now the lid region is <= 1.5x the true lid (test) | kept |
| A12 | Keep the colour start on the Judge's shape term only (> .002), with no more full-gate failures than plain | 1e-4 margin let the crate keep 6 parts for +.0005 shape; colour starts of sword, watchtower, well had floating pieces (search gates only penalise floating; the start check then cut the sword to 2 parts, .457). With the rule only the barrel keeps colour (.945 -> .960) | kept inside A10 |
| A12b | Region faces count as cut faces (not shaved) at 5% contact instead of 50% | Floating gone, but the hull overshoot stays on every face: sword start .903 -> .791, all 7 worse | dropped |
| A13 | Region size threshold in seen (voted surface) voxels, 0.5% of all seen | Barrel clump 62 seen vs hoops ~2.4k; keeps the lamp bulb (18 of ~2.5k) | kept |
| A14 | Colour boundaries as cut candidates (advisor alternative 1): layers where the seen-surface colour mix changes become extra cut positions, and colour impurity (seen voxels off the piece's majority colour) counts in the cut gain | Start IoU vs plain: barrel .945 -> .969 (5 parts, both colours), well .864 -> .871 (18 -> 15 parts), table shape up, crate/lamp/sword same, watchtower .900 -> .902. Never below plain; better than A10 everywhere. `cut_jump` .3/.5 same; impurity weight 3: watchtower .927 but well .860, so 1 kept | open: default mode, 7 examples on GPU next |
| A15 | **Outline cuts (Arjun's idea, 12 Dec):** work from the uncoloured shape. In each render, outline pixels = silhouette contour, depth jumps between neighbours (> 1.5 voxels: one surface in front of another) and creases (normals turn > 65°, above low-poly facet angles); seen surface voxels on outline pixels are edge voxels; layers where they pile up become cut candidates; the usual gain rule decides | Start IoU (plain / colour cuts / **outline** / both): barrel .945/.969/**.973**/.976, lamp .783/.783/**.793**/.793, sword .826/.826/**.849**/.849, watchtower .900/.902/**.909**/.911, well .864/.871/**.858**/.850, crate and table equal. Mean .892/.897/**.901**/.901. **Identical with every prop recoloured to one colour**: needs no colour, so it also suits one-colour props and later photos. More parts (sword 5 -> 9) | open: GPU check on the 7 next (outline only vs both) |
| A16 | **Start check keeps floating-only parts** (bed regression, 12 Dec): the start check dropped the smallest part on any full-gate failure. On 09_four_poster_bed every start part fails only `floating_part` (carve gaps of ~1 voxel); the drops removed the 4 posts/rails (mirror pairs, smallest) and left the canopy still floating, so the refine's contact term dragged it down: refine IoU .715 -> .512, final .520 (M1.7 .753; same mechanism in M1.7 .69 -> .646, recovered by additions). Rule: if every start failure is in `build.start_keep_codes` [floating_part], keep the start (the refine's start snap / contact term repairs gaps); other failures drop as before. Bed (CPU-4 s0, = GPU): refine .715 -> .805, final **.873** on A16 alone (2379587); **.837** with the colour/outline merge (wip/m1.8-next). Affected: 24 of the 45 + the well (docs/m1_8/start_scan_next.json); those 24 average +.026 (+.013 without the bed), 10 of 24 below their early-run IoU; unaffected 21 average +.001. Candelabra (-.052) is not affected (start check passes): its drop is from the colour/outline merge. Advisor 12 Dec: APPROVE WITH CHANGES (D42) | kept (D42) |
| A17 | **Builder-only prune after the final refine** (M1.8 step 5, D42(6); instead of a Judge economy term, A6): smallest part first, a part goes when its search-IoU loss < `build.prune_iou` .002, the search-fitness drop <= `build.prune_fit` 1e-3 and the full gates still pass; total loss per build <= `build.prune_iou_total` .005. Runs outside the eval budget like stage E (<= parts + 1 objective evals) | CPU-4 WSL, caps lifted (dev numbers, `docs/m1_8/prune_cpu4.jsonl`, `prune_bar.txt`): the 7 keep floors s0-2 (21/21; 57 -> 51 parts at s0); the 45 s0: t1+2 reach 30 = 30, ID 32/32, no prop drops > .03 vs M1.7, mean .9266 (pre-prune .9271), **mean part ratio 1.658 -> 1.548** (tank 15 -> 10, robot 13 -> 11, windmill/turret/statue -2). 21 of 45 pruned >= 1 part (30 parts in all); largest loss on a pruned prop -.0028 (warrior statue, 2 parts); armour stand -.0045 / helmet -.0022 pruned nothing (stage-E clock noise on the loaded box). Advisor 13 Dec: APPROVE WITH CHANGES (tests, budget note, prune cost in m1_gate rows) | kept |

### Queued (advisor alternatives, 12 Dec; ranked by expected value per hour)

| # | Approach | Cheap first test |
|---|---|---|
| Q1 | ~~Crease cuts~~ — done as A15 (Arjun's outline idea covers it) | — |
| Q2 | Depth-error proposals: back-project pixels where the target is nearer than the build, cluster, fit prims as residual candidates (parts 2–3 voxels thick never survive the opened residual) | street_lamp, well: error clusters over the true small parts vs the opened-residual components |
| Q3 | Symmetry-first decomposition: detect x/y mirror (reflected-hull IoU >= .95) or radial symmetry, decompose one half/sector, emit mirror/array ops | reflected-hull IoU on the 7 and the 45 (report only); then table/crate half + mirror vs plain |
| Q4 | Local fine carve at 2x resolution only where the coarse fit error clusters | smallest true part's voxels at 128 vs local 256 on watchtower/well; CPU-4 memory and time |
| Q5 | Cross-OS bit-reproducibility (backlog, D44(8); not an M1.8 requirement): Windows vs Linux builds differ on 12/53 rows (platform maths: MSVC/UCRT vs GCC/glibc builds of the stack; not traced to one function). Candidates where a last-digit float difference flips a search decision: compass/CMA stopping tests (`fitness > before + 1e-9`, `restart_min_gain`, the `y[i] == c.x[i]` skip in refine.py, CMA tolfun). Throne and arch gate: identical programs, refine stops one eval apart | rerun the 12 with a deterministic maths path (e.g. fixed-order sums, rounded comparisons) and diff stage by stage |
| Q6 | Speed backlog for M2 (D44(10); each needs its own byte-identity proof like `scripts/raster_ab.py`): after the raster fix, the profiled burger build spends its time in `raster.edge` (~20 s), chamfer backward (~46 s), numpy roll/stack in `kernel/mesh.py` corner_angles/_cross (~25 s), `judge/checks._pairs_touch` (~21 s), hidden-gate 512 px renders (~100 s cum before the fix) | profile again on the new reference; A/B each change over a full build |

| Q7 | Lesson (D44(11)): never let a decision depend on set or dict order of strings. Python randomises string hashes per process, so a tie-break by iteration order makes builds differ run to run (the tank flipped .9596/.9609). Iterate sorted, break ties by name, pin PYTHONHASHSEED=0 in gate runs and prove seed independence with a subprocess test | done in C1b; check new search code for the same pattern (M2 generators and the policy decoder too) |
| Q8 | **Rejected (D52 O1 amendment 1, 14 Dec):** width-mask rule A (a length bin is legal only if its LARGEST decodable width <= w_max). On the NF corpus it masked the real token of 371/3,767 bevel ops (treasure_chest, unclamped generator widths at 0.90 w_max): a masked real token cannot be trained (masked log-softmax target -inf) and restricts what can be built (R3). Adopted rule B: bin legal iff its smallest decodable width <= floor4(w_max), decoded width capped there; 0 real tokens masked, 0 failures in 1.13 M probes. Lesson: with a continuous residual, mask at the (bin, residual) level, not the bin level | docs/m2/o1/o1_measure.md |
| Q9 | **Rejected (D52 O2, 15 Dec): compiled (Rust) op layer for the leaf search.** Ratio control/Rust well 1.58 (run 1) and 1.83 (run 2, after exact shared cuts K1-K4), watchtower 4.01 / 4.69; the bar was >= 2.0 on both. Lesson: on small props (well, 12 parts) the op math is a minority of the build; shared Python orchestration (prefix keys, numpy prims, IR normalise, the outcome tuple) dominates, so a compiled op layer cannot double it. Kept instead: the Rust raster keys (byte check PASS) and the pure-Python scalar arm (control .339 vs numpy .453 ms well; 1.139 vs 1.702 watchtower) as the STOP C search kernel. Revisit only with the whole leaf build compiled (orchestration included), as its own pre-registered item | rejected (run 1 + run 2 final) |
| Q10 | **Rejected as the search path (D52 STOP C re-measure, 15 Dec): the pure numpy + torch-raster leaf.** Python row p48 worse-of 319.1/292.8/272.3 valued evals/s (nano5/10/15), below the 20 % bar 328; reproduces D50 within 1 %. The search runs the scalar control arm + Rust raster (444.9/395.3/358.1); numpy stays the reference kernel for judge, datasets, NF and final outputs | report row only |

### Measured on the 45 (regression/report only)
- Steps 1+2 (A2-A4), GPU s0: tiers 1+2 reach 30/32 (M1.7 26), mean IoU .913 (.891), tilted-9 .9425 (.8796). One regression: 09_four_poster_bed .753 -> .520 (open frame; start poor in every version, loss comes later in the search).
- **D44 Linux CPU-16 reference (13 Dec, 00ff733, idle, clocks lifted):** floors 21/21, t1+2 reach 30/32, ID 32/32, no drop > .03 vs M1.7, mean .9268, part ratio 1.557. Cross-OS vs the Windows CPU-16 partial: 41/53 identical (all 8 example rows), 12 m1v2 mismatches, dIoU -.0126..+.016 (mean +.0003), no reach/ID/floor change (D44(8)). CPU-4 union (11 props): 10/11 byte-identical to CPU-16; 09_four_poster_bed .8422 vs .839 (thread-count variance, amendment 2).
- **D44(10) raster fix (13 Dec):** covered-pixels rasterise, byte-identical (3556/3556 burger calls, 60/60 random soups, frozen-copy tests); rasterise 230 -> 110 s on the burger build (burger ~445 -> ~330 s expected).

### M2 step 7 brain inputs (15 Dec, advisor step-7 review)
- **Rejected: PCA part axes as part features** (step7_plan_draft (C)): ambiguous in sign and order on boxes and
  cylinders, and a cost per child. Replaced by the 6D world rotation of the part's own frame + exact local AABB
  extents (polyzero/model/part_features.py, a0e8a20).
- **Rejected: canvas = rig[:4]** (azimuth 0-135°, half an orbit). Fixed list front/left/top/game at the STOP C setting
  (87ac23d).
- **Found: draft size floor 0.005·D clips 0.6 % of pilot prim sizes** (fence slats to 0.0028·D), unreachable by a
  ±½-step residual head: D54 floor rule (0.001·D on the pilots), test fails at the old floor.
- **Rejected: part features by fan triangulation** (area / volume / triangle count via mesh.triangles(), Python per
  face): 84 ms (well) to 463 ms (watchtower) per part, ~150x the per-child budget. Newell normals (area = |N|/2,
  volume = Σ p0·N/6, triangles = Σ(n−2)), vectorised by face size: 0.25-0.63 ms, equal to the triangulated reference
  to 1e-16 on the 7 (test).
- **Found: an incremental canvas composite is not the full raster on depth ties** (depth is quantised per raster
  call). The leaf rule is now the fold of `state.commit` (strictly nearer wins) for both precompute and search, so
  they agree by construction (214 seen programs, 1391 prefixes: 0 differ vs building the prefix); vs one full raster
  2 prefixes differ (barrel 54 px, rowboat 2 px of 16384). The target is the same fold, so the expert's final state =
  the target.
- **Found: a selector trained on an h that holds its own answer** (op kind predicted from h + kind embedding):
  teacher-forced loss looked perfect, greedy decode picked the wrong kind (3/47). The selector now reads h without it
  (test: greedy after overfit = targets, mutation-checked).

### Step-7 value labels: re-encoding the whole perturbed program (rejected, 15 Dec)
- Tried: label a one-token perturbation by decoding the perturbed STOP C tokens and re-encoding the whole program
  in the table codec, then reading the child token at t.
- Result: actions.encode takes D (the scale) from the built program and sorts parts by part_order, so a perturbed
  PRIM changes D and can reorder parts; on 12 smoke programs 113/248 children (46 %) had a prefix different from the
  expert's, so the value head would have seen a child that was not the labelled program.
- Now: the sibling is re-encoded with the expert's D and part order (encode d/order overrides) and only its token at
  t is used; the labelled program is the expert table prefix + sibling + expert suffix. 0 conversion misses on 30
  smoke programs (3 siblings fail their own build: counted, no child).

### rock_arch, medium: more detail levels to reach 2,000 triangles (rejected, 16 Dec)
- Problem: the detail ladder ends early, so only 11 % (plain) to 68 % (hard) of the medium arches have the tier's 2,000 triangles.
  The floor is a generator aim (fit_budget), no Judge gate and no bar; all 1,200 programs pass.
- Tried (in memory, 30-60 seeds per preset): extra levels with double bevels, with finer pillar cuts, with finer slab cuts. The best one gave 75 / 92 / 92 %
  in tier, every one made slivers (up to 8 of 60) where there were none.
- Now: unchanged. Open for the dataset step: what budget label a medium program below its tier floor gets (also throne 78-86 %).

- **D54 codec bake-off run 1 (16 Dec): blocked, no freeze.** 6 of 3,082 programs (all market_stall) rebuild up to 0.117 mm off (limit 0.1 mm) in all four variants, so the cause is shared code or that kind's program, not the frame or the size bins. Needs a fix and a new run (docs/m2/step6/codec_bakeoff_run1.json).
- **Per-part normal-form checks can miss accumulated rounding (D54 follow-up, 19 Dec).** The parent `stripes_a`
  and child `flaps` each pass when checked on their own. Merging their pre-array transforms rounds their local
  pose translations, and both shifts move the child's vertices along the same world axis. On small/plain/3
  the shifts are 0.0588 mm and 0.0584 mm along negative y, for a combined 0.1173 mm. The codec residuals recover
  the already-rounded values. A strict-first parent-chain retry brings the direct round trip to 0.0751 mm.
  Re-encoding the decoded program for expert tokens drops the child's preserved PRE, restoring the 0.1173 mm miss.
  The same regression moves small/varied/5 from 0.0532 mm back to 0.1035 mm. Prefer relaxed spelling during the retry
  so the authored pre-array transforms survive both encodes.

### Step-6 contamination: regenerate matching programs from seed IDs (dropped, 20 Dec)

Keeping the packed silhouette and hash reduced peak RSS on 2,000 seen-filter inputs
(1,000 small/varied seeds each for treasure_chest and market_stall). Re-running the
generator for Stage B geometry made the 510 exact pairs expensive. Wall time rose
from 139.76 s to 181.87 s with one worker and from 32.61 s to 72.75 s with eight.
The compact payload now carries compressed original PolyIR so Stage B can build
geometry directly.
