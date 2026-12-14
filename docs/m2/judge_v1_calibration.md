# Judge v1 calibration data (14 Dec, wip/m2-judge-v1) — for the advisor / Arjun decision on the hidden limits

Judge v1 as implemented (`polyzero/judge/hidden.py`): sample points = centroids of a level×level split of each triangle (level from the longest edge / (0.02 × frame radius), within [3, 12]); a point is seen where a facing view shows its own triangle, nothing, or its own shell within the depth tolerance (another shell always hides it); the v0 sub-pixel rule kept but not for edge-on views (normal · view > 0.1; v0 let a large face seen exactly edge-on count as seen); contact = within weld of another shell whose normal is within 30° of opposite; coincident = within weld *over* another shell's face within 30° of the same direction (bad even if seen).

**Audit (scripts/judge_attack_audit.py, out/m2/judge_audit_v1.txt):** every hole closed (duplicate_part 0/0.5 mm, flush_decal, buried_cube_0.61, probe 4 n5/n10), the 5 old controls and the 3 new ones (stacked face to face, wall segments sharing an edge, legs on the ground) clean, buried cubes f .3/.5/.7 = .361/.500/.629 vs analytic .367/.500/.633, 0.59/0.61 = .583/.611, probe 4 blocks .794/.906 vs .794/.912, dilution_sink 0.1/0.2 = .357/.643 vs .357/.643.

**But the measure is now honest, and honest hand-made targets bury a lot:** `tests/test_hidden.py::test_all_45_targets_pass_with_margin` fails (02_horned_helmet: a torus brim half inside the dome, horns sunk into it: whole model 26.8 %). v0 under-measured burial (triangle-granular visibility), and the 0.10 / 0.60 limits were set on v0 numbers.

| model | v0 area | v1 area | v0 shell | v1 shell | v1 coincident (area / worst shell) | v1 embedded = unseen inside another shell (area / shell) | v1 enclosed = unseen, not contact, not inside (area / shell) | v0 s | v1 s |
|---|---|---|---|---|---|---|---|---|---|
| 01_kite_shield_stand | 0.010 | 0.033 | 0.342 | 0.567 | 0.000 / 0.000 | 0.033 / 0.567 | 0.000 / 0.000 | 0.93 | 0.59 |
| 02_horned_helmet | 0.054 | 0.268 | 0.122 | 0.534 | 0.000 / 0.000 | 0.268 / 0.533 | 0.000 / 0.002 | 0.48 | 0.35 |
| 03_armour_stand | 0.014 | 0.075 | 0.079 | 0.223 | 0.000 / 0.000 | 0.072 / 0.221 | 0.004 / 0.028 | 0.68 | 0.52 |
| 04_spear_rack | 0.008 | 0.060 | 0.029 | 0.110 | 0.000 / 0.000 | 0.060 / 0.110 | 0.000 / 0.000 | 1.40 | 1.01 |
| 05_throne | 0.019 | 0.040 | 0.027 | 0.133 | 0.001 / 0.003 | 0.014 / 0.133 | 0.025 / 0.036 | 0.68 | 0.48 |
| 06_pillory_stocks | 0.010 | 0.081 | 0.073 | 0.144 | 0.022 / 0.067 | 0.059 / 0.144 | 0.000 / 0.000 | 0.69 | 0.46 |
| 07_cauldron_tripod | 0.043 | 0.098 | 0.375 | 0.490 | 0.000 / 0.000 | 0.097 / 0.490 | 0.001 / 0.010 | 0.69 | 0.44 |
| 08_catapult | 0.011 | 0.129 | 0.070 | 0.225 | 0.016 / 0.039 | 0.113 / 0.186 | 0.000 / 0.002 | 0.78 | 0.55 |
| 09_four_poster_bed | 0.001 | 0.013 | 0.024 | 0.179 | 0.002 / 0.095 | 0.011 / 0.085 | 0.000 / 0.006 | 1.45 | 0.97 |
| 10_office_chair | 0.005 | 0.060 | 0.033 | 0.166 | 0.004 / 0.036 | 0.057 / 0.165 | 0.000 / 0.001 | 0.70 | 0.51 |
| 11_coat_rack | 0.004 | 0.082 | 0.048 | 0.277 | 0.039 / 0.176 | 0.044 / 0.107 | 0.000 / 0.000 | 0.78 | 0.51 |
| 12_satellite_dish | 0.000 | 0.012 | 0.013 | 0.308 | 0.000 / 0.014 | 0.010 / 0.295 | 0.001 / 0.007 | 0.95 | 0.63 |
| 13_tesla_coil | 0.000 | 0.118 | 0.000 | 0.324 | 0.000 / 0.000 | 0.115 / 0.324 | 0.003 / 0.030 | 0.56 | 0.48 |
| 14_defence_turret | 0.009 | 0.067 | 0.257 | 0.345 | 0.000 / 0.000 | 0.067 / 0.345 | 0.000 / 0.000 | 1.19 | 0.66 |
| 15_quad_drone | 0.016 | 0.113 | 0.128 | 0.575 | 0.026 / 0.197 | 0.087 / 0.433 | 0.001 / 0.014 | 0.79 | 0.57 |
| 16_hay_cart | 0.051 | 0.146 | 0.162 | 0.283 | 0.000 / 0.000 | 0.018 / 0.194 | 0.127 / 0.283 | 1.17 | 0.74 |
| 17_rowboat | 0.003 | 0.060 | 0.126 | 0.517 | 0.004 / 0.095 | 0.037 / 0.276 | 0.020 / 0.241 | 0.61 | 0.56 |
| 18_cartoon_car | 0.014 | 0.040 | 0.253 | 0.310 | 0.001 / 0.026 | 0.035 / 0.307 | 0.004 / 0.007 | 0.95 | 0.76 |
| 19_space_fighter | 0.011 | 0.090 | 0.046 | 0.108 | 0.001 / 0.004 | 0.087 / 0.107 | 0.003 / 0.041 | 0.84 | 0.72 |
| 20_tank | 0.001 | 0.107 | 0.020 | 0.151 | 0.000 / 0.000 | 0.101 / 0.151 | 0.005 / 0.037 | 1.44 | 1.27 |
| 21_oak_tree | 0.064 | 0.195 | 0.121 | 0.232 | 0.000 / 0.000 | 0.195 / 0.231 | 0.000 / 0.000 | 0.67 | 0.54 |
| 22_palm_tree | 0.023 | 0.086 | 0.170 | 0.394 | 0.002 / 0.014 | 0.083 / 0.394 | 0.001 / 0.029 | 0.57 | 0.47 |
| 23_saguaro | 0.016 | 0.087 | 0.093 | 0.412 | 0.006 / 0.018 | 0.080 / 0.395 | 0.001 / 0.091 | 1.01 | 0.81 |
| 24_crystal_cluster | 0.050 | 0.189 | 0.125 | 0.543 | 0.000 / 0.000 | 0.189 / 0.543 | 0.000 / 0.001 | 0.81 | 0.58 |
| 25_cottage | 0.013 | 0.047 | 0.379 | 0.685 | 0.001 / 0.039 | 0.027 / 0.685 | 0.018 / 0.385 | 1.00 | 0.79 |
| 26_windmill | 0.014 | 0.038 | 0.312 | 0.385 | 0.001 / 0.014 | 0.034 / 0.381 | 0.002 / 0.050 | 0.91 | 0.69 |
| 27_arch_gate | 0.000 | 0.105 | 0.000 | 0.408 | 0.050 / 0.175 | 0.055 / 0.233 | 0.000 / 0.000 | 0.67 | 0.49 |
| 28_market_stall | 0.003 | 0.062 | 0.093 | 0.223 | 0.001 / 0.005 | 0.055 / 0.207 | 0.006 / 0.205 | 1.10 | 0.93 |
| 29_treasure_chest | 0.028 | 0.353 | 0.264 | 0.688 | 0.030 / 0.066 | 0.165 / 0.479 | 0.158 / 0.351 | 1.01 | 0.77 |
| 30_potion_bottle | 0.027 | 0.087 | 0.152 | 0.385 | 0.000 / 0.000 | 0.087 / 0.384 | 0.000 / 0.001 | 0.57 | 0.42 |
| 31_amphora | 0.014 | 0.067 | 0.105 | 0.399 | 0.000 / 0.000 | 0.067 / 0.399 | 0.000 / 0.000 | 0.57 | 0.45 |
| 32_lantern_post | 0.000 | 0.029 | 0.024 | 0.551 | 0.011 / 0.045 | 0.019 / 0.527 | 0.000 / 0.000 | 0.56 | 0.41 |
| 33_standing_torch | 0.004 | 0.040 | 0.010 | 0.083 | 0.000 / 0.000 | 0.040 / 0.083 | 0.000 / 0.000 | 0.56 | 0.38 |
| 34_candelabra | 0.006 | 0.061 | 0.027 | 0.206 | 0.037 / 0.153 | 0.025 / 0.064 | 0.000 / 0.000 | 0.44 | 0.32 |
| 35_desk_lamp | 0.006 | 0.069 | 0.122 | 0.419 | 0.001 / 0.013 | 0.067 / 0.353 | 0.002 / 0.055 | 0.37 | 0.24 |
| 36_axe_in_stump | 0.018 | 0.069 | 0.202 | 0.523 | 0.000 / 0.000 | 0.069 / 0.523 | 0.000 / 0.000 | 0.78 | 0.45 |
| 37_wheelbarrow | 0.000 | 0.078 | 0.000 | 0.533 | 0.000 / 0.000 | 0.077 / 0.532 | 0.001 / 0.029 | 0.85 | 0.56 |
| 38_grindstone | 0.006 | 0.121 | 0.029 | 0.668 | 0.020 / 0.048 | 0.048 / 0.662 | 0.053 / 0.199 | 0.92 | 0.61 |
| 39_warrior_statue | 0.037 | 0.126 | 0.279 | 0.627 | 0.001 / 0.015 | 0.113 / 0.619 | 0.011 / 0.165 | 0.58 | 0.50 |
| 40_robot | 0.017 | 0.055 | 0.375 | 0.423 | 0.000 / 0.000 | 0.040 / 0.423 | 0.015 / 0.167 | 0.42 | 0.34 |
| 41_scarecrow | 0.030 | 0.212 | 0.303 | 0.419 | 0.009 / 0.040 | 0.203 / 0.398 | 0.000 / 0.000 | 0.57 | 0.44 |
| 42_snowman | 0.046 | 0.171 | 0.197 | 0.545 | 0.001 / 0.007 | 0.170 / 0.545 | 0.001 / 0.007 | 0.58 | 0.51 |
| 43_burger | 0.017 | 0.032 | 0.095 | 0.147 | 0.000 / 0.000 | 0.031 / 0.147 | 0.001 / 0.003 | 2.37 | 1.61 |
| 44_tiered_cake | 0.000 | 0.000 | 0.000 | 0.056 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.056 | 1.41 | 0.93 |
| 45_drumstick | 0.020 | 0.025 | 0.083 | 0.085 | 0.000 / 0.000 | 0.005 / 0.035 | 0.020 / 0.076 | 0.80 | 0.43 |
| ex/barrel | 0.000 | 0.334 | 0.000 | 0.742 | 0.079 / 0.233 | 0.255 / 0.742 | 0.000 / 0.000 | 1.81 | 1.54 |
| ex/crate | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 1.20 | 1.03 |
| ex/street_lamp | 0.011 | 0.029 | 0.448 | 0.477 | 0.000 / 0.000 | 0.029 / 0.477 | 0.000 / 0.000 | 0.65 | 0.57 |
| ex/sword | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.39 | 0.26 |
| ex/table | 0.003 | 0.020 | 0.022 | 0.103 | 0.004 / 0.014 | 0.015 / 0.090 | 0.000 / 0.000 | 0.99 | 0.83 |
| ex/watchtower | 0.026 | 0.081 | 0.312 | 0.557 | 0.007 / 0.031 | 0.064 / 0.557 | 0.010 / 0.113 | 0.98 | 1.71 |
| ex/well | 0.024 | 0.084 | 0.282 | 0.558 | 0.015 / 0.072 | 0.068 / 0.517 | 0.002 / 0.139 | 0.79 | 0.86 |

Totals: measure time v0 44.7 s, v1 34.3 s (52 models, 2 threads, writer running). Classes from a diagnostic (scratch), before the in-plane coincidence change (that change moved only ex/well, by .001 / .017).

v1 over the old limits: area > .10 on 15 of 52, shell > .60 on 5 of 52; worst area 0.353, worst shell 0.742. Attack numbers for comparison: probe 4 n10/.29 area .134, n5/.25 shell .794, buried_cube_0.61 shell .611, twin shell 1.0, flush_decal shell .99.

## Final limits (a') — advisor 14 Dec, after two STOPs (DECISIONS D48(1))
| rule | limit | honest worst (45 + 7 + H1) | margin | must still fail (audit) |
|---|---|---|---|---|
| hidden_part (one shell, C+E+N) | > .95 | .874 (H1 h05_campfire flame core) | .076 | twin 0/0.5 mm 1.0, flush_decal .993, junk_in_solid 1.0 |
| duplicate_surface (one shell, C) | > .40 | .350 (H1 h01_gravestone arch) | .050 | twin 0-2 mm C .75-1.0, flush_decal C .441, radial hub C .403 |
| hidden_area (model, N) | > .30 | .165 (H1) / .158 (chest) | .135 | hollow_box_6_plates N .480 |

Report-only residuals: buried_cube_0.61; probe 4 (n5/n10) at the .25 and .29 sinks (.794-.909); embedded dilution (not gated model-wide); parts_coplanar_overlap_0.5 (C .375) and 0.95.
H2: full pytest readiness test passes under these limits (pass/fail only); margins are checked counts-only by Arjun (scripts/h2_judge_readiness.py).
Builder outputs (v0-tuned search): 3 flips (02_horned_helmet shell .968; 33_standing_torch C .470; 34_candelabra C .440) + 1 on-limit (H1 h07_anvil shell .95037).
Measure cost, 52 models, 2 threads, same run: v0 34.7 s, v1 39.4 s (limits do not change cost).
