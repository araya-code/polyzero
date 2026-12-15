# M2 step 4: procedural generator pilot

seeds 0..199 per cell; workers 4 (1 thread each); PYTHONHASHSEED=0; wall 11515 s

`polyzero/model/actions.py` sha256 `87fe717f147863c4494c15f3bbe41e1b994b07ba5998fddbd3f76db92c4adeff`

## Yield and codec

yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 and passes the full gates (bar: 100%); exact = IoU 1.000.

| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |
|---|---|---|---|---|---|---|---|---|---|
| wooden_cart | small | plain | 200/200 (100.0%) | 644/676/676 | 100.0% | 200/200 | 200 | 1.0000 | - |
| wooden_cart | small | varied | 200/200 (100.0%) | 584/926/1700 | 100.0% | 200/200 | 200 | 1.0000 | - |
| wooden_cart | small | hard | 200/200 (100.0%) | 640/952/1760 | 100.0% | 200/200 | 200 | 1.0000 | - |
| wooden_cart | medium | plain | 200/200 (100.0%) | 2148/2292/2292 | 100.0% | 200/200 | 200 | 1.0000 | - |
| wooden_cart | medium | varied | 200/200 (100.0%) | 1824/2268/3228 | 96.5% | 200/200 | 200 | 1.0000 | - |
| wooden_cart | medium | hard | 200/200 (100.0%) | 1944/2312/3288 | 98.0% | 200/200 | 200 | 1.0000 | - |
| weapon_rack | small | plain | 200/200 (100.0%) | 618/618/800 | 100.0% | 200/200 | 200 | 1.0000 | - |
| weapon_rack | small | varied | 199/200 (99.5%) | 500/656/1292 | 100.0% | 199/199 | 199 | 1.0000 | GenError: contact: hafts does not touch its parent top_rail x1 |
| weapon_rack | small | hard | 199/200 (99.5%) | 500/652/1292 | 100.0% | 199/199 | 199 | 1.0000 | GenError: contact: hafts does not touch its parent top_rail x1 |
| weapon_rack | medium | plain | 200/200 (100.0%) | 2320/2506/2506 | 100.0% | 200/200 | 200 | 1.0000 | - |
| weapon_rack | medium | varied | 199/200 (99.5%) | 1580/2216/2916 | 94.5% | 199/199 | 199 | 1.0000 | GenError: contact: hafts does not touch its parent top_rail x1 |
| weapon_rack | medium | hard | 199/200 (99.5%) | 1580/2268/2916 | 95.0% | 199/199 | 199 | 1.0000 | GenError: contact: hafts does not touch its parent top_rail x1 |
| shield | tiny | plain | 200/200 (100.0%) | 174/282/428 | 100.0% | 200/200 | 200 | 1.0000 | - |
| shield | tiny | varied | 197/200 (98.5%) | 104/248/474 | 100.0% | 197/197 | 197 | 1.0000 | hidden_part x3 |
| shield | tiny | hard | 197/200 (98.5%) | 144/266/474 | 100.0% | 197/197 | 197 | 1.0000 | hidden_part x3 |
| shield | small | plain | 200/200 (100.0%) | 538/630/820 | 100.0% | 200/200 | 200 | 1.0000 | - |
| shield | small | varied | 196/200 (98.0%) | 378/597/1092 | 98.5% | 196/196 | 196 | 1.0000 | hidden_part x2, sliver x2 |
| shield | small | hard | 196/200 (98.0%) | 500/618/1092 | 100.0% | 196/196 | 196 | 1.0000 | hidden_part x2, sliver x2 |
| candelabra | tiny | plain | 200/200 (100.0%) | 354/354/354 | 100.0% | 200/200 | 200 | 1.0000 | - |
| candelabra | tiny | varied | 192/200 (96.0%) | 310/415/500 | 100.0% | 192/192 | 192 | 1.0000 | GenError: no level of detail fits under 500 tris (tiny): {1: 718, 0: x5, self_intersection x2, GenError: no level of detail fits under 500 tris (tiny): {1: 722, 0: x1 |
| candelabra | tiny | hard | 199/200 (99.5%) | 314/418/498 | 100.0% | 199/199 | 199 | 1.0000 | GenError: no level of detail fits under 500 tris (tiny): {1: 694, 0: x1 |
| candelabra | small | plain | 200/200 (100.0%) | 1318/1318/1386 | 100.0% | 200/200 | 200 | 1.0000 | - |
| candelabra | small | varied | 196/200 (98.0%) | 778/1421/1990 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: top_cup / cups_1 share 2.98e-04 m2 of one plan x1, GenError: flush faces: top_cup / risers_1 share 1.48e-04 m2 of one pl x1, GenError: flush faces: top_cup / cups_1 share 7.44e-04 m2 of one plan x1, GenError: flush faces: top_cup / cups_1 share 8.35e-04 m2 of one plan x1 |
| candelabra | small | hard | 196/200 (98.0%) | 656/1566/1990 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: top_cup / risers_1 share 2.35e-04 m2 of one pl x1, GenError: flush faces: top_cup / cups_1 share 5.04e-04 m2 of one plan x1, GenError: flush faces: top_cup / risers_1 share 2.96e-04 m2 of one pl x1, GenError: flush faces: top_cup / risers_1 share 1.22e-04 m2 of one pl x1 |
| cauldron | tiny | plain | 200/200 (100.0%) | 216/216/352 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cauldron | tiny | varied | 200/200 (100.0%) | 172/352/492 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cauldron | tiny | hard | 200/200 (100.0%) | 172/352/492 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cauldron | small | plain | 200/200 (100.0%) | 600/600/1236 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cauldron | small | varied | 193/200 (96.5%) | 500/764/1468 | 100.0% | 193/193 | 193 | 1.0000 | GenError: contact: chain_a does not touch its parent chain_b x7 |
| cauldron | small | hard | 192/200 (96.0%) | 504/762/1468 | 100.0% | 192/192 | 192 | 1.0000 | GenError: contact: chain_a does not touch its parent chain_b x8 |
| throne | small | plain | 200/200 (100.0%) | 528/528/528 | 100.0% | 200/200 | 200 | 1.0000 | - |
| throne | small | varied | 200/200 (100.0%) | 500/590/838 | 100.0% | 200/200 | 200 | 1.0000 | - |
| throne | small | hard | 200/200 (100.0%) | 500/604/852 | 100.0% | 200/200 | 200 | 1.0000 | - |
| throne | medium | plain | 200/200 (100.0%) | 2152/2152/2176 | 100.0% | 200/200 | 200 | 1.0000 | - |
| throne | medium | varied | 200/200 (100.0%) | 1196/2099/3322 | 78.0% | 200/200 | 200 | 1.0000 | - |
| throne | medium | hard | 200/200 (100.0%) | 1196/2130/3322 | 85.5% | 200/200 | 200 | 1.0000 | - |

Every cell >= 90%: **PASS**. Codec 100%: **PASS**.

## Hard preset feature shares

| tag | pool | n | share | bar | ok | per kind |
|---|---|---|---|---|---|---|
| tilted | treasure_chest, rocket, wooden_cart, weapon_rack, cauldron, throne | 1590 | 82.9% | 24.0% | yes | treasure_chest 0.00, rocket 0.00, wooden_cart 1.00, weapon_rack 1.00, cauldron 0.58, throne 0.73 |
| open_frame | fence_section, wooden_cart, weapon_rack, cauldron | 1190 | 95.1% | 29.0% | yes | fence_section 0.00, wooden_cart 1.00, weapon_rack 1.00, cauldron 0.85 |
| small_colour | treasure_chest, fence_section, pine_tree, rocket, wooden_cart, weapon_rack, shield, candelabra, cauldron, throne | 2378 | 79.6% | 29.0% | yes | treasure_chest 0.00, fence_section 0.00, pine_tree 0.00, rocket 0.00, wooden_cart 1.00, weapon_rack 0.56, shield 0.99, candelabra 0.91, cauldron 0.32, throne 0.99 |
| thin | fence_section, rocket, wooden_cart, weapon_rack, candelabra, cauldron | 1585 | 82.3% | 27.0% | yes | fence_section 0.00, rocket 0.00, wooden_cart 1.00, weapon_rack 0.98, candelabra 0.61, cauldron 0.70 |
| axisym | pine_tree, rocket, candelabra, cauldron | 787 | 26.0% | 13.0% | yes | pine_tree 0.00, rocket 0.00, candelabra 0.15, cauldron 0.38 |

## Coverage (yielded programs with the feature)

| kind | linear_array | radial_array | mirror_op | part_mirror | pre_xform | taper | loopcut | extrude | inset | bevel | depth_2 | budget_tiny | budget_small | budget_medium |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| treasure_chest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fence_section | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pine_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rocket | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wooden_cart | 700 | 1200 | 1200 | 1200 | 1200 | 0 | 1200 | 0 | 0 | 1200 | 1200 | 0 | 600 | 600 |
| weapon_rack | 1196 | 0 | 1196 | 0 | 1196 | 348 | 833 | 0 | 0 | 1196 | 1196 | 0 | 598 | 598 |
| shield | 574 | 372 | 796 | 0 | 1168 | 0 | 708 | 260 | 0 | 154 | 1174 | 594 | 592 | 0 |
| candelabra | 909 | 1183 | 0 | 0 | 1183 | 1183 | 516 | 516 | 0 | 768 | 1183 | 591 | 592 | 0 |
| cauldron | 267 | 1185 | 1093 | 0 | 1185 | 418 | 204 | 0 | 0 | 398 | 1185 | 600 | 585 | 0 |
| throne | 1200 | 0 | 1200 | 0 | 1200 | 0 | 833 | 0 | 0 | 1200 | 1200 | 0 | 600 | 600 |
| **all** | 4846 | 3940 | 5485 | 1200 | 7132 | 1949 | 4294 | 776 | 0 | 4916 | 7138 | 1785 | 3567 | 1798 |

Gaps: **inset**.

## Checks

Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent within the weld distance) and flush (no two parts have faces in one plane facing the same way with shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:

- programs built: 7166; contact assert ok: 7166; flush assert ok: 7166; Judge floating_part failures: 0
- generation errors by type: {'GenError': 34}; from the asserts: {'flush': 8, 'other': 7, 'contact': 19}

## Size and speed

- YAML bytes per program, wooden_cart: mean 4267.4, median 4402.0, max 5696
- YAML bytes per program, weapon_rack: mean 4797.8, median 4655.0, max 7914
- YAML bytes per program, shield: mean 2732.6, median 2706.0, max 4879
- YAML bytes per program, candelabra: mean 4848.2, median 4536.0, max 7861
- YAML bytes per program, cauldron: mean 2706.9, median 2096.0, max 4512
- YAML bytes per program, throne: mean 4112.0, median 3882.0, max 8019
- YAML bytes per program, all: mean 3912.9, median 4076.0
- generation: 46.1 programs/s on 4 processes (720 programs, 15.6 s; mean 81 ms per program per process)

## Contact sheets

- `sheet_wooden_cart.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_weapon_rack.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/165, small/hard/2, small/hard/6, small/hard/126, small/hard/154, small/hard/176, small/plain/75, small/plain/170, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_shield.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/90, small/plain/10, small/plain/120, small/plain/165, tiny/hard/3, tiny/hard/7, tiny/hard/129, tiny/hard/157, tiny/hard/177, tiny/plain/76, tiny/plain/170, tiny/varied/7, tiny/varied/90, tiny/varied/164); YAML in `samples/`
- `sheet_candelabra.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/50, small/hard/91, small/plain/10, small/plain/119, small/plain/164, tiny/hard/2, tiny/hard/6, tiny/hard/125, tiny/hard/153, tiny/hard/174, tiny/plain/71, tiny/plain/166, tiny/varied/2, tiny/varied/88, tiny/varied/162); YAML in `samples/`
- `sheet_cauldron.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/91, small/plain/14, small/plain/124, small/plain/169, tiny/hard/10, tiny/hard/14, tiny/hard/132, tiny/hard/160, tiny/hard/181, tiny/plain/79, tiny/plain/173, tiny/varied/10, tiny/varied/92, tiny/varied/164); YAML in `samples/`
- `sheet_throne.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`

## Provenance (which rows come from which run)

| run directory | kinds used | rows used | rows in run |
|---|---|---|---|
| out/gen_medieval_a/dev/part_1 | wooden_cart | 1200 | 2400 |
| out/gen_medieval_a/dev/part_1_shield_v2 | shield | 1200 | 1200 |
| out/gen_medieval_a/dev/part_2 | candelabra, weapon_rack | 2400 | 2400 |
| out/gen_medieval_a/dev/part_3 | cauldron, throne | 2400 | 2400 |

Each run is `python -m polyzero.gen.report --kinds <kinds> --out <dir> --workers 4` (200 seeds per kind x budget x preset, PYTHONHASHSEED=0); the six kinds do not fit one 7200 s command, so they ran in parts. The shield rows of the first run (part_1) were superseded by a rerun after the shield flush fix and are not used. Hard-preset shares and coverage are computed over all rows above together; kinds of other writers that appear in the pool lists have 0 rows.
