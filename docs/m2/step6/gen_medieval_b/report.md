# M2 step 4: procedural generator pilot

seeds 0..199 per cell across 6 parts

`polyzero/model/actions.py` sha256 `2129973f0b002d60766410c0cef615e43a0a318751aa4d27f5f7306d9cf80b57`

## Yield and codec

yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 and passes the full gates (bar: 100%); exact = IoU 1.000.

| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |
|---|---|---|---|---|---|---|---|---|---|
| banner_stand | tiny | plain | 200/200 (100.0%) | 326/326/326 | 100.0% | 200/200 | 200 | 1.0000 | - |
| banner_stand | tiny | varied | 196/200 (98.0%) | 270/346/416 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: pole_rings / banner_tails share 5.65e-04 m2 of x1, GenError: flush faces: bracket / loops share 5.98e-04 m2 of one plane x1, GenError: flush faces: crossbar / loops share 8.27e-04 m2 of one plan x1, GenError: flush faces: crossbar / loops share 4.14e-04 m2 of one plan x1 |
| banner_stand | tiny | hard | 196/200 (98.0%) | 270/346/416 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: pole_rings / banner_tails share 5.65e-04 m2 of x1, GenError: flush faces: bracket / loops share 5.98e-04 m2 of one plane x1, GenError: flush faces: crossbar / loops share 8.27e-04 m2 of one plan x1, GenError: flush faces: crossbar / loops share 4.14e-04 m2 of one plan x1 |
| banner_stand | small | plain | 200/200 (100.0%) | 746/746/746 | 100.0% | 200/200 | 200 | 1.0000 | - |
| banner_stand | small | varied | 196/200 (98.0%) | 550/764/968 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: pole_rings / banner_tails share 3.31e-04 m2 of x1, GenError: flush faces: bracket / loops share 5.98e-04 m2 of one plane x1, GenError: flush faces: crossbar / loops share 6.13e-04 m2 of one plan x1, GenError: flush faces: crossbar / loops share 3.07e-04 m2 of one plan x1 |
| banner_stand | small | hard | 196/200 (98.0%) | 550/764/968 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: pole_rings / banner_tails share 3.31e-04 m2 of x1, GenError: flush faces: bracket / loops share 5.98e-04 m2 of one plane x1, GenError: flush faces: crossbar / loops share 6.13e-04 m2 of one plan x1, GenError: flush faces: crossbar / loops share 3.07e-04 m2 of one plan x1 |
| bookshelf | small | plain | 200/200 (100.0%) | 660/680/720 | 100.0% | 200/200 | 200 | 1.0000 | - |
| bookshelf | small | varied | 200/200 (100.0%) | 502/639/880 | 100.0% | 200/200 | 200 | 1.0000 | - |
| bookshelf | small | hard | 200/200 (100.0%) | 500/637/880 | 100.0% | 200/200 | 200 | 1.0000 | - |
| bookshelf | medium | plain | 200/200 (100.0%) | 3816/3816/4248 | 100.0% | 200/200 | 200 | 1.0000 | - |
| bookshelf | medium | varied | 198/200 (99.0%) | 1704/2488/4808 | 99.5% | 198/198 | 198 | 1.0000 | hidden_area x2 |
| bookshelf | medium | hard | 198/200 (99.0%) | 1716/2518/4808 | 99.5% | 198/198 | 198 | 1.0000 | hidden_area x2 |
| catapult | small | plain | 200/200 (100.0%) | 1752/1752/1752 | 100.0% | 200/200 | 200 | 1.0000 | - |
| catapult | small | varied | 196/200 (98.0%) | 820/1758/2000 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: cw_axle / cw_hangers share 4.90e-03 m2 of one x3, GenError: flush faces: uprights_f / uprights_r share 7.54e-03 m2 of o x1 |
| catapult | small | hard | 196/200 (98.0%) | 820/1758/2000 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: cw_axle / cw_hangers share 4.90e-03 m2 of one x3, GenError: flush faces: uprights_f / uprights_r share 7.54e-03 m2 of o x1 |
| catapult | medium | plain | 200/200 (100.0%) | 3400/3400/3400 | 100.0% | 200/200 | 200 | 1.0000 | - |
| catapult | medium | varied | 196/200 (98.0%) | 1620/3412/4064 | 84.7% | 196/196 | 196 | 1.0000 | GenError: flush faces: cw_axle / cw_hangers share 2.35e-03 m2 of one x3, GenError: flush faces: uprights_f / uprights_r share 7.54e-03 m2 of o x1 |
| catapult | medium | hard | 196/200 (98.0%) | 1620/3412/4064 | 85.7% | 196/196 | 196 | 1.0000 | GenError: flush faces: cw_axle / cw_hangers share 2.35e-03 m2 of one x3, GenError: flush faces: uprights_f / uprights_r share 7.54e-03 m2 of o x1 |
| crystal_cluster | tiny | plain | 200/200 (100.0%) | 404/404/404 | 100.0% | 200/200 | 200 | 1.0000 | - |
| crystal_cluster | tiny | varied | 200/200 (100.0%) | 242/374/464 | 100.0% | 200/200 | 200 | 1.0000 | - |
| crystal_cluster | tiny | hard | 200/200 (100.0%) | 242/374/464 | 100.0% | 200/200 | 200 | 1.0000 | - |
| crystal_cluster | small | plain | 200/200 (100.0%) | 920/950/1030 | 100.0% | 200/200 | 200 | 1.0000 | - |
| crystal_cluster | small | varied | 198/200 (99.0%) | 746/1000/1170 | 100.0% | 198/198 | 198 | 1.0000 | hidden_part x2 |
| crystal_cluster | small | hard | 198/200 (99.0%) | 746/1000/1170 | 100.0% | 198/198 | 198 | 1.0000 | hidden_part x2 |
| hourglass | tiny | plain | 200/200 (100.0%) | 364/364/364 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hourglass | tiny | varied | 200/200 (100.0%) | 280/378/498 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hourglass | tiny | hard | 200/200 (100.0%) | 304/378/498 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hourglass | small | plain | 200/200 (100.0%) | 700/700/700 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hourglass | small | varied | 197/200 (98.5%) | 516/700/802 | 100.0% | 197/197 | 197 | 1.0000 | GenError: flush faces: bot_plate / post_collars share 5.03e-05 m2 of x2, GenError: flush faces: bot_plate / post_collars share 6.71e-05 m2 of x1 |
| hourglass | small | hard | 200/200 (100.0%) | 540/700/802 | 100.0% | 200/200 | 200 | 1.0000 | - |
| potion_bottle | tiny | plain | 200/200 (100.0%) | 212/212/216 | 100.0% | 200/200 | 200 | 1.0000 | - |
| potion_bottle | tiny | varied | 200/200 (100.0%) | 156/242/500 | 100.0% | 200/200 | 200 | 1.0000 | - |
| potion_bottle | tiny | hard | 200/200 (100.0%) | 172/258/500 | 100.0% | 200/200 | 200 | 1.0000 | - |

Every cell >= 90%: **PASS**. Codec 100%: **PASS**.

## Hard preset feature shares

| tag | pool | n | share | bar | ok | per kind |
|---|---|---|---|---|---|---|
| tilted | banner_stand, bookshelf, catapult, crystal_cluster | 1580 | 96.3% | 24.0% | yes | banner_stand 0.94, bookshelf 0.91, catapult 1.00, crystal_cluster 1.00 |
| open_frame | banner_stand, bookshelf, catapult, hourglass | 1582 | 96.3% | 29.0% | yes | banner_stand 1.00, bookshelf 0.85, catapult 1.00, hourglass 1.00 |
| small_colour | banner_stand, bookshelf, catapult, crystal_cluster, hourglass, potion_bottle | 2180 | 62.2% | 29.0% | yes | banner_stand 0.68, bookshelf 0.90, catapult 0.74, crystal_cluster 0.75, hourglass 0.00, potion_bottle 0.70 |
| thin | banner_stand, catapult, hourglass | 1184 | 100.0% | 27.0% | yes | banner_stand 1.00, catapult 1.00, hourglass 1.00 |
| axisym | hourglass, potion_bottle | 600 | 32.8% | 13.0% | yes | hourglass 0.10, potion_bottle 0.80 |

## Coverage (yielded programs with the feature)

| kind | linear_array | radial_array | mirror_op | part_mirror | pre_xform | taper | loopcut | extrude | inset | bevel | depth_2 | budget_tiny | budget_small | budget_medium |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| banner_stand | 1184 | 876 | 1184 | 0 | 1184 | 1184 | 1184 | 0 | 0 | 1184 | 1184 | 592 | 592 | 0 |
| bookshelf | 1196 | 0 | 1196 | 0 | 1196 | 457 | 1069 | 0 | 0 | 1196 | 1196 | 0 | 600 | 596 |
| branching_coral | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| broadleaf_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bush | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cactus | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| candelabra | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cargo_freighter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| catapult | 1184 | 920 | 1184 | 0 | 1184 | 1184 | 1160 | 1160 | 0 | 1160 | 1184 | 0 | 592 | 592 |
| cauldron | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| crystal_cluster | 0 | 1196 | 0 | 0 | 1196 | 0 | 1196 | 0 | 0 | 0 | 1196 | 600 | 596 | 0 |
| dead_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fence_section | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| flower_plant | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| grass_tuft | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hourglass | 0 | 1197 | 0 | 0 | 1197 | 1197 | 597 | 0 | 0 | 1102 | 1197 | 600 | 597 | 0 |
| hover_bike | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_car | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mech_walker | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mushroom_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| palm_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pine_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| planetary_rover | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| potion_bottle | 0 | 100 | 0 | 0 | 100 | 526 | 576 | 0 | 0 | 448 | 600 | 600 | 0 | 0 |
| rock_arch | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rock_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rocket | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| shield | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| starfighter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| throne | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| treasure_chest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tree_stump | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| weapon_rack | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wooden_cart | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **all** | 3564 | 4289 | 3564 | 0 | 6057 | 4548 | 5782 | 1160 | 0 | 5090 | 6557 | 2392 | 2977 | 1188 |

Gaps: **part_mirror, inset**.

## Checks

Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent within the weld distance) and flush (no two parts have faces in one plane facing the same way with shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:

- programs built: 6565; contact assert ok: 6565; flush assert ok: 6565; Judge floating_part failures: 0
- generation errors by type: {'GenError': 35}; from the asserts: {'flush': 35}

## Size and speed

- YAML bytes per program, banner_stand: mean 4431.9, median 4338.5, max 5214
- YAML bytes per program, bookshelf: mean 5722.4, median 5749.0, max 10088
- YAML bytes per program, catapult: mean 7147.9, median 7614.0, max 9001
- YAML bytes per program, crystal_cluster: mean 4201.0, median 4108.0, max 5593
- YAML bytes per program, hourglass: mean 3601.8, median 3565.0, max 4190
- YAML bytes per program, potion_bottle: mean 1947.2, median 1773.5, max 3360
- YAML bytes per program, all: mean 4736.7, median 4330.0
- `/home/arjun/pz-fast/medieval_b/out/parts/banner_stand` (banner_stand, 1200 rows). Generation ran at 76.6 programs/s on 4 processes (120 programs, 1.6 s; mean 49 ms per program per process).
- `/home/arjun/pz-fast/medieval_b/out/parts/bookshelf` (bookshelf, 1200 rows). Generation ran at 42.9 programs/s on 4 processes (120 programs, 2.8 s; mean 89 ms per program per process).
- `/home/arjun/pz-fast/medieval_b/out/parts/catapult` (catapult, 1200 rows). Generation ran at 29.2 programs/s on 4 processes (120 programs, 4.1 s; mean 128 ms per program per process).
- `/home/arjun/pz-fast/medieval_b/out/parts/crystal_cluster` (crystal_cluster, 1200 rows). Generation ran at 63.5 programs/s on 4 processes (120 programs, 1.9 s; mean 58 ms per program per process).
- `/home/arjun/pz-fast/medieval_b/out/parts/hourglass` (hourglass, 1200 rows). Generation ran at 80.0 programs/s on 4 processes (120 programs, 1.5 s; mean 47 ms per program per process).
- `/home/arjun/pz-fast/medieval_b/out/parts/potion_bottle` (potion_bottle, 600 rows). Generation ran at 112.7 programs/s on 4 processes (60 programs, 0.5 s; mean 31 ms per program per process).

## Contact sheets

- `sheet_banner_stand.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/49, small/hard/91, small/plain/10, small/plain/120, small/plain/165, tiny/hard/2, tiny/hard/6, tiny/hard/128, tiny/hard/157, tiny/hard/177, tiny/plain/75, tiny/plain/170, tiny/varied/6, tiny/varied/92, tiny/varied/164); YAML in `samples/`
- `sheet_bookshelf.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/10, medium/plain/121, medium/plain/166, small/hard/4, small/hard/8, small/hard/128, small/hard/156, small/hard/177, small/plain/76, small/plain/171, small/varied/8, small/varied/92, small/varied/164); YAML in `samples/`
- `sheet_catapult.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/10, medium/plain/120, medium/plain/165, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/170, small/varied/6, small/varied/90, small/varied/163); YAML in `samples/`
- `sheet_crystal_cluster.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/20, small/hard/50, small/hard/91, small/plain/10, small/plain/121, small/plain/166, tiny/hard/4, tiny/hard/8, tiny/hard/128, tiny/hard/156, tiny/hard/177, tiny/plain/76, tiny/plain/171, tiny/varied/8, tiny/varied/92, tiny/varied/164); YAML in `samples/`
- `sheet_hourglass.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/8, small/plain/119, small/plain/165, tiny/hard/4, tiny/hard/8, tiny/hard/127, tiny/hard/156, tiny/hard/177, tiny/plain/76, tiny/plain/171, tiny/varied/8, tiny/varied/91, tiny/varied/164); YAML in `samples/`
- `sheet_potion_bottle.png`: game view + front, 16 random yielded samples (budget/preset/seed: tiny/hard/9, tiny/hard/24, tiny/hard/44, tiny/hard/103, tiny/hard/158, tiny/hard/181, tiny/plain/100, tiny/plain/162, tiny/plain/173, tiny/plain/186, tiny/varied/37, tiny/varied/83, tiny/varied/97, tiny/varied/144, tiny/varied/181, tiny/varied/196); YAML in `samples/`
