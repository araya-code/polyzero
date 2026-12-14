# M2 step 4: procedural generator pilot

seeds 0..199 per cell; workers 4 (1 thread each); PYTHONHASHSEED=0; wall 1926 s

`polyzero/model/actions.py` sha256 `75e2d3c47909e10b6a11c46a044ac071045cd10c0d24d8b47a85f8b5a0c2d9a7`

## Yield and codec

yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 and passes the full gates (bar: 100%); exact = IoU 1.000.

| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |
|---|---|---|---|---|---|---|---|---|---|
| treasure_chest | tiny | plain | 200/200 (100.0%) | 288/352/352 | 100.0% | 200/200 | 200 | 1.0000 | - |
| treasure_chest | tiny | varied | 200/200 (100.0%) | 148/312/480 | 100.0% | 200/200 | 200 | 1.0000 | - |
| treasure_chest | tiny | hard | 200/200 (100.0%) | 168/340/492 | 100.0% | 200/200 | 200 | 1.0000 | - |
| treasure_chest | small | plain | 200/200 (100.0%) | 560/856/920 | 100.0% | 200/200 | 200 | 1.0000 | - |
| treasure_chest | small | varied | 200/200 (100.0%) | 500/912/1384 | 100.0% | 200/200 | 200 | 1.0000 | - |
| treasure_chest | small | hard | 200/200 (100.0%) | 520/948/1432 | 100.0% | 200/200 | 200 | 1.0000 | - |
| fence_section | tiny | plain | 200/200 (100.0%) | 102/318/368 | 100.0% | 200/200 | 200 | 1.0000 | - |
| fence_section | tiny | varied | 200/200 (100.0%) | 102/260/496 | 100.0% | 200/200 | 200 | 1.0000 | - |
| fence_section | tiny | hard | 200/200 (100.0%) | 102/260/496 | 100.0% | 200/200 | 200 | 1.0000 | - |
| fence_section | small | plain | 200/200 (100.0%) | 518/714/962 | 100.0% | 200/200 | 200 | 1.0000 | - |
| fence_section | small | varied | 200/200 (100.0%) | 500/636/1288 | 100.0% | 200/200 | 200 | 1.0000 | - |
| fence_section | small | hard | 200/200 (100.0%) | 504/650/1324 | 100.0% | 200/200 | 200 | 1.0000 | - |
| pine_tree | tiny | plain | 200/200 (100.0%) | 278/278/278 | 100.0% | 200/200 | 200 | 1.0000 | - |
| pine_tree | tiny | varied | 200/200 (100.0%) | 102/200/362 | 100.0% | 200/200 | 200 | 1.0000 | - |
| pine_tree | tiny | hard | 200/200 (100.0%) | 190/230/314 | 100.0% | 200/200 | 200 | 1.0000 | - |
| pine_tree | small | plain | 200/200 (100.0%) | 590/590/590 | 100.0% | 200/200 | 200 | 1.0000 | - |
| pine_tree | small | varied | 200/200 (100.0%) | 504/610/1592 | 100.0% | 200/200 | 200 | 1.0000 | - |
| pine_tree | small | hard | 200/200 (100.0%) | 734/1206/1686 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rocket | tiny | plain | 200/200 (100.0%) | 282/282/282 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rocket | tiny | varied | 197/200 (98.5%) | 178/290/434 | 100.0% | 197/197 | 197 | 1.0000 | hidden_part x3 |
| rocket | tiny | hard | 197/200 (98.5%) | 198/302/410 | 100.0% | 197/197 | 197 | 1.0000 | hidden_part x3 |
| rocket | small | plain | 200/200 (100.0%) | 682/682/682 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rocket | small | varied | 200/200 (100.0%) | 506/778/1218 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rocket | small | hard | 200/200 (100.0%) | 506/806/1150 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rocket | medium | plain | 200/200 (100.0%) | 2170/2170/2170 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rocket | medium | varied | 200/200 (100.0%) | 2002/2154/2526 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rocket | medium | hard | 200/200 (100.0%) | 2002/2162/2410 | 100.0% | 200/200 | 200 | 1.0000 | - |

Every cell >= 90%: **PASS**. Codec 100%: **PASS**.

## Hard preset feature shares

| tag | pool | n | share | bar | ok | per kind |
|---|---|---|---|---|---|---|
| tilted | treasure_chest, rocket | 997 | 100.0% | 24.0% | yes | treasure_chest 1.00, rocket 1.00 |
| open_frame | fence_section | 400 | 100.0% | 29.0% | yes | fence_section 1.00 |
| small_colour | treasure_chest, fence_section, pine_tree, rocket | 1797 | 85.1% | 29.0% | yes | treasure_chest 1.00, fence_section 0.33, pine_tree 1.00, rocket 1.00 |
| thin | fence_section, rocket | 997 | 99.2% | 27.0% | yes | fence_section 0.98, rocket 1.00 |
| axisym | pine_tree, rocket | 997 | 54.9% | 13.0% | yes | pine_tree 1.00, rocket 0.25 |

## Coverage (yielded programs with the feature)

| kind | linear_array | radial_array | mirror_op | part_mirror | pre_xform | taper | loopcut | extrude | inset | bevel | depth_2 | budget_tiny | budget_small | budget_medium |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| treasure_chest | 1200 | 0 | 1200 | 0 | 1200 | 0 | 600 | 1191 | 945 | 909 | 1180 | 600 | 600 | 0 |
| fence_section | 1200 | 0 | 0 | 0 | 1200 | 0 | 602 | 0 | 0 | 1178 | 562 | 600 | 600 | 0 |
| pine_tree | 0 | 520 | 0 | 0 | 520 | 1200 | 901 | 855 | 0 | 0 | 1200 | 600 | 600 | 0 |
| rocket | 1199 | 1794 | 0 | 303 | 1794 | 1794 | 1794 | 1794 | 1132 | 0 | 1743 | 594 | 600 | 600 |
| **all** | 3599 | 2314 | 1200 | 303 | 4714 | 2994 | 3897 | 3840 | 2077 | 2087 | 4685 | 2394 | 2400 | 600 |

Gaps: **none**.

## Checks

Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent within the weld distance) and flush (no two parts have faces in one plane facing the same way with shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:

- programs built: 5400; contact assert ok: 5400; flush assert ok: 5400; Judge floating_part failures: 0
- generation errors by type: none; from the asserts: none

## Size and speed

- YAML bytes per program, treasure_chest: mean 2825.2, median 2754.0, max 4256
- YAML bytes per program, fence_section: mean 1914.1, median 1854.0, max 2657
- YAML bytes per program, pine_tree: mean 2146.7, median 1910.0, max 4198
- YAML bytes per program, rocket: mean 3747.2, median 3098.5, max 6722
- YAML bytes per program, all: mean 2778.2, median 2576.0
- generation: 16.0 programs/s on 4 processes (540 programs, 33.8 s; mean 241 ms per program per process)

## Contact sheets

- `sheet_treasure_chest.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
- `sheet_fence_section.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
- `sheet_pine_tree.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
- `sheet_rocket.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/29, medium/hard/73, medium/hard/134, medium/plain/113, medium/varied/80, medium/varied/148, small/plain/101, small/plain/110, small/varied/87, small/varied/133, small/varied/161, tiny/hard/109, tiny/plain/57, tiny/plain/116, tiny/varied/36, tiny/varied/144); YAML in `samples/`
