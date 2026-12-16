# M2 step 4: procedural generator pilot

seeds 0..199 per cell; workers 4 (1 thread each); PYTHONHASHSEED=0; wall 12664 s

`polyzero/model/actions.py` sha256 `87fe717f147863c4494c15f3bbe41e1b994b07ba5998fddbd3f76db92c4adeff`

## Yield and codec

yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 and passes the full gates (bar: 100%); exact = IoU 1.000.

| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |
|---|---|---|---|---|---|---|---|---|---|
| broadleaf_tree | small | plain | 200/200 (100.0%) | 1052/1132/1164 | 100.0% | 200/200 | 200 | 1.0000 | - |
| broadleaf_tree | small | varied | 197/200 (98.5%) | 620/1180/1772 | 100.0% | 197/197 | 197 | 1.0000 | hidden_part x3 |
| broadleaf_tree | small | hard | 197/200 (98.5%) | 620/1292/1836 | 100.0% | 197/197 | 197 | 1.0000 | hidden_part x3 |
| broadleaf_tree | medium | plain | 200/200 (100.0%) | 2140/2240/2300 | 100.0% | 200/200 | 200 | 1.0000 | - |
| broadleaf_tree | medium | varied | 193/200 (96.5%) | 1556/2584/3800 | 91.0% | 193/193 | 193 | 1.0000 | hidden_part x7 |
| broadleaf_tree | medium | hard | 192/200 (96.0%) | 1588/2720/3880 | 93.5% | 192/192 | 192 | 1.0000 | hidden_part x8 |
| palm_tree | small | plain | 200/200 (100.0%) | 1028/1094/1160 | 100.0% | 200/200 | 200 | 1.0000 | - |
| palm_tree | small | varied | 200/200 (100.0%) | 722/1042/1346 | 100.0% | 200/200 | 200 | 1.0000 | - |
| palm_tree | small | hard | 200/200 (100.0%) | 728/1121/1358 | 100.0% | 200/200 | 200 | 1.0000 | - |
| palm_tree | medium | plain | 200/200 (100.0%) | 2364/2534/2704 | 100.0% | 200/200 | 200 | 1.0000 | - |
| palm_tree | medium | varied | 200/200 (100.0%) | 2000/2462/3378 | 100.0% | 200/200 | 200 | 1.0000 | - |
| palm_tree | medium | hard | 200/200 (100.0%) | 2000/2653/3390 | 100.0% | 200/200 | 200 | 1.0000 | - |
| dead_tree | tiny | plain | 200/200 (100.0%) | 112/128/194 | 100.0% | 200/200 | 200 | 1.0000 | - |
| dead_tree | tiny | varied | 200/200 (100.0%) | 104/128/236 | 100.0% | 200/200 | 200 | 1.0000 | - |
| dead_tree | tiny | hard | 200/200 (100.0%) | 104/156/236 | 100.0% | 200/200 | 200 | 1.0000 | - |
| dead_tree | small | plain | 200/200 (100.0%) | 544/580/712 | 100.0% | 200/200 | 200 | 1.0000 | - |
| dead_tree | small | varied | 200/200 (100.0%) | 504/580/772 | 100.0% | 200/200 | 200 | 1.0000 | - |
| dead_tree | small | hard | 200/200 (100.0%) | 504/588/772 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rock_cluster | tiny | plain | 200/200 (100.0%) | 240/320/480 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rock_cluster | tiny | varied | 200/200 (100.0%) | 112/340/496 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rock_cluster | tiny | hard | 200/200 (100.0%) | 112/360/500 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rock_cluster | small | plain | 200/200 (100.0%) | 560/800/960 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rock_cluster | small | varied | 200/200 (100.0%) | 380/778/1524 | 92.0% | 200/200 | 200 | 1.0000 | - |
| rock_cluster | small | hard | 200/200 (100.0%) | 380/776/1524 | 94.0% | 200/200 | 200 | 1.0000 | - |
| rock_arch | small | plain | 200/200 (100.0%) | 500/768/880 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rock_arch | small | varied | 200/200 (100.0%) | 500/634/1028 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rock_arch | small | hard | 200/200 (100.0%) | 500/628/1028 | 100.0% | 200/200 | 200 | 1.0000 | - |
| rock_arch | medium | plain | 200/200 (100.0%) | 1148/1660/2080 | 11.0% | 200/200 | 200 | 1.0000 | - |
| rock_arch | medium | varied | 200/200 (100.0%) | 1328/2076/3372 | 66.5% | 200/200 | 200 | 1.0000 | - |
| rock_arch | medium | hard | 200/200 (100.0%) | 1316/2090/3560 | 68.5% | 200/200 | 200 | 1.0000 | - |
| bush | tiny | plain | 200/200 (100.0%) | 304/340/376 | 100.0% | 200/200 | 200 | 1.0000 | - |
| bush | tiny | varied | 200/200 (100.0%) | 236/376/496 | 100.0% | 200/200 | 200 | 1.0000 | - |
| bush | tiny | hard | 199/200 (99.5%) | 236/404/500 | 100.0% | 199/199 | 199 | 1.0000 | hidden_part x1 |
| bush | small | plain | 200/200 (100.0%) | 720/800/880 | 100.0% | 200/200 | 200 | 1.0000 | - |
| bush | small | varied | 200/200 (100.0%) | 620/900/1380 | 100.0% | 200/200 | 200 | 1.0000 | - |
| bush | small | hard | 200/200 (100.0%) | 620/980/1496 | 100.0% | 200/200 | 200 | 1.0000 | - |

Every cell >= 90%: **PASS**. Codec 100%: **PASS**.

## Hard preset feature shares

| tag | pool | n | share | bar | ok | per kind |
|---|---|---|---|---|---|---|
| tilted | treasure_chest, rocket, broadleaf_tree, palm_tree, dead_tree, rock_cluster, rock_arch | 1989 | 100.0% | 24.0% | yes | treasure_chest 0.00, rocket 0.00, broadleaf_tree 1.00, palm_tree 1.00, dead_tree 1.00, rock_cluster 1.00, rock_arch 1.00 |
| open_frame | fence_section, dead_tree, rock_arch | 800 | 67.5% | 29.0% | yes | fence_section 0.00, dead_tree 0.85, rock_arch 0.49 |
| small_colour | treasure_chest, fence_section, pine_tree, rocket, broadleaf_tree, palm_tree, dead_tree, rock_cluster, rock_arch, bush | 2388 | 82.5% | 29.0% | yes | treasure_chest 0.00, fence_section 0.00, pine_tree 0.00, rocket 0.00, broadleaf_tree 0.99, palm_tree 0.95, dead_tree 0.89, rock_cluster 0.64, rock_arch 0.56, bush 0.92 |
| thin | fence_section, rocket, palm_tree, dead_tree | 800 | 88.1% | 27.0% | yes | fence_section 0.00, rocket 0.00, palm_tree 0.77, dead_tree 1.00 |
| axisym | pine_tree, rocket | 0 | 0.0% | 13.0% | NO | pine_tree 0.00, rocket 0.00 |

## Coverage (yielded programs with the feature)

| kind | linear_array | radial_array | mirror_op | part_mirror | pre_xform | taper | loopcut | extrude | inset | bevel | depth_2 | budget_tiny | budget_small | budget_medium |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| treasure_chest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fence_section | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pine_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rocket | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| broadleaf_tree | 0 | 0 | 0 | 0 | 0 | 1179 | 1179 | 0 | 0 | 0 | 1179 | 0 | 594 | 585 |
| palm_tree | 0 | 1200 | 0 | 0 | 1200 | 1200 | 1200 | 0 | 0 | 0 | 1200 | 0 | 600 | 600 |
| dead_tree | 0 | 0 | 0 | 0 | 0 | 1200 | 1200 | 364 | 0 | 0 | 1132 | 600 | 600 | 0 |
| rock_cluster | 0 | 0 | 0 | 0 | 0 | 509 | 82 | 0 | 0 | 703 | 848 | 600 | 600 | 0 |
| rock_arch | 0 | 0 | 0 | 0 | 0 | 1200 | 1200 | 0 | 0 | 1200 | 1200 | 0 | 600 | 600 |
| bush | 0 | 831 | 0 | 0 | 831 | 0 | 0 | 0 | 0 | 0 | 577 | 599 | 600 | 0 |
| **all** | 0 | 2031 | 0 | 0 | 2031 | 5288 | 4861 | 364 | 0 | 1903 | 6136 | 1799 | 3594 | 1785 |

Gaps: **linear_array, mirror_op, part_mirror, inset**.

## Checks

Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent within the weld distance) and flush (no two parts have faces in one plane facing the same way with shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:

- programs built: 7200; contact assert ok: 7200; flush assert ok: 7200; Judge floating_part failures: 0
- generation errors by type: none; from the asserts: none

## Size and speed

- YAML bytes per program, broadleaf_tree: mean 3996.7, median 3864.0, max 6579
- YAML bytes per program, palm_tree: mean 6412.5, median 6289.5, max 8750
- YAML bytes per program, dead_tree: mean 2847.1, median 2761.5, max 5579
- YAML bytes per program, rock_cluster: mean 1871.9, median 1711.5, max 3246
- YAML bytes per program, rock_arch: mean 4353.9, median 4159.5, max 7318
- YAML bytes per program, bush: mean 1907.1, median 1310.0, max 5239
- YAML bytes per program, all: mean 3563.8, median 3390.5
- generation: 12.9 programs/s on 4 processes (720 programs, 55.7 s; mean 274 ms per program per process)

## Contact sheets

- `sheet_broadleaf_tree.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/49, medium/hard/91, medium/plain/13, medium/plain/122, medium/plain/167, small/hard/7, small/hard/10, small/hard/132, small/hard/160, small/hard/180, small/plain/78, small/plain/171, small/varied/8, small/varied/93, small/varied/164); YAML in `samples/`
- `sheet_palm_tree.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_dead_tree.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
- `sheet_rock_cluster.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
- `sheet_rock_arch.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_bush.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/8, small/plain/120, small/plain/165, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/154, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/8, tiny/varied/91, tiny/varied/163); YAML in `samples/`
