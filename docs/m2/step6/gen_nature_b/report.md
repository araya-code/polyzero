# M2 step 4: procedural generator pilot

seeds 0..199 per cell across 6 parts

`polyzero/model/actions.py` sha256 `2129973f0b002d60766410c0cef615e43a0a318751aa4d27f5f7306d9cf80b57`

## Yield and codec

yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 and passes the full gates (bar: 100%); exact = IoU 1.000.

| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |
|---|---|---|---|---|---|---|---|---|---|
| branching_coral | tiny | plain | 200/200 (100.0%) | 158/158/174 | 100.0% | 200/200 | 200 | 1.0000 | - |
| branching_coral | tiny | varied | 200/200 (100.0%) | 128/208/300 | 100.0% | 200/200 | 200 | 1.0000 | - |
| branching_coral | tiny | hard | 200/200 (100.0%) | 144/231/300 | 100.0% | 200/200 | 200 | 1.0000 | - |
| branching_coral | small | plain | 200/200 (100.0%) | 596/596/672 | 100.0% | 200/200 | 200 | 1.0000 | - |
| branching_coral | small | varied | 194/200 (97.0%) | 560/1120/1832 | 100.0% | 194/194 | 194 | 1.0000 | hidden_part x6 |
| branching_coral | small | hard | 190/200 (95.0%) | 556/1216/1832 | 100.0% | 190/190 | 190 | 1.0000 | hidden_part x10 |
| cactus | tiny | plain | 200/200 (100.0%) | 336/364/496 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cactus | tiny | varied | 200/200 (100.0%) | 248/380/500 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cactus | tiny | hard | 200/200 (100.0%) | 248/382/500 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cactus | small | plain | 200/200 (100.0%) | 520/900/940 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cactus | small | varied | 200/200 (100.0%) | 500/728/1480 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cactus | small | hard | 200/200 (100.0%) | 500/742/1480 | 100.0% | 200/200 | 200 | 1.0000 | - |
| flower_plant | tiny | plain | 200/200 (100.0%) | 296/440/476 | 100.0% | 200/200 | 200 | 1.0000 | - |
| flower_plant | tiny | varied | 200/200 (100.0%) | 216/440/492 | 100.0% | 200/200 | 200 | 1.0000 | - |
| flower_plant | tiny | hard | 200/200 (100.0%) | 216/440/492 | 100.0% | 200/200 | 200 | 1.0000 | - |
| flower_plant | small | plain | 200/200 (100.0%) | 620/1480/1824 | 100.0% | 200/200 | 200 | 1.0000 | - |
| flower_plant | small | varied | 200/200 (100.0%) | 524/1576/2000 | 100.0% | 200/200 | 200 | 1.0000 | - |
| flower_plant | small | hard | 200/200 (100.0%) | 504/1556/2000 | 100.0% | 200/200 | 200 | 1.0000 | - |
| grass_tuft | tiny | plain | 200/200 (100.0%) | 170/170/170 | 100.0% | 200/200 | 200 | 1.0000 | - |
| grass_tuft | tiny | varied | 200/200 (100.0%) | 128/200/284 | 100.0% | 200/200 | 200 | 1.0000 | - |
| grass_tuft | tiny | hard | 200/200 (100.0%) | 158/212/290 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mushroom_cluster | tiny | plain | 200/200 (100.0%) | 108/268/480 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mushroom_cluster | tiny | varied | 200/200 (100.0%) | 100/268/490 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mushroom_cluster | tiny | hard | 200/200 (100.0%) | 100/270/490 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mushroom_cluster | small | plain | 200/200 (100.0%) | 508/800/1432 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mushroom_cluster | small | varied | 200/200 (100.0%) | 500/832/1992 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mushroom_cluster | small | hard | 200/200 (100.0%) | 500/831/1992 | 100.0% | 200/200 | 200 | 1.0000 | - |
| tree_stump | tiny | plain | 200/200 (100.0%) | 236/256/256 | 100.0% | 200/200 | 200 | 1.0000 | - |
| tree_stump | tiny | varied | 200/200 (100.0%) | 144/284/496 | 100.0% | 200/200 | 200 | 1.0000 | - |
| tree_stump | tiny | hard | 200/200 (100.0%) | 144/284/496 | 100.0% | 200/200 | 200 | 1.0000 | - |
| tree_stump | small | plain | 200/200 (100.0%) | 580/660/660 | 100.0% | 200/200 | 200 | 1.0000 | - |
| tree_stump | small | varied | 200/200 (100.0%) | 500/664/1220 | 100.0% | 200/200 | 200 | 1.0000 | - |
| tree_stump | small | hard | 200/200 (100.0%) | 500/664/1220 | 100.0% | 200/200 | 200 | 1.0000 | - |

Every cell >= 90%: **PASS**. Codec 100%: **PASS**.

## Hard preset feature shares

| tag | pool | n | share | bar | ok | per kind |
|---|---|---|---|---|---|---|
| tilted | branching_coral, flower_plant, grass_tuft, mushroom_cluster, tree_stump | 1790 | 94.7% | 24.0% | yes | branching_coral 1.00, flower_plant 1.00, grass_tuft 1.00, mushroom_cluster 0.77, tree_stump 1.00 |
| open_frame | branching_coral | 390 | 87.2% | 29.0% | yes | branching_coral 0.87 |
| small_colour | branching_coral, cactus, flower_plant, grass_tuft, mushroom_cluster, tree_stump | 2190 | 55.3% | 29.0% | yes | branching_coral 0.63, cactus 0.49, flower_plant 0.19, grass_tuft 0.86, mushroom_cluster 0.51, tree_stump 0.80 |
| thin | branching_coral, flower_plant, grass_tuft | 990 | 75.1% | 27.0% | yes | branching_coral 0.40, flower_plant 0.97, grass_tuft 1.00 |
| axisym | cactus, flower_plant, grass_tuft, mushroom_cluster, tree_stump | 1800 | 27.8% | 13.0% | yes | cactus 0.44, flower_plant 0.22, grass_tuft 0.34, mushroom_cluster 0.28, tree_stump 0.14 |

## Coverage (yielded programs with the feature)

| kind | linear_array | radial_array | mirror_op | part_mirror | pre_xform | taper | loopcut | extrude | inset | bevel | depth_2 | budget_tiny | budget_small | budget_medium |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| branching_coral | 0 | 0 | 0 | 0 | 0 | 1184 | 584 | 0 | 0 | 1180 | 1184 | 600 | 584 | 0 |
| broadleaf_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bush | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cactus | 0 | 1158 | 0 | 366 | 1158 | 1151 | 818 | 890 | 0 | 734 | 1066 | 600 | 600 | 0 |
| candelabra | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cargo_freighter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cauldron | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dead_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fence_section | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| flower_plant | 74 | 1200 | 892 | 0 | 1200 | 1200 | 798 | 0 | 0 | 0 | 1200 | 600 | 600 | 0 |
| grass_tuft | 0 | 600 | 0 | 0 | 600 | 0 | 0 | 0 | 0 | 0 | 308 | 600 | 0 | 0 |
| hover_bike | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_car | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mech_walker | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mushroom_cluster | 0 | 155 | 0 | 0 | 155 | 1200 | 1188 | 0 | 0 | 172 | 1200 | 600 | 600 | 0 |
| palm_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pine_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| planetary_rover | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rock_arch | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rock_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rocket | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| shield | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| starfighter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| throne | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| treasure_chest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tree_stump | 0 | 1200 | 0 | 0 | 1200 | 1200 | 716 | 1200 | 1200 | 809 | 808 | 600 | 600 | 0 |
| weapon_rack | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wooden_cart | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **all** | 74 | 4313 | 892 | 366 | 4313 | 5935 | 4104 | 2090 | 1200 | 2895 | 5766 | 3600 | 2984 | 0 |

Gaps: **budget_medium**.

## Checks

Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent within the weld distance) and flush (no two parts have faces in one plane facing the same way with shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:

- programs built: 6600; contact assert ok: 6600; flush assert ok: 6600; Judge floating_part failures: 0
- generation errors by type: none; from the asserts: none

## Size and speed

- YAML bytes per program, branching_coral: mean 4655.3, median 3666.0, max 10143
- YAML bytes per program, cactus: mean 2699.5, median 2481.0, max 6855
- YAML bytes per program, flower_plant: mean 4248.3, median 4063.5, max 9380
- YAML bytes per program, grass_tuft: mean 1686.7, median 1447.0, max 2706
- YAML bytes per program, mushroom_cluster: mean 2594.8, median 2451.5, max 7453
- YAML bytes per program, tree_stump: mean 1882.0, median 1821.0, max 2798
- YAML bytes per program, all: mean 3073.1, median 2497.0
- `/home/arjun/gen-writer-nature-b/out/keep/parts/tree_stump` (tree_stump, 1200 rows). Generation ran at 24.7 programs/s on 4 processes (120 programs, 4.9 s; mean 142 ms per program per process).
- `/home/arjun/gen-writer-nature-b/out/keep/parts/mushroom_cluster` (mushroom_cluster, 1200 rows). Generation ran at 74.9 programs/s on 4 processes (120 programs, 1.6 s; mean 48 ms per program per process).
- `/home/arjun/pz-fast/nature_b/out/parts/cactus` (cactus, 1200 rows). Generation ran at 74.8 programs/s on 4 processes (120 programs, 1.6 s; mean 50 ms per program per process).
- `/home/arjun/pz-fast/nature_b/out/parts/flower_plant` (flower_plant, 1200 rows). Generation ran at 33.8 programs/s on 4 processes (120 programs, 3.6 s; mean 113 ms per program per process).
- `/home/arjun/pz-fast/nature_b/out/parts/grass_tuft` (grass_tuft, 600 rows). Generation ran at 242.9 programs/s on 4 processes (60 programs, 0.2 s; mean 14 ms per program per process).
- `/home/arjun/pz-fast/nature_b/out/parts/branching_coral` (branching_coral, 1200 rows). Generation ran at 52.3 programs/s on 4 processes (120 programs, 2.3 s; mean 66 ms per program per process).

## Contact sheets

- `sheet_branching_coral.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/20, small/hard/49, small/hard/92, small/plain/16, small/plain/126, small/plain/171, tiny/hard/10, tiny/hard/14, tiny/hard/133, tiny/hard/161, tiny/hard/181, tiny/plain/79, tiny/plain/174, tiny/varied/10, tiny/varied/93, tiny/varied/164); YAML in `samples/`
- `sheet_cactus.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
- `sheet_flower_plant.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
- `sheet_grass_tuft.png`: game view + front, 16 random yielded samples (budget/preset/seed: tiny/hard/9, tiny/hard/24, tiny/hard/44, tiny/hard/103, tiny/hard/158, tiny/hard/181, tiny/plain/100, tiny/plain/162, tiny/plain/173, tiny/plain/186, tiny/varied/37, tiny/varied/83, tiny/varied/97, tiny/varied/144, tiny/varied/181, tiny/varied/196); YAML in `samples/`
- `sheet_mushroom_cluster.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
- `sheet_tree_stump.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
