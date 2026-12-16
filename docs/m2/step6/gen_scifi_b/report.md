# M2 step 4: procedural generator pilot

seeds 0..199 per cell across 6 parts

`polyzero/model/actions.py` sha256 `2129973f0b002d60766410c0cef615e43a0a318751aa4d27f5f7306d9cf80b57`

## Yield and codec

yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 and passes the full gates (bar: 100%); exact = IoU 1.000.

| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |
|---|---|---|---|---|---|---|---|---|---|
| defense_turret | small | plain | 200/200 (100.0%) | 700/700/700 | 100.0% | 200/200 | 200 | 1.0000 | - |
| defense_turret | small | varied | 193/200 (96.5%) | 560/744/828 | 100.0% | 193/193 | 193 | 1.0000 | hidden_part x1, GenError: flush faces: yoke / vents share 1.02e-03 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 1.53e-03 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 7.26e-04 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 2.45e-04 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 8.84e-05 m2 of one plane (1 x1 |
| defense_turret | small | hard | 197/200 (98.5%) | 504/724/828 | 100.0% | 197/197 | 197 | 1.0000 | GenError: flush faces: yoke / vents share 1.53e-03 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 7.26e-04 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 9.56e-04 m2 of one plane (1 x1 |
| defense_turret | medium | plain | 200/200 (100.0%) | 2004/2180/2180 | 100.0% | 200/200 | 200 | 1.0000 | - |
| defense_turret | medium | varied | 193/200 (96.5%) | 2004/2116/2380 | 100.0% | 193/193 | 193 | 1.0000 | hidden_part x1, GenError: flush faces: yoke / vents share 1.02e-03 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 1.53e-03 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 7.26e-04 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 2.45e-04 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 8.84e-05 m2 of one plane (1 x1 |
| defense_turret | medium | hard | 193/200 (96.5%) | 2004/2132/2532 | 100.0% | 193/193 | 193 | 1.0000 | hidden_part x1, GenError: flush faces: yoke / vents share 1.02e-03 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 1.53e-03 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 7.26e-04 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 1.49e-03 m2 of one plane (1 x1, GenError: flush faces: yoke / vents share 7.20e-04 m2 of one plane (1 x1 |
| hover_tank | small | plain | 200/200 (100.0%) | 756/756/756 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_tank | small | varied | 200/200 (100.0%) | 728/796/844 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_tank | small | hard | 200/200 (100.0%) | 676/796/844 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_tank | medium | plain | 200/200 (100.0%) | 2016/2080/2208 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_tank | medium | varied | 200/200 (100.0%) | 2000/2192/2492 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_tank | medium | hard | 200/200 (100.0%) | 2000/2168/2428 | 100.0% | 200/200 | 200 | 1.0000 | - |
| lunar_lander | small | plain | 200/200 (100.0%) | 754/754/754 | 100.0% | 200/200 | 200 | 1.0000 | - |
| lunar_lander | small | varied | 199/200 (99.5%) | 686/754/754 | 100.0% | 199/199 | 199 | 1.0000 | hidden_part x1 |
| lunar_lander | small | hard | 199/200 (99.5%) | 686/754/754 | 100.0% | 199/199 | 199 | 1.0000 | hidden_part x1 |
| lunar_lander | medium | plain | 200/200 (100.0%) | 2074/2074/2138 | 100.0% | 200/200 | 200 | 1.0000 | - |
| lunar_lander | medium | varied | 200/200 (100.0%) | 1990/2068/2214 | 98.5% | 200/200 | 200 | 1.0000 | - |
| lunar_lander | medium | hard | 200/200 (100.0%) | 1990/2074/2190 | 99.5% | 200/200 | 200 | 1.0000 | - |
| quad_drone | tiny | plain | 200/200 (100.0%) | 484/484/492 | 100.0% | 200/200 | 200 | 1.0000 | - |
| quad_drone | tiny | varied | 198/200 (99.0%) | 340/440/492 | 100.0% | 198/198 | 198 | 1.0000 | GenError: flush faces: guards / blades share 2.23e-03 m2 of one plane x1, GenError: flush faces: guards / blades share 1.20e-02 m2 of one plane x1 |
| quad_drone | tiny | hard | 200/200 (100.0%) | 380/484/484 | 100.0% | 200/200 | 200 | 1.0000 | - |
| quad_drone | small | plain | 200/200 (100.0%) | 940/940/948 | 100.0% | 200/200 | 200 | 1.0000 | - |
| quad_drone | small | varied | 196/200 (98.0%) | 620/1446/1916 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: guards / blades share 4.12e-04 m2 of one plane x1, GenError: flush faces: guards / blades share 1.92e-03 m2 of one plane x1, GenError: flush faces: guards / blades share 6.92e-04 m2 of one plane x1, GenError: flush faces: guards / blades share 1.20e-02 m2 of one plane x1 |
| quad_drone | small | hard | 200/200 (100.0%) | 1036/1748/1952 | 100.0% | 200/200 | 200 | 1.0000 | - |
| satellite | small | plain | 200/200 (100.0%) | 722/722/722 | 100.0% | 200/200 | 200 | 1.0000 | - |
| satellite | small | varied | 200/200 (100.0%) | 698/762/906 | 100.0% | 200/200 | 200 | 1.0000 | - |
| satellite | small | hard | 200/200 (100.0%) | 698/754/906 | 100.0% | 200/200 | 200 | 1.0000 | - |
| satellite | medium | plain | 200/200 (100.0%) | 2146/2146/2338 | 100.0% | 200/200 | 200 | 1.0000 | - |
| satellite | medium | varied | 200/200 (100.0%) | 2018/2334/2762 | 100.0% | 200/200 | 200 | 1.0000 | - |
| satellite | medium | hard | 200/200 (100.0%) | 2018/2326/2762 | 100.0% | 200/200 | 200 | 1.0000 | - |
| utility_robot | small | plain | 200/200 (100.0%) | 876/876/876 | 100.0% | 200/200 | 200 | 1.0000 | - |
| utility_robot | small | varied | 196/200 (98.0%) | 640/844/988 | 100.0% | 196/196 | 196 | 1.0000 | hidden_part x2, GenError: flush faces: cargo_bed / cargo_rails share 2.73e-02 m2 of o x1, GenError: flush faces: cargo_bed / cargo_rails share 3.52e-02 m2 of o x1 |
| utility_robot | small | hard | 196/200 (98.0%) | 640/844/988 | 100.0% | 196/196 | 196 | 1.0000 | hidden_part x3, GenError: flush faces: cargo_bed / cargo_rails share 7.58e-03 m2 of o x1 |
| utility_robot | medium | plain | 200/200 (100.0%) | 2468/2468/2516 | 100.0% | 200/200 | 200 | 1.0000 | - |
| utility_robot | medium | varied | 195/200 (97.5%) | 2000/2472/2708 | 100.0% | 195/195 | 195 | 1.0000 | hidden_part x3, GenError: flush faces: cargo_bed / cargo_rails share 3.64e-02 m2 of o x1, GenError: flush faces: cargo_bed / cargo_rails share 4.69e-02 m2 of o x1 |
| utility_robot | medium | hard | 197/200 (98.5%) | 2000/2472/2708 | 100.0% | 197/197 | 197 | 1.0000 | hidden_part x2, GenError: flush faces: cargo_bed / cargo_rails share 1.01e-02 m2 of o x1 |

Every cell >= 90%: **PASS**. Codec 100%: **PASS**.

## Hard preset feature shares

| tag | pool | n | share | bar | ok | per kind |
|---|---|---|---|---|---|---|
| tilted | defense_turret, hover_tank, lunar_lander, satellite, utility_robot | 1982 | 100.0% | 24.0% | yes | defense_turret 1.00, hover_tank 1.00, lunar_lander 1.00, satellite 1.00, utility_robot 1.00 |
| open_frame | lunar_lander, quad_drone, satellite | 1199 | 95.7% | 29.0% | yes | lunar_lander 0.87, quad_drone 1.00, satellite 1.00 |
| small_colour | defense_turret, hover_tank, lunar_lander, quad_drone, satellite, utility_robot | 2382 | 93.4% | 29.0% | yes | defense_turret 0.83, hover_tank 0.90, lunar_lander 1.00, quad_drone 0.88, satellite 1.00, utility_robot 1.00 |
| thin | lunar_lander, quad_drone, satellite, utility_robot | 1592 | 99.7% | 27.0% | yes | lunar_lander 1.00, quad_drone 1.00, satellite 1.00, utility_robot 0.99 |
| axisym | defense_turret, lunar_lander, quad_drone | 1189 | 14.9% | 13.0% | yes | defense_turret 0.00, lunar_lander 0.00, quad_drone 0.44 |

## Coverage (yielded programs with the feature)

| kind | linear_array | radial_array | mirror_op | part_mirror | pre_xform | taper | loopcut | extrude | inset | bevel | depth_2 | budget_tiny | budget_small | budget_medium |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| banner_stand | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bookshelf | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| branching_coral | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| broadleaf_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bush | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cactus | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| candelabra | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cargo_freighter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| catapult | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cauldron | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| crystal_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dead_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| defense_turret | 1104 | 1176 | 1176 | 0 | 1176 | 1176 | 588 | 588 | 1108 | 588 | 1176 | 0 | 590 | 586 |
| fence_section | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| flower_plant | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| grass_tuft | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hourglass | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_bike | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_car | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_tank | 1200 | 0 | 1200 | 0 | 1200 | 1200 | 600 | 600 | 0 | 600 | 1200 | 0 | 600 | 600 |
| lunar_lander | 0 | 1198 | 1198 | 0 | 1198 | 1198 | 600 | 600 | 0 | 600 | 1198 | 0 | 598 | 600 |
| mech_walker | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mushroom_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| palm_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pine_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| planetary_rover | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| potion_bottle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| quad_drone | 0 | 1194 | 1194 | 0 | 1194 | 1194 | 596 | 0 | 0 | 806 | 1194 | 598 | 596 | 0 |
| rock_arch | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rock_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rocket | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| satellite | 1200 | 1200 | 1200 | 804 | 1200 | 1200 | 600 | 600 | 0 | 600 | 1200 | 0 | 600 | 600 |
| shield | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| starfighter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| throne | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| treasure_chest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tree_stump | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| utility_robot | 1184 | 0 | 1184 | 870 | 1184 | 0 | 592 | 0 | 0 | 592 | 1184 | 0 | 592 | 592 |
| weapon_rack | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wooden_cart | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **all** | 4688 | 4768 | 7152 | 1674 | 7152 | 5968 | 3576 | 2388 | 1108 | 3786 | 7152 | 598 | 3576 | 2978 |

Gaps: **none**.

## Checks

Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent within the weld distance) and flush (no two parts have faces in one plane facing the same way with shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:

- programs built: 7167; contact assert ok: 7167; flush assert ok: 7167; Judge floating_part failures: 0
- generation errors by type: {'GenError': 33}; from the asserts: {'flush': 33}

## Size and speed

- YAML bytes per program, defense_turret: mean 6080.6, median 6137.0, max 6861
- YAML bytes per program, hover_tank: mean 6968.4, median 6760.0, max 7352
- YAML bytes per program, lunar_lander: mean 6128.7, median 6300.0, max 6414
- YAML bytes per program, quad_drone: mean 4537.5, median 4601.0, max 4976
- YAML bytes per program, satellite: mean 6234.9, median 6267.5, max 6562
- YAML bytes per program, utility_robot: mean 6175.2, median 6176.0, max 6650
- YAML bytes per program, all: mean 6021.6, median 6207.0
- `/home/arjun/pz-fast/scifi_b/out/parts/quad_drone` (quad_drone, 1200 rows). Generation ran at 50.6 programs/s on 4 processes (120 programs, 2.4 s; mean 72 ms per program per process).
- `/home/arjun/pz-fast/scifi_b/out/parts/defense_turret` (defense_turret, 1200 rows). Generation ran at 35.2 programs/s on 4 processes (120 programs, 3.4 s; mean 99 ms per program per process).
- `/home/arjun/pz-fast/scifi_b/out/parts/satellite` (satellite, 1200 rows). Generation ran at 41.5 programs/s on 4 processes (120 programs, 2.9 s; mean 90 ms per program per process).
- `/home/arjun/pz-fast/scifi_b/out/parts/hover_tank` (hover_tank, 1200 rows). Generation ran at 46.1 programs/s on 4 processes (120 programs, 2.6 s; mean 81 ms per program per process).
- `/home/arjun/pz-fast/scifi_b/out/parts/utility_robot` (utility_robot, 1200 rows). Generation ran at 48.0 programs/s on 4 processes (120 programs, 2.5 s; mean 78 ms per program per process).
- `/home/arjun/pz-fast/scifi_b/out/parts/lunar_lander` (lunar_lander, 1200 rows). Generation ran at 34.5 programs/s on 4 processes (120 programs, 3.5 s; mean 107 ms per program per process).

## Contact sheets

- `sheet_defense_turret.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/11, medium/plain/121, medium/plain/165, small/hard/4, small/hard/8, small/hard/127, small/hard/156, small/hard/176, small/plain/74, small/plain/168, small/varied/4, small/varied/88, small/varied/162); YAML in `samples/`
- `sheet_hover_tank.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_lunar_lander.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/8, medium/plain/119, medium/plain/165, small/hard/1, small/hard/5, small/hard/126, small/hard/155, small/hard/175, small/plain/74, small/plain/170, small/varied/7, small/varied/90, small/varied/163); YAML in `samples/`
- `sheet_quad_drone.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/8, small/plain/118, small/plain/164, tiny/hard/3, tiny/hard/7, tiny/hard/127, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/170, tiny/varied/6, tiny/varied/91, tiny/varied/164); YAML in `samples/`
- `sheet_satellite.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_utility_robot.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/20, medium/hard/50, medium/hard/90, medium/plain/9, medium/plain/119, medium/plain/164, small/hard/2, small/hard/6, small/hard/126, small/hard/154, small/hard/174, small/plain/75, small/plain/170, small/varied/6, small/varied/89, small/varied/162); YAML in `samples/`
