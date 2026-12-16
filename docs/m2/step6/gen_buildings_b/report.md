# M2 step 4: procedural generator pilot

seeds 0..199 per cell across 6 parts

`polyzero/model/actions.py` sha256 `9d541ff1cb54450b6e1e26d826eafca03dd250dfe7c4da2d348e25c3cfe9aae6`

## Yield and codec

yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 and passes the full gates (bar: 100%); exact = IoU 1.000.

| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |
|---|---|---|---|---|---|---|---|---|---|
| camp_tent | tiny | plain | 200/200 (100.0%) | 258/258/336 | 100.0% | 200/200 | 200 | 1.0000 | - |
| camp_tent | tiny | varied | 198/200 (99.0%) | 244/258/400 | 100.0% | 198/198 | 198 | 1.0000 | hidden_part x2 |
| camp_tent | tiny | hard | 198/200 (99.0%) | 258/258/400 | 100.0% | 198/198 | 198 | 1.0000 | hidden_part x2 |
| camp_tent | small | plain | 200/200 (100.0%) | 532/598/598 | 100.0% | 200/200 | 200 | 1.0000 | - |
| camp_tent | small | varied | 197/200 (98.5%) | 508/598/680 | 100.0% | 197/197 | 197 | 1.0000 | hidden_part x3 |
| camp_tent | small | hard | 197/200 (98.5%) | 508/598/680 | 100.0% | 197/197 | 197 | 1.0000 | hidden_part x3 |
| castle_wall_segment | small | plain | 200/200 (100.0%) | 532/532/532 | 100.0% | 200/200 | 200 | 1.0000 | - |
| castle_wall_segment | small | varied | 200/200 (100.0%) | 500/592/1208 | 100.0% | 200/200 | 200 | 1.0000 | - |
| castle_wall_segment | small | hard | 200/200 (100.0%) | 500/576/1194 | 100.0% | 200/200 | 200 | 1.0000 | - |
| castle_wall_segment | medium | plain | 200/200 (100.0%) | 3268/3332/3332 | 100.0% | 200/200 | 200 | 1.0000 | - |
| castle_wall_segment | medium | varied | 200/200 (100.0%) | 2304/3343/3688 | 100.0% | 200/200 | 200 | 1.0000 | - |
| castle_wall_segment | medium | hard | 200/200 (100.0%) | 2128/3344/3724 | 100.0% | 200/200 | 200 | 1.0000 | - |
| gazebo | small | plain | 200/200 (100.0%) | 1020/1036/1036 | 100.0% | 200/200 | 200 | 1.0000 | - |
| gazebo | small | varied | 200/200 (100.0%) | 506/914/1436 | 100.0% | 200/200 | 200 | 1.0000 | - |
| gazebo | small | hard | 200/200 (100.0%) | 558/1040/1362 | 100.0% | 200/200 | 200 | 1.0000 | - |
| gazebo | medium | plain | 200/200 (100.0%) | 2852/2884/2916 | 100.0% | 200/200 | 200 | 1.0000 | - |
| gazebo | medium | varied | 200/200 (100.0%) | 1986/2409/3796 | 99.5% | 200/200 | 200 | 1.0000 | - |
| gazebo | medium | hard | 200/200 (100.0%) | 2004/2638/3770 | 100.0% | 200/200 | 200 | 1.0000 | - |
| oil_derrick | small | plain | 200/200 (100.0%) | 900/920/920 | 100.0% | 200/200 | 200 | 1.0000 | - |
| oil_derrick | small | varied | 198/200 (99.0%) | 800/986/1136 | 100.0% | 198/198 | 198 | 1.0000 | hidden_part x2 |
| oil_derrick | small | hard | 198/200 (99.0%) | 800/980/1100 | 100.0% | 198/198 | 198 | 1.0000 | hidden_part x2 |
| oil_derrick | medium | plain | 200/200 (100.0%) | 2012/2032/2032 | 100.0% | 200/200 | 200 | 1.0000 | - |
| oil_derrick | medium | varied | 198/200 (99.0%) | 1996/2160/2580 | 99.0% | 198/198 | 198 | 1.0000 | hidden_part x2 |
| oil_derrick | medium | hard | 198/200 (99.0%) | 1996/2164/2544 | 99.0% | 198/198 | 198 | 1.0000 | hidden_part x2 |
| stone_gateway | small | plain | 200/200 (100.0%) | 756/756/756 | 100.0% | 200/200 | 200 | 1.0000 | - |
| stone_gateway | small | varied | 196/200 (98.0%) | 512/770/1012 | 100.0% | 196/196 | 196 | 1.0000 | GenError: contact: lintel does not touch its parent imposts x4 |
| stone_gateway | small | hard | 199/200 (99.5%) | 704/876/1052 | 100.0% | 199/199 | 199 | 1.0000 | GenError: flush faces: lintel / towers share 4.66e-01 m2 of one plane x1 |
| stone_gateway | medium | plain | 200/200 (100.0%) | 2132/2132/2132 | 100.0% | 200/200 | 200 | 1.0000 | - |
| stone_gateway | medium | varied | 196/200 (98.0%) | 1452/2252/3096 | 94.9% | 196/196 | 196 | 1.0000 | GenError: contact: lintel does not touch its parent imposts x4 |
| stone_gateway | medium | hard | 199/200 (99.5%) | 2004/2436/3080 | 100.0% | 199/199 | 199 | 1.0000 | GenError: flush faces: lintel / towers share 4.66e-01 m2 of one plane x1 |
| utility_pole | tiny | plain | 200/200 (100.0%) | 220/220/220 | 100.0% | 200/200 | 200 | 1.0000 | - |
| utility_pole | tiny | varied | 200/200 (100.0%) | 140/280/420 | 100.0% | 200/200 | 200 | 1.0000 | - |
| utility_pole | tiny | hard | 200/200 (100.0%) | 224/316/420 | 100.0% | 200/200 | 200 | 1.0000 | - |
| utility_pole | small | plain | 200/200 (100.0%) | 572/572/572 | 100.0% | 200/200 | 200 | 1.0000 | - |
| utility_pole | small | varied | 200/200 (100.0%) | 500/572/844 | 100.0% | 200/200 | 200 | 1.0000 | - |
| utility_pole | small | hard | 200/200 (100.0%) | 504/614/844 | 100.0% | 200/200 | 200 | 1.0000 | - |

Every cell >= 90%: **PASS**. Codec 100%: **PASS**.

## Hard preset feature shares

| tag | pool | n | share | bar | ok | per kind |
|---|---|---|---|---|---|---|
| tilted | camp_tent, oil_derrick, stone_gateway, utility_pole | 1589 | 100.0% | 24.0% | yes | camp_tent 1.00, oil_derrick 1.00, stone_gateway 1.00, utility_pole 1.00 |
| open_frame | gazebo, oil_derrick, stone_gateway | 1194 | 100.0% | 29.0% | yes | gazebo 1.00, oil_derrick 1.00, stone_gateway 1.00 |
| small_colour | camp_tent, castle_wall_segment, gazebo, oil_derrick, stone_gateway, utility_pole | 2389 | 98.4% | 29.0% | yes | camp_tent 0.97, castle_wall_segment 1.00, gazebo 1.00, oil_derrick 0.93, stone_gateway 1.00, utility_pole 1.00 |
| thin | camp_tent, gazebo, oil_derrick, stone_gateway, utility_pole | 1989 | 99.8% | 27.0% | yes | camp_tent 0.99, gazebo 1.00, oil_derrick 1.00, stone_gateway 1.00, utility_pole 1.00 |
| axisym | gazebo | 400 | 75.5% | 13.0% | yes | gazebo 0.76 |

## Coverage (yielded programs with the feature)

| kind | linear_array | radial_array | mirror_op | part_mirror | pre_xform | taper | loopcut | extrude | inset | bevel | depth_2 | budget_tiny | budget_small | budget_medium |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| banner_stand | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bookshelf | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| branching_coral | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| broadleaf_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bush | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cactus | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| camp_tent | 530 | 0 | 1190 | 0 | 1190 | 0 | 594 | 0 | 660 | 65 | 1190 | 596 | 594 | 0 |
| candelabra | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cargo_freighter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| castle_wall_segment | 1200 | 0 | 156 | 0 | 1200 | 935 | 1200 | 647 | 0 | 1200 | 1200 | 0 | 600 | 600 |
| catapult | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cauldron | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cottage | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| crystal_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dead_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| defense_turret | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fence_section | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| flower_plant | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| footbridge | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| gazebo | 1200 | 1200 | 130 | 0 | 1200 | 0 | 1200 | 600 | 0 | 1200 | 1200 | 0 | 600 | 600 |
| grass_tuft | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hourglass | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_bike | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_car | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_tank | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| lighthouse | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| lunar_lander | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| market_stall | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mech_walker | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mushroom_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| oil_derrick | 1192 | 0 | 1192 | 0 | 1192 | 0 | 0 | 0 | 1192 | 1119 | 1192 | 0 | 596 | 596 |
| palm_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pine_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| planetary_rover | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| potion_bottle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| quad_drone | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rock_arch | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rock_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rocket | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| satellite | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| shield | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| starfighter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| stone_gateway | 1170 | 1190 | 1190 | 1190 | 1190 | 1190 | 1190 | 595 | 0 | 1190 | 1190 | 0 | 595 | 595 |
| throne | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| treasure_chest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tree_stump | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| utility_pole | 1200 | 0 | 1200 | 0 | 1200 | 1200 | 600 | 0 | 0 | 515 | 1200 | 600 | 600 | 0 |
| utility_robot | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| water_tower | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| weapon_rack | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| windmill | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wooden_cart | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **all** | 6492 | 2390 | 5058 | 1190 | 7172 | 3325 | 4784 | 1842 | 1852 | 5289 | 7172 | 1196 | 3585 | 2391 |

Gaps: **none**.

## Checks

Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent within the weld distance) and flush (no two parts have faces in one plane facing the same way with shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:

- programs built: 7190; contact assert ok: 7190; flush assert ok: 7190; Judge floating_part failures: 0
- generation errors by type: {'GenError': 10}; from the asserts: {'flush': 2, 'contact': 8}

## Size and speed

- YAML bytes per program, camp_tent: mean 3267.8, median 3005.0, max 4035
- YAML bytes per program, castle_wall_segment: mean 3790.5, median 3864.0, max 5647
- YAML bytes per program, gazebo: mean 4741.3, median 4677.0, max 7302
- YAML bytes per program, oil_derrick: mean 9218.9, median 8584.0, max 13338
- YAML bytes per program, stone_gateway: mean 5833.6, median 5664.0, max 8218
- YAML bytes per program, utility_pole: mean 2805.6, median 2744.0, max 4097
- YAML bytes per program, all: mean 4939.3, median 4168.0
- `/home/arjun/pz-fast/buildings_b/out/parts/gazebo` (gazebo, 1200 rows). Generation ran at 32.9 programs/s on 4 processes (120 programs, 3.6 s; mean 111 ms per program per process).
- `/home/arjun/pz-fast/buildings_b/out/parts/stone_gateway` (stone_gateway, 1200 rows). Generation ran at 32.0 programs/s on 4 processes (120 programs, 3.7 s; mean 115 ms per program per process).
- `/home/arjun/pz-fast/alt/pz-fast/buildings_b/out/parts/camp_tent` (camp_tent, 1200 rows). Generation ran at 105.9 programs/s on 4 processes (120 programs, 1.1 s; mean 36 ms per program per process).
- `/home/arjun/pz-fast/buildings_b/out/parts/castle_wall_segment` (castle_wall_segment, 1200 rows). Generation ran at 13.0 programs/s on 4 processes (120 programs, 9.3 s; mean 269 ms per program per process).
- `/home/arjun/pz-fast/buildings_b/out/parts/utility_pole` (utility_pole, 1200 rows). Generation ran at 115.1 programs/s on 4 processes (120 programs, 1.0 s; mean 32 ms per program per process).
- `/home/arjun/pz-fast/alt/pz-fast/buildings_b/out/parts/oil_derrick` (oil_derrick, 1200 rows). Generation ran at 26.7 programs/s on 4 processes (120 programs, 4.5 s; mean 141 ms per program per process).

## Contact sheets

- `sheet_camp_tent.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/88, small/plain/10, small/plain/120, small/plain/165, tiny/hard/3, tiny/hard/7, tiny/hard/127, tiny/hard/156, tiny/hard/176, tiny/plain/76, tiny/plain/170, tiny/varied/7, tiny/varied/90, tiny/varied/163); YAML in `samples/`
- `sheet_castle_wall_segment.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_gazebo.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_oil_derrick.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/91, medium/plain/9, medium/plain/120, medium/plain/165, small/hard/2, small/hard/6, small/hard/127, small/hard/156, small/hard/176, small/plain/75, small/plain/170, small/varied/7, small/varied/92, small/varied/164); YAML in `samples/`
- `sheet_stone_gateway.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/88, medium/plain/8, medium/plain/118, medium/plain/163, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/175, small/plain/74, small/plain/168, small/varied/5, small/varied/88, small/varied/162); YAML in `samples/`
- `sheet_utility_pole.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
