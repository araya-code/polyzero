# M2 step 4: procedural generator pilot

seeds 0..199 per cell across 6 parts

`polyzero/model/actions.py` sha256 `2129973f0b002d60766410c0cef615e43a0a318751aa4d27f5f7306d9cf80b57`

## Yield and codec

yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 and passes the full gates (bar: 100%); exact = IoU 1.000.

| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |
|---|---|---|---|---|---|---|---|---|---|
| cottage | small | plain | 200/200 (100.0%) | 508/508/508 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cottage | small | varied | 200/200 (100.0%) | 502/565/848 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cottage | small | hard | 198/200 (99.0%) | 506/594/892 | 100.0% | 198/198 | 198 | 1.0000 | GenError: flush faces: porch_roof / shutters_g share 2.40e-03 m2 of o x1, GenError: flush faces: porch_roof / shutters_g share 6.90e-03 m2 of o x1 |
| cottage | medium | plain | 200/200 (100.0%) | 3244/3244/3244 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cottage | medium | varied | 200/200 (100.0%) | 2002/2696/4274 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cottage | medium | hard | 198/200 (99.0%) | 2002/2676/4262 | 100.0% | 198/198 | 198 | 1.0000 | GenError: flush faces: porch_roof / shutters_g share 1.98e-02 m2 of o x2 |
| footbridge | small | plain | 200/200 (100.0%) | 888/936/1872 | 100.0% | 200/200 | 200 | 1.0000 | - |
| footbridge | small | varied | 196/200 (98.0%) | 648/1092/2000 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: stringers / legs share 1.15e-01 m2 of one plan x1, GenError: flush faces: stringers / legs share 1.49e-01 m2 of one plan x1, GenError: flush faces: stringers / legs share 8.70e-02 m2 of one plan x1, GenError: flush faces: stringers / legs share 4.45e-01 m2 of one plan x1 |
| footbridge | small | hard | 199/200 (99.5%) | 696/1104/1888 | 100.0% | 199/199 | 199 | 1.0000 | GenError: flush faces: stringers / legs share 8.70e-02 m2 of one plan x1 |
| footbridge | medium | plain | 200/200 (100.0%) | 2240/2688/4128 | 100.0% | 200/200 | 200 | 1.0000 | - |
| footbridge | medium | varied | 196/200 (98.0%) | 2136/2948/4968 | 100.0% | 196/196 | 196 | 1.0000 | GenError: flush faces: stringers / legs share 7.75e-02 m2 of one plan x1, GenError: flush faces: stringers / legs share 1.49e-01 m2 of one plan x1, GenError: flush faces: stringers / legs share 8.70e-02 m2 of one plan x1, GenError: flush faces: stringers / legs share 4.45e-01 m2 of one plan x1 |
| footbridge | medium | hard | 198/200 (99.0%) | 2136/2920/4968 | 100.0% | 198/198 | 198 | 1.0000 | sliver x1, GenError: flush faces: stringers / legs share 8.70e-02 m2 of one plan x1 |
| lighthouse | medium | plain | 200/200 (100.0%) | 2510/2510/2510 | 100.0% | 200/200 | 200 | 1.0000 | - |
| lighthouse | medium | varied | 200/200 (100.0%) | 2034/2584/3484 | 100.0% | 200/200 | 200 | 1.0000 | - |
| lighthouse | medium | hard | 200/200 (100.0%) | 2034/2583/3484 | 100.0% | 200/200 | 200 | 1.0000 | - |
| market_stall | small | plain | 200/200 (100.0%) | 592/692/692 | 100.0% | 200/200 | 115 | 0.9986 | - |
| market_stall | small | varied | 200/200 (100.0%) | 592/648/920 | 100.0% | 200/200 | 112 | 0.9982 | - |
| market_stall | small | hard | 200/200 (100.0%) | 592/664/840 | 100.0% | 200/200 | 113 | 0.9982 | - |
| market_stall | medium | plain | 200/200 (100.0%) | 2760/3044/3044 | 100.0% | 200/200 | 107 | 0.9990 | - |
| market_stall | medium | varied | 200/200 (100.0%) | 2640/2970/3652 | 100.0% | 200/200 | 108 | 0.9997 | - |
| market_stall | medium | hard | 200/200 (100.0%) | 2760/3044/3664 | 100.0% | 200/200 | 106 | 0.9997 | - |
| water_tower | small | plain | 200/200 (100.0%) | 1110/1146/1182 | 100.0% | 200/200 | 200 | 1.0000 | - |
| water_tower | small | varied | 200/200 (100.0%) | 574/1110/1782 | 100.0% | 200/200 | 200 | 1.0000 | - |
| water_tower | small | hard | 200/200 (100.0%) | 574/1100/1782 | 100.0% | 200/200 | 200 | 1.0000 | - |
| water_tower | medium | plain | 200/200 (100.0%) | 3422/3458/3494 | 100.0% | 200/200 | 200 | 1.0000 | - |
| water_tower | medium | varied | 200/200 (100.0%) | 2342/3480/4954 | 100.0% | 200/200 | 200 | 1.0000 | - |
| water_tower | medium | hard | 200/200 (100.0%) | 2342/3506/4986 | 100.0% | 200/200 | 200 | 1.0000 | - |
| windmill | medium | plain | 200/200 (100.0%) | 2246/2246/2246 | 100.0% | 200/200 | 200 | 1.0000 | - |
| windmill | medium | varied | 200/200 (100.0%) | 2010/2160/2422 | 100.0% | 200/200 | 200 | 1.0000 | - |
| windmill | medium | hard | 200/200 (100.0%) | 2010/2142/2406 | 100.0% | 200/200 | 200 | 1.0000 | - |

Every cell >= 90%: **PASS**. Codec 100%: **PASS**.

## Hard preset feature shares

| tag | pool | n | share | bar | ok | per kind |
|---|---|---|---|---|---|---|
| tilted | footbridge, market_stall, water_tower, windmill | 1397 | 99.7% | 24.0% | yes | footbridge 0.99, market_stall 1.00, water_tower 1.00, windmill 1.00 |
| open_frame | footbridge, lighthouse, market_stall, water_tower, windmill | 1597 | 99.9% | 29.0% | yes | footbridge 1.00, lighthouse 0.99, market_stall 1.00, water_tower 1.00, windmill 1.00 |
| small_colour | cottage, footbridge, lighthouse, market_stall, water_tower, windmill | 1993 | 73.3% | 29.0% | yes | cottage 1.00, footbridge 0.44, lighthouse 0.80, market_stall 1.00, water_tower 0.41, windmill 0.82 |
| thin | footbridge, lighthouse, market_stall, water_tower, windmill | 1597 | 99.3% | 27.0% | yes | footbridge 0.97, lighthouse 1.00, market_stall 1.00, water_tower 1.00, windmill 1.00 |
| axisym | lighthouse, water_tower | 600 | 25.0% | 13.0% | yes | lighthouse 0.74, water_tower 0.01 |

## Coverage (yielded programs with the feature)

| kind | linear_array | radial_array | mirror_op | part_mirror | pre_xform | taper | loopcut | extrude | inset | bevel | depth_2 | budget_tiny | budget_small | budget_medium |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| banner_stand | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bookshelf | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| branching_coral | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| broadleaf_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bush | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cactus | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| camp_tent | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| candelabra | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cargo_freighter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| castle_wall_segment | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| catapult | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cauldron | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cottage | 1196 | 0 | 1196 | 0 | 1196 | 0 | 1196 | 1196 | 0 | 598 | 1196 | 0 | 598 | 598 |
| crystal_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dead_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| defense_turret | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fence_section | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| flower_plant | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| footbridge | 1189 | 0 | 1189 | 0 | 1189 | 0 | 594 | 0 | 0 | 533 | 1189 | 0 | 595 | 594 |
| gazebo | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| grass_tuft | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hourglass | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_bike | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_car | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_tank | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| lighthouse | 0 | 600 | 145 | 0 | 600 | 600 | 600 | 0 | 0 | 600 | 600 | 0 | 0 | 600 |
| lunar_lander | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| market_stall | 1200 | 0 | 1200 | 0 | 1200 | 1200 | 1200 | 0 | 0 | 600 | 1200 | 0 | 600 | 600 |
| mech_walker | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mushroom_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| oil_derrick | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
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
| stone_gateway | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| throne | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| treasure_chest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tree_stump | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| utility_pole | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| utility_robot | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| water_tower | 884 | 1200 | 884 | 0 | 1200 | 0 | 1200 | 0 | 0 | 600 | 1200 | 0 | 600 | 600 |
| weapon_rack | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| windmill | 600 | 600 | 0 | 0 | 600 | 600 | 600 | 0 | 0 | 600 | 600 | 0 | 0 | 600 |
| wooden_cart | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **all** | 5069 | 2400 | 4614 | 0 | 5985 | 2400 | 5390 | 1196 | 0 | 3531 | 5985 | 0 | 2393 | 3592 |

Gaps: **part_mirror, inset, budget_tiny**.

## Checks

Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent within the weld distance) and flush (no two parts have faces in one plane facing the same way with shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:

- programs built: 5986; contact assert ok: 5986; flush assert ok: 5986; Judge floating_part failures: 0
- generation errors by type: {'GenError': 14}; from the asserts: {'flush': 14}

## Size and speed

- YAML bytes per program, cottage: mean 6299.5, median 5762.0, max 8683
- YAML bytes per program, footbridge: mean 5607.6, median 5531.0, max 6922
- YAML bytes per program, lighthouse: mean 7126.5, median 6908.0, max 9425
- YAML bytes per program, market_stall: mean 6289.9, median 6472.5, max 7648
- YAML bytes per program, water_tower: mean 6141.7, median 6006.5, max 9473
- YAML bytes per program, windmill: mean 4535.3, median 4517.0, max 5120
- YAML bytes per program, all: mean 6034.5, median 5903.0
- `/home/arjun/pz-fast/buildings_a/out/parts/market_stall` (market_stall, 1200 rows). Generation ran at 46.7 programs/s on 4 processes (120 programs, 2.6 s; mean 82 ms per program per process).
- `/home/arjun/pz-fast/buildings_a/out/parts/windmill` (windmill, 600 rows). Generation ran at 16.6 programs/s on 4 processes (60 programs, 3.6 s; mean 208 ms per program per process).
- `/home/arjun/pz-fast/buildings_a/out/parts/footbridge` (footbridge, 1200 rows). Generation ran at 36.5 programs/s on 4 processes (120 programs, 3.3 s; mean 103 ms per program per process).
- `/home/arjun/pz-fast/buildings_a_old/out/parts/../../../buildings_a/out/parts/cottage` (cottage, 1200 rows). Generation ran at 29.6 programs/s on 4 processes (120 programs, 4.1 s; mean 123 ms per program per process).
- `/home/arjun/pz-fast/buildings_a_old/out/parts/water_tower` (water_tower, 1200 rows). Generation ran at 23.7 programs/s on 4 processes (120 programs, 5.1 s; mean 153 ms per program per process).
- `/home/arjun/pz-fast/buildings_a_old/out/parts/lighthouse` (lighthouse, 600 rows). Generation ran at 26.5 programs/s on 4 processes (60 programs, 2.3 s; mean 137 ms per program per process).

## Contact sheets

- `sheet_cottage.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/90, medium/plain/10, medium/plain/121, medium/plain/166, small/hard/2, small/hard/6, small/hard/127, small/hard/156, small/hard/177, small/plain/76, small/plain/171, small/varied/8, small/varied/92, small/varied/164); YAML in `samples/`
- `sheet_footbridge.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/88, medium/plain/9, medium/plain/119, medium/plain/164, small/hard/3, small/hard/7, small/hard/127, small/hard/155, small/hard/175, small/plain/74, small/plain/169, small/varied/5, small/varied/89, small/varied/164); YAML in `samples/`
- `sheet_lighthouse.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/9, medium/hard/24, medium/hard/44, medium/hard/103, medium/hard/158, medium/hard/181, medium/plain/100, medium/plain/162, medium/plain/173, medium/plain/186, medium/varied/37, medium/varied/83, medium/varied/97, medium/varied/144, medium/varied/181, medium/varied/196); YAML in `samples/`
- `sheet_market_stall.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_water_tower.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_windmill.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/9, medium/hard/24, medium/hard/44, medium/hard/103, medium/hard/158, medium/hard/181, medium/plain/100, medium/plain/162, medium/plain/173, medium/plain/186, medium/varied/37, medium/varied/83, medium/varied/97, medium/varied/144, medium/varied/181, medium/varied/196); YAML in `samples/`
