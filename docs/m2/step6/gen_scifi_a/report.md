# M2 step 4: procedural generator pilot

seeds 0..199 per cell across 6 parts

`polyzero/model/actions.py` sha256 `2129973f0b002d60766410c0cef615e43a0a318751aa4d27f5f7306d9cf80b57`

## Yield and codec

yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 and passes the full gates (bar: 100%); exact = IoU 1.000.

| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |
|---|---|---|---|---|---|---|---|---|---|
| cargo_freighter | small | plain | 200/200 (100.0%) | 1228/1228/1228 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cargo_freighter | small | varied | 200/200 (100.0%) | 536/1176/1600 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cargo_freighter | small | hard | 200/200 (100.0%) | 824/1204/1600 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cargo_freighter | medium | plain | 200/200 (100.0%) | 2524/2524/2524 | 100.0% | 200/200 | 200 | 1.0000 | - |
| cargo_freighter | medium | varied | 200/200 (100.0%) | 1564/2520/3440 | 97.5% | 200/200 | 200 | 1.0000 | - |
| cargo_freighter | medium | hard | 200/200 (100.0%) | 2000/2464/3440 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_bike | tiny | plain | 200/200 (100.0%) | 232/232/232 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_bike | tiny | varied | 200/200 (100.0%) | 192/192/232 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_bike | tiny | hard | 200/200 (100.0%) | 192/192/232 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_bike | small | plain | 200/200 (100.0%) | 604/604/604 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_bike | small | varied | 200/200 (100.0%) | 604/644/644 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_bike | small | hard | 200/200 (100.0%) | 604/644/644 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_car | small | plain | 200/200 (100.0%) | 1040/1040/1040 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_car | small | varied | 197/200 (98.5%) | 504/864/1040 | 100.0% | 197/197 | 197 | 1.0000 | sliver x3 |
| hover_car | small | hard | 199/200 (99.5%) | 504/848/1040 | 100.0% | 199/199 | 199 | 1.0000 | sliver x1 |
| hover_car | medium | plain | 200/200 (100.0%) | 2240/2240/2240 | 100.0% | 200/200 | 200 | 1.0000 | - |
| hover_car | medium | varied | 197/200 (98.5%) | 2000/2120/2260 | 100.0% | 197/197 | 197 | 1.0000 | sliver x3 |
| hover_car | medium | hard | 198/200 (99.0%) | 2000/2092/2240 | 100.0% | 198/198 | 198 | 1.0000 | sliver x1, IRError: parts[0](body).ops: too many ops (max 32) x1 |
| mech_walker | small | plain | 200/200 (100.0%) | 664/664/664 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mech_walker | small | varied | 200/200 (100.0%) | 532/674/860 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mech_walker | small | hard | 200/200 (100.0%) | 568/708/872 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mech_walker | medium | plain | 200/200 (100.0%) | 2008/2008/2008 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mech_walker | medium | varied | 200/200 (100.0%) | 2008/2156/2668 | 100.0% | 200/200 | 200 | 1.0000 | - |
| mech_walker | medium | hard | 200/200 (100.0%) | 2008/2128/2668 | 100.0% | 200/200 | 200 | 1.0000 | - |
| planetary_rover | small | plain | 200/200 (100.0%) | 1620/1620/1620 | 100.0% | 200/200 | 200 | 1.0000 | - |
| planetary_rover | small | varied | 200/200 (100.0%) | 1036/1204/1654 | 100.0% | 200/200 | 200 | 1.0000 | - |
| planetary_rover | small | hard | 200/200 (100.0%) | 1036/1204/1654 | 100.0% | 200/200 | 200 | 1.0000 | - |
| planetary_rover | medium | plain | 200/200 (100.0%) | 2320/2320/2320 | 100.0% | 200/200 | 200 | 1.0000 | - |
| planetary_rover | medium | varied | 200/200 (100.0%) | 2116/2362/2938 | 100.0% | 200/200 | 200 | 1.0000 | - |
| planetary_rover | medium | hard | 200/200 (100.0%) | 2116/2320/2938 | 100.0% | 200/200 | 200 | 1.0000 | - |
| starfighter | small | plain | 200/200 (100.0%) | 794/794/794 | 100.0% | 200/200 | 200 | 1.0000 | - |
| starfighter | small | varied | 200/200 (100.0%) | 502/742/1106 | 100.0% | 200/200 | 200 | 1.0000 | - |
| starfighter | small | hard | 200/200 (100.0%) | 510/740/1106 | 100.0% | 200/200 | 200 | 1.0000 | - |
| starfighter | medium | plain | 200/200 (100.0%) | 2026/2122/2770 | 100.0% | 200/200 | 200 | 1.0000 | - |
| starfighter | medium | varied | 200/200 (100.0%) | 2002/2216/3250 | 100.0% | 200/200 | 200 | 1.0000 | - |
| starfighter | medium | hard | 200/200 (100.0%) | 2002/2200/3322 | 100.0% | 200/200 | 200 | 1.0000 | - |

Every cell >= 90%: **PASS**. Codec 100%: **PASS**.

## Hard preset feature shares

| tag | pool | n | share | bar | ok | per kind |
|---|---|---|---|---|---|---|
| tilted | hover_bike, hover_car, mech_walker, planetary_rover, starfighter | 1997 | 99.6% | 24.0% | yes | hover_bike 1.00, hover_car 1.00, mech_walker 1.00, planetary_rover 1.00, starfighter 0.98 |
| open_frame | cargo_freighter, mech_walker, planetary_rover | 1200 | 100.0% | 29.0% | yes | cargo_freighter 1.00, mech_walker 1.00, planetary_rover 1.00 |
| small_colour | cargo_freighter, hover_bike, hover_car, mech_walker, planetary_rover, starfighter | 2397 | 96.4% | 29.0% | yes | cargo_freighter 1.00, hover_bike 1.00, hover_car 1.00, mech_walker 0.79, planetary_rover 1.00, starfighter 0.99 |
| thin | hover_bike, mech_walker, planetary_rover, starfighter | 1600 | 96.8% | 27.0% | yes | hover_bike 0.87, mech_walker 1.00, planetary_rover 1.00, starfighter 1.00 |
| axisym |  | 0 | n/a | 13.0% | n/a |  |

## Coverage (yielded programs with the feature)

| kind | linear_array | radial_array | mirror_op | part_mirror | pre_xform | taper | loopcut | extrude | inset | bevel | depth_2 | budget_tiny | budget_small | budget_medium |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| broadleaf_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bush | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| candelabra | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cargo_freighter | 1200 | 0 | 1126 | 1172 | 1200 | 1200 | 1200 | 584 | 587 | 1200 | 1200 | 0 | 600 | 600 |
| cauldron | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dead_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fence_section | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hover_bike | 0 | 0 | 1200 | 776 | 1200 | 1200 | 600 | 600 | 0 | 600 | 1200 | 600 | 600 | 0 |
| hover_car | 1188 | 0 | 1191 | 1191 | 1191 | 1191 | 1191 | 1091 | 0 | 1191 | 1191 | 0 | 596 | 595 |
| mech_walker | 1200 | 0 | 1200 | 1200 | 1200 | 1200 | 1200 | 0 | 0 | 1200 | 1200 | 0 | 600 | 600 |
| palm_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pine_tree | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| planetary_rover | 1200 | 0 | 1200 | 0 | 1200 | 1200 | 1200 | 0 | 0 | 1200 | 1200 | 0 | 600 | 600 |
| rock_arch | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rock_cluster | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rocket | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| shield | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| starfighter | 1179 | 936 | 988 | 1200 | 1196 | 1200 | 1200 | 0 | 0 | 0 | 1200 | 0 | 600 | 600 |
| throne | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| treasure_chest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| weapon_rack | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wooden_cart | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **all** | 5967 | 936 | 6905 | 5539 | 7187 | 7191 | 6591 | 2275 | 587 | 5391 | 7191 | 600 | 3596 | 2995 |

Gaps: **none**.

## Checks

Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent within the weld distance) and flush (no two parts have faces in one plane facing the same way with shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:

- programs built: 7199; contact assert ok: 7199; flush assert ok: 7199; Judge floating_part failures: 0
- generation errors by type: {'IRError': 1}; from the asserts: {'other': 1}

## Size and speed

- YAML bytes per program, cargo_freighter: mean 5674.8, median 5604.5, max 6408
- YAML bytes per program, hover_bike: mean 4148.1, median 4137.5, max 4802
- YAML bytes per program, hover_car: mean 5411.2, median 5426.0, max 6402
- YAML bytes per program, mech_walker: mean 5546.4, median 5273.0, max 7913
- YAML bytes per program, planetary_rover: mean 6700.3, median 6753.0, max 7680
- YAML bytes per program, starfighter: mean 4715.1, median 4736.0, max 6352
- YAML bytes per program, all: mean 5365.9, median 5427.0
- `out/scifi_a_parts/cargo_freighter` (cargo_freighter, 1200 rows). Generation ran at 20.9 programs/s on 4 processes (120 programs, 5.7 s; mean 178 ms per program per process).
- `out/scifi_a_parts/hover_bike` (hover_bike, 1200 rows). Generation ran at 48.0 programs/s on 4 processes (120 programs, 2.5 s; mean 78 ms per program per process).
- `out/scifi_a_parts/hover_car` (hover_car, 1200 rows). Generation ran at 12.1 programs/s on 4 processes (120 programs, 9.9 s; mean 317 ms per program per process).
- `out/scifi_a_parts/mech_walker` (mech_walker, 1200 rows). Generation ran at 23.3 programs/s on 4 processes (120 programs, 5.2 s; mean 166 ms per program per process).
- `out/scifi_a_parts/planetary_rover` (planetary_rover, 1200 rows). Generation ran at 23.2 programs/s on 4 processes (120 programs, 5.2 s; mean 169 ms per program per process).
- `out/scifi_a_parts/starfighter` (starfighter, 1200 rows). Generation ran at 26.1 programs/s on 4 processes (120 programs, 4.6 s; mean 141 ms per program per process).

## Contact sheets

- `sheet_cargo_freighter.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_hover_bike.png`: game view + front, 16 random yielded samples (budget/preset/seed: small/hard/19, small/hard/48, small/hard/89, small/plain/9, small/plain/120, small/plain/166, tiny/hard/2, tiny/hard/6, tiny/hard/126, tiny/hard/155, tiny/hard/176, tiny/plain/75, tiny/plain/171, tiny/varied/7, tiny/varied/91, tiny/varied/163); YAML in `samples/`
- `sheet_hover_car.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/88, medium/plain/9, medium/plain/120, medium/plain/165, small/hard/3, small/hard/7, small/hard/126, small/hard/154, small/hard/176, small/plain/74, small/plain/169, small/varied/6, small/varied/90, small/varied/164); YAML in `samples/`
- `sheet_mech_walker.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_planetary_rover.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
- `sheet_starfighter.png`: game view + front, 16 random yielded samples (budget/preset/seed: medium/hard/19, medium/hard/48, medium/hard/89, medium/plain/9, medium/plain/120, medium/plain/166, small/hard/2, small/hard/6, small/hard/126, small/hard/155, small/hard/176, small/plain/75, small/plain/171, small/varied/7, small/varied/91, small/varied/163); YAML in `samples/`
