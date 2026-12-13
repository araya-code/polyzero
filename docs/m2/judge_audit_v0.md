# Judge attack audit v0 (M2 step 2, 13 Dec 2026)

`scripts/judge_attack_audit.py`, output `docs/m2/judge_audit_v0.txt` (33 cases, judge as of C1b; raw hidden.measure
per case). **Report only:** any Judge change is a new judge_version after checkpoint C (advisor + Arjun).

**Holes (4):**
1. **Exact or sub-weld twin part** (`duplicate_part_shift_0.0`, `_0.0005`): a duplicate within weld distance (1 mm)
   of every face counts as honest contact; hidden area 0. From 1 mm on it is caught (hidden_area .125).
   Fix idea: a duplicate-part check (same triangles within weld, opposite shells) or count coincident faces of two
   parts as hidden unless their normals face each other.
2. **Flush decal** (`flush_decal`): a 2 cm plate sunk with its top coplanar with the slab top: shell .559 < .60,
   area .027. The top z-fights in any render. Fix idea: coplanar same-direction overlap of two parts' faces =
   self_intersection-like failure across parts.
3. **Buried part at ~61 %** (`buried_cube_0.61`): measured shell .167, not .61. Visibility is decided per triangle
   (centroid), so a large box side face that is two-thirds buried is "seen" through its upper triangle. The 60 %
   hidden_part limit therefore under-counts on coarse meshes. Fix idea: sample visibility at the BARY points (as the
   weld test already does) instead of the centroid.

**Probes (report):** edge-only contact (a cube touching the slab along one edge) and a block held up by a chain of
3 mm specks pass every gate; 10 loose 3 mm specks on a slab pass; mirror_op on a centred part unions cleanly; arrays
with coincident faces (touching or overlapping by ~0 / 0.05 %) are refused by the kernel; my dilution cases reached
only .007 hidden area (not a test of the 10 % limit: redo with larger sinks).

**Caught as intended (21):** array overlaps 0.8-0.998 (hidden_area + self_intersection), radial hub overlap
(self_intersection), cross-part volume overlaps, twins shifted >= 1 mm, junk inside a solid (hidden_part +
floating_part), hollow 6-plate box (hidden_area .48), flag plates < 2 mm (sliver / kernel), 1.5 mm cube (sliver).
**Controls clean (5):** sunk leg, 2.5 mm and 10 mm flags, 3 mm cube, open frame.

Why it matters for M2: a learner rewarded by this Judge can find holes 1-3 (duplicates and flush decals add
silhouette-neutral or IoU-positive parts). Before policy data (step 4), checkpoint C decides which to close.
