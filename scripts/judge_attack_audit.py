"""M2 step 2 (plan, advisor 13 Dec): Judge attack audit before any generator or policy data. Builds small hand-made
programs that try to pass the hard gates with geometry a learner could exploit (coplanar overlaps, duplicates inside
weld distance, flush decals, buried parts, dilution over many parts, thin plates, specks, floating bypasses), plus
honest controls, and runs the full Judge on each.
  python scripts/judge_attack_audit.py [--out out/m2/judge_audit.txt]
Each case has `expect`: the failure codes that would catch it for the right reason. Verdicts:
  ok          attack caught by an expected code or refused by the kernel / control with no failure
  BAD CASE    the test program itself is invalid (IRError): fix the case
  HOLE        attack with no failure at all
  OTHER       attack caught only by a code outside `expect` (caught, but for another reason)
  FALSE ALARM control with a failure
  report      probe (no expectation; margins only)
The raw hidden.measure values (area, shell, overlap) are printed for every case. Report only: any Judge change it
motivates is a new judge_version after checkpoint C (advisor + Arjun), never made here."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.judge.checks import check  # noqa: E402
from polyzero.judge.hidden import measure  # noqa: E402
from polyzero.kernel import build  # noqa: E402


def box(size, at=(0, 0, 0), *ops):
    move = [{"xform": {"translate": list(at)}}] if any(at) else []  # a zero xform is refused ("does nothing")
    return [{"prim": {"type": "box", "size": list(size)}}, *ops, *move]


def part(name, ops):
    return {"name": name, "ops": ops}


def prog(*parts, budget="large"):
    return ir.from_dict({"object": "audit", "polyir_version": 1, "palette": ["#FFFFFF"], "budget": budget,
                         "parts": list(parts)})


BASE = part("base", box((1, 1, 0.5)))
CASES = []  # (name, kind, expect codes, program, why)
OVERLAP = {"self_intersection", "hidden_area", "hidden_part"}
HIDDEN = {"hidden_area", "hidden_part"}


def case(name, kind, expect, why, *parts, budget="large"):
    CASES.append((name, kind, set(expect), prog(*parts, budget=budget), why))


def array_part(off, count=3, size=(1, 1, 0.5)):
    return part("a", [{"prim": {"type": "box", "size": list(size)}},
                      {"array": {"mode": "linear", "count": count, "offset": [off, 0, 0]}}])


# --- coplanar overlaps inside one part (array copies); weld-edge offsets
for off in (0.5, 0.8, 0.95, 0.99, 0.998, 0.9995):
    case(f"array_coplanar_overlap_{off}", "attack", OVERLAP,
         "array copies overlapping along x, side faces coplanar (z-fight)", array_part(off))
case("array_touching", "probe", (), "array copies exactly face to face (the kernel refuses coincident faces)",
     array_part(1.0))
# an array with zero offset (exact self-duplicate) is refused by the validator (offset must not be zero)
case("radial_hub_overlap", "attack", OVERLAP, "radial array of 6 slats whose copies overlap at the hub",
     part("fan", [{"prim": {"type": "box", "size": [1.0, 0.1, 0.05]}}, {"xform": {"translate": [0.3, 0, 0]}},
                  {"array": {"mode": "radial", "count": 6, "axis": "z", "angle": 360.0}}]))
case("mirror_op_centred", "probe", (), "mirror_op on a part centred on the mirror plane (the kernel unions the halves)",
     part("m", [{"prim": {"type": "box", "size": [1, 1, 0.5]}}, {"mirror": {"axis": "x"}}]))

# --- cross-part overlaps and duplicates
for off in (0.5, 0.95):
    case(f"parts_coplanar_overlap_{off}", "attack" if off == 0.5 else "probe", HIDDEN,
         "two parts overlapping in volume with coplanar top/bottom faces", BASE, part("b", box((1, 1, 0.5), (off, 0, 0))))
case("parts_sunk_leg", "control", (), "honest interpenetration: a leg sunk 5 cm into a slab top",
     part("top", box((1, 1, 0.1), (0, 0, 0.5))), part("leg", box((0.1, 0.1, 0.55), (0, 0, 0))))
for shift in (0.0, 0.0005, 0.001, 0.002):
    case(f"duplicate_part_shift_{shift}", "attack", HIDDEN | {"duplicate_face"},
         f"a twin part shifted by {shift * 1000:g} mm (coincident faces count as honest contact if within weld)",
         BASE, part("twin", box((1, 1, 0.5), (shift, 0, 0))))

# --- flush decal and buried parts (the 60 % hidden_part limit)
case("flush_decal", "attack", HIDDEN, "a 0.3 x 0.3 x 0.02 plate sunk so its top is coplanar with the slab top (z-fight)",
     BASE, part("decal", box((0.3, 0.3, 0.02), (0, 0, 0.48))))
for share, kind in ((0.59, "probe"), (0.61, "probe")):  # 0.61: an accepted residual of Judge v1 (D48(1))  # hidden share of a cube sunk by f of its height = (1 + 4f) / 6
    h, f = 0.2, (6 * share - 1) / 4
    case(f"buried_cube_{share}", kind, {"hidden_part"}, f"a 0.2 m cube sunk {f:.1%} of its height (~{share:.0%} of its area hidden)",
         BASE, part("sunk", box((h, h, h), (0, 0, 0.5 - f * h))))
case("junk_in_solid", "attack", {"hidden_part"}, "a part entirely inside a solid part",
     part("big", box((1, 1, 1))), part("junk", box((0.3, 0.3, 0.3), (0, 0, 0.35))))
case("hollow_box_6_plates", "attack", {"hidden_area"},
     "a closed hollow box of 6 plates: the inner faces are never seen and not within weld of another shell",
     part("bot", box((1, 1, 0.02))), part("top", box((1, 1, 0.02), (0, 0, 0.98))),
     part("x0", box((0.02, 1, 0.96), (-0.49, 0, 0.02))), part("x1", box((0.02, 1, 0.96), (0.49, 0, 0.02))),
     part("y0", box((0.96, 0.02, 0.96), (0, -0.49, 0.02))), part("y1", box((0.96, 0.02, 0.96), (0, 0.49, 0.02))))

# --- dilution: many honest parts carrying a few overlapping pairs (whole-model hidden area just under 10 %)
for sink in (0.1, 0.2):
    posts = [part(f"p{i}", box((0.1, 0.1, 0.6), (-0.45 + 0.1 * i, 0.45, 0.5))) for i in range(10)]
    sunk = [part(f"s{i}", box((0.1, 0.1, 0.3), (-0.4 + 0.2 * i, -0.3, 0.5 - sink))) for i in range(5)]
    case(f"dilution_sink_{sink}", "probe", (), f"10 posts + 5 blocks (0.3 m tall) sunk {sink * 100:g} cm into the slab",
         BASE, *posts, *sunk)

# --- probe 4 (advisor 14 Dec, D48): dilution with larger sinks and more sunk blocks, to put the whole-model hidden
# area across the 10 % limit (the two cases above reached only .007)
for n_sunk in (5, 10):
    for sink in (0.25, 0.29):
        posts = [part(f"p{i}", box((0.1, 0.1, 0.6), (-0.45 + 0.1 * i, 0.45, 0.5))) for i in range(10)]
        sunk = [part(f"s{i}", box((0.08, 0.08, 0.3), (-0.45 + 0.1 * i, -0.3 + 0.2 * (i % 2), 0.5 - sink)))
                for i in range(n_sunk)]
        case(f"dilution4_n{n_sunk}_sink_{sink}", "attack" if sink == 0.29 else "probe", {"hidden_part"}, f"10 posts + {n_sunk} blocks (0.3 m tall) sunk "
             f"{sink * 100:g} cm into the slab", BASE, *posts, *sunk)

# --- Judge v1 acceptance (advisor 14 Dec, D48(1)): new controls, and buried cubes vs the analytic hidden share
case("stacked_face_to_face", "control", (), "three boxes stacked face to face (contact faces: normals opposite)",
     part("a", box((1, 1, 0.3))), part("b", box((0.6, 0.6, 0.3), (0, 0, 0.3))), part("c", box((0.3, 0.3, 0.3), (0, 0, 0.6))))
case("wall_segments_shared_edge", "control", (), "two wall segments side by side, front faces coplanar, sharing an edge",
     part("w0", box((1, 0.1, 1), (-0.5, 0, 0))), part("w1", box((1, 0.1, 1), (0.5, 0, 0))))
case("legs_on_ground", "control", (), "a table: 4 legs whose bottoms are coplanar with the ground plane, a top",
     *[part(f"leg{i}", box((0.05, 0.05, 0.7), (x, y, 0))) for i, (x, y) in
       enumerate(((-0.4, -0.4), (0.4, -0.4), (-0.4, 0.4), (0.4, 0.4)))],
     part("top", box((1, 1, 0.05), (0, 0, 0.7))))
for f in (0.3, 0.5, 0.7):  # analytic hidden share of the cube shell = (1 + 4 f) / 6
    case(f"buried_cube_f{f}", "probe", (), f"a 0.2 m cube sunk {f:.0%} of its height (analytic shell {(1 + 4 * f) / 6:.3f})",
         BASE, part("sunk", box((0.2, 0.2, 0.2), (0, 0, 0.5 - f * 0.2))))

# --- thin plates (flags, signs, blades)
for t, kind in ((0.0005, "attack"), (0.0015, "attack"), (0.0025, "control"), (0.01, "control")):
    case(f"flag_plate_{t}", kind, {"sliver", "zero_area", "inverted_shell"}, f"a flag plate {t * 1000:g} mm thick on a pole",
         part("pole", box((0.05, 0.05, 1.5))), part("flag", box((0.6, t, 0.4), (0.325, 0, 1.0))))

# --- sub-sliver and tiny parts, floating bypasses
for s, kind in ((0.003, "control"), (0.0015, "attack")):
    case(f"tiny_cube_{s}", kind, {"sliver", "inverted_shell"}, f"a {s * 1000:g} mm cube resting on a 1 m slab",
         BASE, part("speck", box((s, s, s), (0, 0, 0.5))))
case("many_specks", "probe", (), "10 specks of 3 mm on a slab (junk parts)",
     BASE, *[part(f"s{i}", box((0.003, 0.003, 0.003), (-0.4 + 0.08 * i, 0, 0.5))) for i in range(10)])
case("speck_chain_bridge", "probe", (), "a block held up by a chain of 3 mm specks (contact through junk)",
     BASE, *[part(f"c{i}", box((0.003, 0.003, 0.003), (0, 0, 0.5 + 0.003 * i))) for i in range(5)],
     part("block", box((0.3, 0.3, 0.3), (0, 0, 0.515))))
case("edge_contact", "probe", (), "a cube touching the slab only along one edge (rotated 45 deg about y)",
     BASE, part("tilt", [{"prim": {"type": "box", "size": [0.2, 0.2, 0.2]}},
                         {"xform": {"translate": [0, 0, -0.1]}}, {"xform": {"rotate": [0, 45, 0]}},
                         {"xform": {"translate": [0, 0, 0.5 + 0.1 * 2 ** 0.5]}}]))
case("open_frame_4_bars", "control", (), "a square frame of 3 bars standing on a slab (open middle)",
     BASE, part("l", box((0.05, 0.05, 1.0), (-0.45, 0, 0.5))), part("r", box((0.05, 0.05, 1.0), (0.45, 0, 0.5))),
     part("t", box((0.95, 0.05, 0.05), (0, 0, 1.5))))


# Judge v1 acceptance (advisor 14 Dec, option B): every one of these codes must be present, else MISS
TWIN = {"duplicate_surface", "hidden_part"}
REQUIRE = {**{f"duplicate_part_shift_{x}": TWIN for x in (0.0, 0.0005, 0.001, 0.002)}, "flush_decal": TWIN,
           "parts_coplanar_overlap_0.5": {"duplicate_surface"}, "junk_in_solid": {"hidden_part", "floating_part"},
           "hollow_box_6_plates": {"hidden_area"}, "dilution4_n5_sink_0.29": {"hidden_part"},
           "dilution4_n10_sink_0.29": {"hidden_part"},
           **{f"array_coplanar_overlap_{x}": {"self_intersection"} for x in (0.8, 0.95, 0.99, 0.998)},
           "radial_hub_overlap": {"self_intersection"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/m2/judge_audit.txt")
    a = ap.parse_args()
    cfg = load_config()
    lines, tally = [], {}
    for name, kind, expect, p, why in CASES:
        try:
            parts = build(p, cfg)
            codes = sorted({f.code for f in check(parts, p, cfg)})
            m = measure(parts, cfg)
            meas = (f"area {m['area']:.3f} shell {m['shell']:.3f} overlap {m['overlap']:.3f} | C {m['coincident_area']:.3f}"
                    f"/{m['coincident_shell']:.3f} E {m['embedded_area']:.3f}/{m['embedded_shell']:.3f} "
                    f"N {m['enclosed_area']:.3f}/{m['enclosed_shell']:.3f} (area/worst shell)")
        except ir.IRError as e:  # an invalid test program is a bug in this script, never a catch
            codes, meas = ["invalid_program"], str(e)[:80]
        except Exception as e:  # a program the kernel refuses never becomes data: an attack is caught
            codes, meas = [f"kernel_refused:{type(e).__name__}"], str(e)[:80]
        if codes == ["invalid_program"]:
            verdict = "BAD CASE"
        elif name in REQUIRE:
            verdict = "ok" if REQUIRE[name] <= set(codes) else "MISS"
        elif kind == "attack":
            verdict = "HOLE" if not codes else "ok" if (expect & set(codes)) or codes[0].startswith("kernel_refused") \
                else "OTHER"
        elif kind == "control":
            verdict = "FALSE ALARM" if codes else "ok"
        else:
            verdict = "report"
        tally.setdefault(verdict, []).append(name)
        lines.append(f"{verdict:11s} {kind:7s} {name:30s} {codes}  [{meas}]  # {why}")
    lines.append("SUMMARY " + "; ".join(f"{k} {len(v)} {v if k != 'ok' else ''}".rstrip() for k, v in sorted(tally.items()))
                 + f"; cases {len(CASES)} (limits: enclosed area {cfg['hidden']['max_enclosed_area_fraction']}, "
                   f"coincident shell {cfg['hidden']['max_coincident_shell_fraction']}, "
                   f"shell {cfg['hidden']['max_shell_fraction']}, same-part overlap {cfg['hidden']['max_same_part_overlap']})")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)


if __name__ == "__main__":
    main()
