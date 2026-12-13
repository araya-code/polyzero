"""M2 step 6: multi-view image targets (target/views.py). Masks come from the 7 examples rendered on the level rig
(never H1/H2), painted on a plain background; plus an open frame (the hole must stay open)."""
import numpy as np
import pytest

from polyzero import ir
from polyzero.config import load_config
from polyzero.kernel import build
from polyzero.render import rasterise, triangle_soup
from polyzero.target.views import SIDES, align, components, consistency, level_views, mask_from_image, palette

CFG = load_config()
RES = 128
EXAMPLES = ["barrel", "crate", "street_lamp", "sword", "table", "watchtower", "well"]
BG = np.array([0.93, 0.93, 0.90])


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def render(name, sides=tuple(SIDES)):
    """Silhouettes (n, RES, RES) and colour images of an example on the level rig framed like views.align does."""
    p = ir.load(f"examples/{name}.yaml")
    soup = triangle_soup(build(p, CFG))
    v = soup["verts"].reshape(-1, 3)
    low, high = v.min(0), v.max(0)
    size = high - low
    half = float(np.linalg.norm(size) / 2 * CFG["render"]["frame_margin"])
    views = level_views(list(sides), (low + high) / 2, half)
    _, tri = rasterise(soup, views, RES, CFG)
    hit = (tri >= 0).cpu().numpy()
    pal = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in p.palette])
    colour = np.asarray(soup["colour"])[np.clip(tri.cpu().numpy(), 0, None)]
    rgb = np.where(hit[..., None], pal[colour], BG)
    return hit, rgb, size


@pytest.mark.parametrize("name", EXAMPLES)
def test_mask_from_image_recovers_the_silhouette(name):
    hit, rgb, _ = render(name, ("front", "left", "top"))
    for k in range(len(hit)):
        if (np.linalg.norm(rgb[k][hit[k]] - BG, axis=1) < CFG["views"]["bg_tol"]).mean() > 0.02:
            continue  # parts painted like the background: covered by the low-contrast warning, not this test
        m, _ = mask_from_image(rgb[k], CFG)
        assert iou(m, hit[k]) >= 0.98, (name, k, iou(m, hit[k]))


def test_open_frame_keeps_its_hole():
    img = np.tile(BG, (RES, RES, 1))
    frame = np.zeros((RES, RES), bool)
    frame[20:108, 20:108] = True
    frame[35:93, 35:93] = False
    img[frame] = (0.4, 0.2, 0.1)
    m, notes = mask_from_image(img, CFG)
    assert iou(m, frame) >= 0.98 and not m[64, 64] and not notes


def test_components_are_4_connected():
    m = np.zeros((6, 6), bool)
    m[0, 0] = m[1, 1] = True  # diagonal only: two components
    m[3:5, 3:5] = True
    lab = components(m)
    assert lab.max() == 2 and lab[0, 0] != lab[1, 1] and len(set(lab[3:5, 3:5].ravel())) == 1


@pytest.mark.parametrize("name", EXAMPLES)
def test_align_round_trip(name):
    hit, _, size = render(name)
    tall = [hit[k].any(1).sum() for k, s in enumerate(SIDES) if s not in ("top", "bottom")]
    if max(tall) - min(tall) > 2:  # a part edge-on in some side view draws no pixels: no image says the true scale
        pytest.skip(f"side views differ in height ({min(tall)}-{max(tall)} px): align assumes each shows the full height")
    a = align(dict(zip(SIDES, hit)), RES, CFG, height=float(size[2]))
    px = 2 * np.linalg.norm(size) / 2 * CFG["render"]["frame_margin"] * 2 / RES  # 2 px in metres
    assert np.allclose(a["size"], size, rtol=0.03, atol=px), (a["size"], size)
    for k, side in enumerate(a["names"]):
        assert iou(a["masks"][k], hit[k]) >= 0.90, (name, side, iou(a["masks"][k], hit[k]))
    assert consistency(a, CFG) == []


def test_front_only_reports_the_guessed_depth():
    hit, _, size = render("crate", ("front",))
    a = align({"front": hit[0]}, RES, CFG)
    assert any("depth unknown" in n for n in a["notes"]) and any("height not given" in n for n in a["notes"])


def test_consistency_flags_a_swapped_view():
    hit, _, size = render("sword")
    masks = dict(zip(SIDES, hit))
    masks["left"], masks["front"] = masks["front"], masks["left"]
    a = align(masks, RES, CFG, height=float(size[2]))
    assert consistency(a, CFG)


def test_palette_is_deterministic_and_bounded():
    hit, rgb, _ = render("well", ("front",))
    p1, p2 = palette(rgb[0], hit[0], CFG), palette(rgb[0], hit[0], CFG)
    assert 1 <= len(p1) <= CFG["views"]["palette"]["k"]
    assert [tuple(c) for c, _ in p1] == [tuple(c) for c, _ in p2]
    assert abs(sum(s for _, s in p1) - 1) < 1e-9
