"""Multi-view image targets (D32; IMPLEMENTATION §8.1 steps 2-4 and 6; M2 step 6, advisor 13 Dec: APPROVE WITH CHANGES).
Pure numpy; no change to render/, search/ or judge/ (the Judge's "score only the given views" is a later change).

  mask_from_image(rgb)                -> (mask, notes)   plain-background rule, no hole fill (open frames stay open)
  align(images, res, height=None)     -> dict            labelled masks on the level orthographic rig (explicit framing)
  consistency(aligned)                -> [warning]       exact orthographic identities between the given views
  palette(rgb, mask)                  -> [(rgb, share)]  deterministic k-means, <= views.palette.k colours

Level views (D18: -Y is the front): front az 0, back 180, left 90 (camera at +X: the object's left), right 270, top
el +90, bottom el -90, built with render.rig._view. In these views back = fliplr(front), right = fliplr(left),
bottom = fliplr(top); front columns = top columns (x), front rows = left rows (z), left columns = top rows reversed (y).
"""
import numpy as np

from ..render.rig import _view

SIDES = {"front": (0.0, 0.0), "back": (180.0, 0.0), "left": (90.0, 0.0), "right": (270.0, 0.0),
         "top": (0.0, 90.0), "bottom": (0.0, -90.0)}


def level_views(names, centre, half):
    return [_view(n, *SIDES[n], centre, half) for n in names]


# ---------------------------------------------------------------- masks
def _shift(a, dy, dx, fill):
    out = np.full_like(a, fill)
    h, w = a.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def erode(m, n=1):
    for _ in range(n):
        m = m & _shift(m, 1, 0, False) & _shift(m, -1, 0, False) & _shift(m, 0, 1, False) & _shift(m, 0, -1, False)
    return m


def dilate(m, n=1):
    for _ in range(n):
        m = m | _shift(m, 1, 0, False) | _shift(m, -1, 0, False) | _shift(m, 0, 1, False) | _shift(m, 0, -1, False)
    return m


def components(mask):
    """4-connected labels (int array, -1 = background): hook-and-jump on pixel indices, numpy only."""
    h, w = mask.shape
    big = h * w
    flat_mask = mask.ravel()
    lab = np.where(flat_mask, np.arange(big), big)
    sel = np.nonzero(flat_mask)[0]
    while True:
        prev = lab.copy()
        grid = lab.reshape(h, w)
        m = grid.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = _shift(grid, dy, dx, big)
            m = np.minimum(m, np.where(mask & _shift(mask, dy, dx, False), nb, big))
        m = m.ravel()
        np.minimum.at(lab, lab[sel], m[sel])  # hook each root onto the smallest neighbour label
        lab[sel] = np.minimum(lab[sel], m[sel])
        while True:  # pointer jumping
            nxt = lab.copy()
            nxt[sel] = lab[lab[sel]]
            if np.array_equal(nxt, lab):
                break
            lab = nxt
        if np.array_equal(lab, prev):
            break
    out = np.full(big, -1)
    _, out[sel] = np.unique(lab[sel], return_inverse=True)
    return out.reshape(h, w)


def border_background(rgb):
    """Median colour of the image border (the plain-background rule)."""
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return np.median(edge, axis=0)


def mask_from_image(rgb, cfg):
    """rgb (H, W, 3) floats in [0, 1] on a plain background -> (bool mask, notes). Keeps every component with at least
    keep_frac of the largest one's area (several pieces may be one object seen through a gap); drops lone pixels and
    closes 1 px cracks; never fills holes."""
    v = cfg["views"]
    bg = border_background(rgb)
    dist = np.linalg.norm(rgb - bg, axis=-1)
    m = dist > v["bg_tol"]
    alone = ~(_shift(m, 1, 0, False) | _shift(m, -1, 0, False) | _shift(m, 0, 1, False) | _shift(m, 0, -1, False))
    m = m & ~alone  # single-pixel specks (a full 1 px open would also cut 1-2 px poles and blades)
    m = erode(dilate(m))  # close: 1 px cracks (not holes larger than that)
    notes = []
    lab = components(m)
    if lab.max() < 0:
        return m, ["no object found against the background"]
    sizes = np.bincount(lab[lab >= 0])
    keep = np.nonzero(sizes >= v["keep_frac"] * sizes.max())[0]
    m = np.isin(lab, keep)
    if np.median(dist[m]) < v["bg_warn"]:
        notes.append(f"object colour is close to the background (median distance {np.median(dist[m]):.2f}): "
                     "use a plainer, contrasting background")
    return m, notes


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


# ---------------------------------------------------------------- alignment
def _resample(crop, rect, res, ss):
    """Place the cropped mask into the pixel rectangle rect = (x0, x1, y0, y1) (floats) of a res x res canvas:
    each canvas pixel is covered if > half of its ss x ss sub-samples land on the crop's object."""
    out = np.zeros((res, res), bool)
    x0, x1, y0, y1 = rect
    ch, cw = crop.shape
    xi, yi = np.arange(max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), res)), \
        np.arange(max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), res))
    if not len(xi) or not len(yi):
        return out
    sub = (np.arange(ss) + 0.5) / ss
    px = (xi[:, None] + sub[None, :]).ravel()
    py = (yi[:, None] + sub[None, :]).ravel()
    u = (px - x0) / (x1 - x0) * cw
    w = (py - y0) / (y1 - y0) * ch
    ok_u, ok_w = (u >= 0) & (u < cw), (w >= 0) & (w < ch)
    s = crop[np.clip(w.astype(int), 0, ch - 1)][:, np.clip(u.astype(int), 0, cw - 1)] & ok_w[:, None] & ok_u[None, :]
    cover = s.reshape(len(yi), ss, len(xi), ss).mean((1, 3)) > 0.5
    out[np.ix_(yi, xi)] = cover
    return out


def align(images, res, cfg, height=None):
    """images: {side: bool mask or (H, W, 3) rgb} for 1/2/4/6 sides. Returns {"names", "views", "masks" (n, res, res),
    "size" (W, D, H) metres, "centre", "half", "notes"}. Shared scale: the object's height is equal in every side view;
    top/bottom are scaled by the width (x). Framing is explicit: centre (0, 0, H/2) (base on the ground, centred),
    half = frame_margin x half the box diagonal. Unknown depth (no left/right/top/bottom) = views.unknown_depth_ratio x
    width, reported in notes."""
    v, notes = cfg["views"], []
    masks = {}
    for side, img in images.items():
        if side not in SIDES:
            raise ValueError(f"unknown side {side!r}; use {list(SIDES)}")
        if img.ndim == 3:
            img, n = mask_from_image(img, cfg)
            notes += [f"{side}: {x}" for x in n]
        masks[side] = img
    h = float(height or v["default_height_m"])
    if height is None:
        notes.append(f"height not given: {h} m (views.default_height_m)")
    notes.append("scale: each side view is taken to show the full height (a part seen edge-on draws no pixels)")

    def aspect(side):  # width / height of the bbox in that image
        y0, y1, x0, x1 = bbox(masks[side])
        return (x1 - x0) / (y1 - y0)

    sides = [s for s in ("front", "back") if s in masks]
    lr = [s for s in ("left", "right") if s in masks]
    tb = [s for s in ("top", "bottom") if s in masks]
    if not sides and not lr:
        raise ValueError("need at least one side view (front, back, left or right)")
    width = h * np.mean([aspect(s) for s in sides]) if sides else None
    depth = h * np.mean([aspect(s) for s in lr]) if lr else None
    if tb:
        y0, y1, x0, x1 = bbox(masks[tb[0]])
        if width is None:
            width = depth * (x1 - x0) / (y1 - y0)
        elif depth is None:
            depth = width * (y1 - y0) / (x1 - x0)
    if depth is None:
        depth = v["unknown_depth_ratio"] * width
        notes.append(f"depth unknown with views {sorted(masks)}: {depth:.3f} m = views.unknown_depth_ratio x width")
    if width is None:
        width = v["unknown_depth_ratio"] * depth
        notes.append(f"width unknown with views {sorted(masks)}: {width:.3f} m = views.unknown_depth_ratio x depth")
    centre = np.array([0.0, 0.0, h / 2])
    half = float(np.linalg.norm([width, depth, h]) / 2 * cfg["render"]["frame_margin"])
    names = [s for s in SIDES if s in masks]
    views = level_views(names, centre, half)
    extent = {"front": (width, h), "back": (width, h), "left": (depth, h), "right": (depth, h),
              "top": (width, depth), "bottom": (width, depth)}
    out = []
    for n in names:
        y0, y1, x0, x1 = bbox(masks[n])
        crop = masks[n][y0:y1, x0:x1]
        ew, eh = extent[n]
        c = res / 2  # the view centre is the box centre in every level view
        k = res / (2 * half)
        out.append(_resample(crop, (c - ew / 2 * k, c + ew / 2 * k, c - eh / 2 * k, c + eh / 2 * k), res,
                             v["supersample"]))
    return {"names": names, "views": views, "masks": np.stack(out), "size": (width, depth, h), "centre": centre,
            "half": half, "notes": notes}


# ---------------------------------------------------------------- consistency
def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def _mismatch(p, q):
    """Share of positions where two occupancy profiles disagree, over the positions either occupies."""
    either = (p | q).sum()
    return float((p ^ q).sum() / either) if either else 0.0


def consistency(aligned, cfg):
    """Warnings (each names the view that disagrees) from the orthographic identities of the given views."""
    v = cfg["views"]
    m = dict(zip(aligned["names"], aligned["masks"]))
    warn = []
    for a, b in (("front", "back"), ("left", "right"), ("top", "bottom")):
        if a in m and b in m:
            iou = _iou(m[a], np.fliplr(m[b]))
            if iou < v["check_iou"]:
                warn.append(f"{b} does not mirror {a} (IoU {iou:.2f} < {v['check_iou']}): wrong side, rotated, "
                            "not mirrored, or another object")
    col, row = lambda x: x.any(0), lambda x: x.any(1)  # noqa: E731
    side = next((s for s in ("front", "back") if s in m), None)
    lr = next((s for s in ("left", "right") if s in m), None)
    tb = next((s for s in ("top", "bottom") if s in m), None)
    # bring the alternates into the front / left / top orientation
    f = None if side is None else (m[side] if side == "front" else np.fliplr(m[side]))
    l = None if lr is None else (m[lr] if lr == "left" else np.fliplr(m[lr]))  # noqa: E741
    t = None if tb is None else (m[tb] if tb == "top" else np.fliplr(m[tb]))
    checks = []
    if f is not None and t is not None:
        checks.append((tb, f"{tb} x-profile vs {side} columns", col(f), col(t)))
    if f is not None and l is not None:
        checks.append((lr, f"{lr} z-profile (rows) vs {side} rows", row(f), row(l)))
    if l is not None and t is not None:
        checks.append((tb, f"{tb} y-profile vs {lr} columns", col(l), row(t)[::-1]))
    for who, what, p, q in checks:
        bad = _mismatch(p, q)
        if bad > v["check_profile"]:
            warn.append(f"{who}: {what} disagree on {bad:.0%} of positions (> {v['check_profile']:.0%})")
    return warn


# ---------------------------------------------------------------- palette
def palette(rgb, mask, cfg):
    """[(colour (3,), share)] by deterministic k-means on the eroded mask's pixels: farthest-point init from the median
    colour, Lloyd iterations, clusters closer than views.palette.merge merged; at most k, sorted by pixel share."""
    p = cfg["views"]["palette"]
    core = erode(mask, p["erode_px"])
    px = rgb[core if core.any() else mask].reshape(-1, 3)
    centres = [np.median(px, axis=0)]
    while len(centres) < p["k"]:
        d = np.min([np.linalg.norm(px - c, axis=1) for c in centres], axis=0)
        if d.max() < p["merge"]:
            break
        centres.append(px[int(d.argmax())])
    c = np.array(centres)
    for _ in range(p["iters"]):
        lab = np.argmin(np.linalg.norm(px[:, None] - c[None], axis=2), axis=1)
        c = np.array([px[lab == i].mean(0) if (lab == i).any() else c[i] for i in range(len(c))])
    lab = np.argmin(np.linalg.norm(px[:, None] - c[None], axis=2), axis=1)
    groups = [[i] for i in range(len(c))]
    merged = True
    while merged:  # merge the closest pair under the threshold, weighted by pixels
        merged = False
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                ca = np.average(c[groups[a]], 0, [max((lab == i).sum(), 1) for i in groups[a]])
                cb = np.average(c[groups[b]], 0, [max((lab == i).sum(), 1) for i in groups[b]])
                dd = np.linalg.norm(ca - cb)
                if dd < p["merge"] and (best is None or dd < best[0]):
                    best = (dd, a, b)
        if best:
            _, a, b = best
            groups[a] += groups.pop(b)
            merged = True
    out = []
    for g in groups:
        pick = np.isin(lab, g)
        if pick.any():
            out.append((px[pick].mean(0), float(pick.mean())))
    return sorted(out, key=lambda t: -t[1])
