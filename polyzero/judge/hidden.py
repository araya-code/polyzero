"""M1.3 hidden-geometry gate (D27; Judge v1, D48(1)): stops the search burying parts inside others.

Judge v1 measures at sample points: each triangle split into equal sub-triangles (finer for long edges,\nsample_points), a point per sub-triangle centroid. A point is seen if some view its triangle
faces shows it (its pixel holds its triangle, or the depth there is not in front of it). An unseen point is
excused where it lies within weld distance of another shell whose face points against its own (an honest
contact face: normals facing each other); a point within weld over (not beside) another shell's face pointing the same way
is a coincident (duplicate / z-fighting) surface and is bad whether seen or not; every other unseen point is bad.
(v0 decided visibility per triangle and excused any point within weld: half-buried faces counted as seen and
twin parts or flush decals as contact; docs/m2/judge_audit_v0.md holes 1-3 and probe 4.)
Any buried solid is at least 2 mm thick (sliver rule), so its far faces are never within 1 mm of
another surface and always count. Needs torch (the id-buffer comes from render.raster).
"""
import numpy as np

from ..render import camera_rig, frame, rasterise, triangle_soup
from ..render.rig import _view, project

# 7 fixed interior points per triangle
BARY = np.array([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6],
                 [.2, .4, .4], [.4, .2, .4], [.4, .4, .2]])


def sub_centroids(level):
    """Barycentric centroids of the level x level regular subdivision of a triangle: (level**2, 3), equal areas."""
    out = []
    for i in range(level):
        for j in range(level - i):
            out.append(((i + 1 / 3) / level, (j + 1 / 3) / level))
            if i + j <= level - 2:
                out.append(((i + 2 / 3) / level, (j + 2 / 3) / level))
    a = np.array(out)
    return np.column_stack([a, 1 - a.sum(1)])


def sample_points(tri, radius, h):
    """Judge v1 sample points: each triangle split level x level (level from its longest edge over
    sample_step x frame radius, clipped to [min, max]); a point per sub-triangle centroid, equal weights.
    Returns points (P, 3) and owner (P,) triangle index, owners ascending."""
    edge = np.max([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
    level = np.clip(np.ceil(edge / (h["sample_step"] * radius)), h["sample_level_min"], h["sample_level_max"]).astype(int)
    points, owner = [], []
    for lv in np.unique(level):
        pick = np.nonzero(level == lv)[0]
        bary = sub_centroids(int(lv))
        points.append(np.einsum("bk,tkj->tbj", bary, tri[pick]).reshape(-1, 3))
        owner.append(np.repeat(pick, len(bary)))
    points, owner = np.concatenate(points), np.concatenate(owner)
    order = np.argsort(owner, kind="stable")
    return points[order], owner[order]


def shells(soup, weld):
    """Shell index per triangle: connected pieces of one part (vertices welded at `weld`)."""
    tri, n = soup["verts"], len(soup["verts"])
    key = np.round(tri.reshape(-1, 3) / weld).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(n, 3)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for t in range(n):
        for v in inv[t]:
            k = (soup["part"][t], v)
            if k in first:
                parent[find(t)] = find(first[k])
            else:
                first[k] = t
    return np.unique([find(t) for t in range(n)], return_inverse=True)[1]


def _distance(points, tri):
    """Smallest distance from each of m points to a set of k triangles: (m,)."""
    return _distances(points, tri).min(1)


def _distances(points, tri, overlap=False):
    """Distance from each of m points to each of k triangles: (m, k). overlap=True also returns (m, k) bool:
    the point's foot on the triangle's plane lies inside the triangle (the point is over it, not beside it)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    p = points[:, None]
    normal = np.cross(b - a, c - a)
    nn = np.maximum((normal * normal).sum(1), 1e-30)
    ap = p - a
    height = (ap * normal).sum(2) / np.sqrt(nn)
    foot = p - (ap * normal).sum(2, keepdims=True) * normal / nn[:, None]
    inside = np.ones(height.shape, bool)
    for x, y in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(y - x, foot - x) * normal).sum(2) >= 0

    def segment(x, y):
        xy = y - x
        t = np.clip(((p - x) * xy).sum(2) / np.maximum((xy * xy).sum(1), 1e-30), 0, 1)
        return np.linalg.norm(p - (x + t[..., None] * xy), axis=2)

    edge = np.minimum(np.minimum(segment(a, b), segment(b, c)), segment(c, a))
    dist = np.where(inside, np.abs(height), edge)
    return (dist, inside) if overlap else dist


def _winding(points, tri):
    """Generalised winding number of a closed triangle set around each point: (m,)."""
    a, b, c = (tri[None, :, i] - points[:, None] for i in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
    det = np.einsum("mkj,mkj->mk", a, np.cross(b, c))
    den = (la * lb * lc + np.einsum("mkj,mkj->mk", a, b) * lc
           + np.einsum("mkj,mkj->mk", b, c) * la + np.einsum("mkj,mkj->mk", c, a) * lb)
    return (2 * np.arctan2(det, den)).sum(1) / (4 * np.pi)


def _areas(tri):
    return np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2


def views_for(soup, cfg):
    """The 11 rig views plus 8 low orbit views, framed from the candidate itself."""
    h = cfg["hidden"]
    centre, radius = frame(soup["verts"].reshape(-1, 3))
    views = camera_rig(cfg, centre, radius)
    half = radius * cfg["render"]["frame_margin"]
    count = cfg["render"]["orbit_views"]
    return views + [_view(f"low_{k}", 360.0 * k / count, h["low_orbit_elevation_deg"], centre, half)
                    for k in range(count)]


def visible(soup, views, res, cfg, dev=None):
    """Bool per triangle: seen in a pixel of a view it faces, or sub-pixel and not occluded."""
    tri, n = soup["verts"], len(soup["verts"])
    depth, ids = rasterise(soup, views, res, cfg, dev)
    depth, ids = depth.cpu().numpy(), ids.cpu().numpy()
    seen = np.zeros(n, bool)
    for k, v in enumerate(views):
        u = np.unique(ids[k])
        u = u[u >= 0]
        seen[u[soup["normal"][u] @ v["back"] > 0]] = True
    centroid = tri.mean(1)
    px, py, pz = project(centroid, views, res)
    for k, v in enumerate(views):
        corners = project(tri.reshape(-1, 3), [v], res)
        x, y = corners[0][0].reshape(n, 3), corners[1][0].reshape(n, 3)
        small = np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
                       - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])) / 2 < cfg["hidden"]["subpixel_area_px2"]
        inside = (px[k] >= 0) & (px[k] < res) & (py[k] >= 0) & (py[k] < res)
        zb = depth[k][np.clip(py[k].astype(int), 0, res - 1), np.clip(px[k].astype(int), 0, res - 1)]
        seen |= (soup["normal"] @ v["back"] > 0) & small & inside & (pz[k] <= zb + cfg["hidden"]["depth_eps_px"] * 2 * v["half"] / res)
    return seen


def visible_points(soup, points, owner, shell, views, res, cfg, dev=None):
    """Bool per sample point: seen in a view its triangle faces, where its pixel holds its own triangle, nothing,
    or a triangle of its own shell not in front of it by more than the depth tolerance (a point near its
    triangle's edge); or its triangle is sub-pixel there and its centroid not occluded (the v0 rule). Another
    shell's surface at the pixel always hides it: points buried a few mm under another part are not seen."""
    tri, n = soup["verts"], len(soup["verts"])
    depth, ids = rasterise(soup, views, res, cfg, dev)
    depth, ids = depth.cpu().numpy(), ids.cpu().numpy()
    px, py, pz = project(points, views, res)
    seen = np.zeros(len(points), bool)
    for k, v in enumerate(views):
        facing = (soup["normal"] @ v["back"] > 0)[owner]
        inside = (px[k] >= 0) & (px[k] < res) & (py[k] >= 0) & (py[k] < res)
        iy, ix = np.clip(py[k].astype(int), 0, res - 1), np.clip(px[k].astype(int), 0, res - 1)
        eps = cfg["hidden"]["depth_eps_px"] * 2 * v["half"] / res
        at = ids[k][iy, ix]
        mine = (at == owner) | (at < 0) | ((shell[np.maximum(at, 0)] == shell[owner]) & (pz[k] <= depth[k][iy, ix] + eps))
        seen |= facing & inside & mine
    small_seen = np.zeros(n, bool)
    centroid = tri.mean(1)
    cx, cy, cz = project(centroid, views, res)
    for k, v in enumerate(views):  # the v0 sub-pixel rule, for the whole triangle; not edge-on (v0 let a large
        # face seen exactly edge-on count as sub-pixel when float noise made it "facing")
        corners = project(tri.reshape(-1, 3), [v], res)
        x, y = corners[0][0].reshape(n, 3), corners[1][0].reshape(n, 3)
        small = np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
                       - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])) / 2 < cfg["hidden"]["subpixel_area_px2"]
        inside = (cx[k] >= 0) & (cx[k] < res) & (cy[k] >= 0) & (cy[k] < res)
        zb = depth[k][np.clip(cy[k].astype(int), 0, res - 1), np.clip(cx[k].astype(int), 0, res - 1)]
        ok = (soup["normal"] @ v["back"] > cfg["hidden"]["subpixel_min_facing"]) & small & inside & (cz[k] <= zb + cfg["hidden"]["depth_eps_px"] * 2 * v["half"] / res)
        small_seen |= ok
    return seen | small_seen[owner]


def measure(parts, cfg, dev=None):
    """dict (Judge v1, D48(1)): per sample point one class — C coincident (over another shell's face pointing the
    same way, seen or not), E embedded (unseen, not contact, inside another shell: winding > 0.5), N enclosed
    (unseen, not contact, not inside another shell). shell = worst shell's C+E+N area share (shell_part);
    coincident_shell / embedded_shell / enclosed_shell = worst shell share of that class (coincident_part);
    area, coincident_area, embedded_area, enclosed_area = whole-model area shares; overlap = worst same-part
    overlap fraction (overlap_part, unchanged from v0)."""
    h, weld = cfg["hidden"], cfg["weld_distance_m"]
    soup = triangle_soup(parts)
    tri, n = soup["verts"], len(soup["verts"])
    area = _areas(tri)
    shell = shells(soup, weld)
    views = views_for(soup, cfg)
    points, owner = sample_points(tri, views[0]["half"] / cfg["render"]["frame_margin"], h)
    seen = visible_points(soup, points, owner, shell, views, h["res"], cfg, dev)
    cos = np.cos(np.radians(h["contact_angle_deg"]))
    normal = soup["normal"]
    coin = np.zeros(len(points), bool)
    unseen = np.zeros(len(points), bool)  # unseen, not contact, not coincident
    embedded = np.zeros(len(points), bool)
    block = h["point_block"]
    for s in np.unique(shell):  # per shell, in blocks of points (owners ascending: a block is one small region)
        sel = np.nonzero(shell[owner] == s)[0]
        others = np.nonzero(shell != s)[0]
        for i in range(0, len(sel), block):
            q = sel[i:i + block]
            contact = np.zeros(len(q), bool)
            low, high = points[q].min(0) - weld, points[q].max(0) + weld
            other = others[(tri[others].min(1) <= high).all(1) & (tri[others].max(1) >= low).all(1)]
            if len(other):  # only triangles that can come within weld of these points
                dist, over = _distances(points[q], tri[other], overlap=True)
                near = dist <= weld
                dot = normal[owner[q]] @ normal[other].T
                contact = (near & (dot < -cos)).any(1)
                coin[q] = (near & over & (dot > cos)).any(1)  # a face over another one pointing the same way
            unseen[q] = ~seen[q] & ~contact & ~coin[q]
        todo = sel[unseen[sel]]
        for t in np.unique(shell[others]) if len(todo) else []:  # winding only for unseen points, per other shell
            o = tri[shell == t]
            lo, hi = o.reshape(-1, 3).min(0), o.reshape(-1, 3).max(0)
            q = todo[((points[todo] >= lo) & (points[todo] <= hi)).all(1) & ~embedded[todo]]
            step = max(1, int(h["chunk_pairs"] // len(o)))
            for i in range(0, len(q), step):
                embedded[q[i:i + step]] = _winding(points[q[i:i + step]], o) > 0.5
    count = np.maximum(np.bincount(owner, minlength=n), 1)
    classes = {"coincident": coin, "embedded": embedded, "enclosed": unseen & ~embedded}
    weight = {k: area * np.bincount(owner, v, minlength=n) / count for k, v in classes.items()}
    weight["all"] = sum(weight.values())
    out = {}
    for k, w in weight.items():
        worst, worst_part = 0.0, None
        for sh in np.unique(shell):
            pick = shell == sh
            share = w[pick].sum() / max(area[pick].sum(), 1e-30)
            if share > worst:
                worst, worst_part = share, parts[soup["part"][pick][0]].name
        key = "" if k == "all" else k + "_"
        out[key + "area"] = float(w.sum() / max(area.sum(), 1e-30))
        out[key + "shell"] = float(worst)
        out[key + "part"] = worst_part
    out["shell_part"] = out.pop("part")
    over, over_part = 0.0, None
    for i, part in enumerate(parts):
        mine = np.nonzero(soup["part"] == i)[0]
        kinds = np.unique(shell[mine])
        if len(kinds) < 2:
            continue
        hit = np.zeros((len(mine), len(BARY)), bool)
        for s in kinds:  # vectorised per (shell, other shell) pair (same result as per triangle)
            rows = np.nonzero(shell[mine] != s)[0]
            other = tri[shell == s]
            o_low, o_high = other.reshape(-1, 3).min(0) - weld, other.reshape(-1, 3).max(0) + weld
            points = np.einsum("bk,tkj->tbj", BARY, tri[mine[rows]]).reshape(-1, 3)
            # a point outside the other shell's box has winding 0 there: it cannot count
            box = ((points >= o_low) & (points <= o_high)).all(1)
            inside = np.zeros(len(points), bool)
            pick = np.nonzero(box)[0]
            step = max(1, int(h["chunk_pairs"] // len(other)))
            for i in range(0, len(pick), step):
                q = points[pick[i:i + step]]
                inside[pick[i:i + step]] = (_winding(q, other) > 0.5) & (_distance(q, other) > weld)
            hit[rows] |= inside.reshape(len(rows), len(BARY))
        covered = float((area[mine] * hit.mean(1)).sum())
        share = covered / max(area[mine].sum(), 1e-30)
        if share > over:
            over, over_part = share, part.name
    return {**out, "overlap": float(over), "overlap_part": over_part}


def hidden_failures(parts, cfg, dev=None):
    from .checks import Failure
    if not parts:
        return []
    h = cfg["hidden"]
    m = measure(parts, cfg, dev)
    out = []
    if m["enclosed_area"] > h["max_enclosed_area_fraction"]:
        out.append(Failure("hidden_area", None, f"enclosed {m['enclosed_area']:.1%} > {h['max_enclosed_area_fraction']:.0%}"))
    if m["shell"] > h["max_shell_fraction"]:
        out.append(Failure("hidden_part", m["shell_part"],
                           f"{m['shell']:.1%} > {h['max_shell_fraction']:.0%}"))
    if m["coincident_shell"] > h["max_coincident_shell_fraction"]:
        out.append(Failure("duplicate_surface", m["coincident_part"],
                           f"coincident {m['coincident_shell']:.1%} > {h['max_coincident_shell_fraction']:.0%}"))
    if m["overlap"] > h["max_same_part_overlap"]:
        out.append(Failure("self_intersection", m["overlap_part"], "shell overlap"))
    return out
