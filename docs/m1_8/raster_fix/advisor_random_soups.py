import sys, copy, importlib.util, numpy as np, torch
sys.path.insert(0, "/home/arjun/polyzero"); sys.path.insert(0, "/home/arjun/polyzero/tests")
from helpers import CFG
from polyzero.render import raster as old, camera_rig, frame
spec = importlib.util.spec_from_file_location("rnew", "/tmp/claude-1000/s/047229630885/scratchpad/rast/raster_new.py")
new = importlib.util.module_from_spec(spec); spec.loader.exec_module(new)
torch.set_num_threads(16)
rng = np.random.default_rng(0); n_ok = 0; n = 0
for trial in range(60):
    k = int(rng.integers(1, 400))
    centres = rng.normal(size=(k, 1, 3)) * rng.choice([0.2, 1, 3])
    scale = rng.choice([1e-4, 0.01, 0.1, 1.0, 4.0], size=(k, 1, 1))
    tri = centres + rng.normal(size=(k, 3, 3)) * scale
    m = rng.random(k) < 0.15; tri[m, 2] = tri[m, 0] + (tri[m, 1] - tri[m, 0]) * rng.random((m.sum(), 1))  # degenerate/colinear
    m = rng.random(k) < 0.1; tri[m, 1] = tri[m, 0]  # zero area
    tri = tri.astype(np.float64)
    soup = {"verts": tri}
    c, r = frame(tri.reshape(-1, 3))
    views = camera_rig(CFG, c, r)
    res = int(rng.choice([16, 37, 64, 128, 200]))
    cfg = copy.deepcopy(CFG)
    if trial % 3 == 0: cfg["render"]["chunk_elements"] = int(rng.choice([1, 50, 1000]))
    d0, t0 = old.rasterise(soup, views, res, cfg, torch.device("cpu"))
    d1, t1 = new.rasterise(soup, views, res, cfg, torch.device("cpu"))
    n += 1; n_ok += torch.equal(d0, d1) and torch.equal(t0, t1)
print("identical", n_ok, "/", n)
