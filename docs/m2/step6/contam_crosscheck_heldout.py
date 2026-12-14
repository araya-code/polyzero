import sys, random
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np
import gen_contamination as G
from polyzero import ir
from polyzero.config import load_config
from polyzero.gen import generate
from polyzero.bench import heldout
from polyzero.kernel import build
from polyzero.bench.m1_targets import silhouettes
from polyzero.render import camera_rig, frame, triangle_soup
def itm(prog):
    soup = triangle_soup(build(prog, cfg)); v = camera_rig(cfg, *frame(soup['verts'].reshape(-1, 3)))
    return {'soup': soup, 'views': v, 'sil': silhouettes(soup, v, cfg['judge']['res'], cfg)}
cfg = load_config(); ctx = G.Ctx(cfg)
refs = G.load_refs(ctx, "seen", [])
rng = random.Random(7); out = []
jobs = [("treasure_chest","small","varied"),("rocket","small","hard"),("pine_tree","tiny","varied"),("fence_section","small","plain")]
for n in range(24):
    k,b,p = jobs[n % 4]; s = 30000 + n
    prog = generate(k,b,p,s,cfg); it = ctx.item(prog)
    j = rng.randrange(len(refs)); name, _, r = refs[j]
    A = float(G.iou_a(it["packed"][None], r["packed"])[0])
    rp = ir.load(sorted(__import__("pathlib").Path("targets/m1v2" if name.startswith("m1v2") else "examples").glob(name.split("/")[1]+".yaml"))[0])
    ia, ib = itm(rp), itm(prog); X = max(heldout.cross(ia, ib, cfg), heldout.cross(ib, ia, cfg))
    out.append(abs(A-X)); print(k, name, round(A,4), round(X,4))
print("max", max(out))
