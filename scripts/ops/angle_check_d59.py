import sys
sys.path.insert(0, "/home/arjun/polyzero-m2")
from polyzero.config import load_config
from polyzero.gen import generate
from polyzero.kernel import width_nf
from polyzero.model import actions as A, fields as F
cfg = load_config(); t = F.table(); c = F.codec_options(t)
seen = {}
for kind, pre in (("gazebo", "varied"), ("stone_gateway", "varied"), ("stone_gateway", "hard")):
    for seed in range(40):
        try:
            prog = generate(kind, "small", pre, seed, cfg)
        except Exception as e:
            print(kind, "gen", type(e).__name__, e); break
        angs = sorted({op.params["angle"] for p in prog.parts for op in p.ops if op.kind == "array" and op.params["mode"] == "radial"} - {360, 360.0})
        if not angs: continue
        nf, _, _ = width_nf.normalise(prog, cfg, check=False)
        try:
            F.flatten(A.encode(nf, cfg, c=c), cfg); r = "ok"
        except ValueError as e:
            r = "ValueError: " + str(e)[:60]
        seen.setdefault((kind, tuple(angs), r), []).append(seed)
for k, v in seen.items(): print(k, v[:5], len(v))
