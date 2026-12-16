"""Count distinct `plain` programs (200 seeds per kind and budget): python scripts/gen_plain_hashes.py OUT.json KIND..."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polyzero import ir  # noqa: E402
from polyzero.gen import generate, registry  # noqa: E402
from polyzero.gen.grammar import config  # noqa: E402
cfg=config(); out={}
for k in sys.argv[2:]:
    for b in registry()[k].BUDGETS:
        out[f"{k}/{b}"]={"programs":200,"distinct":len({ir.canonical_hash(generate(k,b,"plain",s,cfg),cfg) for s in range(200)})}
open(sys.argv[1],"w").write(json.dumps(out,indent=1)+"\n"); print(min(v["distinct"] for v in out.values()))
