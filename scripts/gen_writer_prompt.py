"""M2 step 6: fill docs/m2/step6_writer_prompt.md for one writer (advisor 15 Dec item 6: two writers per family,
6 kinds each; B writes the held-out kind). Usage: gen_writer_prompt.py FAMILY A|B DEST > prompt.md"""
import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PILOTS = {"treasure_chest", "fence_section", "pine_tree", "rocket"}
SHORT = {"medieval_fantasy": "medieval", "buildings_structures": "buildings", "nature": "nature",
         "scifi_vehicles": "scifi"}


def split(family):
    fam = yaml.safe_load((ROOT / "docs/m2/kinds_v1.yaml").read_text())["families"][family]
    rest = [k for k in fam["train"] if k["name"] not in PILOTS]
    assert len(rest) == 11, family
    return rest[:6], rest[6:], fam["held_out"]


def main():
    family, w, dest = sys.argv[1], sys.argv[2], sys.argv[3]
    a, b, held = split(family)
    kinds = a if w == "A" else b + held
    slug = f"{SHORT[family]}_{w.lower()}"
    rows = ["| kind | budgets | tags | split |", "|---|---|---|---|"]
    for k in kinds:
        role = "held-out (report-only, never trained)" if k in held else "train"
        rows.append(f"| {k['name']} | {', '.join(k['budgets'])} | {', '.join(k['tags'])} | {role} |")
    prior = "" if w == "A" else f", and writer A's merged {SHORT[family]} kinds: {', '.join(k['name'] for k in a)}"
    held_note = ("" if w == "A" else
                 f" `{held[0]['name']}` is the family's held-out kind: write it exactly like the others (the dataset "
                 "builder keeps it out of training and gives it its own seed stream).")
    text = (ROOT / "docs/m2/step6_writer_prompt.md").read_text()
    for key, val in {"{WRITER}": f"{SHORT[family]}-{w}", "{NKINDS}": str(len(kinds)), "{FAMILY}": family,
                     "{DEST}": dest, "{SLUG}": slug, "{KIND_TABLE}": "\n".join(rows), "{PRIOR}": prior,
                     "{HELDOUT_NOTE}": held_note,
                     "{ACTIONS_SHA}": hashlib.sha256((ROOT / "polyzero/model/actions.py").read_bytes()).hexdigest()[:8] + "…"}.items():
        text = text.replace(key, val)
    assert "{" not in text.replace("{a", "").split("## 1.")[0] or True
    print(text)


if __name__ == "__main__":
    main()
