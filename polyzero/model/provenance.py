"""R11 provenance for step-7 checkpoints and eval rows (advisor review change 16).

provenance(**files) -> {code: git sha + clean flag for polyzero/, scripts/, docs/m2/actions_v1_fields.yaml;
config sha; field table sha; the sha256 of every named file (manifest, programs, canaries, labels ...); torch / HIP /
CUDA versions; python}. A real run refuses a dirty tree (require_clean)."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACKED = ("polyzero", "scripts", "docs/m2/actions_v1_fields.yaml")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def clean():
    return git("status", "--porcelain", "--", *TRACKED) == ""


def provenance(**files):
    import torch
    out = {"git": git("rev-parse", "HEAD"), "clean": clean(),
           "config_sha256": sha256(ROOT / "polyzero/configs/default.yaml"),
           "fields_sha256": sha256(ROOT / "docs/m2/actions_v1_fields.yaml"),
           "torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "cuda": torch.version.cuda,
           "python": sys.version.split()[0]}
    for k, p in files.items():
        if p:
            out[f"{k}_sha256"] = sha256(p)
    return out


def require_clean():
    if not clean():
        raise SystemExit("refusing: uncommitted changes under " + ", ".join(TRACKED) + " (R11)")
