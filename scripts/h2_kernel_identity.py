"""D48(2) standing M2-gate precondition, D45 R7-safe: every targets/h2 program builds to the same part digests, seams
and error codes with the new Mesh.finalize as with the frozen one (tests/finalize_old.py). Prints COUNTS ONLY:
never a name, a path below targets/h2, or any content.
Run: PYTHONPATH=<repo> PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python scripts/h2_kernel_identity.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from finalize_old import finalize_old  # noqa: E402
from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.kernel.mesh import KernelError, Mesh  # noqa: E402


def outcome(program, cfg):
    try:
        return ("ok", [(p.mesh.digest(), tuple(sorted(p.mesh.seams))) for p in build(program, cfg)])
    except KernelError as e:
        return ("kernel_error", e.code)


def main():
    cfg, new = load_config(), Mesh.finalize
    files = sorted((ROOT / "targets" / "h2").rglob("*.yaml"))
    same = diff = unreadable = errors = 0
    for f in files:
        try:
            prog = ir.load(f)
        except Exception:
            unreadable += 1
            continue
        Mesh.finalize = new
        a = outcome(prog, cfg)
        Mesh.finalize = finalize_old
        b = outcome(prog, cfg)
        Mesh.finalize = new
        same += a == b
        diff += a != b
        errors += b[0] != "ok"
    print(f"h2 kernel identity: programs {len(files)}, identical {same}, different {diff}, not loadable {unreadable}, "
          f"kernel errors (both) {errors} -> {'PASS' if diff == 0 and same > 0 else 'FAIL'}")


if __name__ == "__main__":
    main()
