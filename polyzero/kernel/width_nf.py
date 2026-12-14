"""Width normal form (D52 O1, advisor review change 1): data = what is built (D53 R13).

The D22 repairs in kernel.build change what a program asks for into what it builds. The normal form (NF) writes the
built result back into the program, so the stored program asks for exactly what is built and never needs a repair:
  (a) inset / bevel whose width was clamped: width := the width the clamp built (`use`) at IR precision,
      round(use, canonical_decimals): the validator rounds every number to that precision before building, so a
      full-precision `use` cannot be stored (D52 amendment, 14 Dec). round(use) still builds with no repair
      (use = 0.45 x the widest width that builds and use >= the 5 mm floor, so rounding by <= 5e-5 m stays below it);
      the NF program then builds round(use) instead of use: its own build is the record (R13), and the vertex
      shift from the clamped build is reported, never hidden; extrude whose inset was clamped: inset := round(use);
  (b) inset / bevel whose clamp returned None (no-op): the op is dropped;
  (c) extrude whose inset clamp returned None: inset := 0, the extrude is kept (it still builds its geometry);
  (d) inset / extrude / bevel with an empty selection (D22(a) no-op): the op is dropped.
Cases (b)-(d) build byte-identical part meshes and frames (tests/test_width_nf.py); every NF program makes no D22
repair and NF is idempotent.
Every rewrite is counted and returned (never silent).
"""
import copy
from dataclasses import dataclass, field

from ..ir.validator import analyse
import importlib

_build = importlib.import_module("polyzero.kernel.build")  # the module (the package re-exports the function `build`)


@dataclass
class Event:
    part: str
    index: int          # op index in the part (as built: after analyse)
    kind: str           # op kind
    what: str           # "clamp" | "clamp_none" | "noop"
    asked: float | None = None
    use: float | None = None


@dataclass
class Trace:
    events: list = field(default_factory=list)
    error: str | None = None   # the build raised (KernelError / IRError): no NF for this program
    _at: tuple = (None, None, None)

    def at(self, part, index, op):
        self._at = (part, index, op.kind)

    def clamp(self, asked, use):
        part, index, kind = self._at
        self.events.append(Event(part, index, kind, "clamp" if use is not None else "clamp_none", asked, use))

    def noop(self):
        part, index, kind = self._at
        self.events.append(Event(part, index, kind, "noop"))


def trace(program, cfg):
    """Build once without a cache with the observe-only hook; return the Trace (events in build order)."""
    t = Trace()
    previous, _build._observer = _build._observer, t
    try:
        _build.build(program, cfg)
    except Exception as e:  # noqa: BLE001 - a failing program has no NF; the caller counts it
        t.error = f"{type(e).__name__}: {e}"
    finally:
        _build._observer = previous
    return t


def normalise(program, cfg):
    """(NF program, Trace, counts). The input is not changed. Raises ValueError if the program does not build."""
    errors, prog = analyse(program, cfg)
    if errors:
        raise ValueError("; ".join(errors))
    t = trace(prog, cfg)
    if t.error is not None:
        raise ValueError(t.error)
    decimals = cfg["canonical_decimals"]
    prog = copy.deepcopy(prog)
    by_name = {p.name: p for p in prog.parts}
    drop = {}
    counts = {}
    for e in t.events:
        op = by_name[e.part].ops[e.index]
        assert op.kind == e.kind, (e, op.kind)
        if e.what == "noop":
            case = "d_empty_drop"
            drop.setdefault(e.part, set()).add(e.index)
        elif e.kind == "extrude":
            if e.what == "clamp":
                case = "a_extrude_inset_use"
                op.params["inset"] = round(e.use, decimals) + 0.0
            else:
                case = "c_extrude_inset_zero"
                op.params["inset"] = 0.0
        elif e.what == "clamp":
            case = f"a_{e.kind}_width_use"
            op.params["width"] = round(e.use, decimals) + 0.0
        else:
            case = f"b_{e.kind}_drop"
            drop.setdefault(e.part, set()).add(e.index)
        counts[case] = counts.get(case, 0) + 1
    for name, indices in drop.items():
        part = by_name[name]
        part.ops = [op for i, op in enumerate(part.ops) if i not in indices]
    return prog, t, counts


def is_normal(program, cfg):
    """True when building the program makes no D22 repair (no clamp, no empty-selection no-op)."""
    t = trace(program, cfg)
    return t.error is None and not t.events
