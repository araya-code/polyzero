"""M1.8 step 5 (D42(6)): builder-only prune after the final refine, with a stub judge."""
import copy
from types import SimpleNamespace

from helpers import CFG, part, prim, program
from polyzero import ir
from polyzero.search.add import final_prune

B = copy.deepcopy(CFG["build"])
B.update(final_prune=True, prune_iou=0.002, prune_fit=1.0e-3, prune_iou_total=0.005)
SIZES = {"big": 1.0, "mid": 0.5, "small": 0.2, "tiny": 0.1}  # volume order: tiny < small < mid < big


def names_of(prog):
    return frozenset(p["name"] for p in ir.to_dict(prog)["parts"])


class Judge:
    """iou(missing) / fitness(missing) / fails(names) take the set of removed part names."""

    def __init__(self, all_names, iou=lambda m: 0.0, fit=None, fails=lambda n: []):
        self.all, self.iou, self.fit, self.fails, self.evals, self.trials = all_names, iou, fit, fails, 0, []

    def evaluate(self, prog):
        self.evals += 1
        missing = self.all - names_of(prog)
        self.trials.append(missing)
        i = 0.9 - self.iou(missing)
        return SimpleNamespace(iou=i, fitness=i if self.fit is None else 0.9 - self.fit(missing))

    def full(self, prog):
        return {"failures": [SimpleNamespace(code=c, part=None) for c in self.fails(names_of(prog))]}


def run(names=tuple(SIZES), b=B, **kw):
    prog = program(*[part(n, [prim(size=(SIZES[n],) * 3)]) for n in names])
    judge = Judge(names_of(prog), **kw)
    report = {"stages": [], "final_pruned": []}

    def stage(name, e0, extra=None):
        report["stages"].append(dict({"stage": name, "evals": judge.evals - e0}, **(extra or {})))

    out = final_prune(prog, judge, b, ["#FFFFFF"], "large", report, stage)
    return out, report, judge


def costs(**per_part):
    return lambda missing: sum(per_part.get(n, 0.05) for n in missing)


def test_redundant_part_is_dropped():
    out, rep, _ = run(iou=costs(tiny=0.0005))
    assert rep["final_pruned"] == ["tiny"] and names_of(out) == {"big", "mid", "small"}
    assert rep["final_prune"]["iou_lost"] == 0.0005 and rep["stages"][-1]["stage"] == "final_prune"


def test_iou_loss_at_the_limit_keeps_the_part():
    _, rep, _ = run(iou=costs(tiny=0.0025))
    assert rep["final_pruned"] == []


def test_fitness_drop_keeps_the_part():
    _, rep, _ = run(iou=costs(tiny=0.0), fit=costs(tiny=2.0e-3))
    assert rep["final_pruned"] == []


def test_gate_failure_on_the_trial_keeps_the_part():
    _, rep, _ = run(iou=costs(tiny=0.0), fails=lambda n: [] if "tiny" in n else ["floating_part"])
    assert rep["final_pruned"] == []


def test_total_loss_limit_stops_further_drops():
    _, rep, _ = run(iou=costs(tiny=0.0018, small=0.0018, mid=0.0018), fit=lambda m: 0.0)
    assert rep["final_pruned"] == ["tiny", "small"]  # a third would make .0054 > .005
    assert abs(rep["final_prune"]["iou_lost"] - 0.0036) < 1e-9


def test_failing_program_is_not_pruned():
    out, rep, j = run(iou=lambda m: 0.0, fails=lambda n: ["sliver"])
    assert rep["final_pruned"] == [] and names_of(out) == set(SIZES) and j.evals == 1


def test_last_part_is_never_dropped_and_order_is_smallest_first():
    out, rep, j = run(iou=lambda m: 0.0)
    assert rep["final_pruned"] == ["tiny", "small", "mid"] and names_of(out) == {"big"}
    assert j.trials[1] == {"tiny"}  # first trial (after the baseline eval) drops the smallest part
    assert rep["final_prune"]["evals"] == 4  # baseline + 3 trials: at most parts + 1
    out, rep, _ = run(names=("big",), iou=lambda m: 0.0)
    assert rep["final_pruned"] == [] and names_of(out) == {"big"}


def test_switched_off_adds_no_stage():
    out, rep, j = run(b=dict(B, final_prune=False), iou=lambda m: 0.0)
    assert names_of(out) == set(SIZES) and rep["stages"] == [] and j.evals == 0 and "final_prune" not in rep
