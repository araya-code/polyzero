"""Step-7 trainer regressions on tiny stores and deterministic CPU tensors."""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from polyzero.data.store import Store
from polyzero.model import ckpt
from scripts import train_step7 as policy
from scripts import train_value_step7 as value


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class TinyBrain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.4]))
        self.value_q = torch.nn.Parameter(torch.tensor([[0.1, 0.3]]))
        self.leaf = torch.nn.Linear(2, 1)
        with torch.no_grad():
            self.leaf.weight.fill_(0.2)
            self.leaf.bias.zero_()

    def loss(self, b, y, masks):
        noise = random.random() + np.random.random() + torch.rand(()) if self.training else 0
        nll = (self.weight * b - y - noise).square()
        return {"per_token_nll": nll, "total": nll.mean()}

    def forward(self, b):
        return None, None, b * self.weight, None

    def value(self, h, pad, child):
        features = torch.stack((h, child), dim=1) + self.value_q
        return self.leaf(features).flatten()


@pytest.fixture
def setup(tmp_path, monkeypatch, request):
    paths = {name: tmp_path / name for name in ("pre", "value", "policy.pt", "canaries.jsonl",
                                                "programs.jsonl", "manifest.json")}
    store, vstore = (Store(paths[name], create=True) for name in ("pre", "value"))
    w, vw = store.writer("p"), vstore.writer("v")
    rows = []
    for seed in range(3 + getattr(request, "param", 2)):
        split = "train" if seed < 3 else "val_a"
        rid = f"arch/8/plain/{seed}"
        rows.append(dict(kind="arch", budget=8, preset="plain", seed=seed, split=split, hash=str(seed)))
        w.add(dict(type="program", id=rid, split=split, hash=str(seed), step7={"seed": seed}))
        vw.add(dict(type="value", id=rid, split=split, step7v={"seed": seed}))
    for writer, db in ((w, store), (vw, vstore)):
        writer.commit()
        db.merge()
    paths["programs.jsonl"].write_text("".join(json.dumps(row) + "\n" for row in rows))
    paths["canaries.jsonl"].write_text('{"canary":"good"}\n{"canary":"bad"}\n')
    sha = ckpt.sha256(paths["canaries.jsonl"])
    p_sha = ckpt.sha256(paths["programs.jsonl"])
    paths["manifest.json"].write_text(json.dumps(dict(programs=len(rows), programs_sha256=p_sha, canaries_sha256=sha)))
    (store.root / "precompute_meta.json").write_text(json.dumps(dict(
        programs=str(paths["programs.jsonl"]), manifest=str(paths["manifest.json"]),
        programs_sha256=p_sha, manifest_sha256=ckpt.sha256(paths["manifest.json"]))))
    (vstore.root / "value_meta.json").write_text(json.dumps(dict(programs_sha256=p_sha)))
    torch.save(dict(model=TinyBrain().state_dict(), preset="tiny", stage="policy", usable=True), paths["policy.pt"])

    def unpack(record, arrays):
        return [float(record["seed"]) + 1, float(record["seed"]) + 2]

    def children(record, arrays, parents):
        return [dict(parent=parents[0], t=0, label=0., child=0., **{"class": "pose"})]

    def expert(parents, t):
        return dict(parent=parents[0], t=t, label=1., child=1.)

    def policy_batch(batch):
        b = torch.tensor(batch)
        return b, b * 0, None

    def value_batch(model, kids, dev):
        return (torch.tensor([k[field] for k in kids], device=dev) for field in ("parent", "child", "label"))

    for trainer in (policy, value):
        monkeypatch.setattr(trainer, "make", lambda *a: TinyBrain())
        monkeypatch.setattr(trainer, "load_config", lambda: None)
        monkeypatch.setattr(trainer, "require_clean", lambda: None)
        monkeypatch.setattr(trainer, "unpack", unpack)
    monkeypatch.setattr(policy, "collate", policy_batch)
    monkeypatch.setattr(value, "batch_inputs", value_batch)
    monkeypatch.setattr(value.VD, "unpack", children)
    monkeypatch.setattr(value.VD, "expert_child", expert)

    real_popen = subprocess.Popen

    class CanaryResult:
        pid = 2147483647

        def __init__(self, rc):
            self.returncode = rc

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    def popen(cmd, *args, **kwargs):
        if not any(str(arg).endswith("/canary_check.py") for arg in cmd):
            return real_popen(cmd, *args, **kwargs)
        assert "--smoke-good-only" not in cmd
        assert cmd[cmd.index("--sha") + 1] == sha
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["start_new_session"] is True
        kwargs["stdout"].write('{"ok": true, "n": 2}')
        return CanaryResult(0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    real_killpg = policy.os.killpg
    monkeypatch.setattr(policy.os, "killpg", lambda pid, sig: (
        real_killpg(pid, sig) if pid != CanaryResult.pid else None))

    def launch(trainer, out, *extra, samples="204", batch="2", interval="0", sha_arg=sha):
        tail = ["--preset", "tiny", "--loader", "dicts"] if trainer is policy else [
            "--policy", str(paths["policy.pt"]), "--value-store", str(vstore.root)]
        argv = ["trainer", "--device", "cpu", "--store", str(store.root), "--out", str(out),
                "--batch", batch, "--samples", samples, "--ck-every-s", interval,
                "--canaries", str(paths["canaries.jsonl"]), "--canaries-sha", sha_arg, *tail, *extra]
        monkeypatch.setattr(sys, "argv", argv)
        trainer.main()

    return paths, launch


def assert_bytes(a, b):
    if torch.is_tensor(a):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.numpy().tobytes() == b.numpy().tobytes()
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_bytes(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_bytes(x, y)
    else:
        assert a == b


def test_sampler_carries_tail_and_fills_batches_larger_than_epoch():
    stream = ckpt.SampleStream(list(range(3)), 41)
    consumed = stream.take(2) + stream.take(2) + stream.take(5)
    assert [sorted(consumed[i:i + 3]) for i in (0, 3, 6)] == [list(range(3))] * 3
    assert stream.state_dict() == {"epoch": 3, "cursor": 0}


@pytest.mark.parametrize("trainer", [policy, value])
def test_full_batch_when_epoch_is_smaller(setup, trainer, tmp_path, monkeypatch):
    _, launch = setup
    name = "collate" if trainer is policy else "batch_inputs"
    original = getattr(trainer, name)
    batch_sizes = []

    def observe(*args):
        batch_sizes.append(len(args[0] if trainer is policy else args[1]))
        return original(*args)

    monkeypatch.setattr(trainer, name, observe)
    out = tmp_path / "large_batch"
    launch(trainer, out, batch="8", samples="8")
    assert batch_sizes[0] == 8
    assert load(out / "last.pt")["stream"] == {"epoch": 1, "cursor": 2}


@pytest.mark.parametrize("trainer", [policy, value])
@pytest.mark.parametrize("stop", [1, 2, 3], ids=["within-epoch", "after-validation", "at-epoch-border"])
def test_bit_exact_resume(setup, tmp_path, trainer, stop, monkeypatch):
    _, launch = setup
    full, resumed = tmp_path / "full", tmp_path / "partial"
    launch(trainer, full)
    save = ckpt.Checkpoints.save

    class Interrupted(Exception):
        pass

    def stop_at(self, identity, model, opt, sched, stream, state, device, best=None, **kwargs):
        save(self, identity, model, opt, sched, stream, state, device, best, **kwargs)
        if state["step"] == stop:
            raise Interrupted

    with monkeypatch.context() as m:
        m.setattr(ckpt.Checkpoints, "save", stop_at)
        with pytest.raises(Interrupted):
            launch(trainer, resumed)
    saved = load(resumed / "last.pt")
    assert saved["state"]["step"] == stop
    assert saved["stream"] == {"epoch": stop // 3, "cursor": (stop * 2) % 6}
    if stop == 2:
        assert saved["best"]["step"] == 2
    launch(trainer, resumed, "--resume")
    a, b = (load(folder / "last.pt") for folder in (full, resumed))
    for key in ("model", "opt", "sched", "stream", "best", "rng", "stage"):
        assert_bytes(a[key], b[key])
    assert a["state"] | {"wall": 0, "train_s": 0} == b["state"] | {"wall": 0, "train_s": 0}
    log = [json.loads(line) for line in (resumed / "log.jsonl").read_text().splitlines()]
    assert any(row["event"] == "canary" and row["tag"].startswith("step") and row["ok"] for row in log)
    assert any(row["event"] == "canary" and row["tag"] == "resume" and row["ok"] for row in log)
    assert log[-1]["samples"] == b["state"]["step"] * 2


@pytest.mark.parametrize("trainer", [policy, value])
def test_refuses_misaligned_samples_and_missing_last(setup, trainer, tmp_path):
    _, launch = setup
    with pytest.raises(ValueError, match="multiple"):
        launch(trainer, tmp_path / "unaligned", samples="3")
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "log.jsonl").touch()
    with pytest.raises(ValueError, match="no last.pt"):
        launch(trainer, broken, "--resume")


@pytest.mark.parametrize("trainer", [policy, value])
@pytest.mark.parametrize("change", ["args", "code", "train", "provenance", "inputs"])
def test_resume_identity_refusal(setup, trainer, change, tmp_path, monkeypatch):
    paths, launch = setup
    out = tmp_path / "run"
    launch(trainer, out, samples="4")
    extra = []
    if change == "args":
        extra = ["--lr", ".1"]
    elif change == "code":
        monkeypatch.setattr(ckpt, "source_hash", lambda *a: "changed")
        change = "code_sha"
    elif change == "train":
        monkeypatch.setattr(trainer, "train_summary", lambda ids: {"train_ids_sha256": "changed"})
    elif change == "provenance":
        meta = paths["pre"] / "precompute_meta.json"
        meta.write_text(meta.read_text() + "\n")
    else:
        idx = (paths["pre"] if trainer is policy else paths["value"]) / "index.jsonl"
        idx.write_text("".join(reversed(idx.read_text().splitlines(keepends=True))))
        saved_train = load(out / "last.pt")["identity"]["train"]
        monkeypatch.setattr(trainer, "train_summary", lambda ids: saved_train)
    with pytest.raises(ValueError, match=f"{change} differs"):
        launch(trainer, out, "--resume", *extra, samples="4")


@pytest.mark.parametrize("trainer", [policy, value])
def test_best_commit_recovers_and_checks_sha(setup, trainer, tmp_path, monkeypatch):
    _, launch = setup
    out = tmp_path / "run"
    replace = ckpt.os.replace

    def interrupt(src, dst):
        if Path(dst).name == "best.pt":
            raise OSError("interrupted publication")
        return replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(ckpt.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            launch(trainer, out, samples="4")
    assert not (out / "best.pt").exists()
    assert (out / ".best.next.pt").exists()
    launch(trainer, out, "--resume", samples="4")
    best = out / "best.pt"
    info = load(out / "last.pt")["best"]
    assert info == {"step": load(best)["step"], "sha256": ckpt.sha256(best)}
    best.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="best.pt SHA"):
        launch(trainer, out, "--resume", samples="4")


@pytest.mark.parametrize("trainer", [policy, value])
@pytest.mark.parametrize("keep", [0, 1])
def test_incomplete_validation_refused(setup, trainer, keep, tmp_path):
    paths, launch = setup
    idx = (paths["value"] if trainer is value else paths["pre"]) / "index.jsonl"
    rows = idx.read_text().splitlines()
    val, train = [], []
    for row in rows:
        (val if json.loads(row)["split"] == "val_a" else train).append(row)
    idx.write_text("\n".join(train + val[:keep]) + "\n")
    with pytest.raises(ValueError, match="val.*empty|val.*incomplete"):
        launch(trainer, tmp_path / "run", samples="2")


@pytest.mark.parametrize("trainer", [policy, value])
def test_nonfinite_validation_refused(setup, trainer, tmp_path, monkeypatch):
    _, launch = setup
    if trainer is policy:
        old = TinyBrain.loss

        def loss(self, *args):
            if not self.training:
                return {"per_token_nll": torch.tensor([torch.nan])}
            return old(self, *args)

        monkeypatch.setattr(TinyBrain, "loss", loss)
    else:
        monkeypatch.setattr(value, "predict", lambda *a: np.full(4, np.nan))
    with pytest.raises(ValueError, match="non-finite validation"):
        launch(trainer, tmp_path / "run", samples="2")


def test_policy_selects_without_bf16(setup, tmp_path, monkeypatch):
    _, launch = setup
    old = policy.evaluate
    seen = []

    def evaluate(*args, bf16=False):
        seen.append(bf16 if len(args) == 4 else args[4])
        return old(*args[:4], bf16)

    monkeypatch.setattr(policy, "evaluate", evaluate)
    launch(policy, tmp_path / "run", "--bf16", samples="2")
    assert seen == [False]


@pytest.mark.parametrize("trainer", [policy, value])
@pytest.mark.parametrize("failure", ["end", "step1"])
def test_canary_binding_and_publication(setup, trainer, failure, tmp_path, monkeypatch):
    _, launch = setup
    with pytest.raises(ValueError, match="canaries-sha differs"):
        launch(trainer, tmp_path / "wrong-sha", samples="2", sha_arg="wrong")
    with pytest.raises(ValueError, match="both canary directions"):
        launch(trainer, tmp_path / "one-direction", "--canaries-smoke-good-only", samples="2")
    popen = subprocess.Popen

    def miss_check(cmd, *args, **kwargs):
        proc = popen(cmd, *args, **kwargs)
        if any(str(arg).endswith("/canary_check.py") for arg in cmd) and f"_{failure}.json" in kwargs["stdout"].name:
            if failure == "end":
                assert load(tmp_path / "miss" / "best.pt")["usable"] is False
            kwargs["stdout"].seek(0)
            kwargs["stdout"].truncate()
            kwargs["stdout"].write('{"ok": false, "misses": ["bad canary"]}')
            proc.returncode = 2
        return proc

    with monkeypatch.context() as m:
        m.setattr(subprocess, "Popen", miss_check)
        with pytest.raises(SystemExit) as err:
            launch(trainer, tmp_path / "miss", samples="2" if failure == "end" else "8")
        assert err.value.code == 4
        assert load(tmp_path / "miss" / "best.pt")["usable"] is False


@pytest.mark.parametrize("trainer", [policy, value])
@pytest.mark.parametrize("interval", ["0", "3600"])
def test_canaries_follow_timed_checkpoints_not_new_bests(setup, trainer, interval, tmp_path, monkeypatch):
    _, launch = setup
    out = tmp_path / "run"
    scores = iter([4., 3., 2., 1.])
    if trainer is policy:
        monkeypatch.setattr(policy, "evaluate", lambda *a, **kw: next(scores))
    else:
        monkeypatch.setattr(value, "value_selection", lambda *a: (next(scores), True))
    original = subprocess.Popen
    started = []

    def popen(cmd, *args, **kwargs):
        proc = original(cmd, *args, **kwargs)
        if any(str(arg).endswith("/canary_check.py") for arg in cmd):
            tag = Path(kwargs["stdout"].name).stem.split("_", 2)[-1]
            started.append(tag)
            if tag == "end":
                assert load(out / "best.pt")["usable"] is False
            if tag.startswith("step"):
                # Keep the check in flight through further evaluations and timed checkpoints.
                proc.poll = lambda: None
                wait = proc.wait

                def wait_at_end(timeout=None):
                    assert load(out / "last.pt")["state"]["step"] == 4
                    return wait(timeout=timeout)

                proc.wait = wait_at_end
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    launch(trainer, out, samples="8", interval=interval)
    assert started == (["launch", "step1", "end"] if interval == "0" else ["launch", "end"])
    assert load(out / "best.pt")["usable"] is True


def test_blocking_canaries_do_not_consume_policy_box(setup, tmp_path, monkeypatch):
    _, launch = setup
    clock = 0.0
    popen = subprocess.Popen

    def slow_check(cmd, *args, **kwargs):
        nonlocal clock
        if any(str(arg).endswith("/canary_check.py") for arg in cmd):
            clock += 3600
        return popen(cmd, *args, **kwargs)

    monkeypatch.setattr(policy.time, "monotonic", lambda: clock)
    monkeypatch.setattr(subprocess, "Popen", slow_check)
    out = tmp_path / "box"
    launch(policy, out, "--box-h", ".01", samples="4", interval="3600")
    assert load(out / "last.pt")["state"]["step"] == 2
    assert load(out / "last.pt")["state"]["wall"] == 0


@pytest.mark.parametrize("trainer", [policy, value])
def test_resume_recovers_interrupted_end_publication(setup, trainer, tmp_path, monkeypatch):
    _, launch = setup
    out = tmp_path / "run"
    replace = ckpt.os.replace

    def interrupt(src, dst):
        if Path(dst).name == "best.pt" and load(src)["usable"]:
            raise OSError("interrupted certification")
        return replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(ckpt.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted certification"):
            launch(trainer, out, samples="2")
    best = out / "best.pt"
    pending = out / ".best.next.pt"
    assert load(best)["usable"] is False
    assert load(pending)["usable"] is True
    assert load(out / "last.pt")["best"]["sha256"] == ckpt.sha256(pending)
    before = load(best)["model"]
    popen = subprocess.Popen

    def check_resume(cmd, *args, **kwargs):
        if any(str(arg).endswith("/canary_check.py") for arg in cmd):
            assert load(best)["usable"] is False
        return popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", check_resume)
    launch(trainer, out, "--resume", samples="2")
    assert not pending.exists()
    assert ckpt.sha256(best) == load(out / "last.pt")["best"]["sha256"]
    assert load(best)["usable"] is True
    assert_bytes(load(best)["model"], before)


@pytest.mark.parametrize("trainer", [policy, value])
def test_checkpoint_stage_and_policy_sha(setup, trainer, tmp_path):
    paths, launch = setup
    out = tmp_path / "ok"
    launch(trainer, out, samples="2")
    for name in ("best.pt", "last.pt"):
        z = load(out / name)
        assert z["stage"] == ("policy" if trainer is policy else "value")
        if name == "best.pt":
            assert z["usable"] is True
        if trainer is value:
            assert z["policy_sha256"] == ckpt.sha256(paths["policy.pt"])


def test_nested_cell_balanced_subsets():
    rows = [{"id": f"{kind}/8/plain/{n}"} for kind, size in (("tree", 9), ("arch", 3)) for n in range(size)]
    chosen = [ckpt.program_subset(list(reversed(rows)), n) for n in range(1, 13)]
    assert all(after[:-1] == before for before, after in zip(chosen, chosen[1:]))
    assert all(sum(r["id"].startswith("arch") for r in chosen[end - 1]) == end // 4 for end in (4, 8, 12))
    assert ckpt.program_subset(rows, 12) == chosen[-1]


def test_spearman_and_selection_reject_undefined_ranks():
    assert value._spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(np.sqrt(3) / 2)
    assert value._spearman([1, 1], [0, 1]) is None
    assert value._spearman([0, 1], [1, 1]) is None
    assert value.value_selection(np.array([1., 1.]), np.array([1., 1.]), [[0, 1]]) == (0., False)


def test_constant_value_predictions_do_not_create_best(setup, tmp_path, monkeypatch):
    _, launch = setup
    monkeypatch.setattr(value, "predict", lambda *a: np.full(4, .5, dtype=np.float32))
    out = tmp_path / "constant_value"
    with pytest.raises(ValueError, match="no selectable value checkpoint"):
        launch(value, out, samples="2")
    assert not (out / "best.pt").exists()


def test_value_query_has_no_weight_decay():
    model = TinyBrain()
    model.weight.requires_grad_(False)
    groups = value.value_param_groups(model, .05)
    assert any(p is model.value_q for p in groups[1]["params"])
    assert groups[1]["weight_decay"] == 0


def test_value_resume_refuses_changed_policy(setup, tmp_path):
    paths, launch = setup
    out = tmp_path / "value_run"
    launch(value, out, samples="2")
    z = load(paths["policy.pt"])
    z["step"] = 100
    torch.save(z, paths["policy.pt"])
    with pytest.raises(ValueError, match="policy SHA differs"):
        launch(value, out, "--resume", samples="2")


@pytest.mark.parametrize("setup", [100], indirect=True)
@pytest.mark.parametrize("case", ["recorded", "unlisted", "over_limit"])
def test_value_validation_honors_only_documented_skips(setup, tmp_path, case):
    paths, launch = setup
    idx = paths["value"] / "index.jsonl"
    removed = {"arch/8/plain/3"}
    if case == "over_limit":
        removed.add("arch/8/plain/4")
    rows = [line for line in idx.read_text().splitlines() if json.loads(line)["id"] not in removed]
    idx.write_text("\n".join(rows) + "\n")
    meta_path = paths["value"] / "value_meta.json"
    meta = json.loads(meta_path.read_text())
    if case != "unlisted":
        meta["skipped"] = {rid: {"split": "val_a", "reason": "no_children"} for rid in removed}
    meta_path.write_text(json.dumps(meta))
    out = tmp_path / "skipped"
    if case == "unlisted":
        with pytest.raises(ValueError, match="unlisted missing"):
            launch(value, out, samples="2")
    elif case == "over_limit":
        with pytest.raises(ValueError, match="more than 1%"):
            launch(value, out, samples="2")
    else:
        launch(value, out, samples="2")
        events = [json.loads(row) for row in (out / "log.jsonl").read_text().splitlines()]
        start = next(row for row in events if row["event"] == "start")
        assert start["val_a_skipped"] == 1
        assert start["val_children"] == 198


def test_value_box_stops_after_selectable_checkpoint(setup, tmp_path, monkeypatch):
    _, launch = setup
    clock = [0.0]
    predict = value.predict

    def advance(*args, **kwargs):
        result = predict(*args, **kwargs)
        clock[0] += 100
        return result

    monkeypatch.setattr(value.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(value, 'predict', advance)
    out = tmp_path / 'value-box'
    launch(value, out, '--box-h', '.01', samples='20', interval='3600')
    rows = [json.loads(line) for line in (out / 'log.jsonl').read_text().splitlines()]
    assert any(row['event'] == 'box_overrun' for row in rows)
    assert load(out / 'last.pt')['state']['step'] < 10


@pytest.mark.parametrize('trainer', [policy, value])
def test_train_time_excludes_evaluation(setup, tmp_path, monkeypatch, trainer):
    _, launch = setup
    clock = [0.0]
    monkeypatch.setattr(trainer.time, 'monotonic', lambda: clock[0])
    evaluation = 'evaluate' if trainer is policy else 'predict'
    evaluate = getattr(trainer, evaluation)
    step = torch.optim.AdamW.step

    def slow_eval(*args, **kwargs):
        clock[0] += 50
        return evaluate(*args, **kwargs)

    def timed_step(*args, **kwargs):
        clock[0] += 2
        return step(*args, **kwargs)

    monkeypatch.setattr(trainer, evaluation, slow_eval)
    monkeypatch.setattr(torch.optim.AdamW, 'step', timed_step)
    out = tmp_path / 'timed'
    launch(trainer, out, '--fixed-steps', samples='6', interval='3600')
    rows = [json.loads(line) for line in (out / 'log.jsonl').read_text().splitlines()]
    assert [r['train_s'] for r in rows if r['event'] == 'eval'] == [2, 4, 6]
    assert rows[-1]['train_s'] == 6


def test_d58_value_selection_accepts_undefined_rank_metrics(setup, tmp_path, monkeypatch):
    _, launch = setup
    monkeypatch.setattr(value, "predict", lambda *a: np.full(4, .5, dtype=np.float32))
    out = tmp_path / 'mse-only'
    launch(value, out, '--select-mse-only', '--fixed-steps', samples='8', interval='3600')
    saved = load(out / 'best.pt')
    assert saved['step'] == 1 and saved['usable'] is True
    assert load(out / 'last.pt')['state']['step'] == 4
    assert json.loads((out / 'report_val.json').read_text())['within_sibling_spearman'] is None
