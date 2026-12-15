"""Step-7 training speed: compare to scalar GRU steps and the pre-change loss."""
import hashlib
from pathlib import Path

import pytest
import torch
import torch.nn.functional as Fn

from polyzero import ir
from polyzero.config import load_config
from polyzero.model import brain_v1, fields as F
from polyzero.model.brain_v1 import BrainV1, make
from polyzero.model.legality import masked_log_softmax
from polyzero.model.samples import collate, program_samples

CFG = load_config()
EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml"))


@pytest.fixture(scope="module")
def batch():
    assert len(EXAMPLES) == 7
    return collate([s for path in EXAMPLES for s in program_samples(ir.load(path), CFG)[0]])


def _model(preset="small"):
    torch.manual_seed(0)
    model = BrainV1(CFG, d=64, layers=2, heads=4) if preset == "small" else make(preset, CFG)
    # At initialization these are all zero, which would hide missing or misindexed residuals.
    with torch.no_grad():
        for v in model.res_vec.values():
            v.normal_(std=0.1)
    return model


@pytest.mark.parametrize("preset", ["small", "nano5"])
def test_all_positions_states_loss_and_gradients(batch, preset):
    b, y, masks = batch
    model = _model(preset)
    rows = b["open_rows"]
    ref = torch.stack([model.open_state_of(r) for r in rows])
    with torch.no_grad():
        got = model.open_states_batch(rows)
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=0)
        assert torch.count_nonzero(got[[not r for r in rows]]) == 0

    # An explicit state bypasses the new path, including for backward.
    old = _loss_before(model, dict(b, open_state=ref), y, masks)["total"]
    old.backward()
    grads = {name: p.grad for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    sizes = []
    hook = model.gru.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0])))
    loss = model.loss(b, y, masks)["total"]
    hook.remove()
    assert sizes == [sum(len(r) > t for r in rows) for t in range(max(map(len, rows)))]
    torch.testing.assert_close(loss, old, atol=0, rtol=1e-6)
    loss.backward()
    for name, p in model.named_parameters():
        want = grads[name]
        if want is None:
            assert p.grad is None, name
        else:
            assert p.grad is not None, name
            diff = (p.grad - want).norm()
            assert diff <= 1e-4 * want.norm(), (name, diff, want.norm())


def test_empty_and_part_reset(batch):
    model = _model()
    rows = max(batch[0]["open_rows"], key=len)
    assert torch.equal(model.open_states_batch([[], []]), torch.zeros(2, model.d))
    with pytest.raises(AssertionError):
        model.open_states_batch([rows + rows[:1]])  # PART inside an open part
    with pytest.raises(AssertionError):
        model.open_states_batch([rows[1:]])  # missing initial PART


@torch.no_grad()
def test_low_precision_gru_update_in_mixed_batch(batch):
    # CUDA autocast can return bf16 from GRUCell even when the initial state is fp32.
    model = _model()
    part = next(r for r in batch[0]["open_rows"] if len(r) == 1)
    want = model.open_state_of(part).bfloat16().float()
    model.gru.register_forward_hook(lambda _, args, out: out.bfloat16())
    got = model.open_states_batch([[], part])
    assert torch.equal(got, torch.stack([torch.zeros_like(want), want]))


@torch.no_grad()
def test_checkpoint_round_trip(batch, tmp_path):
    model = _model().eval()
    # Sorted state_dict keys of the original d=64, layers=2 model at fe00b4d.
    keys = "\n".join(sorted(model.state_dict())).encode()
    assert hashlib.sha256(keys).hexdigest() == "af617d6b06d044fb3c9a25ebdb3a0a171d05bbb11715356856ad85af15db9fab"
    path = tmp_path / "policy.pt"
    torch.save(model.state_dict(), path)
    restored = BrainV1(CFG, d=64, layers=2, heads=4).eval()
    restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    for got, want in zip(restored(batch[0]), model(batch[0])):
        assert torch.equal(got, want)


@torch.no_grad()
def test_autocast_uses_fp32_loss_inputs_and_nll(batch, monkeypatch):
    model = _model()

    def guard(module, name):
        fn = getattr(module, name)

        def checked(logits, *args, **kwargs):
            assert logits.dtype == torch.float32, name
            return fn(logits, *args, **kwargs)

        monkeypatch.setattr(module, name, checked)

    guard(brain_v1, "masked_log_softmax")
    guard(Fn, "cross_entropy")
    guard(Fn, "huber_loss")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model.loss(*batch)
    assert all(v.dtype == torch.float32 for v in out.values())
    per = out["per_token_nll"]
    assert torch.isfinite(per).all()
    assert not torch.equal(per, per.bfloat16().float())


@torch.no_grad()
def test_fp32_loss_bytes_with_identical_gru_input(batch):
    b, y, masks = batch
    model = _model()
    b = dict(b, open_state=torch.stack([model.open_state_of(r) for r in b["open_rows"]]))
    old = _loss_before(model, b, y, masks)
    got = model.loss(b, y, masks)
    assert got.keys() == old.keys()
    for key, want in old.items():
        assert got[key].dtype == want.dtype and got[key].shape == want.shape, key
        assert got[key].numpy().tobytes() == want.numpy().tobytes(), key


# Frozen BrainV1.loss from fe00b4d. Keep the original reductions and indexing so the byte
# comparison is independent of CPU architecture, thread count and PyTorch version.
def _loss_before(self, b, y, masks=None):
    """Teacher-forced loss of one target token per sample. y: type (B,) long; fields {key: (class (B,) long, -1 =
    absent, residual (B,) float)} keyed by (typ, field) as flatten() names them; first (B,) bool = first PART
    position, parts (B,) long = the program's part count. masks: {"token": (B,9)} | {(typ, key): (B,n)} bool."""
    masks = masks or {}
    s, keys, _, _ = self(b)
    out = {}
    tm = masks.get("token", torch.ones(len(s), len(F.TYPES), dtype=torch.bool, device=s.device))
    tok_nll = -masked_log_softmax(self.token_head(s), tm).gather(1, y["type"][:, None])[:, 0]
    out["token"] = tok_nll.mean()
    per = tok_nll.detach().clone()  # per-sample policy NLL summed over the token's fields (selection rule)
    ce, hub, n_ce, n_res = s.new_zeros(()), s.new_zeros(()), 0, 0
    for ti, typ in enumerate(F.TYPES):
        rows = y["type"] == ti
        if not rows.any():
            continue
        sel_key = self.selector(typ)
        sel = y["fields"].get((typ, sel_key), (None,))[0] if sel_key else None
        h0 = self.field_state(s, typ)  # the selector itself is predicted without its own answer
        h = h0 if sel is None else self.field_state(s, typ, sel.clamp(min=0))
        for ty, key, n, has_r, _ in F.head_specs(self.t):
            if ty != typ or (typ, key) not in y["fields"]:
                continue
            cls, res = y["fields"][(typ, key)]
            use = rows & (cls >= 0)
            if not use.any():
                continue
            if key == "parent":
                lp = self.pointer_logits(h, keys, b["part_pad"])
                target = torch.where(cls == self.pmax, torch.zeros_like(cls), cls + 1)
                m = masks.get((typ, key))
                if m is not None:  # legality layout: part k at k, root at parts_max -> root first
                    m = torch.cat([m[:, self.pmax:], m[:, :lp.shape[1] - 1]], 1)
                lsm = masked_log_softmax(lp, torch.isfinite(lp) if m is None else (m & torch.isfinite(lp)))
                ce = ce - lsm[use, target[use]].sum()
                per[use] -= lsm[use, target[use]].detach()
                n_ce += int(use.sum())
                continue
            coarse = None
            if key.endswith(".fine"):
                coarse = y["fields"][(typ, key.replace(".fine", ".coarse"))][0].clamp(min=0)
            logits, r = self.field_logits(h0 if key == sel_key else h, typ, key, coarse)
            m = masks.get((typ, key), torch.ones_like(logits, dtype=torch.bool))
            lsm = masked_log_softmax(logits[use], m[use])
            ce = ce - lsm.gather(1, cls[use, None]).sum()
            per[use] -= lsm.gather(1, cls[use, None])[:, 0].detach()
            n_ce += int(use.sum())
            if has_r and r is not None:
                pred = r[use].gather(1, cls[use, None])[:, 0]
                hub = hub + Fn.huber_loss(pred, res[use].clamp(-0.5, 0.5), reduction="sum", delta=0.1)
                n_res += int(use.sum())
    out["fields"] = ce / max(n_ce, 1)
    out["residual"] = hub / max(n_res, 1)
    first = y.get("first")
    if first is not None and first.any():
        out["blueprint"] = Fn.cross_entropy(self.blueprint(s[first]), (y["parts"][first] - 1).clamp(0, self.pmax - 1))
    else:
        out["blueprint"] = s.new_zeros(())
    out["total"] = out["token"] + out["fields"] + out["residual"] + 0.1 * out["blueprint"]
    out["per_token_nll"] = per
    return out
