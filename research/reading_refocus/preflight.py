"""Check the paired geometry, support, gradients and measured GPU budget."""

import sys
import numpy as np
import torch
from research.ink_span import optics
from . import focus as f, study as s, lines
from .study import c

SUPPORT = [s.R / "focus.py", s.R / "lines.py", s.R / "preflight.py", s.path("course")]


def gradients(p, t, d):
    x = p.detach().clone().requires_grad_(True)
    r = x.softmax(-1)
    loss = f.error(r, t, d).mean()
    first, second = torch.autograd.grad(loss, (r, x))
    a, b = f.pullback(r.detach(), t, d)
    errors = {}
    for k, pred, actual in (("probability", a, first), ("logit", b, second)):
        delta = (pred - actual).abs().max().item()
        assert delta < 1e-12
        errors[k] = delta
    return errors


def verify(optics_bank, batch):
    n, m = batch["site"].shape
    centers = batch["site"] * 4 + batch["shift"]
    assert (centers[:, 1:] - centers[:, :-1] >= 6).all()
    assert (batch["occupied"].sum(-1) == m).all()
    assert (batch["last"] <= optics.WIDTH).all()
    assert batch["clean"].any() and batch["erased"].any()
    assert torch.equal(
        batch["original"].reshape(n, 32, m, 32).transpose(1, 2),
        optics_bank.tiles[0, batch["label"]],
    )
    # Independently recut the unmodified controls from the generated page.
    hw = {k: v.cpu().numpy() for k, v in batch.items()}
    tiles = optics_bank.tiles[batch["face"], batch["label"]].cpu().numpy()
    seen = 0
    for i in range(n):
        if not hw["clean"][i, 0]:
            continue
        for j in range(m):
            w = int(hw["width"][i, j])
            x = 4 * int(hw["site"][i, j]) + int(hw["shift"][i, j]) - w // 2
            assert np.array_equal(tiles[i, j, :, :w], hw["gray"][i, :, x : x + w])
            seen += 1
    return dict(
        control_cells=seen, marks=n * m, masked=int((batch["erased"] > 0).sum())
    )


def main(pin):
    tick, b = s.begin("preflight", *SUPPORT, gpu=True)
    meta = s.read("course", pin)
    f.setup(s.SEEDS[0])
    initial = s.old.energy()
    teacher, reader, bank, origin = f.load("cuda")
    group = lines.Library.load(meta, "cuda")
    assert origin["eye"] == s.sources()[0]["state"]
    assert f.fingerprint(reader) == f.fingerprint(teacher)
    original = f.fingerprint(teacher)
    batch = lines.sample(group)
    sample = verify(group.bank, batch)
    reader.eval()
    with torch.no_grad():
        y = f.teachers(teacher, bank, batch, False)
        _, q = reader(batch["gray"])
        scores = f.probabilities(reader, optics.gather(q, batch["site"]))
    errors = gradients(scores[0, :12].double(), y[0, :12].double(), bank.double())
    direct, items = optics.cost(
        reader, dict(batch, valid=torch.ones(s.LINES, dtype=torch.bool, device="cuda"))
    )
    baseline, _ = f.objective(reader, teacher, bank, batch, "labels", False)
    assert torch.equal(direct, baseline)
    del direct, items, baseline
    optimizer = torch.optim.AdamW(
        [p for p in reader.parameters() if p.requires_grad], fused=True
    )
    results = {}
    for arm in s.ARMS:
        reader.load_state_dict(teacher.state_dict())
        optimizer.state.clear()
        optimizer.zero_grad(set_to_none=True)
        reader.train()
        loss, counters = f.objective(reader, teacher, bank, batch, arm)
        loss.backward()
        grad = [x for x in reader.parameters() if x.requires_grad]
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in grad)
        assert all(x.grad is None for x in teacher.parameters())
        norm = torch.nn.utils.clip_grad_norm_(grad, 3.0, error_if_nonfinite=True)
        optimizer.step()
        assert f.fingerprint(reader) != original and torch.equal(
            reader.basis, teacher.basis
        )
        results[arm] = dict(
            loss=loss.item(),
            supervised=counters[1].item(),
            latent=counters[2].item(),
            norm=norm.item(),
        )
    assert len(set(d["supervised"] for d in results.values())) == 1
    assert results["partner"]["latent"] != results["focus"]["latent"]
    assert results["labels"]["latent"] == results["focus"]["latent"]
    reader.load_state_dict(teacher.state_dict())
    assert f.fingerprint(reader) == f.fingerprint(teacher) == original
    s.publish(
        "preflight",
        tick,
        b,
        board=s.board(initial),
        initial=original,
        course=pin,
        model=origin,
        probe=results,
        reset=True,
        first_sample=sample,
        steps=s.STEPS,
        params=f.counts(reader),
        gradient=errors,
        bank=c.digest(bank.cpu().numpy().tobytes()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
