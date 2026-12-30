"""A matched objective change, with original visual history and actions."""

import os
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file, save

from research.turn_memory import learning as l, train as previous
from . import study as s
from .study import c


def distributed(logits, sites, labels, arm):
    """Per-turn proper scoring rule on owned sites. Rows without a label are inert."""
    if arm not in s.TREATMENTS:
        raise ValueError("Unknown rule")
    begin, end = labels[:, 0], labels[:, 1]
    inside = (
        (sites[None, :] >= begin[:, None])
        & (sites[None, :] < end[:, None])
        & (begin >= 0)[:, None]
    )
    width = inside.sum(1).clamp_min(1).to(logits.dtype)
    logp = logits.log_softmax(1)
    negative = -logp.masked_fill(~inside, 0.0).sum(1)
    return negative / (width if arm == "flat" else 8 * width.sqrt())


def update(net, opt, lesson, step, i, total, arm):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = l.source.ramp(i, total) * g["peak"]
    features, y, order, labels = lesson.bring(step)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        values = net(*features)
    parts = l.attn.objective(values, order, y, labels, False)[step.skip :]
    nll, _, ll = parts.sum(0).unbind(0)
    _, logits = l.attn.assemble(values, order)
    focus = distributed(logits, order.page, labels, arm)[step.skip :].sum()
    loss = (nll + 0.25 * focus + 0.05 * ll) / 12
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack((nll.detach(), focus.detach(), ll.detach(), norm, loss.detach()))


def setup(arm, control, config):
    target = s.W / arm
    target.mkdir()
    bank = target / "course"
    bank.mkdir()
    result = {}
    for i, item in enumerate(config["bank"]):
        f = "course/bank-%02d.eqg" % i
        assert control["course"] == c.sha(s.previous.path("course"))
        path = c.check(s.previous.W / f, item["sha256"])
        out = target / f
        os.link(path, out)
        assert path.samefile(out)
        result[arm + "/" + f] = item["sha256"]
    return result


def fit(pin, arm, *pins):
    assert arm in s.TREATMENTS and __debug__
    parent = s.previous.read("words", pin)
    pre = s.previous.read("preflight", parent["pin"])
    assert pre["verified"] and parent["verified"]
    config = s.previous.read("course", pre["course"])
    assert parent["course"] == pre["course"]
    links = [
        s.previous.path("words"),
        s.previous.path("preflight"),
        s.R / "train.py",
        s.INK,
        "tests/test_marked_support.py",
    ]
    for j, (key, h) in enumerate(
        zip(s.TREATMENTS[: s.TREATMENTS.index(arm)], pins, strict=True)
    ):
        check = s.read(key, h)
        assert (
            check["pin"] == pin
            and check["previous"] == list(pins[:j])
            and check["verified"]
        )
        links.append(s.path(key))
    t, b = s.begin(arm, *l.dependencies(), *links, gpu=True)
    board = s.energy.energy()
    lesson, steps, config_plan = previous.arrange(pre["course"], "words")
    assert parent["plan"] == pre["arms"]["words"]["plan"] == config_plan
    assert config_plan["updates"] == 26957 and config_plan["exposures"] == 322302
    bank = setup(arm, parent, config)
    config = config_plan
    net = l.initial("cuda")
    assert (
        l.source.signature(net) == pre["initial"]
        and previous.parameters(net) == pre["parameters"]
    )
    opt = l.optimizer(net)
    state = arm + "/words.safetensors"
    trace = arm + "-loss.npy"
    assert not any((s.W / f).exists() for f in (state, trace))
    log = torch.empty((len(steps), 5), device="cuda")
    torch.cuda.synchronize()
    begun = perf_counter()
    first = count = 0
    visits = np.zeros(lesson.n, "i4")
    for i, step in enumerate(steps):
        log[i] = update(net, opt, lesson, step, i, len(steps), arm)
        visits[step.live] += 1
        count += len(step.live)
        if i == 0 or not ((i + 1) % 384) or i + 1 == len(steps):
            values = log[first : i + 1].cpu().numpy()
            assert np.isfinite(values).all() and (values[:, 3] > 0).all()
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - begun, 2),
                *[round(float(v) / count, 4) for v in values[:, :2].sum(0)],
                round(float(values[:, 3].max()), 4),
                flush=True,
            )
            first = i + 1
            count = 0
    table = log.cpu().numpy().copy()
    elapsed = perf_counter() - begun
    assert np.isfinite(table).all() and np.all(visits == l.EPOCHS)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    before = l.source.signature(net)
    assert before != pre["initial"]
    net.eval().cpu()
    files = {
        **bank,
        trace: c.install(s.W / trace, lambda f: np.save(f, table, allow_pickle=False)),
        state: c.install(s.W / state, lambda f: f.write(save(net.state_dict()))),
    }
    new = l.initial("cpu").eval()
    new.load_state_dict(load_file(str(c.check(s.W / state, files[state]))), strict=True)
    assert before == l.source.signature(new)
    with torch.inference_mode():
        step = steps[0].batch
        (f, q), _ = lesson.read(lesson.batch([int(step.documents[0])]))
        x = l.m.Field(*(v.cpu() for v in f))
        r = q.cpu()
        a = l.attn.summary(net(x, r))
        assert torch.equal(a, l.attn.summary(new(x, r))) and torch.isfinite(a).all()
        restored = c.digest(a.numpy().tobytes())
    epochs = []
    k = 0
    for size in config["steps"]:
        block = table[k : k + size]
        epochs.append(
            dict(
                means=(block[:, :3].sum(0, dtype="f8") / lesson.n).tolist(),
                max_gradient=float(block[:, 3].max()),
            )
        )
        k += size
    assert k == len(table)
    s.finish(
        arm,
        t,
        b,
        board=board,
        initial=pre["initial"],
        parameters=pre["parameters"],
        previous=list(pins),
        course=pre["course"],
        pin=pin,
        plan=config,
        seconds=elapsed,
        restored=restored,
        files=files,
        epochs=epochs,
        terminal=before,
        verified=True,
    )


if __name__ == "__main__":
    fit(*sys.argv[1:])
