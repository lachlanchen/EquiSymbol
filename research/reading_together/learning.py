"""Use the same block plan as Shared. The only targets added are native decisions."""

from copy import deepcopy
import torch
from safetensors.torch import load_file
from research.shared_turns import learning as old
from research.shared_turns.learning import (
    l as l,
    source as source,
    prior as prior,
    model as model,
)
from equisymbol import reading_together as law, window_reader
from . import study as s

EPOCHS = old.EPOCHS
validate = old.validate


def arrange(pin):
    assert pin == s.COURSE
    lessons, steps, conf = old.arrange(pin)
    pre = s.previous.read(
        "preflight", "7975755a5a334b0e1b7200b4e8b102f92fbd8d8150f80385d2e06af109e3ea41"
    )
    assert pre["verified"] and pre["plan"] == conf and len(steps) == 35835
    return lessons, steps, conf


def base():
    source = l.s.read("words", s.DIALOGUE)
    assert source["verified"]
    return l.s.file(source, "words.safetensors"), source["terminal"]


def dependencies():
    return [
        *old.dependencies(),
        s.previous.R / "learning.py",
        s.previous.path("preflight"),
        l.s.path("words"),
        "equisymbol/window_reader.py",
        base()[0],
    ]


def setup(arm, device="cuda"):
    if arm not in s.ARMS:
        raise ValueError("Unknown objective")
    where, signature = base()
    net = l.initial("cpu")
    net.load_state_dict(load_file(str(where)), strict=True)
    assert source.signature(net) == signature
    teachers = None
    if arm != "warm":
        fixed = deepcopy(net)
        articles = window_reader.Reader(deepcopy(net.base))
        articles.load_state_dict(load_file(str(l.STATE)), strict=True)
        teachers = tuple(
            z.eval().requires_grad_(False).to(device) for z in (fixed, articles)
        )
    net.to(device).train().requires_grad_(True)
    torch.manual_seed(s.SEED)
    return net, teachers


@torch.no_grad()
def conserve(net, teachers, lessons, probes):
    out = []
    net.eval()
    for z, meta in probes:
        features, y, _, labels = lessons[z.part].bring(z.block)
        weights, members, _, _ = y
        teacher = teachers[z.part]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            study = net(*features)
            example = teacher(*features)
        objective = law.teaching(
            study, example, y, labels, article=bool(z.part), locations=True
        )
        assert torch.isfinite(objective).all() and (objective >= -1e-4).all()
        A = law.distribution(study, weights, members, "student")
        B = law.distribution(example, weights, members, "joint" if z.part else "words")
        errors = []
        for u in (A, B):
            wi = u.weights.softmax(-1)
            inside = u.logits.softmax(-1).sum(-1)
            reconstructed = (wi * inside[members.clamp_min(0)]).sum(-1)
            branch = u.branches.exp()
            marginal = reconstructed * branch[:, 0] + branch[:, 1:].sum(-1)
            checks = (branch.sum(-1), reconstructed, marginal)
            errors.extend(float((item - 1).abs().max()) for item in checks)
        assert max(errors) < 1e-5
        out.append(
            dict(**meta, max_error=max(errors), teaching=objective.sum(0).tolist())
        )
    net.train()
    return out


def update(net, teachers, opt, lessons, step, i, total, arm):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = source.ramp(i, total) * group["peak"]
    part = step.part
    batch = step.block
    features, y, order, labels = lessons[part].bring(batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if teachers:
            with torch.no_grad():
                target = teachers[part](*features)
        student = net(*features)
    outcome = model.objective(student, y, labels, order=order, shared=True)[
        batch.skip :
    ]
    answer, place, script = outcome.sum(0).unbind(0)
    if teachers:
        instruction = law.teaching(
            student, target, y, labels, article=bool(part), locations=arm == "full"
        )
        coarse, exact = instruction[batch.skip :].sum(0).unbind(0)
    else:
        coarse = exact = answer.new_zeros(())
    loss = (answer + 0.25 * place + 0.05 * script + coarse + exact) / 12
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack((answer, place, script, norm, loss, coarse, exact)).detach()
