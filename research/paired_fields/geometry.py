"""Question-only states from real and blank images at the same resolution."""

from contextlib import nullcontext
import sys

import torch
from safetensors.torch import save
from equisymbol.visual_dialogue import network, prompt, surface
from research.follow_ink import machine as m
from . import generate as g, reuse, learning, closure
from .study import R, E, W, c, ARMS, read, plan, begin, close

PATH = W / "visual-control.safetensors"
SOURCES = ("intact", "white")


def grid(cards):
    names = [r["key"] for r in cards]
    report = [r["lang"] for r in cards]
    if (
        len(cards) != 2864
        or len(set(names)) != 179
        or any(
            len(set(names[k : k + 16])) != 1
            or report[k : k + 16] != ["en"] * 8 + ["zh"] * 8
            for k in range(0, len(names), 16)
        )
        or [r["view"] for r in cards] != list(range(8)) * 358
        or any("y" in r for r in cards)
    ):
        raise ValueError("Wrong receipt projection")
    return c.digest(c.orjson.dumps([[r["key"], r["lang"], r["view"]] for r in cards]))


def empty(args):
    return {**args, "pixel_values": torch.ones_like(args["pixel_values"])}


@torch.inference_mode()
def produce(bank, trunk, deltas, cards):
    modes = torch.empty((2, 3, len(cards)), dtype=torch.long)
    counts = torch.empty_like(modes)
    vectors = torch.empty((*modes.shape, 2048), dtype=torch.bfloat16)
    hits = misses = 0
    for i in range(0, len(cards), 8):
        caches = [reuse.Images(trunk), reuse.Images(trunk)]
        for j in range(i, i + 8, 2):
            sub = cards[j : j + 2]
            reqs = [bank.prompt(s["student"]) for s in sub]
            step, _, _ = prompt.batch(trunk, reqs, device=trunk.device, pad_to=8)
            for k, z in enumerate(caches):
                h = z.encode(step if k == 0 else empty(step))
                for idx, arm in enumerate(ARMS):
                    delta = deltas[arm]
                    with delta.apply_to(trunk) if delta is not None else nullcontext():
                        out = network.complete(trunk, h, step["position_ids"])
                        last = learning.first(out, sub).to(out.dtype)
                        scores = network.projector(trunk, last).float().cpu().numpy()
                    if last.dtype != vectors.dtype or not torch.isfinite(last).all():
                        raise ArithmeticError("Invalid pre-answer representation")
                    vectors[k, idx, j : j + 2].copy_(last)
                    for offset, logit in enumerate(scores):
                        pen = surface.Surface()
                        modes[k, idx, j + offset] = pen.step(logit)
                        counts[k, idx, j + offset] = pen.path[0].ties
                    del last, out
                del h
        hits += sum(z.hits for z in caches)
        misses += sum(z.misses for z in caches)
        del caches, z, step
        if i % 128 == 0:
            print("contrast", i + 8, len(cards), hits, misses, flush=True)
    if torch.any(counts < 1):
        raise ArithmeticError("Missing visual actions")
    return dict(first=modes, ties=counts, hidden=vectors), dict(
        hits=hits, misses=misses
    )


def run(pin, rule):
    tick = begin("geometry", 20)
    if PATH.exists():
        raise FileExistsError(PATH)
    c.check(E / "geometry.md", rule)
    code = plan(
        E / "geometry.md",
        E / "proof.json",
        "research/formal/PairSight.lean",
        R / "geometry.py",
        R / "geometry_score.py",
        R / "learning.py",
        R / "messages.py",
        R / "reuse.py",
        R / "closure.py",
        R / "project.py",
        R / "generate.py",
        *m.FILES,
    )
    bank, _ = closure.authenticated(pin)
    seal = read("freeze", pin)
    updates = g.matched(*seal["weights"])
    hardware = {}
    cards = [r for r in bank.rows if r["topic"] == "form"]
    order = grid(cards)
    with bank, m.restore(hardware) as trunk:
        deltas = {a: g.restore(trunk, a, updates) for a in ARMS}
        surface.partner()
        before = m.now()
        values, cost = produce(bank, trunk, deltas, cards)
        elapsed = m.now() - before
        payload = save(values)
        c.install(PATH, lambda fd: fd.write(payload))
        if c.sha(PATH) != c.digest(payload):
            raise ValueError("Incomplete states")
    close(
        "geometry",
        tick,
        bindings=code,
        order=order,
        protocol=rule,
        freeze=pin,
        states=c.sha(PATH),
        counts=cost,
        seconds=elapsed,
        hardware=hardware,
        tensors={k: list(t.shape) for k, t in values.items()},
        shape=SOURCES,
        arms=ARMS,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
