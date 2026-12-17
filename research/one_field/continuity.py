"""Transfer the drawing test by weight identity. Exercise four real input routes and both pens."""

from __future__ import annotations
import gc
from pathlib import Path
import sys

import torch

from research.context_words import drawing, emit
from research.page_session import check
from research.stream_legend import sha, read, write
from . import common as c, release

OUT = c.PUBLIC / "continuity.json"
FILES = [
    str(Path(x).resolve().relative_to(Path.cwd()))
    for x in (__file__, check.__file__, drawing.__file__, emit.__file__)
]


def bindings(model, subset):
    package = release.verified(model)
    archive = package["bindings"]["study"]
    drawing.closed(subset, archive)
    return dict(**c.bind(c.RULE, *FILES), model=model, drawing=subset, study=archive)


def exercise(model, prior, q, s):
    page = model.open(s)
    first = page.slice(0, len(page))
    expected = prior.prepare(s).working.visual
    assert page.camera == "marks" and first.cells == expected.cells
    original = first.fingerprint
    before = page.ask(q)
    for source in (check.Pieces.native(list(check.vocabulary().encode(s))), first, first.framed()):
        other = model.open(source)
        assert other.camera == "marks" and other.slice(0, len(other)).cells == expected.cells
        reply = other.ask(q)
        assert before.keys() == reply.keys()
        for k, v in before.items():
            if k in ("original", "visual"):
                assert reply[k].cells == v.cells
            else:
                assert reply[k] == v
    changed = page.replace(0, expected.cells[1])
    assert changed.slice(0, len(page), original=True).cells == first.cells
    assert changed.slice(0, 1).cells == expected.cells[1:2]
    assert changed.replace(0, None).slice(0, len(page)).cells == first.cells

    out = page.write(q, maximum=48, pictures_only=True)
    control = prior.write(q, source=s, maximum=48, pictures_only=True)
    assert out.visual.cells == control.visual.cells and out.reply.stop == control.reply.stop
    drawn = page.complete([0, 2], pictures_only=True)
    saved = prior.complete(s, [0, 2], pictures_only=True)
    assert drawn.visual.cells == saved.visual.cells and drawn.filled.cells == saved.filled.cells
    return dict(
        source=original,
        routes=4,
        quote=before["status"],
        reversible=True,
        writing=dict(marks=out.visual.fingerprint, n=len(out.visual), stop=out.reply.stop),
        drawing=dict(marks=drawn.visual.fingerprint, page=drawn.filled.fingerprint, n=len(drawn.visual)),
    )


def verified(pin, model, drawings):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Require non-scan verification")
    x = read(OUT)
    assert x["complete"] and x["bindings"] == bindings(model, drawings)
    assert set(x["models"]) == set(c.ORDER)
    for report in x["models"].values():
        assert set(report["examples"]) == {k for k, _, _ in check.PROMPTS}
        assert all(
            record["routes"] == 4 and record["reversible"] for record in report["examples"].values()
        )
    return x


@torch.inference_mode()
def main(model, drawings):
    cg, t = c.setup([OUT], cpu=True)
    torch.set_num_threads(1)
    b = bindings(model, drawings)
    root = read(release.OUT)
    study = emit.closed(b["study"])["bindings"]
    results = {}
    for arm in c.ORDER:
        system = release.restore(root, arm, "cpu")
        prior, inv = emit.load(study, arm, "cpu")
        assert system.inventory()["lines"] == inv
        # The complete signed reader layer, not just the name of the selected variant.
        digest = release.signature(system.language.context.layer)
        assert digest == release.signature(prior.context.layer)
        probes = {name: exercise(system, prior, q, s) for name, q, s in check.PROMPTS}
        results[arm] = dict(body=digest, examples=probes)
        del system, prior
        gc.collect()
    write(OUT, dict(bindings=b, models=results, cost=c.cpu_cost(cg, t), complete=True))
    print("terminal continuity", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
