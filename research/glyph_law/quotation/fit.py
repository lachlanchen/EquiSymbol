"""Matched, terminal-only address adaptation. All non-address parameters stay fixed."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import sys

import torch

from equisymbol import quotation as qr
from research.glyph_law import inputs as src
from research.glyph_law.quotation import data as d, objective as core
from research.glyph_law.fit import joules
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import sha, write


def paper(arm):
    if arm not in d.ARMS:
        raise ValueError("Unexpected model")
    return d.PUBLIC / arm / "fit.json"


def patch(arm):
    if arm not in d.ARMS:
        raise ValueError("Unexpected model")
    return d.HOME / arm / "address.safetensors"


def agree(pin):
    probe = d.checked(core.TRIAL, pin)
    if (
        not probe["qualified"]
        or probe["preflight"] != sha(Path(__file__).with_name("trial.py"))
        or probe["code"] != core.pins()
        or probe["fit_code"] != sha(__file__)
        or probe["torch"] != str(torch.__version__)
        or probe["parent"] != d.PARENT
    ):
        raise ValueError("Unverified preflight")
    return probe


def fit(owner, arm, pin, start):
    base = energy(owner.gpus)
    probe = agree(pin)
    public, weights = paper(arm), patch(arm)
    if public.exists() or weights.exists():
        raise FileExistsError("Existing address fit")
    evidence = core.material(owner, probe["source"])
    torch.manual_seed(core.SEED)
    writer = core.decode(owner.device)
    assert core.frozen_state(writer) == probe["frozen"]
    book = core.Packed(evidence, writer)
    if book.plans != probe["plan"] or book.witness != probe["features"]:
        raise ValueError("Schedule or camera does not reproduce")
    actor = core.Learner(writer, book, arm)
    assert actor.sizes == probe["runs"][arm]["sizes"]
    torch.cuda.synchronize()
    clock = perf_counter()
    n = len(actor.plan)
    print("start", arm, n, book.plans[arm]["order"], round(clock - start, 2), flush=True)
    curve = []
    for first in range(0, n, 128):
        upto = min(n, first + 128)
        measured = torch.stack([actor.update(i) for i in range(first, upto)]).double().cpu()
        assert torch.isfinite(measured).all()
        count = sum(len(x) for _, x in actor.plan[first:upto])
        cost = float(measured[:, 0].sum())
        norm = measured[:, 1]
        curve.append(
            dict(
                until=upto,
                decisions=count,
                nll_sum=cost,
                mean=cost / count,
                norm_max=float(norm.max()),
                clipped=int((norm > 1).sum()),
                seconds=perf_counter() - clock,
            )
        )
        print("step", arm, upto, round(cost / count, 5), round(perf_counter() - start, 1), flush=True)
    assert sum(r["decisions"] for r in curve) == book.plans[arm]["questions"]
    assert len(actor.opt.state) == len(actor.params) and all(
        int(y["step"].item()) == n for y in actor.opt.state.values()
    )
    assert core.frozen_state(writer) == probe["frozen"] and agree(pin) == probe
    reference = src.state(writer.model)
    assert reference != probe["state"]
    initial = d.checked(src.PUBLIC / "shared/fit.json", d.PARENT)["weights"]
    head = qr.export(writer.model, initial)
    digest = sha256(head).hexdigest()
    weights.parent.mkdir(exist_ok=True, parents=True)
    part = weights.with_suffix(".part")
    part.write_bytes(head)
    clean = core.decode(owner.device)
    qr.restore(clean.model, initial, part.read_bytes(), digest)
    assert src.state(clean.model) == reference and core.frozen_state(clean) == probe["frozen"]
    os.replace(part, weights)
    end = energy(owner.gpus)
    final = dict(
        arm=arm,
        trial=pin,
        parent=d.PARENT,
        base=initial,
        weights=digest,
        edited=sum(actor.sizes.values()),
        names=actor.sizes,
        variant=reference,
        frozen=probe["frozen"],
        features=book.witness,
        plan=book.plans[arm],
        opening=base,
        closing=end,
        board_joules=joules(base, end),
        curve=curve,
        bytes=weights.stat().st_size,
        cost=core.finish(start, 3600),
    )
    write(public, final)
    print("terminal", sha(public), arm, digest, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("python -m research.glyph_law.quotation.fit {plain,switch} PREFLIGHT_SHA256")
    start = perf_counter()
    with job(0.78) as run:
        fit(run, sys.argv[1], sys.argv[2], start)
