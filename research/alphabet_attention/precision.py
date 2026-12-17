"""Audit the query block at every original training center, before any held call."""

from __future__ import annotations
from itertools import islice
import sys
from time import perf_counter
import torch

from . import emit as e
from research.stream_legend import sha, write


@torch.inference_mode()
def main(*pins):
    from equisymbol import alphabet_tiles as t

    start = perf_counter()
    e.base.train.bounds(20, True)
    e.base.numerical()
    bind = e.bindings(*pins)
    name = "precision-" + sha(t.__file__)[:10] + ".json"
    out = e.PUBLIC / name
    if out.exists():
        raise FileExistsError(out)
    faces = {k: e.reserve.Print(k) for k in e.reserve.FONTS}
    records = []
    with e.base.train.job(0.68) as owner:
        model, _ = e.transfer.load(bind["assembly"], "interaction", owner.device)
        dense = e.Reader(model, capture=False)
        streamed = e.AlphabetReader(model, capture=False)
        for group, j, q, body in islice(e.index.original(), 32):
            question = dense.model.prepare(q).working.visual
            _, ix, known, _ = dense._question(question)
            picture = faces["en" if not group else "zh"].print(body)[0]
            for view in e.reserve.VIEWS:
                _, gap, s = dense._centers(e.image(e.reserve.encode(picture, view)))
                g = torch.as_tensor(gap, device=owner.device)
                assert len(s) <= 960 - len(question)
                a, w, x = dense._moments(s, g, ix, known, True)
                b, k, y = streamed._moments(s, g, ix, known, True)
                assert torch.equal(w, k)
                delta = torch.as_tensor(abs(a[3:] - b[3:]), device=owner.device)
                win = w[None, :] == ix[:, None]
                top = abs(b[3:] - b[2])
                probe = torch.as_tensor(top, device=owner.device).masked_fill(~win | ~known[:, None], 0)
                diff = delta.max().item()
                case = dict(
                    positions=len(s),
                    scale=streamed.scale.item(),
                    agreements=diff,
                    own_error=probe.max().item(),
                    nonmode=delta.masked_fill(win, 0).max().item(),
                    above=int((delta > 0.0001).sum()),
                    above_tolerance=int((delta >= 0.02).sum()),
                )
                if diff > 1e-4:
                    i, r = divmod(int(delta.argmax()), len(s))
                    case.update(
                        mode=bool(win[i, r]),
                        reference=float(a[3 + i, r]),
                        replay=float(b[3 + i, r]),
                        top=float(b[2, r]),
                    )
                    print("diagnostic", len(records), case, flush=True)
                records.append(case)
    assert len(records) == 64
    sums = {k: sum(v[k] for v in records) for k in ("positions", "above", "above_tolerance")}
    maxima = {k: max(v[k] for v in records) for k in ("agreements", "own_error", "nonmode")}
    print(sums, maxima, flush=True)
    write(
        out,
        dict(
            bindings=bind,
            trial=sha(__file__),
            checks=records,
            totals=sums,
            maxima=maxima,
            cost=e.base.train.guard(start),
        ),
    )
    print("precision", sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
