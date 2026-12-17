"""Generate every continuation before any answer is interpreted."""

from collections import Counter
from hashlib import sha256
from itertools import islice
import os
import sys
from time import perf_counter

import torch
from research.glyph_composition import produce as g
from research.one_field import common as c
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured
from . import train as t, sources as s

FREEZE = s.PUBLIC / "freeze.json"
REPLIES = s.HOME / "replies.jsonl.gz"
NEW = (*t.ARMS, "combined", "full")
TOTAL = 26624  # 1024×6 + 5120×4


def binding(trial, *ends):
    old = g.certified(s.RELEASE)
    b = t.bind()
    fits = dict(zip(t.ARMS, ends, strict=True))
    for arm, pin in fits.items():
        f, folder = t.paths(arm)
        card = s.check.read(f, pin)
        assert card["job"] == t.config(arm, trial) and card["step"] == t.STEPS
        s.check.check(folder / "weights.safetensors", card["weights"])
    return dict(
        training=b,
        trial=trial,
        models=fits,
        previous=old["bindings"],
        sealed=s.RELEASE,
        code={
            str(k): sha(k)
            for k in (
                s.CODE / "emit.py",
                "research/glyph_composition/produce.py",
                "research/emit_ilm_refinement.py",
                "equisymbol/strip_writer.py",
            )
        },
    )


def compact(writers, group, rewritten, counts, times):
    available = [item.source for item in group if item.source is not None]
    rows = [{} for r in group]
    for name, writer in writers.items():
        if name == "combined" and not rewritten:
            continue
        torch.cuda.synchronize()
        start = perf_counter()
        result = list(writer.replies(available, combine=True))
        torch.cuda.synchronize()
        times[name] += perf_counter() - start
        seq = iter(result)
        for item, record in zip(group, rows, strict=True):
            response = next(seq) if item.source is not None else g.Response(g.Folio(()), "no_page", ())
            raw = g.capture(response)
            assert g.recover(item, writer.literals, raw) == response
            record[name] = raw
            counts[name].update(
                {response.stop: 1, "marks": len(response.ink), "steps": len(response.actions)}
            )
        assert next(seq, None) is None
    return rows


def outputs(source, writers, net, ptr, counts, times, initial):
    for changed, cases in ((True, s.requests(source, t.DATA)), (False, s.a.cases(source))):
        n = 0
        while group := list(islice(cases, 96)):
            rows = []
            for i in range(0, len(group), 32):
                rows.extend(compact(writers, group[i : i + 32], changed, counts, times))
            if changed:
                qs = [g.prompt_for_previous(source, r, j) for j, r in enumerate(group, n)]
                drafts = g.prior.draw(qs, net, {"full": ptr}, times)
                for result, question, draft in zip(rows, qs, drafts, strict=True):
                    x = draft["full"]
                    assert (x is None) == (question.page is None)
                    result["full"] = x
                    counts["full"][x["stop"] if x is not None else "capacity"] += 1
            for r, results in zip(group, rows, strict=True):
                assert tuple(results) == (NEW if changed else t.ARMS)
                s.a.describe(initial[int(changed)], r)
                yield dict(reworded=changed, query=r.key(), results=results)
            n += len(group)
            if n % 384 == 0:
                print("writing", changed, n, dict(times), flush=True)
        assert n == (1024 if changed else 5120)


def audit(path, pin, order):
    h = [sha256(), sha256()]
    total = 0
    for i, r in enumerate(load_rows(path, pin)):
        changed = i < 1024
        assert r["reworded"] == changed and tuple(r["results"]) == (NEW if changed else t.ARMS)
        total += len(r["results"])
        h[int(changed)].update(repr(tuple(r["query"].items())).encode() + b"\n")
    assert i == 6143 and total == TOTAL and [k.hexdigest() for k in h] == order
    return total


def emit(trial, *pins):
    root, t0 = c.setup([FREEZE, REPLIES], cpu=False)
    b = binding(trial, *pins)
    g.prior.extract.verify(b["previous"]["export"])
    s.d.verify(s.fit.TRAIN)
    src = s.a.plan.Sources()
    with job(0.70) as run, torch.inference_mode():
        assert run.world == 1
        start = energy(run.gpus)
        cam = g.camera(device=run.device)
        lits = g.palette((s.d.DATA / "pixels.npy").read_bytes())
        models = {name: t.restore(name, pin, trial, run.device) for name, pin in b["models"].items()}
        models["combined"] = s.fit.restore("combined", s.ORIGINAL, s.TRIAL, run.device)
        writers = {k: g.Writer(v, cam, lits) for k, v in models.items()}
        net = g.prior.earlier.network(None, run.device)
        ptr = g.Refinement.load(g.prior.extract.file("full"), g.FULL, run.device)
        torch.cuda.synchronize()
        ready = perf_counter() - t0
        counts = {k: Counter() for k in NEW}
        times = Counter()
        traces = [sha256(), sha256()]
        fingerprint = save_rows(REPLIES, outputs(src, writers, net, ptr, counts, times, traces))
        order = [h.hexdigest() for h in traces]
        assert order[0] == b["previous"]["order"]
        n = audit(REPLIES, fingerprint, order)
        assert binding(trial, *pins) == b
        cost = measured(root, t0, run, start)
        assert cost["allocated"] < 19 * 2**30
        write(
            FREEZE,
            dict(
                bindings=b,
                answers=n,
                requests=6144,
                order=order,
                records=fingerprint,
                ready=ready,
                counts=counts,
                times=times,
                cost=cost,
                unit=os.environ["INVOCATION_ID"],
            ),
        )
        print("sealed", n, sha(FREEZE), flush=True)


def verify(pin):
    q = s.check.read(FREEZE, pin)
    b = q["bindings"]
    assert binding(b["trial"], *(b["models"][k] for k in t.ARMS)) == b
    assert (
        q["answers"] == audit(REPLIES, q["records"], q["order"]) == TOTAL
        and q["order"][0] == b["previous"]["order"]
    )
    return q


if __name__ == "__main__":
    os.umask(0o077)
    emit(*sys.argv[1:])
