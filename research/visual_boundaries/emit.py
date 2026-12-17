"""One camera comparison on the same paragraph reader, blinded to positions until closure."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import numpy as np
import torch
from equisymbol import drawing_stream as combined
from research.evidence_geometry import emit as original
from research.glyph_law.inputs import bounds
from research.inline_reading import emit as prior, sources as s
from research.mark_transport import emit as before, release
from research.question_change import paths as d
from research.stream_legend import sha
from research.stream_exam_kit import save_rows
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured

from . import drawings as a, train as t, sources

ARMS = ("unchanged", "single", "pooled")
PANELS = ("additional", "reused", "ordinary")
DEST = a.LOCAL / "captures"
OUT = a.PUBLIC / "freeze.json"
NAMES = ("cases.jsonl.gz", "answers.zip")
PLAN = "b7084f217e834fd91b20a78c7f101069338e064e8f380be201c77052bb4b0095"
DECISION = "f9e4a174f00a6a6a13cbfb214787b06952e1f728e49e42cae2118a382753d5b1"


def bind(fit):
    q = d.read(before.FREEZE, "5aeb02c91616d54528aef108f91114f97d8c546ed83963ae624e54149204ee61")
    z = d.read(t.OUT, fit)
    assert d.read(before.FREEZE.with_name("result.json"), DECISION)["bindings"]["freeze"] == sha(
        before.FREEZE
    )
    assert q["bindings"]["release"] == PLAN == sha(release.OUT)
    assert z["bindings"] == t.binding(z["bindings"]["corpus"])
    return dict(
        detector=fit,
        sources=z["bindings"]["sources"],
        earlier=a.INLINE,
        language=PLAN,
        predecessor=DECISION,
        model="contract",
        regular=original.STUDY,
        documents=q["bindings"]["photos"],
        code={
            k: sha(k)
            for k in (
                "research/visual_boundaries/emit.py",
                "equisymbol/drawing_stream.py",
                "research/inline_reading/emit.py",
                "research/mark_transport/emit.py",
                "research/visual_support/train.py",
                "equisymbol/visual_boundaries.py",
                "equisymbol/phrase_system.py",
                "equisymbol/page_flow.py",
            )
        },
    )


def documents(b):
    independent = list(sources.inputs(b["sources"]))
    reused = list(s.inputs(b["earlier"]))
    ordinary = list(before.ordinary())
    assert sha(original.previous.PAGES) == b["documents"]
    return {
        "additional": (sources.PIX, list(prior.work(independent))),
        "reused": (s.PICS, list(prior.work(reused))),
        "ordinary": (original.previous.PAGES, ordinary),
    }


def distribution(values):
    return dict(
        n=len(values),
        seconds=sum(values),
        min=min(values),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        max=max(values),
    )


class Layer(combined.Reader):
    """Hold a trace of detector decisions for the two independent questions."""

    recent = None

    def proposals(self, raw):
        view = super().proposals(raw)
        self.recent = [dict(rect=list(g.rect), confidence=g.score, column=g.column) for g in view[-1]]
        return view


def capture(net, arm, name, folder, zip_file, req, start):
    path = folder / name / arm
    path.mkdir(parents=True)
    times = []
    counts = Counter()
    seen = set()
    with ZipFile(path / "answers.zip", "x", compression=ZIP_DEFLATED, compresslevel=1) as pixels:

        def save(stream):
            b = prior.serialize(stream)
            h = s.h(b)
            if h not in seen:
                pixels.writestr(h, b)
                seen.add(h)
            return h

        def cases():
            for n, (j, face, mode, key, queries) in enumerate(req):
                photo = zip_file.read(key)
                assert s.h(photo) == key and len(queries) == 2
                if not n:
                    # Account for lazy kernels separately. Keep all measured calls.
                    def scratch(stream):
                        return s.h(prior.serialize(stream))

                    prior.apply(net, photo, queries, scratch)
                    torch.cuda.synchronize()
                if arm != ARMS[0]:
                    net.recent = None
                torch.cuda.synchronize()
                tick = perf_counter()
                data = prior.apply(net, photo, queries, save)
                torch.cuda.synchronize()
                elapsed = perf_counter() - tick
                times.append(elapsed)
                for query in data["queries"]:
                    for route in prior.ROUTES:
                        counts[
                            query.get("failure") or query["answers"][route].get("failure") or "quoted"
                        ] += 1
                if (n + 1) % 128 == 0:
                    print(arm, name, n + 1, round(perf_counter() - start, 3), flush=True)
                proposals = [] if arm == ARMS[0] else net.recent
                yield dict(
                    i=j, face=face, mode=mode, page=key, seconds=elapsed, proposals=proposals, **data
                )

        save_rows(path / NAMES[0], cases())
    assert sum(counts.values()) == 4 * len(req)
    return dict(
        cost=distribution(times),
        outcomes=counts,
        unique_streams=len(seen),
        files={k: sha(path / k) for k in NAMES},
    )


def main(pin):
    start = perf_counter()
    root = bounds(20, True)
    if OUT.exists() or DEST.exists():
        raise FileExistsError("Keep joint camera releases intact")
    b = bind(pin)
    requests = documents(b)
    bundle = release.verify(PLAN)
    with job(0.72) as worker, TemporaryDirectory(
        dir=a.LOCAL
    ) as tmp, torch.inference_mode(), ExitStack() as stack:
        before_energy = energy(worker.gpus)
        dest = Path(tmp) / "captures"
        sheets = {k: stack.enter_context(ZipFile(p)) for k, (p, _) in requests.items()}
        eye, threshold = t.restore(pin, worker.device)
        base = release.load("contract", bundle, worker.device)
        inventory = base.inventory()
        count = sum(p.numel() for p in eye.parameters())
        panels = {k: {} for k in PANELS}
        for arm in ARMS:
            net = base if arm == ARMS[0] else Layer(base, eye, threshold, arm)
            for key in PANELS:
                panels[key][arm] = capture(net, arm, key, dest, sheets[key], requests[key][1], start)
        cost = measured(root, start, worker, before_energy)
        assert cost["allocated"] <= 19 * 2**30
        book = dict(
            bindings=b,
            panels=panels,
            threshold=threshold,
            base=inventory,
            detector=count,
            total=inventory["total"] + count,
            inference_files=bundle["models"]["contract"]["bytes"] + t.STATE.stat().st_size,
            cost=cost,
        )
        dest.rename(DEST)
    d.save(OUT, book)
    print(sha(OUT), flush=True)


def verify(pin):
    doc = d.read(OUT, pin)
    bindings = doc["bindings"]
    assert bind(bindings["detector"]) == bindings
    assert tuple(doc["panels"]) == PANELS
    n = d.read(sources.OUT, bindings["sources"])["stats"]["total"]
    for key, count in zip(PANELS, (6 * n, 6 * 128, 2 * 385), strict=True):
        group = doc["panels"][key]
        assert tuple(group) == ARMS
        for arm, pack in group.items():
            assert pack["cost"]["n"] == count and sum(pack["outcomes"].values()) == 4 * count
            for f in NAMES:
                d.check(DEST / key / arm / f, pack["files"][f])
    return doc


if __name__ == "__main__":
    main(sys.argv[1])
