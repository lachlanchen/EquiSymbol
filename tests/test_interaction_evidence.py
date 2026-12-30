from types import SimpleNamespace
from collections import Counter
from dataclasses import asdict
import pytest
from PIL import Image
from radial.stream_folio import png
from research.paper_links import emit, seal, grade, verify
from research.paper_links.study import c
from equisymbol import (
    article,
    paper_routes,
    paper_interaction as link,
    printed_paper,
    paper_reader as p,
)
import numpy as np


def test_preserve_invalid_slots_in_all_scores():
    rng = np.random.default_rng(8)
    for n in (1, 7, 31, 123, 128, 513):
        a = paper_routes.Predictor(False).eval()
        b = link.Interaction().eval()
        x = rng.standard_normal((n, 40)).astype("f")
        x[::3, :15] = 0
        x[::3, 39] = 0
        lengths = list(map(int, rng.integers(1, 301, n)))
        idx = SimpleNamespace(
            sources=[SimpleNamespace(visual=[None] * v) for v in lengths]
        )
        out = link.all_scores(
            a, b, idx, (x, np.zeros(100, dtype="f"), np.zeros((n, 100), dtype="f"))
        )
        archive = {k: v.astype("<f8").tobytes() for k, v in out.items()}
        archive["mask"] = (
            np.any(x[:, list(link.DIRECT)] != 0, axis=1).astype("u1").tobytes()
        )
        rec = dict(direct="mask", arms={k: dict(values=k) for k in out})
        seal.check_scores(x, a, b, lengths, rec, archive.__getitem__, Counter())
        archive["link"] = archive["length"]
        with pytest.raises(AssertionError):
            seal.check_scores(x, a, b, lengths, rec, archive.__getitem__, Counter())


def test_query_to_packet_and_recount(monkeypatch):
    def unavailable(self, rank=1):
        raise ValueError("unavailable")

    monkeypatch.setattr(printed_paper.Search, "ask", unavailable)
    question = dict(body="Which item?", key="q")
    model = link.Interaction().eval()
    net = p.Reader(None, paper_routes.Predictor(False).eval())
    addresses = []
    rows = []
    regions = []
    for i, label in enumerate(("item", "x", "x", "x")):
        addr = p.Address(
            i, page=1, rectangle=(6, 12 * i + 6, 246, 12 * i + 16), column=0, lines=1
        )
        addresses.append(addr)
        field = Image.new("RGB", (240, 10), "white")
        cuts = np.array(
            [[5 * j + 1, 1, 5 * j + 6, 9, -1, 0] for j in range(len(label))],
            dtype="<i4",
        )
        rows.append(article.Reading(article.capture(label).visual, field, cuts))
        regions.append(dict(**asdict(addr), png=c.digest(png(field))))
    doc = article.Document(range(len(rows)), rows)
    page = Image.new("RGB", (256, 62), "white")
    source = SimpleNamespace(
        views={1: (page.size, page)}, index=doc, addresses=addresses, meta={"pages": 1}
    )
    files = {}

    def add(data, small=False):
        k = c.digest(data)
        files[k] = data
        return k

    result = emit.process(net, question, source, model, "fit", add, Counter())
    counts = Counter()
    seal.inspect(
        dict(weights="fit"),
        net,
        model,
        dict(meta=source.meta, regions=regions, requests=[result]),
        [question],
        doc,
        files.__getitem__,
        {},
        counts,
    )
    assert counts["scores"] == 24 and counts["hits"] == 24
    result["arms"]["match"]["packet"]["hits"][0]["score"] = -1000
    with pytest.raises(AssertionError):
        seal.inspect(
            dict(weights="fit"),
            net,
            model,
            dict(meta=source.meta, regions=regions, requests=[result]),
            [question],
            doc,
            files.__getitem__,
            {},
            counts,
        )


def test_mixed_paper_sizes_and_repeated_ties():
    ledger = []
    for i in range(60):
        for j in range(i % 4 + 1):
            methods = {}
            for k, n in enumerate(grade.ALL):
                methods[n] = {m: int(j == k and i % 3 == 1) for m in grade.old.SCORES}
                if i % 4 and n in grade.PRIMARY:
                    methods[n + "/displaced"] = {m: 0 for m in grade.old.SCORES[:4]}
            ledger.append(
                dict(
                    id=str(i),
                    grades=dict(anchor=dict(methods=methods, mapped=True, answers=[])),
                )
            )
    summary = grade.report(ledger, "anchor")
    assert verify.measure(ledger, summary, "anchor", Counter()) < 1e-12
    assert not grade.decision(summary)["qualified"]
