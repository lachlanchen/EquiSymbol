"""Recount each new visual reply, every original control and all paired intervals."""

import sys
import numpy as np
from research.picture_conversation import data
from research.reading_conversation import check as prior
from . import seal, grade, study as s
from .study import c, first


def verify(doc, stories, values, cards, first_equal):
    truth = c.read(data.RAW / "dev-official.json", data.DEV)
    articles = {data.address(r["id"]): r for r in truth["data"]}
    ledger = {(v["i"], v["turn"], v["mode"]): v for v in values}
    assert len(ledger) == len(values) == 2000
    for r in grade.old(doc["link"], stories):
        assert r == ledger[r["i"], r["turn"], r["mode"]]
    errors = []

    def same(a, b):
        x = float(abs(a - b))
        assert x < 1e-12
        errors.append(x)

    for card in cards:
        i, j = card["i"], card["turn"]
        meta = stories[i]
        source = articles[meta["id"]]
        assert (
            c.digest(source["story"]) == meta["text_sha256"]
            and source["source"] == meta["domain"]
        )
        assert (
            c.digest(source["questions"][j]["input_text"])
            == meta["questions"][j]["text_sha256"]
        )
        refs = [
            a[j]["input_text"]
            for a in (source["answers"], *source["additional_answers"].values())
        ]
        record = card.get("record", {})
        text = record.get("text") or ""
        good = bool(
            text.strip()
            and record.get("valid")
            and record.get("stop") in {"stop", "close"}
        )
        em, f1 = prior.recount(refs, text) if good else (0.0, 0.0)
        row = ledger[i, j, "exchanged" if card["mode"] == "exchanged" else "page"]
        assert (
            row["usable"] == good
            and row["missing"] == card["unavailable"]
            and row["domain"] == source["source"]
        )
        same(f1, row["f1"])
        same(em, row["em"])
    rng = np.random.Generator(np.random.PCG64(512121))
    ids = [
        [i for i, v in enumerate(stories) if v["domain"] == key] for key in data.DOMAINS
    ]
    sample = np.concatenate([rng.choice(a, (10000, 20)) for a in ids], axis=1)
    bounds = {}

    def component(g, k):
        return [g[q] for q in ("f1", "em", "usable")][k]

    def scores(m, k):
        return np.asarray(
            [[component(ledger[i, j, m], k) for j in range(4)] for i in range(100)],
            "f8",
        )

    intervals = 0
    for k, name in enumerate(("f1", "em", "usable")):
        mine = scores("page", k)
        for arm in s.LABELS:
            v = scores(arm, k)
            stats = doc["details"][arm]
            same(stats["all"][name], v.mean())
            same(stats["later"][name], v[:, 1:].mean())
            for j in range(4):
                same(stats["positions"][j][name], v[:, j].mean())
            for group, ii in zip(data.DOMAINS, ids, strict=True):
                same(doc["domains"][group][arm][name], v[ii, 1:].mean())
            if arm == "page":
                continue
            for field, t in (
                ("first", slice(None, 1)),
                ("later", slice(1, None)),
                ("all", slice(None)),
            ):
                d = mine[:, t] - v[:, t]
                res = doc["pairs"][arm][field][name]
                assert res["more"] == int((d > 0).sum()) and res["less"] == int(
                    (d < 0).sum()
                )
                same(res["delta"], d.mean())
                delta = (
                    sum(d[:, j][sample].sum(axis=1) for j in range(d.shape[1])) / d.size
                )
                a, b = np.quantile(delta, [0.025, 0.975])
                same(res["interval"][0], a)
                same(res["interval"][1], b)
                intervals += 1
                if name == "f1" and field == "later":
                    bounds[arm] = a
    pass_rate = scores("page", 2).sum() >= 380
    domain_ok = all(scores("page", 0)[ii, 1:].mean() > 0.5 for ii in ids)
    advantage = bounds["exchanged"] > 0 and bounds["single"] > 0
    promote = bool(
        bounds["exchanged"] > 0
        and bounds["earlier"] > 0
        and bounds["single"] > -0.03
        and domain_ok
        and pass_rate
        and first_equal["intact"] == 100
    )
    assert (
        promote == doc["application"]
        and advantage == doc["benefit"]
        and intervals == 36
    )
    return dict(
        application=promote,
        history_benefit=bool(advantage),
        verified=True,
        rows=len(values),
        comparisons=len(errors),
        intervals=intervals,
        max_drift=max(errors),
    )


def main(pin):
    now, b = s.begin(
        "check", *grade.FILES, s.path("result"), s.R / "check.py", first.R / "check.py"
    )
    doc = s.read("result", pin)
    stories, cards, closed = seal.opened(doc["seal"])
    answers = s.rows(doc, grade.ROWS)
    summary = verify(doc, stories, answers, cards, closed["first_equal"])
    s.issue("check", now, b, result=pin, **summary)


if __name__ == "__main__":
    main(*sys.argv[1:])
