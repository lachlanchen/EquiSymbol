"""Independent word counts, jackknife agreement and complete-family resampling."""

from collections import Counter
import re
import string
import sys

import numpy as np

from . import study as t, seal
from .study import data, c

STAGE = "check"


def words(text):
    tokens = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(the|an|a)\b", " ", tokens).split()


def recount(refs, text):
    hyp = words(text)
    scores = []
    for ref in refs:
        gold = words(ref)
        overlap = sum(min(n, hyp.count(w)) for w, n in Counter(gold).items())
        total = len(hyp) + len(gold)
        scores.append((int(gold == hyp), 2 * overlap / total if total else 1.0))
    if len(scores) == 1:
        return tuple(scores[0])

    # Every omission except (possibly) the unique top keeps the largest.
    def pooled(values):
        *_, runner, best = sorted(values)
        return best + (runner - best) / len(values)

    return tuple(map(pooled, zip(*scores)))


def main(pin):
    tick, bind = t.begin(STAGE, t.path("result"), t.R / "check.py")
    doc = t.read("result", pin)
    closed = t.read("seal", doc["seal"])
    release = t.read("responses", closed["responses"])
    stories, inputs, n = seal.all_rows(release)
    assert n == closed["decisions"] and inputs == t.rows(closed, seal.REPLIES)
    raw = c.read(data.RAW / "dev-official.json", data.DEV)
    source = {data.address(d["id"]): d for d in raw["data"]}
    assert len(source) == len(raw["data"])
    hist = np.empty((100, 3, 4, 3))
    hist.fill(np.nan)
    errors = []

    def check(a, b):
        delta = abs(a - b)
        assert delta < 1e-12, (a, b)
        errors.append(float(delta))

    for r, g in zip(inputs, t.rows(doc, "grades.gz"), strict=True):
        s = stories[r["i"]]
        j = r["turn"]
        assert (g["i"], g["turn"], g["mode"]) == (s["ordinal"], j, r["mode"])
        od = source[s["id"]]
        assert (
            c.digest(od["story"]) == s["text_sha256"]
            and od["source"] == s["domain"] == g["domain"]
        )
        assert (
            c.digest(od["questions"][j]["input_text"])
            == s["questions"][j]["text_sha256"]
        )
        refs = [
            refs[j]["input_text"]
            for refs in [od["answers"], *od["additional_answers"].values()]
        ]
        record = r.get("record") or {}
        hyp = record.get("text") or ""
        usable = bool(
            hyp.strip()
            and record.get("valid")
            and record.get("stop") in {"stop", "close"}
        )
        em, f1 = recount(refs, hyp) if usable else (0.0, 0.0)
        check(g["em"], em)
        check(g["f1"], f1)
        assert usable == g["usable"] and (not record) == g["missing"]
        k = ("intact", "single", "exchanged").index(r["mode"])
        hist[r["i"], k, j, :] = [em, f1, usable]
    assert np.isfinite(hist).all() and np.array_equal(
        hist[:, 0, 0, :], hist[:, 1, 0, :]
    )
    gen = np.random.Generator(np.random.PCG64(512121))
    selected = []
    domain_ok = []
    for group in [*data.DOMAINS, None]:
        idx = [m for m, r in enumerate(stories) if group in (r["domain"], None)]
        if group:
            assert len(idx) == 20
            selected.append(gen.choice(idx, size=(10000, 20)))
            domain_ok.append(hist[idx, 0, 1:, 1].mean() > 0.5)
        report = doc["domains"][group] if group else doc["overall"]
        for k, name in enumerate(t.BRANCHES):
            for cut, span in (
                ("first", slice(None, 1)),
                ("later", slice(1, None)),
                ("all", slice(None)),
            ):
                values = hist[idx, k, span, :].reshape(-1, 3)
                cell = report[name][cut]
                assert (
                    len(values) == cell["n"]
                    and int(values[:, 2].sum()) == cell["usable"]
                )
                check(values[:, 0].mean(), cell["em"])
                check(values[:, 1].mean(), cell["f1"])
    passed = True
    for k, name in enumerate(t.BRANCHES[1:], 1):
        for column, key in enumerate(["em", "f1"]):
            differences = hist[:, 0, 1:, column] - hist[:, k, 1:, column]
            draws = sum(differences[j].sum(axis=(1, 2)) for j in selected) / 300
            a, b = np.quantile(draws, [0.025, 0.975])
            target = doc["paired"][name][key]
            check(a, target["ci"][0])
            check(b, target["ci"][1])
            check(differences.mean(), target["mean"])
            if key == "f1" and a <= 0:
                passed = False
    ready = hist[:, 0, :, 2].sum() >= 380
    assert doc["requirements"] == dict(
        f1_history_and_page=passed, usable=bool(ready), domain_f1=all(domain_ok)
    )
    assert doc["recommend"] == bool(passed and ready and all(domain_ok))
    t.issue(
        STAGE,
        tick,
        bind,
        result=pin,
        stories=len(stories),
        votes=len(inputs),
        intervals=4,
        comparisons=len(errors),
        max_drift=max(errors),
        recommend=doc["recommend"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
