"""Paired assignment on anonymous ink, with page-level uncertainty."""

import re
import sys
import unicodedata
from statistics import median

import numpy as np

from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import study as s, pairs
from .study import c


def clean(value):
    if value is None:
        return None
    x = unicodedata.normalize("NFKC", value).strip().removesuffix("%").rstrip()
    if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", x):
        return None
    return x.replace(",", "")


def truths(data):
    labels = {}
    assert len(data) == len(pairs.ROWS)
    for p, row in zip(data, pairs.ROWS, strict=True):
        assert row[0] == p["page"] and row[1] == p["table"]
        assert [c.digest(x) for x in row[-2:]] == p["key_sha256"]
        assert len(set(clean(x) for x in row[-2:])) == 2
        labels[row[0]] = [clean(x) for x in row[-2:]]
        for q in p["questions"]:
            assert q["prompt"] == c.digest(pairs.prompt(row, q["language"], q["index"]))
    return labels


def read(row):
    file = s.OUTPUT / str(row["id"]) / row["arm"] / "answer.eqg"
    reply = Carrier.receive(
        lexicon(), c.check(file, row["files"]["answer.eqg"]).read_bytes()
    )
    assert not reply.corrections
    printed = None if reply.unidentified else "".join(reply.characters)
    if printed is not None:
        assert printed == row["answer"]["text"]
    answer = clean(printed) if row["complete"] else None
    return printed, answer


def compare(success, alternatives, n=10000):
    # Same page draws across every condition, both languages and images.
    rng = np.random.Generator(np.random.PCG64(1261231))
    draw = rng.integers(0, len(success), size=(n, len(success)))
    results = {}
    for arm, v in alternatives.items():
        diff = success - v
        ci = np.percentile(diff[draw].mean(1), [2.5, 97.5])
        results[arm] = dict(
            diff=float(diff.mean()),
            ci=ci.tolist(),
            pages_won=int((diff > 0).sum()),
            pages_lost=int((diff < 0).sum()),
        )
    return results


def summarize(rows, d):
    answers = truths(d["roster"])
    by_page = list(answers)
    data = {}
    stats = {}
    ledger = []
    for name, _, _, _ in s.ARMS:
        chosen = [r for r in rows if r["arm"] == name]
        assert len(chosen) == 8 * len(by_page)
        x = np.zeros((len(by_page), 2, 2, 2), bool)
        join = {}
        by = []
        positions = []
        for row in chosen:
            p, lang, j, v = [row[k] for k in ["page", "language", "item", "variant"]]
            i = by_page.index(p)
            g = ["en", "zh"].index(lang)
            assert (p, lang, j, v) not in join
            seen, value = read(row)
            join[(p, lang, j, v)] = seen
            correct = value is not None and value == answers[p][j ^ v]
            x[i, g, j, v] = correct
            positions.append(int(np.prod(row["grids"][0])))
            ledger.append(
                dict(
                    page=p,
                    language=lang,
                    item=j,
                    variant=v,
                    arm=name,
                    answer=row["files"]["answer.eqg"],
                    correct=correct,
                    stop=row["stop"],
                )
            )
        changed = sum(
            join[p, g, j, 0] != join[p, g, j, 1]
            for p in by_page
            for g in ("en", "zh")
            for j in range(2)
        )
        both = x.all(-1)
        for i, p in enumerate(by_page):
            by.append(
                dict(
                    page=p,
                    original=int(x[i, :, :, 0].sum()),
                    edited=int(x[i, :, :, 1].sum()),
                    both=int(both[i].sum()),
                    both_en=int(both[i, 0].sum()),
                    both_zh=int(both[i, 1].sum()),
                )
            )
        data[name] = both.mean((1, 2))
        stats[name] = dict(
            original=int(x[:, :, :, 0].sum()),
            edited=int(x[:, :, :, 1].sum()),
            both=int(both.sum()),
            en=int(both[:, 0].sum()),
            zh=int(both[:, 1].sum()),
            all_four_en=int(both[:, 0].all(-1).sum()),
            all_four_zh=int(both[:, 1].all(-1).sum()),
            changed=changed,
            capped=sum(r["stop"] == "cap" for r in chosen),
            positions=sum(positions),
            prompt=sum(r["positions"] for r in chosen),
            seconds=sum(r["elapsed"] for r in chosen),
            median_s=median(r["elapsed"] for r in chosen),
            by_page=by,
        )
    margin = compare(data["packed"], {k: v for k, v in data.items() if k != "packed"})
    b = (
        len(by_page) >= 12
        and stats["packed"]["both"] > 2 * len(by_page)
        and margin["ink"]["ci"][0] > 0
        and margin["large"]["ci"][0] > -0.05
    )
    return ledger, dict(
        pages=len(by_page),
        questions=len(by_page) * 4,
        statistics=stats,
        contrast=margin,
        favourable=bool(b),
        internal_gain=margin["edges"]["ci"][0] > 0,
    )


def main(pin):
    t = s.begin("result")
    z = s.read("closed", pin)
    d = s.read("data", z["data"])
    bound = s.bind(s.R / "grade.py", s.path("closed"), s.path("data"), s.R / "pairs.py")
    rows = list(c.consume(s.TRACE, z["rows"]))
    assert len(rows) == z["answers"]
    ledger, stats = summarize(rows, d)
    h = c.rows(s.A / "hits.jsonl.gz", ledger)
    s.publish("result", t, bound, sealed=pin, hits=h, **stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
