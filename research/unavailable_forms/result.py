"""Join after all 20,304 requests are answered and the physical packets are frozen."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile
import sys
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import volume, ink, reading, atlas_book
from radial.stream_folio import Glyph, png
from . import source, study as s
from .study import c

ARMS = ("raw", "decline", "strongest", "pooled")
BETWEEN = (
    ("strongest", "raw"),
    ("strongest", "decline"),
    ("pooled", "strongest"),
    ("pooled", "raw"),
    ("pooled", "decline"),
)
N = 10000


def grades(base, log):
    inputs = c.consume(s.REQUESTS, base["files"]["questions"])
    records = c.consume(s.LOG, log["files"]["outputs"])
    truth = c.consume(s.GOALS, base["files"]["answers"])
    checked = set()
    with ZipFile(
        c.check(s.FILES, log["files"]["packets"])
    ) as z, atlas_book.open_book() as book:

        @lru_cache(maxsize=60)
        def glyph(img, eqg):
            body = z.read(eqg)
            (g,) = reading.opaque(body).cells
            raw = z.read(img)
            assert (
                c.digest(raw) == img
                and c.digest(body) == eqg
                and png(g.original()) == raw
            )
            assert Glyph.from_image(Image.open(BytesIO(raw))) == g
            checked.update([img, eqg])
            return g

        @lru_cache(maxsize=32)
        def table(title):
            page = book.lookup(title)
            if page is None:
                return None
            try:
                tbl, _ = volume.table(book, page)
            except ValueError:
                return None
            picture, boxes = tbl.render()
            return tbl, ink.visual_hash(picture), boxes

        for q, r, y in zip(inputs, records, truth, strict=True):
            assert (
                source.keys(q) == source.keys(r) == source.keys(y)
                and q["image"] == r["image"]
            )
            v = r["reply"]
            guard = v["guard"]
            branch = guard["decision"]
            assert (v["route"] == "quoted") == (branch["raw"] == "quoted")
            visible = v["sheet"] is not None
            available = y["source"] is not None
            good_page = visible and v["title"] == y["heading"]
            entry = table(v["title"]) if v["title"] else None
            if visible:
                assert entry and v["sheet"] == entry[1]
            exact = False
            matches = False
            if v["route"] == "quoted":
                star = v["slot"]
                tbl, _, bounds = entry
                assert v["box"] == list(bounds[star]) and star == int(
                    np.argmax(v["logits"])
                )
                slot = tbl.rows[star]
                physical = glyph(v["files"]["answer.png"], v["files"]["answer.eqg"])
                assert physical == slot.ink and physical.digest == v["mark"]
                matches = available and v["mark"] == y["source"]["ink"]
                exact = bool(
                    good_page
                    and matches
                    and len(slot.addresses) == 1
                    and slot.field == y["role"]
                    and slot.addresses[0]["png"] == y["source"]["png"]
                )
            else:
                assert v["slot"] is None and v["mark"] is None and not v["files"]
            decisions = dict(branch, decline="declined" if visible else "no_reply")
            sent = {k: z == "quoted" for k, z in decisions.items()}
            assert sent["pooled"] <= sent["strongest"] <= sent["raw"]
            correct = {
                k: (exact and sent[k])
                if available
                else (good_page and decisions[k] == "declined")
                for k in ARMS
            }
            forecast = (
                guard["guard"]["chance_absent"]
                if good_page and guard["guard"] is not None
                else None
            )
            yield dict(
                **source.keys(q),
                available=available,
                opened=good_page,
                visible=visible,
                same_ink=matches,
                correct=correct,
                decisions=decisions,
                sent=sent,
                forecast=forecast,
            )
        assert len(checked) == len(z.namelist()) == log["archive"]


def counts(rows):
    n = len(rows)
    calibration = [r for r in rows if r["forecast"] is not None]
    forecast = [r["forecast"] for r in calibration]
    real = [float(not r["available"]) for r in calibration]
    present = sum(r["available"] for r in rows)
    absent = n - present
    assert present and absent
    stats = {}
    for k in ARMS:
        good = sum(r["available"] and r["correct"][k] for r in rows)
        withhold = sum(not r["available"] and r["correct"][k] for r in rows)
        sent = sum(r["sent"][k] for r in rows)
        errors = sent - good
        stats[k] = dict(
            single=good,
            rejections=withhold,
            quotes=sent,
            incorrect=errors,
            wrong_heading=sum(r["sent"][k] and not r["opened"] for r in rows),
            false_returns=sum(r["sent"][k] and not r["available"] for r in rows),
            wrong_declines=sum(
                r["available"] and r["decisions"][k] == "declined" for r in rows
            ),
            outcomes=dict(Counter(r["decisions"][k] for r in rows)),
            precision=good / sent if sent else None,
            coverage=sent / n,
            accuracy=(good + withhold) / n,
            net_harm=(errors - good) / n,
            balanced=0.5 * (good / present + withhold / absent),
        )
    return dict(
        questions=n,
        present=present,
        absent=absent,
        opened=sum(r["opened"] for r in rows),
        arms=stats,
        calibration=dict(
            n=len(real),
            mean=np.mean(forecast).item() if real else None,
            actual=np.mean(real).item() if real else None,
            brier=np.mean((np.asarray(real) - forecast) ** 2).item() if real else None,
        ),
    )


def values(rows):
    titles = sorted({r["entry"] for r in rows})
    assert titles == list(range(len(titles)))
    key = {(r["entry"], r["slot"]): r for r in rows}
    assert len(key) == len(rows) == len(titles) * 6
    x = np.zeros((len(titles), 2, len(ARMS) + 1))
    for i in titles:
        for j in range(6):
            y = key[i, j]
            x[i, int(y["available"])] += np.array(
                [1] + [int(y["correct"][a]) for a in ARMS]
            )
    return x


def draws(n):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    pos = rng.integers(0, n, size=(N, n))
    return np.array([np.bincount(a, minlength=n) for a in pos], dtype=np.float64)


def contrast(rows, w, summary):
    m = values(rows)
    res = w @ m.reshape(m.shape[0], -1)
    strata = res.reshape(len(w), 2, -1)
    valid = np.all(strata[:, :, 0] > 0, axis=1)
    rates = np.mean(strata[valid, :, 1:] / strata[valid, :, :1], axis=1)
    stats = {}
    for u, v in BETWEEN:
        by = rates[:, ARMS.index(u)] - rates[:, ARMS.index(v)]
        base = summary["arms"][u]["balanced"] - summary["arms"][v]["balanced"]
        transition = [
            sum(r["correct"][z] and not r["correct"][y] for r in rows)
            for z, y in ((u, v), (v, u))
        ]
        stats[u + "-" + v] = dict(
            change=base,
            bounds=np.percentile(by, [2.5, 97.5]).tolist(),
            changes=transition,
        )
    for u in ("strongest", "pooled"):
        by = rates[:, ARMS.index(u)] - 0.5
        stats[u + "-ideal_decline"] = dict(
            change=summary["arms"][u]["balanced"] - 0.5,
            bounds=np.percentile(by, [2.5, 97.5]).tolist(),
        )
    return dict(intervals=stats, nonempty=int(valid.sum()))


def gates(report):
    verdicts = {}
    for language in s.LANG:
        doc = report["main"][language]
        raw = doc["arms"]["raw"]
        guarded = doc["arms"]["strongest"]
        verdicts[language] = dict(
            beats_raw=doc["intervals"]["strongest-raw"]["bounds"][0] > 0,
            beats_decline=doc["intervals"]["strongest-decline"]["bounds"][0] > 0,
            beats_ideal_decline=doc["intervals"]["strongest-ideal_decline"]["bounds"][0]
            > 0,
            retains=raw["single"] > 0 and 4 * guarded["single"] >= 3 * raw["single"],
            removes=raw["false_returns"] > 0
            and 4 * guarded["false_returns"] <= raw["false_returns"],
        )
    return dict(
        gates=verdicts,
        recommend=all(all(v.values()) for v in verdicts.values()),
        pooled_better=all(
            report["main"][k]["intervals"]["pooled-strongest"]["bounds"][0] > 0
            for k in s.LANG
        ),
    )


def run(pin):
    t = s.start("result")
    log, b = s.read("issue", pin)
    base, _ = s.read("source", log["source"])
    rows = list(grades(base, log))
    assert len(rows) == log["queries"] == 20304
    report = {}
    for variant, n in [("main", 1628), ("second", 64)]:
        report[variant] = {}
        w = draws(n)
        for language in s.LANG:
            part = [
                r
                for r in rows
                if (bool(r["damage"]) == (n == 64)) and r["language"] == language
            ]
            summary = counts(part)
            assert len(part) == n * 6
            report[variant][language] = summary | contrast(part, w, summary)
        del w
    decision = gates(report)
    s.end(
        "result",
        t,
        b,
        issue=pin,
        seed=s.SEED,
        draws=N,
        decisions=c.rows(s.RESULTS, rows),
        rows=len(rows),
        by=report,
        decision=decision,
    )
    print(decision, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
