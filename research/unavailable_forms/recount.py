"""Verify choices, physical outputs, empirical risks and paired intervals independently."""

from collections import Counter, defaultdict
import sys
from zipfile import ZipFile
from math import exp, fsum
from io import BytesIO

import numpy as np
from PIL import Image
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import atlas_book, reading, ink
from . import study as s
from .study import c

POLICIES = ("raw", "decline", "strongest", "pooled")


def list_id(r):
    return r["entry"], r["slot"], r["language"], r["damage"]


def independent(outputs, inputs, stats):
    log = c.consume(s.LOG, outputs["files"]["outputs"])
    raw = c.consume(s.REQUESTS, inputs["files"]["questions"])
    receipts = c.consume(s.RESULTS, stats["decisions"])
    structure = defaultdict(list)
    glyphs = {}
    checked = set()
    n = Counter()
    with atlas_book.open_book() as book, ZipFile(
        c.check(s.FILES, outputs["files"]["packets"])
    ) as z:
        order = sorted(
            book.entries, key=lambda name: c.digest(("public/459/" + name).encode())
        )
        for q, r, g in zip(raw, log, receipts, strict=True):
            entry, slot, language, damage = list_id(r)
            assert list_id(q) == list_id(g) == list_id(r)
            name = order[entry]
            stage = atlas_book.STAGES[slot]
            assert name in q["query"] and r["image"] == q["image"]
            items = [x for x in book.entries[name].pictures if x["stage"] == stage]
            assert len(items) <= 1
            yes = bool(items)
            v = r["reply"]
            guard = v["guard"]
            present = v["sheet"] is not None
            right = present and name == v["title"]
            returns = v["mark"] is not None
            valid = False
            mass = None
            reason = guard["reason"]
            highest = joint = False
            if returns:
                h = v["files"]["answer.png"]
                packet = v["files"]["answer.eqg"]
                checked.update((h, packet))
                if h not in glyphs:
                    blob = z.read(h)
                    assert c.digest(blob) == h
                    glyphs[h] = Glyph.from_image(Image.open(BytesIO(blob)))
                if packet not in glyphs:
                    data = z.read(packet)
                    assert c.digest(data) == packet
                    (glyphs[packet],) = reading.opaque(data).cells
                chosen = glyphs[h]
                assert glyphs[packet] == chosen and chosen.digest == v["mark"]
                top = sorted(range(len(v["logits"])), key=lambda i: -v["logits"][i])[0]
                assert v["slot"] == top
                if right and yes:
                    item = items[0]
                    other = Glyph.from_image(ink.photo(book.picture(item)))
                    if other == chosen:
                        group = book.entries[name]
                        distinct = (
                            sum(x["raster"] == item["raster"] for x in group.pictures)
                            == 1
                        )
                        valid = distinct
                        if not distinct:
                            n["ambiguous_drawing"] += 1
                if reason == "available":
                    extra = [
                        i for i in outputs["headings"] if i not in guard["visible"]
                    ]
                    assert extra == guard["outside"]
                    prob = [exp(t) for t in v["logits"]]
                    more = [exp(t) for t in guard["logits"]]
                    assert len(prob) == len(guard["visible"]) and len(extra) == len(
                        more
                    )
                    highest = all(u < prob[top] for u in more)
                    joint = sum(more) < prob[top]
                    mass = fsum(more) / fsum(more + prob)
                    assert abs(mass - guard["guard"]["chance_absent"]) < 1e-12
                    assert not joint or highest
                else:
                    assert reason == "unknown_caption"
            else:
                assert reason == "no_reply"
            decisions = [returns, False, highest, joint]
            answered = dict(zip(POLICIES, decisions, strict=True))
            assert g["sent"] == answered
            explicit = [
                False,
                present,
                returns and reason == "available" and not highest,
                returns and reason == "available" and not joint,
            ]
            correct = [
                hit and valid if yes else no and right
                for hit, no in zip(decisions, explicit, strict=True)
            ]
            assert g["correct"] == dict(zip(POLICIES, correct, strict=True))
            assert g["available"] == yes and g["opened"] == right
            n["questions"] += 1
            n["returned"] += int(returns)
            n["novel_caption"] += int(reason == "unknown_caption")
            structure[("second" if damage else "main", language)].append(
                (
                    entry,
                    slot,
                    int(yes),
                    right,
                    decisions,
                    correct,
                    mass if right else None,
                )
            )
        assert checked == set(z.namelist())
    return structure, n


def summarize(rows, scope):
    n = len(rows)
    assert n == scope["questions"]
    rows = sorted(rows, key=lambda r: r[:2])
    nbook = n // 6
    assert [(row[0], row[1]) for row in rows] == [
        (h, i) for h in range(nbook) for i in range(6)
    ]
    yes = np.array([r[2] for r in rows], bool)
    right = np.array([r[3] for r in rows], bool)
    quote = np.array([r[4] for r in rows], bool).T
    success = np.array([r[5] for r in rows], bool).T
    assert (yes.sum(), (~yes).sum(), right.sum()) == (
        scope["present"],
        scope["absent"],
        scope["opened"],
    )
    cal = [(r[6], 1 - r[2]) for r in rows if r[6] is not None]
    assert len(cal) == scope["calibration"]["n"]
    if cal:
        f = np.array(cal)
        np.testing.assert_allclose(
            [f[:, 0].mean(), f[:, 1].mean(), np.mean((f[:, 0] - f[:, 1]) ** 2)],
            [scope["calibration"][k] for k in ("mean", "actual", "brier")],
            atol=1e-13,
            rtol=0,
        )
    score = {}
    for i, k in enumerate(POLICIES):
        total = scope["arms"][k]
        credit = success[i]
        answered = quote[i]
        assert total["single"] == sum(credit & yes) and total["rejections"] == sum(
            credit & ~yes
        )
        assert total["quotes"] == answered.sum() and total["wrong_heading"] == sum(
            answered & ~right
        )
        assert total["incorrect"] == sum(answered & ~credit) and total[
            "false_returns"
        ] == sum(answered & ~yes)
        assert (
            abs(total["net_harm"] - (sum(answered & ~credit) - sum(credit & yes)) / n)
            < 1e-14
        )
        score[k] = 0.5 * (credit[yes].mean() + credit[~yes].mean())
        assert abs(score[k] - total["balanced"]) < 1e-14
    rng = np.random.Generator(np.random.PCG64(1200459))
    # Directly enumerate the resampled six-question blocks, with repeated titles.
    parts = np.vstack([yes, success & yes, success & ~yes]).reshape(9, nbook, 6).sum(-1)
    buf = []
    for _ in range(100):
        ids = rng.integers(nbook, size=(100, nbook))
        sampled = parts[:, ids].sum(-1)
        seen = sampled[0]
        mask = (seen > 0) & (seen < n)
        buf.append(
            0.5
            * (sampled[1:5, mask] / seen[mask] + sampled[5:, mask] / (n - seen[mask]))
        )
    estimates = np.concatenate(buf, axis=1)
    base = dict(zip(POLICIES, estimates, strict=True))
    assert estimates.shape[1] == scope["nonempty"]
    base["ideal_decline"] = score["ideal_decline"] = 0.5
    for pair, info in scope["intervals"].items():
        u, v = pair.split("-")
        assert abs(score[u] - score[v] - info["change"]) < 1e-14
        np.testing.assert_allclose(
            np.quantile(base[u] - base[v], [0.025, 0.975]),
            info["bounds"],
            rtol=0,
            atol=1e-14,
        )
        if v != "ideal_decline":
            d = success[POLICIES.index(u)].astype(int) - success[
                POLICIES.index(v)
            ].astype(int)
            assert [int((d == z).sum()) for z in (1, -1)] == info["changes"]
    return len(scope["intervals"])


def run(pin):
    t = s.start("recount")
    stats, b = s.read("result", pin)
    output, _ = s.read("issue", stats["issue"])
    inputs, _ = s.read("source", output["source"])
    groups, n = independent(output, inputs, stats)
    tested = 0
    assert len(groups) == 4
    for (edition, lang), rows in groups.items():
        scope = stats["by"][edition][lang]
        tested += summarize(rows, scope)
        if edition == "main":
            z = scope["arms"]
            diff = scope["intervals"]
            ok = (
                z["raw"]["single"] > 0
                and z["strongest"]["single"] >= 0.75 * z["raw"]["single"]
            )
            slices = (
                z["raw"]["false_returns"] > 0
                and z["strongest"]["false_returns"] <= 0.25 * z["raw"]["false_returns"]
            )
            assert stats["decision"]["gates"][lang] == dict(
                beats_raw=diff["strongest-raw"]["bounds"][0] > 0,
                beats_decline=diff["strongest-decline"]["bounds"][0] > 0,
                beats_ideal_decline=diff["strongest-ideal_decline"]["bounds"][0] > 0,
                retains=ok,
                removes=slices,
            )
    assert n["questions"] == 20304 and tested == 28
    assert stats["decision"]["recommend"] == all(
        x for y in stats["decision"]["gates"].values() for x in y.values()
    )
    assert stats["decision"]["pooled_better"] == all(
        stats["by"]["main"][k]["intervals"]["pooled-strongest"]["bounds"][0] > 0
        for k in s.LANG
    )
    s.end(
        "recount",
        t,
        b,
        result=pin,
        totals=n,
        intervals=tested,
        decision=stats["decision"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
