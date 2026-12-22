"""Recount from original page rectangles and replies using a separate aggregation."""

from collections import defaultdict, Counter
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image
from io import BytesIO
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import volume, reading, ink
from . import emit, panel, study as s, result as operator
from .study import c


def key(r):
    return (r["rank"], r["index"], r["view"])


def recount(meta, info, src):
    responses = {
        (r["cohort"], *key(r)): r
        for r in c.consume(emit.OUTPUT, info["files"]["answers"])
    }
    ledger = {
        (r["cohort"], *key(r)): r for r in c.consume(operator.GRADES, meta["ledger"])
    }
    assert len(responses) == len(ledger) == 1024
    a = operator.previous
    g = operator.selection
    full = {
        key(y): y for y in c.consume(a.LOG, c.read(a.RESULT, s.BASEGRADE)["ledger"])
    }
    focus = {
        key(y): y
        for y in c.consume(g.SCORES, c.read(g.RESULT, s.SUBGRADE)["scores"])
        if y["task"] == "field"
    }
    out = defaultdict(dict)
    seen = set()
    n = Counter()
    with volume.library() as book, ZipFile(
        c.check(emit.ARCHIVE, info["files"]["pixels"])
    ) as z:
        pngs = {}
        for name in z.namelist():
            data = z.read(name)
            assert c.digest(data) == name
            if data.startswith(b"\x89PNG"):
                pngs[name] = Glyph.from_image(Image.open(BytesIO(data)))
            else:
                (pngs[name],) = reading.opaque(data).cells
        d = c.read(emit.old.SOURCE, s.OLD)
        for cohort, requests, goals in (
            (
                "original",
                emit.old.source(s.OLD),
                c.consume(
                    emit.old.DATA / "references.jsonl.gz", d["files"]["references"]
                ),
            ),
            (
                "further",
                panel.requests(src),
                c.consume(panel.REFERENCES, src["files"]["references"]),
            ),
        ):
            people = set()
            for i, (r, ref) in enumerate(zip(requests, goals, strict=True)):
                assert ref["rank"] == r["rank"] and r["family"] not in people
                people.add(r["family"])
                sheet, _ = volume.table(book, book.lookup(r["title"]))
                rotated = volume.Table(
                    sheet.title,
                    tuple(
                        sheet.rows[j % len(sheet.rows)]
                        for j in range(1, len(sheet.rows) + 1)
                    ),
                )
                for j, want in enumerate(ref["answers"]):
                    for v in ("typed", "picture"):
                        uid = (cohort, r["rank"], j, v)
                        raw = responses[uid]
                        val = ledger[uid]
                        family = (cohort, r["pool"], i)
                        assert (
                            val["family"] == r["family"]
                            and val["ordinal"] == i
                            and val["target"] == want["ink"]
                        )
                        assert (
                            val["pool"] == r["pool"] == raw["pool"] and uid not in seen
                        )
                        seen.add(uid)
                        marks = {}
                        for mode, record in raw["arms"].items():
                            n["responses"] += 1
                            frame = rotated if mode == "rotated" else sheet
                            im, boxes = frame.render()
                            opened = record.get("page") == ink.visual_hash(im)
                            done = record["stop"] == "complete"
                            n["complete"] += int(done)
                            img = None
                            if done:
                                img, packet = (
                                    pngs[record["files"][x]]
                                    for x in ("answer.png", "answer.eqg")
                                )
                                assert img == packet and img.digest == record["ink"]
                            requested = False
                            value = False
                            if done and opened:
                                rects = [
                                    idx
                                    for idx, b in enumerate(boxes)
                                    if list(b) == record["box"]
                                ]
                                assert len(rects) == 1 and rects[0] == record[
                                    "position"
                                ] == int(np.argmax(record["scores"]))
                                row = frame.rows[rects[0]]
                                assert (
                                    row.ink
                                    == img
                                    == Glyph.from_image(im.crop(boxes[rects[0]]))
                                )
                                requested = row.field == want["field"] and list(
                                    row.addresses
                                ) == [want["address"]]
                                value = want["text"] is None or bool(
                                    row.reading
                                    and c.normalize(row.reading)
                                    == c.normalize(want["text"])
                                )
                            marks[mode] = bool(
                                requested and value and img.digest == want["ink"]
                            )
                            check = val["scores"][mode]
                            assert (
                                check["right"],
                                check["address"],
                                check["complete"],
                                check["ink"],
                            ) == (
                                opened,
                                requested,
                                done,
                                done and img.digest == want["ink"],
                            )
                            if cohort == "original" and mode in ("interval", "matched"):
                                marks[mode + "_wording"] = value
                        if cohort == "original":
                            marks["complete"] = full[uid[1:]]["scores"]["opened"][
                                "correct"
                            ]
                            marks["selected"] = focus[uid[1:]]["scores"]["focus"][
                                "correct"
                            ]
                        assert marks == val["hits"]
                        out[family][v, j] = marks
            assert len(people) == 128
    assert seen == set(responses) and n["responses"] == 5632
    return out, n


def multiplicities(draws):
    sampled = draws.reshape(-1) + 64 * np.repeat(np.arange(10000), 64)
    return np.bincount(sampled, minlength=640000).reshape(10000, 64)


def check_statistics(data, groups):
    rng = np.random.Generator(np.random.PCG64(1200458))
    w = {
        k: multiplicities(rng.choice(64, (10000, 64), replace=True))
        for k in ["sign", "word"]
    }
    counts = Counter()
    for cohort, sets in groups.items():
        for name, res in sets.items():
            pool = ["sign", "word"] if name == "all" else [name]
            weights = np.hstack([w[k] for k in pool])
            rows = [data[u] for k in pool for u in sorted(data) if u[:2] == (cohort, k)]
            assert (
                len(rows) == res["families"] == weights.shape[1]
                and len(rows) * 4 == res["questions"]
            )
            measures = {}
            for mode, summary in res["scores"].items():
                decisions = np.array(
                    [
                        [r[v, i][mode] for v in ("typed", "picture") for i in range(2)]
                        for r in rows
                    ],
                    dtype=np.int64,
                )
                both = decisions[:, ::2] * decisions[:, 1::2]
                total = np.stack((decisions.sum(1), both.sum(1), both.prod(1)), axis=1)
                assert total.sum(axis=0).tolist() == [
                    summary[k] for k in ("single", "pair", "all_four")
                ]
                for j, k in enumerate(("typed", "picture")):
                    assert summary["views"][k] == dict(
                        single=int(decisions[:, 2 * j : 2 * j + 2].sum()),
                        pair=int(both[:, j].sum()),
                    )
                measures[mode] = (decisions, both, total)
                counts["strata"] += 7
            for contrast, details in res["contrasts"].items():
                a, b = contrast.split("-")
                for j, unit in enumerate(("single", "pair")):
                    d = measures[a][j] - measures[b][j]
                    assert details[unit] == [
                        np.count_nonzero(d > 0),
                        np.count_nonzero(d < 0),
                    ]
                gain = measures[a][2] - measures[b][2]
                n = len(rows) * np.array([4, 2, 1])
                series = (weights @ gain) / n
                endpoints = np.quantile(series, (0.025, 0.975), axis=0)
                for j, label in enumerate(("single", "pair", "all_four")):
                    old = details["estimates"][label]
                    np.testing.assert_allclose(
                        old["bounds"], endpoints[:, j], atol=1e-14, rtol=0
                    )
                    assert abs(old["change"] - gain[:, j].sum() / n[j]) < 1e-14
                    counts["intervals"] += 1
    return counts


def run(key):
    t = s.start("recount")
    meta, b = s.read("result", key)
    info, _ = s.read("seal", meta["seal"])
    src, _ = s.read("panel", info["panel"])
    data, n = recount(meta, info, src)
    totals = check_statistics(data, meta["groups"])
    old = meta["groups"]["original"]["all"]
    passed = {
        arm: min(
            old["contrasts"][arm + "-complete"]["estimates"][k]["bounds"][0]
            for k in ("pair", "single")
        )
        > 0
        for arm in ("interval", "matched")
    }
    for name in ("sign", "word"):
        r = meta["groups"]["further"][name]
        passed[name] = (
            min(v["pair"] for v in r["scores"]["interval"]["views"].values()) * 2
            >= r["families"]
            and r["contrasts"]["interval-other"]["estimates"]["pair"]["bounds"][0] > 0
        )
    assert meta["decision"] == dict(
        comparisons=passed, recommend_all=all(passed.values())
    )
    s.end(
        "recount",
        t,
        b | s.bind(s.R / "recount.py"),
        result=key,
        families=len(data),
        checks=n | totals,
        decision=meta["decision"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
