"""Replay sealed pixels against source boxes before scoring selective answers."""

from __future__ import annotations
from collections import Counter
from io import BytesIO
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
from radial.stream_folio import Glyph, Folio
from research.answer_transfer import verify
from research.grade_stream_glance import picture
from research.visual_reading.replay import decoder
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt
from . import emit, stats, sources as data, pictures, thresholds, fit
from .emit import earlier, e


OUT = data.PUBLIC / "result.json"
LEDGER = data.PRIVATE / "grades.gz"


def input_key(r):
    return r["kind"], r["view"], r["id"]


def admit(pin):
    rel = emit.sealed(pin)
    digest = rel["files"]["records.gz"]
    counts = Counter()
    seen = set()
    for row in load_rows(emit.BASE / "records.gz", digest):
        key = input_key(row)
        assert key not in seen and key[1] in stats.CONDITIONS
        assert (row["failure"] and not row["arms"]) or (
            row["failure"] is None and set(row["arms"]) == set(fit.SYSTEMS)
        )
        seen.add(key)
        counts[key[:2]] += 1
    assert counts == {(k, v): n for k, m in rel["counts"].items() for v, n in m.items()}
    return rel


def labels(rel):
    book = pictures.verify(rel["bindings"]["views"])
    r = pictures.eligibility(book["population"])
    name = "dev.labels.gz"
    decisions = {}
    for row, label in zip(
        pictures.inputs(r), load_rows(data.PRIVATE / name, r["private"][name]), strict=True
    ):
        assert row["id"] == label["id"] and row["id"] not in decisions
        decisions[row["id"]] = dict(
            kind="dev",
            group=row["group"],
            language=row["language"],
            id=row["id"],
            passage=pictures.rawsha(row["passage"].encode()),
            absent=label["absent"],
            sites=label["sites"],
            overlap=label["overlap"],
            answers={},
        )
    assert len(decisions) == 9285
    meta = read(earlier.r.OUT)
    assert sha(earlier.r.Y) == meta["targets"]
    for doc, label in zip(earlier.r.inputs(earlier.SOURCE), read(earlier.r.Y), strict=True):
        assert doc["id"] == label["id"] and len(label["targets"]) == 2
        for i, gold in enumerate(label["targets"]):
            identity = doc["id"] + "-" + str(i)
            assert identity not in decisions and len(gold) > 0
            decisions[identity] = dict(
                kind="retention",
                group=doc["id"],
                language=doc["key"][:2],
                id=identity,
                passage=pictures.rawsha(doc["passage"].encode()),
                absent=False,
                sites=gold,
                overlap={},
                answers={},
            )
    assert len(decisions) == 10309
    return decisions


class Marks:
    """The union of covered pixels carries ink weights from the original printing."""

    def __init__(self, layout, size):
        self.size = size
        self.layout = layout
        self.items = {}
        self.visible = {i for i, v in enumerate(layout) if v.visible}
        width, height = size
        index, values, owner = [], [], []
        for i in sorted(self.visible):
            stamp = layout[i]
            y, x = np.nonzero(stamp.ink)
            values.append(stamp.ink[y, x])
            index.append((y + stamp.y) * width + (x + stamp.x))
            owner.append(np.full(len(x), i, "i4"))
        self.indices = np.concatenate(index)
        self.labels = np.concatenate(owner)
        self.mass = np.concatenate(values)
        self.total = np.bincount(self.labels, self.mass, minlength=len(layout))
        assert set(np.flatnonzero(self.total)) == self.visible
        self.mask = np.zeros((height, width), dtype=bool)

    def covered(self, boxes):
        key = tuple(tuple(b) for b in boxes)
        if key in self.items:
            return self.items[key]
        width, height = self.size
        for x, y, z, t in key:
            assert 0 <= x < z <= width and 0 <= y < t <= height
            self.mask[y:t, x:z] = True
        hits = self.mask.ravel()[self.indices]
        covered = np.bincount(self.labels[hits], self.mass[hits], minlength=len(self.layout))
        result = set(np.flatnonzero((2 * covered >= self.total) & (self.total > 0)))
        if not self.items:
            assert result == set(verify.crop_coverage(self.size, self.layout, boxes)) & self.visible
        for x, y, z, t in key:
            self.mask[y:t, x:z] = False
        self.items[key] = result
        return result


def outcomes(answer, rules, *, failed, n, photo, read_strip, marks, p, targets):
    failure = failed or answer.get("failure")
    if failure:
        return {
            stats.POLICIES[k]: dict(failure=failure, accepted=False, exact=False, spelled=False)
            for k in rules
        }
    scores = e.Scores(**answer["scores"])
    start, stop = scores.start, scores.stop
    assert 0 <= start < stop <= n and stop - start == len(answer["boxes"]) <= 96
    e.validate(
        [start * 96 + (stop - start - 1), scores.concentration, scores.evidence, scores.presence], 0, n
    )
    decisions = {k: rule.accept(scores) for k, rule in rules.items()}
    assert decisions == answer["accept"]
    assert answer["stop"] == ("quoted" if decisions["calibrated"] else "no_evidence")
    crop = read_strip(answer["evidence"])
    glyphs = read_strip(answer["working"])
    assert crop == Folio(tuple(Glyph.from_image(photo.crop(box)) for box in answer["boxes"]))
    assert len(crop) == len(glyphs)
    words = decoder(glyphs.cells)
    assert words.text == answer["spelling"] and list(words.holes) == answer["holes"]
    actual = marks.covered(answer["boxes"])
    location = bool(actual) and any(actual == (set(range(a, b)) & marks.visible) for a, b in targets)
    printed = {"".join(p[a:b].split()) for a, b in targets}
    spelling = words.text is not None and "".join(words.text.split()) in printed
    return {
        stats.POLICIES[k]: dict(failure=None, accepted=value, exact=location, spelled=spelling)
        for k, value in decisions.items()
    }


def replay(rel):
    rules = {a: thresholds.policies(a, read(thresholds.OUT)) for a in fit.SYSTEMS}
    joined = labels(rel)
    fonts = {k: data.printing.Print(k) for k in data.LANG}
    predictions = iter(load_rows(emit.BASE / "records.gz", rel["files"]["records.gz"]))
    use = set()
    with ZipFile(emit.BASE / "quotes.zip") as z:

        def strip(digest):
            raw = z.read(digest)
            assert pictures.rawsha(raw) == digest
            use.add(digest)
            return picture(raw)

        for i, (kind, language, v, p, blob, questions) in enumerate(emit.source_stream(rel["bindings"])):
            with Image.open(BytesIO(blob)) as image:
                photo = image.convert("RGBA")
            clean, positions = fonts[language].print(p)
            assert data.printing.encode(clean, v) == blob and len(positions) == len(p)
            marks = Marks(positions, clean.size)
            for q in questions:
                pred = next(predictions)
                target = joined[q["id"]]
                assert input_key(pred) == (kind, v, q["id"])
                assert target["kind"] == kind and target["group"] == pred["family"] == q["group"]
                assert target["language"] == pred["language"] == language and pred["passage"] == target[
                    "passage"
                ] == pictures.rawsha(p.encode())
                assert pred["question"] == pictures.rawsha(q["question"].encode()) and pred[
                    "image"
                ] == pictures.rawsha(blob)
                assert target["absent"] == (not target["sites"])
                assert v not in target["answers"] and all(
                    0 <= a < b <= len(p) and b - a <= 96 for a, b in target["sites"]
                )
                if pred["failure"] == "width":
                    assert len(q["question"]) + pred["detected"] > data.LIMIT
                answers = {}
                for arm in fit.SYSTEMS:
                    r = pred["arms"].get(arm, {})
                    metrics = outcomes(
                        r,
                        rules[arm],
                        failed=pred["failure"],
                        n=pred["detected"],
                        photo=photo,
                        read_strip=strip,
                        marks=marks,
                        p=p,
                        targets=target["sites"],
                    )
                    answers.update({arm + "/" + k: o for k, o in metrics.items()})
                assert set(answers) == set(stats.ARMS)
                target["answers"][v] = answers
            if (i + 1) % 256 == 0:
                print("recovered", i + 1, len(use), flush=True)
        assert next(predictions, None) is None and len(z.namelist()) == rel["stored_strips"] == len(use)
    assert all(set(r["answers"]) == set(stats.CONDITIONS) for r in joined.values())
    return list(joined.values())


def main(pin):
    t = perf_counter()
    root = cpu()
    if OUT.exists() or LEDGER.exists():
        raise FileExistsError("Preserve the original grades")
    rel = admit(pin)
    paths = ["research/visual_evidence/" + key + ".py" for key in ("grade", "stats")]
    code = {
        f: sha(f)
        for f in (
            *paths,
            "research/visual_reading/replay.py",
            "research/answer_transfer/verify.py",
            "research/grade_stream_glance.py",
        )
    }
    records = replay(rel)
    results = stats.review(records)
    for lang, pairs in (("en", 3644), ("zh", 3)):
        assert results["summary"][lang]["pairs"] == pairs
    assert all(sha(k) == v for k, v in code.items()) and rel == admit(pin)
    stamp = save_rows(LEDGER, records)
    assert all(a == b for a, b in zip(records, load_rows(LEDGER, stamp), strict=True))
    cost = receipt(root, t)
    assert cost["seconds"] < 7200 and not cost["swap_bytes"]
    write(OUT, dict(freeze=pin, ledger=stamp, code=code, cost=cost, **results))
    print("qualified", results["decision"]["confirm"], "terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
