"""Replay the physical input and emitted glyphs after all writer releases."""

from __future__ import annotations

from io import BytesIO
import json
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from radial.ilm.tokens import lexicon
from research.emit_stream_inline import receipt
from research.glyph_law.retention import exam, reader, old
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.visual_language import parity
from research.visual_reading import replay, grade as registered
from . import free as f
from .free import r, src

RESULT = f.PUBLIC / "result.json"
LEDGER = f.LOCAL / "grades.jsonl.gz"
ARMS = f.replies.ARMS
LABELS = tuple(f"{k}-{v}" for k in ARMS for v in f.CONDITIONS)
PRIMARY = "context-glyph"
REPEATS = 10000
SEED = 602960
FIELDS = (
    "exact",
    "literal",
    "eos",
    "extract",
    "cap",
    "valid",
    "nonempty",
    "camera_failure",
    "too_long",
    "lifted",
    "cells",
    "emissions",
    "actions",
    "unknowns",
    "unstopped_exact",
    "control",
)


def streams(doc, face, press, meta, calls, pages, crops):
    """Recover the actual camera output, even when the earlier answerer exceeded its width."""
    typed, _, source, layout = press.item(doc)
    assert len(typed) == len(layout) == len(doc["passage"])
    results = {"glyph": (f.letter(face, doc["passage"]).cells, None, None)}
    for view in r.VIEWS:
        pixels = replay.verify.verified_bytes(pages, meta[view])
        assert pixels == r.encode(source, view)
        shots = [x for x in calls if x["camera"] == "joint" and x["format"] == view]
        assert shots and all(x["raster"] == meta[view] for x in shots)
        keys = {x["reply"].get("scan") for x in shots}
        assert len(keys) == 1
        key = next(iter(keys))
        if key is None:
            results[view] = (None, None, "ValueError")
        else:
            scan = json.loads(replay.verify.verified_bytes(crops, key))
            _, predicted = replay.reconstruction(
                scan, Image.open(BytesIO(pixels)).convert("RGBA"), typed
            )
            results[view] = (predicted, key, None)
    return results


def score(q, labels, answer, doc, spans, decoder, known):
    assert (answer is None) == (labels["failure"] is not None)
    if answer is None:
        glyphs = None
    else:
        assert q.page is not None and q.uid == labels["uid"]
        glyphs = f.external.record.read(q.page, answer)
        assert f.external.record.write(q.page, glyphs) == answer
        assert len(glyphs.decisions.events) <= q.limit == 48
    sheet = reader.inspect(glyphs, decoder, known)
    z = exam.converted(dict(uid=labels["uid"], answer=sheet))
    passage = doc["passage"]
    assert spans and all(0 <= a < b <= len(passage) for a, b in spans)
    # The existing passage scorer calls this normalization family 'mlqa'.
    # The four actual collection names remain separate in all reporting.
    gold = dict(
        id=labels["uid"],
        task="mlqa",
        language=doc["key"][:2],
        source=passage,
        answers=[passage[a:b] for a, b in spans],
    )
    measures = exam.grades(gold, z, None)
    measures.update(
        camera_failure=int(labels["failure"] == "ValueError"),
        too_long=int(labels["failure"] == "capacity"),
        unknowns=len(sheet["positions"]),
        **{k: sheet[k] for k in ("lifted", "emissions", "cells", "actions")},
    )
    assert measures["lifted"] + measures["emissions"] == measures["cells"]
    assert not measures["exact"] or (z["stop"] == "eos" and z["valid"])
    return dict(grades=measures, ink=sheet["hash"], stop=z["stop"], text=z["text"])


def rebuild(pin, history):
    if not __debug__ or not pin or sha(f.FREEZE) != pin:
        raise ValueError("Expected all three terminal releases")
    document = read(f.FREEZE)
    ledger = f.verify(document)
    incoming = f.calls(ledger)
    study = f.STUDY
    visual = document["binding"]["visual"]
    earlier = parity.before(history, visual)
    past = f.original.closed(study, visual)
    press, docs, photos = f.original.enrollment(study)
    previous = replay.native_rows(study, past, docs, photos)
    assert past["register"] == replay.hash_cells(replay.stamps())
    assert set(previous) == {x["id"] for x in docs}
    flags = replay.exposure.verify(past["bindings"]["inputs"][2])
    baseline = load_rows(r.PRIVATE / "grades.jsonl.gz", earlier["ledger"])
    assert sha(r.Y) == read(r.OUT)["targets"]
    targets = read(r.Y)
    face = f.BookInput("trained")
    decoder = old.pen.visual.Interpreter.load(read(src.PUBLIC.parent / "fit.json")["replay"])
    known = lexicon().known
    out = []
    seen = set()
    with ZipFile(study.archive / "pages.zip") as pages, ZipFile(study.archive / "crops.zip") as crops:
        for n, (doc, meta, refs, base) in enumerate(
            zip(docs, photos, targets, baseline, strict=True), 1
        ):
            i = doc["id"]
            assert i == meta["id"] == refs["id"] == base["id"]
            assert doc["key"] == refs["key"] == base["key"] and base["overlap"] == flags[i]
            assert len(refs["targets"]) == 2
            actual = streams(doc, face, press, meta, previous[i], pages, crops)
            scores = {k: [] for k in LABELS}
            for question, info in f.turns(doc, face, actual):
                assert info["uid"] not in seen
                seen.add(info["uid"])
                for arm, x in next(incoming).items():
                    assert {k: v for k, v in x.items() if k != "reply"} == info
                    label = arm + "-" + info["view"]
                    assert len(scores[label]) == info["slot"]
                    scores[label].append(
                        score(
                            question,
                            info,
                            x["reply"],
                            doc,
                            refs["targets"][info["slot"]],
                            decoder,
                            known,
                        )
                    )
            out.append(dict(id=i, key=doc["key"], overlap=flags[i], scores=scores))
            if n % 64 == 0:
                print("replayed", n, flush=True)
    assert next(incoming, None) is None and len(seen) == f.COUNT
    assert len(out) == len({d["id"] for d in out}) == 512
    return out, ledger


def pairs():
    for view in f.CONDITIONS:
        for before in ("guided", "shape"):
            yield "context-" + view, before + "-" + view
        yield "shape-" + view, "guided-" + view
    for arm in ARMS:
        yield arm + "-glyph", arm + "-erased"
        for v in r.VIEWS:
            yield arm + "-" + v, arm + "-glyph"


def summary(rows, repeats=REPEATS):
    parts = {}
    by_label = {label: [] for label in LABELS}
    for j, key in enumerate(r.NAMES):
        docs = [row for row in rows if row["key"] == key]
        n = len(docs)
        if not n:
            parts[key] = dict(n=0)
            continue
        samples = registered.reference.draws(n, SEED + j, repeats)
        weights = np.asarray([np.bincount(ix, minlength=n) for ix in samples], dtype="f8")
        assert np.all(weights.sum(1) == n)
        counts = {}
        tests = {}
        table = {}
        for label in LABELS:
            records = [[x["grades"] for x in doc["scores"][label]] for doc in docs]
            items = sum(records, [])
            assert len(items) == 2 * n
            m = np.asarray([[s["exact"] for s in pair] for pair in records], dtype="i8")
            assert m.shape == (n, 2) and np.isin(m, [0, 1]).all()
            table[label] = m
            draws = weights @ np.column_stack([m.sum(1), m.prod(1)]) / np.array([2 * n, n])
            by_label[label].append(draws)
            counts[label] = dict(
                **{k: sum(x[k] for x in items) for k in FIELDS},
                n=2 * n,
                rate=float(m.mean()),
                both=int(m.prod(1).sum()),
                f1=float(np.mean([x["f1"] for x in items])),
                interval=registered.interval(draws[:, 0]),
                both_interval=registered.interval(draws[:, 1]),
            )
        for a, b in pairs():
            diff = table[a] - table[b]
            tests[a + "/" + b] = dict(
                delta=float(diff.mean()),
                gains=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                interval=registered.interval((weights @ diff.sum(1)) / (2 * n)),
            )
        parts[key] = dict(n=n, scores=counts, comparisons=tests)
    assert sum(v["n"] for v in parts.values()) == len(rows)
    if not all(v["n"] for v in parts.values()):
        return dict(collections=parts, macro=None, comparisons=None)
    macro = {}
    for k, dist in by_label.items():
        boot = np.mean(dist, axis=0)
        macro[k] = dict(
            rate=float(np.mean([p["scores"][k]["rate"] for p in parts.values()])),
            both=float(np.mean([p["scores"][k]["both"] / p["n"] for p in parts.values()])),
            interval=registered.interval(boot[:, 0]),
            both_interval=registered.interval(boot[:, 1]),
        )
    contrasts = {}
    for a, b in pairs():
        tag = a + "/" + b
        terms = [v["comparisons"][tag] for v in parts.values()]
        dist = np.mean(
            [x[:, 0] - y[:, 0] for x, y in zip(by_label[a], by_label[b], strict=True)], axis=0
        )
        contrasts[tag] = dict(
            delta=float(np.mean([t["delta"] for t in terms])),
            gains=sum(t["gains"] for t in terms),
            losses=sum(t["losses"] for t in terms),
            interval=registered.interval(dist),
        )
    return dict(collections=parts, macro=macro, comparisons=contrasts)


def verdict(report):
    terms = {}
    for v in ("glyph", *r.VIEWS):
        vs = {}
        for k in ("guided", "shape"):
            tag = "context-" + v + "/" + k + "-" + v
            effect = report["comparisons"][tag]["interval"][0] > 0
            floor = min(m["comparisons"][tag]["delta"] for m in report["collections"].values())
            vs[k] = dict(superior=effect, worst=floor, passes=effect and floor >= -0.03)
        terms[v] = dict(controls=vs, passes=all(x["passes"] for x in vs.values()))
    sensitive = report["comparisons"][PRIMARY + "/context-erased"]["interval"][0] > 0
    main = sensitive and terms["glyph"]["passes"]
    return dict(
        primary=main,
        images=main and all(terms[v]["passes"] for v in r.VIEWS),
        sensitive=sensitive,
        views=terms,
    )


def main(pin, history):
    start = perf_counter()
    cg = src.bounds(8, False)
    cv2.setNumThreads(1)
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError("Preserve the original judgments")
    rows, ledger = rebuild(pin, history)
    assert all(sum(d["key"] == k for d in rows) == 128 for k in r.NAMES)
    full = summary(rows)
    clean = summary([d for d in rows if not d["overlap"]])
    outcome = verdict(full)
    digest = save_rows(LEDGER, rows)
    assert rows == list(load_rows(LEDGER, digest))
    assert sha(f.FREEZE) == pin
    write(
        RESULT,
        dict(
            release=pin,
            previous=history,
            implementation=sha(__file__),
            ledger=digest,
            records=len(rows) * 2 * len(LABELS),
            documents=len(rows),
            seed=SEED,
            draws=REPEATS,
            all=full,
            without_pretraining_matches=clean,
            decision=outcome,
            models={k: x["inventory"] for k, x in ledger.items()},
            cost=receipt(cg, start),
        ),
    )
    print("terminal", outcome, sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
