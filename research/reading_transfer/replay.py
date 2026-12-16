"""Reconstruct recovered pages independently of the training or prediction loop."""

from __future__ import annotations

from contextlib import ExitStack
import json
from zipfile import ZipFile

from research.stream_legend import read, sha
from research.stream_exam_kit import load_rows
from research.visual_language import parity
from research.visual_reading import replay as old, reserve as r
from . import emit as new, learning


def compare_scan(current, prior, job, new_call, old_call):
    """Check the ordered rectangles and working pictures, allowing confidence drift."""
    fields = ("id", "key", "slot", "condition", "ordinal", "raster", "question", "clock", "format")
    assert all(new_call[k] == old_call[k] for k in fields)
    assert new_call["reply"]["question"] == old_call["reply"]["question"]
    if job == "glyph":
        assert new_call["reply"]["scan"] == old_call["reply"]["scan"]
        return
    assert old_call["camera"] == new_call["camera"] == "joint"

    def body(f, key):
        if key is None:
            return None
        x = json.loads(old.verify.verified_bytes(f, key))
        del x["confidence"]
        return x

    x = new_call["reply"].get("scan")
    y = old_call["reply"].get("scan")
    assert body(current, x) == body(prior, y)


def inspect(pin):
    release = new.closed(pin)
    schedule = release["bindings"]
    original, grades = schedule["inputs"][3:5]
    prior = read(new.PRIOR.freeze)
    reference = parity.before(grades, original)
    press, docs, photos = new.base.enrollment(new.PRIOR)
    assert release["register"] == prior["register"] == old.hash_cells(old.stamps())
    assert release["pages"] == sha(new.PRIOR.archive / "pages.zip")
    cases = old.native_rows(new.PRIOR, prior, docs, photos)
    generator, meta = old.comparisons(new.PRIOR, prior, reference["control"])
    native = {
        a: old.native_rows(new.study(a), release["models"][a], docs, photos) for a in learning.ARMS
    }
    assert all(set(records) == set(generator) == set(cases) for records in native.values())
    earlier = list(load_rows(r.PRIVATE / "grades.jsonl.gz", reference["ledger"]))
    assert len(earlier) == len(cases) == 512
    assert sha(r.Y) == read(r.OUT)["targets"]
    targets = read(r.Y)
    exposure = old.exposure.verify(prior["bindings"]["inputs"][2])
    result = []
    with ExitStack() as s:
        pages = s.enter_context(ZipFile(new.PRIOR.archive / "pages.zip"))
        previous = s.enter_context(ZipFile(new.PRIOR.archive / "crops.zip"))
        files = {
            a: dict(
                pages=pages,
                **{
                    k: s.enter_context(ZipFile(new.study(a).archive / (k + ".zip")))
                    for k in ("answers", "crops")
                },
            )
            for a in learning.ARMS
        }
        seen = {a: {k: set() for k in files[a]} for a in files}

        def getter(arm):
            def get(kind, k):
                seen[arm][kind].add(k)
                return old.verify.verified_bytes(files[arm][kind], k)

            return get

        for n, (doc, t, p, before) in enumerate(zip(docs, targets, photos, earlier, strict=True), 1):
            key = doc["id"]
            assert before["id"] == key and before["key"] == doc["key"]
            assert before["overlap"] == exposure[key]
            selected = {
                (item["slot"], item["format"], item["condition"]): item
                for item in cases[key]
                if item["camera"] == "joint" or item["format"] == "glyph"
            }
            assert len(selected) == 12
            entry = dict(
                id=key, key=doc["key"], overlap=exposure[key], systems={"original": before["scores"]}
            )
            for arm in learning.ARMS:
                calls = native[arm][key]
                assert len(calls) == 12
                for c in calls:
                    j, v, m = c["slot"], c["format"], c["condition"]
                    compare_scan(files[arm]["crops"], previous, v, c, selected[(j, v, m)])
                fresh = old.assess(new.PRIOR, doc, press, calls, t, p, generator[key], getter(arm))
                assert all(y == before["sensors"][tag] for tag, y in fresh["sensors"].items())
                for name, stats in fresh["scores"].items():
                    if name.startswith("qwen-"):
                        assert stats == before["scores"][name]
                entry["systems"][arm] = dict(fresh["scores"])
            result.append(entry)
            if n % 64 == 0:
                print("recovered", n, flush=True)
        for arm, group in files.items():
            for name, book in group.items():
                assert len(seen[arm][name]) == len(book.namelist()) and seen[arm][name] == set(
                    book.namelist()
                )
    return release, meta, reference, result
