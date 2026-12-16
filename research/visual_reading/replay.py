"""Recover optical decisions, addresses and returned RGBA bytes from the sealed records."""

from __future__ import annotations

from contextlib import ExitStack
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
import json
from math import isfinite
from zipfile import ZipFile

import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

from equisymbol.optics import press as register
from radial.ilm.language import Lens
from radial.ilm.paper import BookInput
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from research.answer_transfer import verify, grade as original, sources
from research.glyph_context import transfer_grade as earlier
from research.visual_anchors import geometry
from research.visual_anchors.grade import if_possible, hash_cells
from research.grade_stream_glance import picture
from research.printed_questions.grade import check_span
from research.stream_legend import sha, read
from research.stream_exam_kit import load_rows

from . import emit as producer, reserve as r, generator, requests as q, exposure

ALIGNED = "aligned"
ERASED = "erased"


def native(name, view, condition):
    label = "glyph" if view == "glyph" else name + "-" + view
    return label if condition == ALIGNED else label + "-erased"


def price(base):
    assert 0 < base["physical"] <= base["ns"]
    return dict(physical=base["physical"], ns=base["ns"])


def comparisons(study, proof, prior):
    if study.tag == "prior":
        if sha(earlier.OUT) != prior:
            raise ValueError("Missing original comparison")
        info = read(earlier.OUT)
        assert info["answers"] == proof["bindings"]["inputs"][0]
        assert info["code"] == {k: sha(k) for k in earlier.CODE}
        docs = list(load_rows(earlier.LEDGER, info["ledger"]))
        assert len(docs) == study.count
        return {d["id"]: d for d in docs}, None
    doc, answers, times = generator.check(prior)
    assert doc["bindings"]["plan"] == proof["bindings"]["inputs"][1]
    groups = defaultdict(list)
    for i, row in enumerate(answers):
        groups[row["id"]].append(dict(**row, timing=[]))
    for sweep, (j, i) in zip(times, q.sweeps(answers), strict=True):
        x = answers[i]
        saved = groups[x["id"]][x["slot"] * 3 + q.FORMATS.index(x["format"])]
        assert saved["slot"] == x["slot"] and saved["format"] == x["format"]
        saved["timing"].append(sweep)
    return groups, doc


def native_rows(study, proof, documents, photos):
    calls = iter(load_rows(study.archive / "calls.gz", proof["files"]["calls.gz"]))
    timings = iter(load_rows(study.archive / "clock.gz", proof["files"]["clock.gz"]))
    groups = defaultdict(list)
    for camera in study.names:
        group = []
        for spec in producer.work(study, documents, photos, camera):
            x = next(calls)
            assert x == dict(**spec, **price(x), reply=x["reply"])
            group.append(x)
            x["timing"] = []
            groups[x["id"]].append(x)
        if study.tag == "new":
            for sweep, index in q.sweeps(group):
                raw = next(timings)
                assert (raw["camera"], raw["sweep"], raw["index"]) == (camera, sweep, index)
                price(raw)
                assert raw["verified"] == (raw["difference"] is None)
                group[index]["timing"].append(raw)
    assert next(calls, None) is next(timings, None) is None
    assert sum(len(g) for g in groups.values()) == proof["calls"]
    assert sum(len(a["timing"]) for g in groups.values() for a in g) == proof["timed"]
    return groups


@lru_cache(maxsize=1)
def stamps():
    return BookInput("trained").stream(" ").blind().cells + register().cells


def reconstruction(scan, photo, typed):
    """Rebuild both sets of glyphs independently of any trained model."""
    if photo is None:
        assert scan == dict(n=len(typed), anonymized=typed.fingerprint)
        return typed.cells, typed.cells
    assert tuple(scan["size"]) == photo.size
    n = len(scan["boxes"])
    assert n == len(scan["confidence"]) == len(scan["choices"]) == scan["n"] and n > 0
    assert all(isfinite(c) and 0 <= c <= 1.00001 for c in scan["confidence"])
    for a, b, c, d in scan["boxes"]:
        assert 0 <= a < c <= photo.width and 0 <= b < d <= photo.height
    ink = tuple(Glyph.from_image(photo.crop(tuple(b))) for b in scan["boxes"])
    assets = stamps()
    assert all(
        i is None or isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(assets)
        for i in scan["choices"]
    )
    predicted = tuple(g if i is None else assets[i] for i, g in zip(scan["choices"], ink, strict=True))
    assert hash_cells(ink) == scan["original"] and hash_cells(predicted) == scan["anonymized"]
    return ink, predicted


def recognition(passage, typed, layout, boxes, working):
    """Report one-to-one matches and address-free edit distance on nonspace ink.

    The former needs exactly one covering crop at the typesetter's centre and
    exactly one centre inside that crop. The latter compares the two sequences
    after removing only positive identifications of the canonical gap.
    """
    sites = geometry.sole_center(layout, boxes)
    visible = {j for j, m in enumerate(layout) if m.visible}
    expected = [typed.cells[i].digest for i in sorted(visible)]
    assert len(expected) == sum(not x.isspace() for x in passage)
    counts = np.zeros(len(layout), dtype=np.int64)
    centers = np.asarray([g.center for g in layout])
    for a, b, c, d in boxes:
        counts += (centers[:, 0] >= a) & (centers[:, 1] >= b) & (centers[:, 0] < c) & (centers[:, 1] < d)
    pairs = [(j, i) for j, i in enumerate(sites) if i in visible and counts[i] == 1]
    observed = [g.digest for g in working if g != stamps()[0]]
    right = sum(working[j] == typed.cells[i] for j, i in pairs)
    correct = len(set(i for j, i in pairs if working[j] == typed.cells[i]))
    assert right == correct <= len(visible)
    aliases = palette()
    return dict(
        characters=len(layout),
        detected=len(working),
        ink=len(visible),
        matched=len(pairs),
        recovered=right,
        unassigned=sum(g.digest not in aliases for g in working),
        visible_edits=Levenshtein.distance(expected, observed),
    )


@lru_cache(maxsize=1)
def palette():
    return frozenset(g.digest for g in stamps())


def decoder(cells):
    return Lens(tuple(lexicon().known(g) for g in cells))


def inspect_route(blob, typed, layout, sizes, targets, scan):
    if blob is not None:
        with Image.open(BytesIO(blob)) as im:
            page = im.convert("RGBA")
    else:
        page = None
    if scan is None:
        assert page is not None
        ink = working = ()
    else:
        ink, working = reconstruction(scan, page, typed)
    if page is not None:
        rects = scan["boxes"] if scan else []
        reach, witness = if_possible(rects, page.size, layout, sizes, targets)
        recount = verify.ink_index(page.size, layout)
        visible = {i for i, p in enumerate(layout) if p.visible}

    @lru_cache(maxsize=None)
    def find(left, right):
        if page is None:
            return list(range(left, right))
        b = rects[left:right]
        sites = verify.crop_coverage(page.size, layout, b)
        assert sites == recount(b)
        if reach is not None:
            assert visible.intersection(sites) == set(np.flatnonzero(reach[left] <= right))
        return sites

    def recover(site):
        if page is None:
            return True
        if witness[site] is None:
            return False
        i, j, a, b = witness[site]
        assert set(find(i, j)) & visible == set(range(a, b)) & visible
        return True

    return ink, working, find, recover


def local_score(out, inputs, image, query, slot, passage, spans, visible, payload):
    observed, working, positions, possible = inputs
    assert out["question"] == query.fingerprint and out["length"] == len(query)
    failure = "camera" if not working else "width" if len(query) + len(working) > 960 else None
    assert out["error"] == failure
    sites = []
    if failure:
        assert out["reason"] and "left" not in out and "evidence" not in out
        printed = False
        holes = None
    else:
        i, j = out["left"], out["right"]
        assert (
            0 <= i < j <= len(working)
            and j - i <= 96
            and 0 <= out["score"] <= 1.00001
            and out["reason"] is None
        )
        for field, k, subset in (("visible", "visual", working), ("observed", "evidence", observed)):
            actual = picture(payload(out[k]))
            assert actual == Folio(tuple(subset[i:j])) and actual.fingerprint == out[field]
        decoded = decoder(working[i:j])
        assert decoded.text == out["spelling"] and list(decoded.holes) == out["holes"]
        choices = {"".join(passage[a:b].split()) for a, b in spans}
        printed = decoded.text is not None and "".join(decoded.text.split()) in choices
        holes = len(decoded.holes)
        sites = positions(i, j)
    correct, strict = original.score(
        dict(failed=failure, sites=sites, view="image" if image else "glyph"), spans, visible
    )
    reachable = possible(slot)
    assert not correct or reachable
    assert not strict or correct
    return dict(
        exact=correct,
        strict=strict,
        spelling=printed,
        both_criteria=correct and printed,
        failed=failure,
        reachable=reachable,
        holes=holes,
        sites=sites,
        slot=slot,
    )


def compare_old(d, baseline, out, summary):
    assert (d["id"], d["key"]) == (baseline["id"], baseline["key"])
    if out["camera"] == "local":
        name = "shared" if out["condition"] == ALIGNED else "shared-erased"
        prior = baseline["image"][name][out["slot"]]
        assert all(summary[k] == prior[k] for k in ("slot", "exact", "strict", "failed"))
        assert summary["sites"] == (prior["sites"] or [])


def other_scores(generator_rows, passage, answers):
    scores = defaultdict(list)
    assert len(generator_rows) == 6
    for row in generator_rows:
        k = "qwen-" + row["format"]
        slot = row["slot"]
        assert len(scores[k]) == slot
        out = check_span(row, passage, answers[slot])

        def timed(sample):
            check = check_span(sample["difference"] or row, passage, answers[slot])
            return dict(
                sweep=sample["sweep"],
                ns=sample["ns"],
                identical=sample["verified"],
                exact=check["exact"],
            )

        out.update(timing=[timed(x) for x in row["timing"]], slot=slot)
        scores[k].append(out)
    return scores


def assess(study, d, press, examples, targets, metadata, control, get):
    identity = d["id"]
    assert identity == targets["id"] == metadata["id"] and d["key"] == targets["key"]
    typed, questions, uncompressed, layout = press.item(d)
    if study.tag == "new":
        questions = [BookInput("trained").stream(v).blind().visual for v in d["questions"]]
    sizes = [len(x) for x in questions]
    answers = targets["targets"]
    assert len(questions) == len(answers) == 2 and len(typed) == len(layout) == len(d["passage"])
    visible = {i for i, x in enumerate(layout) if x.visible}
    page = {}
    for k in study.views:
        obj = get("pages", metadata[k])
        assert obj == (
            r.encode(uncompressed, k) if study.tag == "new" else producer.large.png(uncompressed)
        )
        page[k] = obj
    sensors = {}
    routes = {}
    scores = defaultdict(list)
    for call in examples:
        slot = call["slot"]
        view = call["format"]
        camera = call["camera"]
        out = call["reply"]
        scan_id = out.get("scan")
        tag = (camera, view)
        if tag not in routes:
            scan = json.loads(get("crops", scan_id)) if scan_id else None
            inputs = inspect_route(page.get(view), typed, layout, sizes, answers, scan)
            routes[tag] = (scan_id, inputs)
            if view != "glyph":
                sensors[camera + "-" + view] = recognition(
                    d["passage"], typed, layout, scan["boxes"] if scan else [], inputs[1]
                )
        saved, inputs = routes[tag]
        assert scan_id == saved and identity == call["id"]

        def evaluate(record):
            assert record.get("scan") == saved
            return local_score(
                record,
                inputs,
                view != "glyph",
                questions[slot],
                slot,
                d["passage"],
                answers[slot],
                visible,
                lambda h: get("answers", h),
            )

        metrics = evaluate(out)
        if study.tag == "prior":
            compare_old(d, control, call, metrics)
        times = []
        for sample in call["timing"]:
            score = metrics if sample["verified"] else evaluate(sample["difference"])
            times.append(
                dict(
                    sweep=sample["sweep"],
                    **price(sample),
                    identical=sample["verified"],
                    **{k: score[k] for k in ("exact", "spelling", "both_criteria")},
                )
            )
        name = native(camera, view, call["condition"])
        assert len(scores[name]) == slot
        scores[name].append(dict(**metrics, timing=times))

    if study.tag == "new":
        scores.update(other_scores(control, d["passage"], answers))
    assert all(len(s) == 2 for s in scores.values())
    return dict(id=identity, key=d["key"], scores=scores, sensors=sensors)


def verify_all(study, pin, comparison):
    release = producer.closed(study, pin)
    contrast, generator_info = comparisons(study, release, comparison)
    press, docs, photos = producer.enrollment(study)
    calls = native_rows(study, release, docs, photos)
    assert set(calls) == set(contrast) == {d["id"] for d in docs}
    assert release["register"] == hash_cells(stamps())
    prior = study.tag == "prior"
    exposed = {} if prior else exposure.verify(release["bindings"]["inputs"][2])
    # Only open original annotations once all model files, source links
    # and terminal receipts have passed on both full collections.
    target, meta = (sources.Y, sources.OUT) if prior else (r.Y, r.OUT)
    assert sha(target) == read(meta)["targets"]
    refs = read(target)
    out = []
    with ExitStack() as stack:
        archives = {
            k: stack.enter_context(ZipFile(study.archive / (k + ".zip")))
            for k in ("answers", "crops", "pages")
        }
        seen = {k: set() for k in archives}

        def get(kind, key):
            data = verify.verified_bytes(archives[kind], key)
            seen[kind].add(key)
            return data

        for j, (doc, t, photo) in enumerate(zip(docs, refs, photos, strict=True), 1):
            i = doc["id"]
            record = assess(study, doc, press, calls[i], t, photo, contrast[i], get)
            record["overlap"] = exposed.get(i)
            out.append(record)
            if j % 64 == 0:
                print("independently reconstructed", j, flush=True)
        assert all(
            len(seen[k]) == len(archives[k].namelist()) and seen[k] == set(archives[k].namelist())
            for k in archives
        )
    return release, generator_info, out
