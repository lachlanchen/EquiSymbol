"""Evaluate the position and reading of emitted pictures after both panels close."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import json
import sys
import time
import unicodedata

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

from radial.stream_exchange import loads
from radial.stream_folio import Folio, Glyph
from research import stream_manuscript_order as pairing
from research import stream_manuscript_sources as data
from research import stream_ancient_material as ancient
from research.read_stream_manuscripts import verified
from research.emit_stream_manuscripts import (
    ARMS,
    PANELS,
    ROOT,
    PUB,
    location,
    channels,
    inputs,
    original,
    reservation,
)
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

RESULT = PUB / "result.json"
LEDGER = ROOT / "edits.jsonl.gz"
SEED = 841302
N = 10000


def normalized(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def vocabulary(frozen):
    raw = PUB.parent / "routing/camera.json"
    assert sha(raw) == reservation.CAMERA
    names = original()["reference"]["symbols"]
    filename = ROOT.parent / "reading/names.txt"
    assert sha(filename) == names == frozen["symbols"]
    chars = filename.read_bytes().decode("utf8")
    assert len(chars) == frozen["alphabet"]
    return frozenset(normalized(chars))


def truth(pin):
    # Verify all outputs again at entry. The projection excludes quotation prompts,
    # author OCR alternatives, commentary, and the text of each scan's QA turn.
    archive, records = verified(pin)
    labels = []
    spec = data.certify(reservation.INVENTORY)
    for m, obj in zip(spec["assignment"], data.rows(["chars"]), strict=True):
        if m["split"] != "test" or m["row"] != m["original"]:
            continue
        chars = obj["chars"]
        assert all(a["offset"] < b["offset"] for a, b in zip(chars, chars[1:]))
        labels.append((m["source"], "".join(c["text"] or "" for c in chars), chars))
    a = ancient.roster(reservation.ANCIENT)
    file = ancient.LOCAL / "reserve.json"
    assert sha(file) == a["private"]["reserve"]
    # Two levels of arrays from a checksummed JSON file. Select only
    # transcript lines by position. Validate each with its publisher hash.
    lines = file.read_text().removesuffix("\n").split("\n")
    assert len(lines) == 6 * 96 + 2
    for r in a["cases"]["reserve"][48:]:
        transcript = json.loads(lines[4 + 6 * r["ordinal"]].strip().removesuffix(","))
        assert ancient.key(transcript) == r["text"]
        labels.append((r["image"], transcript, None))
    assert len(labels) == len(records) == 160
    assert all(v[0] == r["input"]["source"] for v, r in zip(labels, records, strict=True))
    return archive, records, labels


def restore_page(rec, page, joint):
    body = rec["transfer"]["native"]
    p = location(body["sha"])
    packet = p.read_bytes()
    assert sha256(packet).hexdigest() == body["sha"] and len(packet) == body["bytes"]
    out = joint.read(loads(packet, joint))
    glyphs = out.cells
    assert not any(a or b for a, b in out.errors) and glyphs.fingerprint == rec["surface"]
    assert len(out.objects) == body["local"] and len(glyphs) == len(rec["text"])
    cells = []
    previous = -1
    for block, cell in zip(rec["marks"], glyphs.cells, strict=True):
        rect = tuple(block["rect"])
        col = block["column"]
        assert col >= 0 and col in (previous, previous + 1)
        previous = col
        box = Glyph.from_image(page.crop(rect), line=col, box=rect)
        assert cell.rgba == box.rgba and (cell.width, cell.height) == (box.width, box.height)
        cells.append(box)
    assert Folio(tuple(cells)).fingerprint == glyphs.fingerprint
    return len(cells)


def grade(data, text, chars, alphabet):
    ref = normalized(text)
    label = data["text"]
    output = normalized(label)
    counts = Counter(
        pages=1,
        reference=len(ref),
        oov=sum(c not in alphabet for c in ref),
        missing_type=len(set(ref) - alphabet),
        returned=len(data["marks"]),
        empties=int(not len(data["marks"])),
        proposed=len(output),
        edits=Levenshtein.distance(ref, output),
        raw_edits=Levenshtein.distance(text, label),
        raw_reference=len(text),
        exact=int(ref == output),
    )
    if chars is None:
        return dict(counts=counts)
    reference = pairing.xyxy([g["bbox_px"] for g in chars])
    layout = pairing.measure(reference, [a["rect"] for a in data["marks"]])
    assert counts["returned"] == layout["counts"]["returned"] == len(label)
    counts.update({k: v for k, v in layout["counts"].items() if k != "returned"})
    walk = dict(layout["chain"])
    for j, item in enumerate(chars):
        v = item["text"] or ""
        scalar = len(v) == 1
        seen = j in walk
        correct = seen and bool(v) and label[walk[j]] == v
        for name, condition in [
            ("all", True),
            ("uncertain", bool(item["uncertain"])),
            ("supplementary", scalar and ord(v) > 65535),
            ("compound_or_absent", not scalar),
            ("representable", scalar and len(normalized(v)) == 1 and normalized(v) in alphabet),
        ]:
            if condition:
                counts[name] += 1
                counts[name + "_ordered"] += int(seen)
                counts[name + "_correct"] += int(correct)
    counts["order_cost"] = counts["spatial"] - counts["ordered"]
    assert counts["ordered"] == counts["all_ordered"]
    layout["counts"] = counts
    return layout


def rates(counts, geometry):
    assert counts["reference"] > 0
    stats = dict(cer=counts["edits"] / counts["reference"], oov=counts["oov"] / counts["reference"])
    if geometry:
        n, m = counts["labels"], counts["returned"]
        for mode in ("ordered", "spatial"):
            k = counts[mode]
            stats[mode + "_f1"] = pairing.f1(k, n, m)
            stats[mode + "_precision"] = k / m if m else 0.0
            stats[mode + "_recall"] = k / n if n else 0.0
        stats["lost_to_order"] = stats["spatial_f1"] - stats["ordered_f1"]
        stats["located_and_read"] = counts["all_correct"] / n
    return stats


def difference(d, draws):
    scores = d[draws].mean(1)
    return dict(
        mean=float(d.mean()),
        ci=np.quantile(scores, [0.025, 0.975]).tolist(),
        wins=int((d > 0).sum()),
        ties=int((d == 0).sum()),
        losses=int((d < 0).sum()),
    )


def summarize(rows, split):
    subset = [row for row in rows if row["split"] == split]
    groups = sorted(set(row["group"] for row in subset))
    geometry = split == "test"
    assert len(groups) == (4 if geometry else 24)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(len(groups), size=(N, len(groups)))
    scores = {}
    by_book = {}
    for arm in ARMS:
        hits = defaultdict(Counter)
        for r in subset:
            hits[r["group"]].update(r["answers"][arm]["counts"])
        summaries = {k: rates(hits[k], geometry) for k in groups}
        by_book[arm] = {
            key: np.array([summaries[g][key] for g in groups]) for key in summaries[groups[0]]
        }
        totals = Counter()
        for x in hits.values():
            totals.update(x)
        scores[arm] = dict(
            counts=totals,
            micro=rates(totals, geometry),
            macro={k: float(v.mean()) for k, v in by_book[arm].items()},
            by_book=summaries,
        )
    comparisons = {}
    for arm in ARMS:
        if arm == "adapted":
            continue
        comparisons[arm] = {
            "cer_gain": difference(by_book[arm]["cer"] - by_book["adapted"]["cer"], draws)
        }
        if geometry:
            for name in ("ordered_f1", "spatial_f1", "located_and_read"):
                comparisons[arm][name + "_gain"] = difference(
                    by_book["adapted"][name] - by_book[arm][name], draws
                )
    return dict(groups=len(groups), arms=scores, relative_to=comparisons)


def verdict(scores, success):
    a = scores["test"]
    checks = dict(pixels=success, minimum=a["arms"]["adapted"]["macro"]["ordered_f1"] >= 0.8)
    for k in ("published", "calibrated"):
        delta = a["relative_to"][k]["ordered_f1_gain"]
        checks[k + "_mean"] = delta["mean"] >= 0.02
        checks[k + "_wins"] = delta["wins"] >= 3
    permit = all(checks.values())
    drop = scores["reserved"]["relative_to"]["published"]["cer_gain"]["ci"][0] > 0
    return dict(
        controls=checks, manuscripts=permit, external_gain=drop, ordinary_vertical=permit and drop
    )


def costs(records):
    out = {}
    for name in ARMS:
        examples = [r["results"][name] for r in records]
        out[name] = {
            "phases": {
                k: dict(
                    total=sum(v["times"][k] for v in examples),
                    median=float(np.median([v["times"][k] for v in examples])),
                )
                for k in ("locate", "transfer", "read")
            },
            "streams": {
                a: {
                    k: sum(v["transfer"][a][k] for v in examples)
                    for k in ("n", "local", "unique", "bank_rgba", "bytes", "words")
                }
                for a in ("native", "qwen")
            },
        }
    return out


def replay(pin):
    if not __debug__ or not pin or sha(RESULT) != pin:
        raise ValueError("Missing or modified grades")
    meta = read(RESULT)
    assert meta["source"] == sha(__file__)
    frozen, _ = verified(meta["predictions"])
    entries = list(load_rows(LEDGER, meta["ledger"]))
    assert len(entries) == 160 and [r["input"] for r in entries] == list(data_rows())
    return meta, entries, frozen


def data_rows():
    from research.emit_stream_manuscripts import roster

    return roster()


def run(pin):
    start = time.perf_counter()
    c = cpu()
    assert not RESULT.exists() and not LEDGER.exists() and __debug__
    cv2.setNumThreads(1)
    archive, records, labels = truth(pin)
    alphabet = vocabulary(archive)
    joint = channels()["native"]
    rows = []
    processed = 0
    for item, (m, blob, _), (source, text, chars) in zip(records, inputs(), labels, strict=True):
        assert m["source"] == source == item["input"]["source"]
        page = data.open_page(blob)
        answers = {}
        for name in ARMS:
            rec = item["results"][name]
            processed += restore_page(rec, page, joint)
            answers[name] = grade(rec, text, chars, alphabet)
        rows.append(dict(input=item["input"], group=m["group"], split=m["split"], answers=answers))
        if not len(rows) % 20:
            print("recovered", len(rows), processed, flush=True)
    report = {k: summarize(rows, k) for k in PANELS}
    assert processed == sum(report[k]["arms"][n]["counts"]["returned"] for k in PANELS for n in ARMS)
    assert report["test"]["arms"]["adapted"]["counts"]["labels"] == 22032
    assert report["test"]["arms"]["adapted"]["counts"]["supplementary"] == 4822
    assert report["test"]["arms"]["adapted"]["counts"]["uncertain"] == 243
    decision = verdict(report, True)
    write(
        RESULT,
        dict(
            predictions=pin,
            source=sha(__file__),
            ledger=save_rows(LEDGER, rows),
            reader_size=len(alphabet),
            seed=SEED,
            resamples=N,
            panels=report,
            decision=decision,
            decoded=processed,
            costs=costs(records),
            resources=receipt(c, start),
        ),
    )
    replay(sha(RESULT))
    print(sha(RESULT), decision, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
