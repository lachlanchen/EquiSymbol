"""Recreate the full score grids, private input references and bit addresses independently."""

from __future__ import annotations
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from math import sqrt
import json
import struct
from time import perf_counter
import sys
from zipfile import ZipFile

import numpy as np
from radial.stream_folio import Folio
from radial.stream_shaping import Shaper
from research import emit_stream_scroll as run
from research import grade_stream_votes as earlier
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows

SCHEDULE = "c289ffa262fec4fe6e4581e120d27f4039200eb9ac193fba3fa9776032cfd85e"
CHECK = run.PUBLIC / "audit.json"
PRIVATE = run.HERE / "verified.gz"
SCRIPT = "research/audit_stream_scroll.py"
W = 96


def expected(q, n):
    if q + n <= 960:
        return [(0, n)]
    c = 960 - q
    last = 4 * ((n - c + 3) // 4)
    width = (c - 192) // 4 * 4
    hops = 1
    while hops * width < last:
        hops += 1
    starts = [(last * i // hops) // 4 * 4 for i in range(hops + 1)]
    return [(a, min(a + c, n)) for a in starts]


def choice(grid):
    loc = int(np.argmax(grid))
    pos, off = divmod(loc, W)
    return pos, pos + off + 1, float(grid.flat[loc])


def sheet(n):
    return np.minimum(n - np.arange(n), W)[:, None] > np.arange(W)


def materialized(q, n, blocks):
    """Solve the overlap means against full coordinates. No frontier or retirement."""
    views = expected(q, n)
    long = len(views) > 1
    assert len(blocks) == len(views) + int(long)
    for (a, b), block in zip(views + ([(0, n)] if long else []), blocks, strict=True):
        good = sheet(b - a)
        assert (
            good.shape == block.shape
            and np.isfinite(block[good]).all()
            and np.isneginf(block[~good]).all()
        )
    first = choice(blocks[0])
    if not long:
        return (
            dict.fromkeys(("prefix", "confidence", "aligned", "mean", "global", "raw"), first),
            0.0,
            0.0,
            0,
        )
    maxima = np.full((n, W), -np.inf)
    prob = maxima.copy()
    counts = np.zeros((n, W), np.int32)
    total = np.zeros((n, W))
    adjusted = np.zeros((n, W))
    gaps = [0.0]
    squared = 0.0
    comparisons = 0
    for i, (a, b) in enumerate(views):
        x = blocks[i].astype(float)
        good = np.isfinite(x)
        if i:
            u, z = views[i - 1]
            assert u < a < b and z - a >= 192 and z < b
            delta = x[: z - a][sheet(z - a)] - blocks[i - 1][a - u :][sheet(z - a)]
            shift = float(delta.sum()) / delta.size
            gaps.append(gaps[-1] + shift)
            squared += float(np.square(delta - shift).sum())
            comparisons += delta.size
        peak = x.max()
        c = peak + np.log(np.exp(x - peak).sum())
        prob[a:b] = np.maximum(prob[a:b], x - c)
        maxima[a:b] = np.maximum(maxima[a:b], x)
        counts[a:b] += good
        total[a:b] += np.where(good, x, 0)
        adjusted[a:b] += np.where(good, x - gaps[-1], 0)
    assert np.array_equal(counts > 0, sheet(n))
    result = dict(prefix=first, raw=choice(maxima), confidence=choice(prob), global_=choice(blocks[-1]))
    result["global"] = result.pop("global_")
    for name, grid in [("aligned", adjusted), ("mean", total)]:
        np.divide(grid, counts, out=grid, where=counts > 0)
        grid[counts == 0] = -np.inf
        result[name] = choice(grid)
    return result, sqrt(squared / comparisons), max(gaps) - min(gaps), comparisons


def unpack(encoded):
    """Recover each factor digit from basis columns. Check all other columns."""
    packet = b64decode(encoded, validate=True)
    assert len(packet) == 80
    values = []
    p = 0
    for bits in (6, 6, 6, 7):
        n = 2**bits
        u = np.unpackbits(np.frombuffer(packet, np.uint8, count=n // 4, offset=p))
        p += n // 4
        digit = sum(int(u[2 * (1 << j)]) << j for j in range(bits))
        assert (u[::2] + u[1::2] == 1).all()
        assert all(((digit & i).bit_count() & 1) == v for i, v in enumerate(u[::2].tolist()))
        values.append(digit)
    loc = values[0] * 4096 + values[1] * 64 + values[2]
    assert values[3] < W
    return loc, loc + values[3] + 1


def planes(row, f):
    blocks = []
    for item in row["logits"]:
        assert f.tell() == item["offset"]
        raw = f.read(item["bytes"])
        assert sha256(raw).hexdigest() == item["sha"]
        blocks.append(np.frombuffer(raw, "<f4").reshape(item["n"], W))
    return blocks


def validate_answers(row, page, blocks, archive, seen):
    q, n = row["sizes"]
    result, rms, amplitude, shared = materialized(q, n, blocks)
    assert set(result) == set(row["arms"])
    delta = 0.0
    geom = row["geometry"]
    assert geom["shared"] == shared and geom["candidates"] == int(sheet(n).sum())
    assert abs(geom["rms"] - rms) < 1.0e-10 and abs(geom["offset_range"] - amplitude) < 1.0e-10
    for name, expected_ in result.items():
        start, stop, logit = expected_
        out = row["arms"][name]
        assert (out["left"], out["right"]) == (start, stop) == unpack(out["packet"]) and out[
            "stop"
        ] == "edge"
        delta = max(delta, abs(logit - out["score"]))
        assert abs(logit - out["score"]) < 1.0e-10
        part = Folio(page[start:stop])
        assert part.fingerprint == out["picture"]
        data = struct.pack("<I", len(part)) + b"".join(
            struct.pack("<II", x.width, x.height) + x.rgba for x in part.cells
        )
        key = sha256(data).hexdigest()
        assert key == out["rgba"]
        if key not in seen:
            assert archive.read(key) == data
            seen.add(key)
    return delta


def references(spec, lang, brush):
    """Verify labels from original offsets and shapes, after every score has been released."""
    ds = run.data
    guard, _ = ds.short.src.twin.protected()
    table = ds.short.raw(lang)
    base = ds.PRIVATE / lang
    receipts = load_rows(base / "references.gz", spec["files"]["references.gz"])
    i = 0
    for d, grp in enumerate(table):
        texts = [s["context"] for s in grp["paragraphs"]]
        assert not guard.overlaps(" ".join(texts))
        paragraphs = [brush(s) for s in texts]
        merged = []
        starts = []
        for item in paragraphs:
            if merged:
                merged.extend(brush(" ").cells.cells)
            starts.append(len(merged))
            merged.extend(item.cells.cells)
        article = ds.digest(merged)
        for j, (shaped, para) in enumerate(zip(paragraphs, grp["paragraphs"], strict=True)):
            assert not guard.overlaps(para["context"])
            reverse = {idx: t for t, idx in enumerate(shaped.offsets)}
            for qa in para["qas"]:
                assert not guard.overlaps(qa["question"])
                query = brush(qa["question"])
                found = set()
                record = next(receipts)
                for answer in qa["answers"]:
                    term = answer["text"]
                    t = answer["answer_start"]
                    assert term and shaped.text[t : t + len(term)] == term and t >= 0
                    for x, lo in reverse.items():
                        end = x + len(term)
                        if end in reverse and shaped.text.startswith(term, x):
                            hi = reverse[end]
                            group = Folio(shaped.cells.cells[lo:hi])
                            if any(g.rgba != bytes([255]) * len(g.rgba) for g in group.cells):
                                found.add((lo, hi, group.fingerprint))
                assert record["doc"] == d and record["paragraph"] == j and record["index"] == i
                assert record["offsets"] == list(shaped.offsets) and starts[j] == record["base"]
                assert record["all_widths"] == [list(x) for x in sorted(found)]
                assert record["sites"] == [list(x) for x in sorted(found) if x[1] - x[0] <= W]
                assert record["sizes"] == [len(query.cells), len(shaped.cells), len(merged)]
                yield record | dict(
                    query=query.fingerprint,
                    small=shaped.fingerprint,
                    large=article,
                    id=sha256(qa["id"].encode()).hexdigest(),
                )
                i += 1
    assert i == ds.N and next(receipts, None) is None


def bind(freeze, old):
    if not freeze or not old or sha(run.FREEZE) != freeze or sha(earlier.RESULT) != old:
        raise ValueError("Missing independent digests")
    assert sha(run.PUBLIC / "schedule.json") == SCHEDULE
    plan = read(run.PUBLIC / "schedule.json")
    assert all(sha(k) == v for k, v in plan["code"].items())
    assert run.SOURCE == plan["inputs"] and sha(earlier.DETAIL) == read(earlier.RESULT)["private"]
    codes = {
        k: sha(k) for k in (SCRIPT, earlier.HERE, "radial/stream_shaping.py", "radial/stream_folio.py")
    }
    assert sha(run.data.RESULT) == run.SOURCE
    return dict(release=freeze, previous=old, schedule=SCHEDULE, code=codes)


def main(freeze, old):
    cg = cpu()
    start = perf_counter()
    if CHECK.exists() or PRIVATE.exists():
        raise ValueError("Preserve the original audit")
    b = bind(freeze, old)
    info, rows = run.frozen(freeze)
    study = read(run.data.RESULT)
    plan = read(run.PUBLIC / "schedule.json")
    counts = plan["totals"].values()
    assert info["totals"]["bytes"] == sum(z["bytes"] for z in counts)
    assert info["totals"]["scores"] == sum(z["scores"] for z in counts)
    previous = {
        (r["section"], r["index"]): r
        for r in load_rows(earlier.DETAIL, read(earlier.RESULT)["private"])
        if r["section"] in run.data.LANGS
    }
    assert len(previous) == 2030
    seen = set()
    maximum = 0.0
    order = sha256()
    with (run.DEST / "logits.bin").open("rb") as f, ZipFile(run.DEST / "answers.zip") as archive:
        for i, ((source, _, stream), row) in enumerate(zip(run.sources(study), rows, strict=True)):
            assert all(row[k] == v for k, v in source.items())
            order.update(json.dumps(source, sort_keys=True).encode())
            maximum = max(maximum, validate_answers(row, stream, planes(row, f), archive, seen))
            if i % 1000 == 999:
                print(i + 1, round(perf_counter() - start, 2), flush=True)
        assert not f.read(1)
        assert seen == set(archive.namelist()) and len(seen) == info["unique"] == len(archive.namelist())
    assert plan["order"] == order.hexdigest()
    totals = {k: Counter() for k in run.data.LANGS}
    stored = []
    brush = Shaper()
    prior_ids = []
    for lang in run.data.LANGS:
        current = []
        for r in references(study["sides"][lang], lang, brush):
            current.append(r["id"])
            totals[lang]["checked"] += 1
            for detail in ("paragraph", "article"):
                for condition in run.CONDITIONS:
                    row = rows[len(stored)]
                    assert (row["lang"], row["index"], row["condition"], row["view"]) == (
                        lang,
                        r["index"],
                        condition,
                        detail,
                    )
                    assert (
                        row["question"] == r["query"]
                        and row["page"] == r["small" if detail == "paragraph" else "large"]
                    )
                    offset = 0 if detail == "paragraph" else r["base"]
                    all_truth = [[a + offset, c + offset, pic] for a, c, pic in r["all_widths"]]
                    if detail == "paragraph" and r["previous"] is not None:
                        oldrow = (
                            previous.pop((lang, r["previous"]))
                            if condition == "erased"
                            else previous[lang, r["previous"]]
                        )
                        assert r["sites"] == oldrow["sites"] and (oldrow["p"], oldrow["q"]) == (
                            r["small"],
                            r["query"],
                        )
                        ref = oldrow["erased" if condition == "erased" else "same"]["shift"]
                        out = row["arms"]["aligned"]
                        totals[lang][condition + "_old"] += 1
                        totals[lang][condition + "_same"] += int(
                            ref["address"] == [out["left"], out["right"]]
                            and ref["ink"] == out["picture"]
                        )
                    stored.append(
                        dict(
                            lang=lang,
                            index=r["index"],
                            publisher=r["id"],
                            doc=r["doc"],
                            paragraph=r["paragraph"],
                            offset=offset,
                            paragraph_cells=r["sizes"][1],
                            view=detail,
                            condition=condition,
                            all_widths=all_truth,
                        )
                    )
        if prior_ids:
            assert prior_ids == current
        prior_ids = current
    assert not previous and len(stored) == len(rows)
    file = save_rows(PRIVATE, stored)
    assert bind(freeze, old) == b
    result = dict(
        bindings=b,
        rows=len(rows),
        answers=info["totals"]["outputs"],
        same_singletons=info["totals"]["same"],
        max_score_error=maximum,
        readback=totals,
        labels=file,
        unique=len(seen),
        cost=receipt(cg, start),
    )
    write(CHECK, result)
    print(sha(CHECK), result["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
