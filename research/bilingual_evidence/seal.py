"""Read the source pictures and every model record. Never open test references here."""

from collections import Counter
import math
import struct
import sys
from zipfile import ZipFile

import numpy as np

from equisymbol.visual_dialogue import ink, reading_field
from research.visual_dialogue import responses
from . import edition, frame, source, write, match, small, study as s
from .study import c


def verify_crop(photo, output, sites):
    box = tuple(output["box"])
    if box not in sites:
        a, b, x, y = box
        assert all(isinstance(t, int) and not isinstance(t, bool) for t in box)
        assert 0 <= a < x <= photo.shape[1] and 0 <= b < y <= photo.shape[0]
        rgb = np.asarray(photo)[b:y, a:x]
        rgba = np.empty((*rgb.shape[:2], 4), np.uint8)
        rgba[:, :, :3] = rgb
        rgba[:, :, 3] = 255
        sites[box] = c.digest(struct.pack("<II", x - a, y - b) + rgba.tobytes())
    if sites[box] != output["glyph"]:
        raise ValueError("Returned pixels are not from their claimed rectangle")


def check_placement(view, size, raw, expected):
    rect = raw["box"]
    for k, n in enumerate([0, 1, 0, 1]):
        q, r = divmod(int(expected[k]) * size[n], view[n])
        assert q + int(r > 0 and k > 1) == rect[k]


def printed(row, turn, page):
    assert (
        turn["print"]
        == row["print"]
        == ink.visual_hash(source.ask(row["question"]).picture())
    )
    assert turn["limit"] == 32 and tuple(turn["grid"]) == tuple(
        reading_field.grid(page.size, write.r.BUDGET)
    )
    assert len(turn["input"]["images"]) == 2
    assert set(turn["arms"]) == set(turn["logits"]) == set(write.m.RULES)
    for k, item in turn["arms"].items():
        a = write.values(turn, k)
        masses, boxes = write.m.edges(a, turn["grid"])
        med = write.m.enclose(write.m.median(masses, boxes), page.size)
        check_placement(page.size, row["size"], item, med)


def draw(energy, scores):
    # Closed form for four draws, computed from differences of powers at each occupied rank.
    weights = [math.exp(x - max(energy)).as_integer_ratio() for x in energy]
    common = max(b for _, b in weights)
    v = [a * (common // b) for a, b in weights]
    before = 0
    nums = [0] * len(v)
    order = sorted(range(len(v)), key=scores.__getitem__)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[i]] == scores[order[j]]:
            j += 1
        mass = sum(v[k] for k in order[i:j])
        after = before + mass
        z, rem = divmod(after**4 - before**4, mass)
        assert rem == 0
        for k in order[i:j]:
            nums[k] = z * v[k]
        before = after
        i = j
    assert sum(nums) == sum(v) ** 4
    return nums.index(max(nums))


def proposal(r):
    n = len(r["boxes"])
    assert 0 < n <= 96 and len(r["confidence"]) == n
    assert all(0.0 <= x <= 1.0 for x in r["confidence"])
    for x0, y0, x1, y1 in r["boxes"]:
        assert 0 <= x0 < x1 <= r["view"][0] and 0 <= y0 < y1 <= r["view"][1]
    for v in r["arms"].values():
        assert 0 <= v["choice"] < n
        check_placement(r["view"], r["size"], v, r["boxes"][v["choice"]])
    return n


def visual(info, reply, donor, own_tile, foreign_tile):
    n = proposal(info)
    assert set(info["arms"]) == set(match.ARMS)
    assert info["input"] == reply["packet"] and info["foreign"] == donor["packet"]
    assert info["tile"] == own_tile and info["donor_tile"] == foreign_tile
    assert info["map"] == c.digest(bytes.fromhex(reply["logits"]["distribution"]))
    text = reply["record"]["text"] or ""
    assert info["support"] == match.alphabet(text)
    rank = info["rank"]
    assert len(info["greedy"]) == n and set(rank) == {*match.CUES, "optical_exchanged"}
    assert all(np.shape(x) == (n,) and np.isfinite(x).all() for x in rank.values())
    assert np.array_equal(rank["edit"], match.rival.compare(text, info["greedy"]))
    for key, ok in (
        ("spelling", info["support"]["spelling"]),
        ("optical", own_tile),
        ("optical_exchanged", foreign_tile),
    ):
        if not ok:
            assert not any(rank[key])
    loc = match.search.log_map(info["boxes"], info["view"], *write.field(reply))
    assert np.allclose(info["location"], loc, atol=2e-13, rtol=0.0)
    image = 1.5 * np.log(np.maximum(1e-8, info["confidence"]))
    prior = image + 1.35 * np.array(info["location"])
    optical = 16.0 * np.array(rank["optical"])
    combined = prior + optical
    energies = dict(
        image=image,
        map=prior,
        reply=image + optical,
        combined=combined,
        transferred=prior + 16.0 * np.array(rank["optical_exchanged"]),
        log_spelling=prior + rank["spelling"],
    )
    chosen = {k: int(a.argmax()) for k, a in energies.items()}
    chosen.update({k: draw(prior.tolist(), a) for k, a in rank.items()})
    chosen["recheck"] = draw(combined.tolist(), rank["spelling"])
    if chosen != {k: a["choice"] for k, a in info["arms"].items()}:
        raise ValueError("Reranked proposal disagrees")


def compact(row, w):
    n = proposal(w)
    q = source.ask(row["question"], True).picture()
    assert ink.visual_hash(q) == row["compact"] == w["input"]
    _, boxes, count = small.eye.windows(q)
    assert boxes == w["windows"] and count == w["count"]
    assert set(w["arms"]) == set(w["scores"]) == set(small.ARMS)
    assert len(w["readings"]) == n and all(len(z) == 16 for z in w["readings"])
    for k, vals in w["scores"].items():
        assert len(vals) == n and np.isfinite(vals).all()
        pos = vals.index(max(vals))
        a = w["arms"][k]
        assert a["choice"] == pos and a["spell"] == w["readings"][pos]
        assert (a["text"], a["stop"]) == small.eye.reading(a["spell"])


def written(rows, doc):
    emits = []
    tiles = []
    for data, path in frame.groups(write.PATH, rows, doc, pixels=True):
        seen = set()
        with ZipFile(path) as z:
            for reply in data:
                a = responses.replay(z, reply, seen)
                marks = match.g.marks(a.displayed.ink)
                tiles.append(c.digest(marks.tobytes()) if marks is not None else None)
                emits.append(reply)
            assert sorted(z.namelist()) == sorted(t + ".eqg" for t in seen)
    return emits, tiles


def reads(writer, matcher, little):
    rows, doc, b = write.release(writer)
    x, xb = s.read("match", matcher)
    y, yb = s.read("small", little)
    if (
        x["writer"] != writer
        or x["visual"] != match.EYE
        or y["projection"] != doc["projection"]
    ):
        raise ValueError("Different inputs")
    if y["base"] != small.BASE or y["method"] != frame.METHOD or y["seed"] != 1200454:
        raise ValueError("Incorrect compact model")
    allb = b | xb | yb
    assert all(v.items() <= allb.items() for v in (b, xb, yb))
    return rows, (doc, x, y), allb


def main(writer, matcher, little):
    t = s.begin("seal")
    rows, (doc, x, y), b = reads(writer, matcher, little)
    b |= c.pins([s.R / "seal.py"])
    responses_, tiles = written(rows, doc)
    competitors = frame.items(match.PATH, rows, x)
    smalls = frame.items(small.PATH, rows, y)
    count = Counter()
    with ZipFile(edition.original("test.zip")) as photos:
        for row, reply, p, w in zip(rows, responses_, competitors, smalls, strict=True):
            i = row["ordinal"]
            j = row["donor"]
            assert p["donor"] == j and p["print"] == row["print"]
            assert (
                row["language"] == rows[j]["language"] and row["rgb"] != rows[j]["rgb"]
            )
            photo = source.photo(photos, row)
            view = frame.plane(photo)
            assert list(view.size) == reply["view"] == w["view"] == p["view"]
            printed(row, reply, view)
            visual(p, reply, responses_[j], tiles[i], tiles[j])
            compact(row, w)
            crops = {}
            full = np.asarray(photo)
            for d in [reply, p, w]:
                for val in d["arms"].values():
                    verify_crop(full, val, crops)
                    count["crops"] += 1
            count["unique_within"] += len(crops)
            count["responses"] += 1
            count["sites"] += len(p["boxes"])
            count["reduced"] += int(view.size != photo.size)
            count["same_proposals"] += int(
                p["boxes"] == w["boxes"] and p["confidence"] == w["confidence"]
            )
            if (i + 1) % 500 == 0:
                print("verified", i + 1, flush=True)
    assert count["responses"] == s.N and count["crops"] == s.N * 17
    s.publish(
        "seal",
        t,
        b,
        writer=writer,
        matcher=matcher,
        small=little,
        projection=doc["projection"],
        observed=dict(count),
        method=frame.METHOD,
        no_test_reference=True,
    )


def closed(pin):
    doc, b = s.read("seal", pin)
    assert doc["observed"]["crops"] == s.N * 17 and doc["no_test_reference"]
    rows, series, more = reads(doc["writer"], doc["matcher"], doc["small"])
    assert more.items() <= b.items()
    return rows, series, b


def native(rows, series):
    a, b, d = series
    return zip(
        frame.items(write.PATH, rows, a, True),
        frame.items(match.PATH, rows, b),
        frame.items(small.PATH, rows, d),
        strict=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
