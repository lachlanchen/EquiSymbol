"""Audit decisions, including picture equality and masked glyphs, without rerunning any learner."""

import sys
import time
import unicodedata
from collections import Counter
from PIL import Image, ImageDraw
import numpy as np
from research.check_stream_spot import (
    Joint,
    Alphabet,
    Spellings,
    Tiles,
    StreamCodec,
    reader,
    representative,
    check,
)
from research.stream_exam_kit import load_rows
from research.stream_boundary_panel import TRUTH, PANEL, read, sha, write, HOME, PUB
from research.emit_stream_boundaries import FREEZE, restore_row
from research.emit_stream_inline import cpu, receipt

OUT = PUB / "recount.json"
PRIVATE = HOME / "ink_review.png"
ARMS = ("spell", "varied", "boundary", "catalogue")


def text(j, stream):
    t = [j.known(g) for g in stream.cells]
    if t and all(s is not None for s in t):
        return "".join(t)


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def raw(i, doc, key, gold, j, shelf, manifest, count, previews, diagnosis):
    tag = doc["tag"]
    k = tag["ordinal"]
    route = tag["route"]
    checkp = manifest["cases"][i]
    assert all(checkp[v] == tag[v] for v in ("language", "group", "ordinal", "route"))
    title = key["words"][i]
    assert title == gold["key"]
    wanted = shelf.lookup(title)
    assert (wanted is None) == (route == "absent")
    a = [representative(j, x) for x in doc["streams"]]
    b = doc["boundaries"]
    hits = []
    for n, row in enumerate(b["proposals"]):
        cut = a[0].take(range(row["begin"], row["end"]))
        assert cut.fingerprint == row["pixels"]
        if n < b["tried"]:
            s = text(j, cut)
            if s and shelf.lookup(s):
                hits.append(n)
    assert len(hits) <= 1 and b["chosen"] == (hits or [0])[0]
    count["ranked_proposals"] += len(b["proposals"])
    if hits:
        assert b["tried"] == 1 + hits[0]
    else:
        assert len(b["proposals"]) == b["tried"]
    for method in ARMS:
        v = doc["results"][method]
        visual = representative(j, v["title"])
        log = gold["scores"][method]
        if method == "spell":
            call = v["call"]
            s = call["raw"] if call["reply"]["stop"] == "eos" else None
            assert not s or text(j, visual) == s
        else:
            loc = v["call"]["selected"]
            take = a[int(loc["field"] == "subject")]
            addr = range(loc["begin"], loc["end"])
            assert visual.fingerprint == loc["pixels"] == take.take(addr).fingerprint
            s = text(j, visual)
            if s is None and loc["field"] == "subject" and len(visual) == len(take):
                candidate = doc["source"]["reading"]
                s = candidate if candidate and "\ufffc" not in candidate else None
        assert s == v["literal"] and (s == title) == log["title"]
        found = shelf.lookup(s) if s else None
        assert v["found"] == (found.head if found else None)
        assert log["returned"] == bool(found)
        assert log["entry"] == bool(wanted and found and wanted.head == found.head)
        count["address"] += 1
        if route in ("direct", "drawing"):
            resp = doc["results"][v.get("reuse", method)]["reply"]
            packet = dict(trace=dict(resp, head=s, key=v["found"]), visual=resp["visual"])
            checked = check(packet, None, key["art"][k], j, shelf, method)
            for field, y in checked.items():
                if field in log:
                    assert log[field] == y
            count["complete_replies"] += 1
            if k < 4:
                previews.append((route, k, method, a[-1], representative(j, resp["visual"])))
        if not log["title"]:
            diagnosis[
                "/".join(
                    (
                        route,
                        tag["language"],
                        method,
                        "longer" if s and title in s else "shorter" if s and s in title else "other",
                    )
                )
            ] += 1
    if route.startswith("quotation-"):
        part = int(route.endswith("b"))
        meta = manifest["quotations"][k]
        assert meta["group"] == gold["collection"]
        assert gold["prompt"] == meta["questions"][part]["in_prompt"]
        for method, out in doc["quotation"].items():
            stream = representative(j, out["wire"])
            n = 1 - part if method == "exchanged" else part
            word = key["spans"][k]["answers"][n]
            changed = method == "marked"
            target = meta["questions"][n]["marked" if changed else "target"]
            traced = out["trace"]
            s = text(j, stream)
            assert s == traced["received"]
            assert (traced["span"]["pixels"] if traced["span"] else None) == (
                stream.fingerprint if len(stream) else None
            )
            physical = stream.fingerprint == target
            exact = physical if changed else bool(s and norm(s) == norm(word))
            log = gold["scores"][method]
            assert (
                log["exact"] == exact
                and log["pixels"] == physical
                and log["bytes"] == bool(not changed and s == word)
            )
            assert log["text"] == (s is not None)
            if changed and physical:
                assert s is None and sum(j.known(g) is None for g in stream.cells) == 1
                count["unknown_glyph_returns"] += 1
            if method == "donor" and physical:
                # A matching short answer is sometimes present on another page.
                diagnosis["same_donor/" + meta["group"] + "/" + str(part)] += 1
            count["quotations"] += 1
    if i % 200 == 199:
        print("checked", i + 1, flush=True)


def chart(previews):
    assert len(previews) == 32
    p = Image.new("RGB", (1320, 4 * 8 * 96), "white")
    d = ImageDraw.Draw(p)
    for n, (mode, i, k, q, ans) in enumerate(previews):
        y = n * 96
        d.text((4, y + 10), f"{mode} {i} {k}", fill="black")
        d.line((0, y, 1320, y), fill="gray")
        for x, width, stream in ((124, 256, q), (400, 906, ans)):
            if len(stream):
                im = stream.canvas(columns=14 if x == 124 else 50, side=32)
                im.thumbnail((width, 92))
                p.paste(im, (x, y + 2))
    p.save(PRIVATE)
    return sha(PRIVATE)


def joined(spec, records):
    rows = {(r["tag"]["route"], r["tag"]["ordinal"]): r for r in records}
    assert len(rows) == 1310
    verified = Counter()
    for route, groups in spec.items():
        src = {
            "word": ["word-en", "word-zh"],
            "referents": ["first", "last"],
            "quotation": ["quotation-a", "quotation-b"],
        }.get(route, [route])
        inds = sorted(i for k, i in rows if k == src[0])
        for key, items in groups.items():
            ids = [
                i
                for i in inds
                if key == "all"
                or key == rows[src[0], i]["tag"]["language"]
                or key == rows[src[0], i].get("collection")
                or (key == "no_echo" and not any(rows[k, i]["prompt"] for k in src))
            ]
            n = len(ids)
            assert n and len({rows[k, i]["tag"]["group"] for k in src for i in ids}) == n
            random = np.random.default_rng(20270106)
            draws = random.choice(n, (10000, n))
            for metric, c in items.items():
                assert n == c["n"]
                f = "title" if metric == "fraction" else metric
                methods = tuple(c["hits"])
                a = np.asarray(
                    [
                        [[int(rows[k, i]["scores"][method][f]) for k in src] for i in ids]
                        for method in methods
                    ]
                )
                z = a.mean(axis=2) if f != metric else a.min(axis=2)
                values = dict(zip(methods, z, strict=True))
                assert {k: v.sum() for k, v in values.items()} == c["hits"]
                verified["totals"] += len(methods)
                for name, left, right in [
                    ("spell", "boundary", "spell"),
                    ("varied", "boundary", "varied"),
                    ("conditioning", "catalogue", "boundary"),
                ]:
                    delta = values[left] - values[right]
                    cc = c["contrasts"][name]
                    assert (
                        (delta > 0).sum() == cc["gain"]
                        and (delta < 0).sum() == cc["loss"]
                        and delta.mean() == cc["delta"]
                    )
                    endpoints = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                    assert np.max(np.abs(endpoints - cc["interval"])) < 1e-14
                    verified["paired_intervals"] += 1
    return verified


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    path = PUB / "result.json"
    assert __debug__ and not OUT.exists() and sha(path) == pin
    summary = read(path)
    assert sha(FREEZE) == summary["freeze"] and sha(PANEL) == summary["selection"]
    cfg = read(FREEZE)
    manifest = read(PANEL)
    assert sha(TRUTH) == manifest["truth"]
    truth = read(TRUTH)
    scores = list(load_rows(HOME / "evaluated.jsonl.gz", summary["private"]))
    assert len(scores) == len(cfg["files"]) == len(manifest["cases"]) == 1310
    j = Joint(
        Alphabet.native(Spellings(Tiles.load()), StreamCodec.load("models/glyph-stream/bytes.json"))
    )
    count, diagnosis = Counter(), Counter()
    previews = []
    with reader() as fit, reader("test", pictures=False) as test:
        shelves = dict(fit=fit, test=test)
        assert {k: v.identity for k, v in shelves.items()} == cfg["settings"]["indices"]
        for i, r in enumerate(scores):
            doc = restore_row(i, r["tag"], cfg["digest"], cfg["files"][i])
            raw(
                i,
                doc,
                truth,
                r,
                j,
                shelves[manifest["cases"][i]["index"]],
                manifest,
                count,
                previews,
                diagnosis,
            )
    verified = joined(summary["summary"], scores)
    assert count["address"] == 5240 and count["complete_replies"] == 1024 and count["quotations"] == 2288
    private = chart(previews)
    write(
        OUT,
        dict(
            program=sha(__file__),
            result=pin,
            freeze=summary["freeze"],
            verified=dict(**verified, **count),
            first_four_private=private,
            errors=diagnosis,
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUT), verified, count)


if __name__ == "__main__":
    main(*sys.argv[1:])
