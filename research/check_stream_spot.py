"""Recount title and illustrated answers directly from the two visual streams."""

from __future__ import annotations
import sys
import time
import numpy as np
from radial.stream_tape import Joint
from radial.stream_actions import Alphabet, Spellings
from radial.stream_raster import Tiles
from radial.stream_codec import StreamCodec
from research.stream_illustrated_panel import private, validate
from research.stream_shelf import reader
from research.emit_stream_inline import cpu, receipt
from research.replay_stream_illustrated import representative, check
from research.emit_stream_spot import (
    PUB,
    HOME,
    ROWS,
    OLD,
    ARMS,
    FREEZE,
    location,
    load_rows,
    sha,
    read,
    write,
)

CHECK = PUB / "recount.json"


def main(pin):
    t = time.perf_counter()
    cg = cpu()
    assert __debug__ and pin and not CHECK.exists() and sha(PUB / "result.json") == pin
    report = read(PUB / "result.json")
    assert sha(FREEZE) == report["freeze"]
    meta = read(FREEZE)
    for i, signature in enumerate(meta["logs"]):
        f, m = location(i)
        assert sha(m) == signature and sha(f) == read(m)["rows"]
    marks = list(load_rows(HOME / "scores.jsonl.gz", report["private"]))
    assert len(marks) == len(meta["logs"]) == 640
    fp = private("reserve", "key")
    assert sha(fp) == validate(OLD)["samples"]["reserve"]["key"]
    joint = Joint(
        Alphabet.native(Spellings(Tiles.load()), StreamCodec.load("models/glyph-stream/bytes.json"))
    )
    truth = read(fp)
    heads = read(ROWS)
    checks = inks = 0
    store = {}
    with reader() as shelf:
        for i, m in enumerate(marks):
            file, seal = location(i)
            (o,) = load_rows(file, read(seal)["rows"])
            j, route = o["tag"]["ordinal"], o["tag"]["route"]
            assert (j, route) == (m["i"], m["route"])
            entry = heads[j]
            wanted = entry[{"last": "donor", "english": "english"}.get(route, "head")]
            q = representative(joint, o["streams"][0])
            assert q.project() == entry["questions"][route]
            original = truth[j]
            if m["reverse"]:
                original = dict(
                    original, items=original["items"][::-1], targets=original["targets"][::-1]
                )
            for k, z in o["results"].items():
                seen = representative(joint, z["title"])
                if k == "spell":
                    s = z["call"]["raw"]
                    assert not s or s == seen.project()
                else:
                    b = z["call"]["selected"]
                    src = representative(joint, o["streams"][1]) if b["field"] == "subject" else q
                    assert seen.fingerprint == src.take(range(b["begin"], b["end"])).fingerprint
                    parsed = [joint.known(g) for g in seen.cells]
                    if all(v is not None for v in parsed):
                        s = "".join(parsed)
                    else:
                        assert b["field"] == "subject" and b["begin"] == 0 and b["end"] == len(src)
                        s = (
                            o["source"]["reading"]
                            if "\ufffc" not in o["source"]["reading"] and o["source"]["reading"]
                            else None
                        )
                assert z["literal"] == s and m["arms"][k]["scores"]["title"] == (s == wanted)
                checks += 1
                doc = shelf.lookup(s)
                assert (doc.head if doc else None) == z["found"]
                if route in ("direct", "drawing"):
                    a = o["results"][z.get("reuse", k)]["reply"]
                    primary = check(
                        {"trace": dict(a, head=s, key=z["found"]), "visual": a["visual"]},
                        None,
                        original,
                        joint,
                        shelf,
                        k,
                    )
                    assert all(
                        m["arms"][k]["scores"][field] == v
                        for field, v in primary.items()
                        if field != "lead"
                    )
                    inks += 1
            store[route, j] = m
    intervals = 0
    for route, parts in report["results"].items():
        for group, outputs in parts.items():
            streams = ["first", "last"] if route == "both" else [route]
            ids = [
                i
                for i in range(128)
                if group
                in (
                    "all",
                    store[streams[0], i]["language"],
                    "reverse" if store[streams[0], i]["reverse"] else "forward",
                )
            ]
            n = len(ids)
            rng = np.random.default_rng(20270103)
            index = rng.integers(n, size=(10000, n))
            for metric, o in outputs.items():
                hit = {
                    k: np.array(
                        [
                            int(all(store[r, i]["arms"][k]["scores"][metric] for r in streams))
                            for i in ids
                        ]
                    )
                    for k in ARMS
                }
                assert n == o["n"] and {k: sum(v) for k, v in hit.items()} == o["hits"]
                for pair, c in o["paired"].items():
                    x, y = pair.split("-")
                    delta = hit[x] - hit[y]
                    assert (
                        np.count_nonzero(delta > 0) == c["gain"]
                        and np.count_nonzero(delta < 0) == c["loss"]
                    )
                    assert np.array_equal(
                        np.quantile(delta[index].sum(1) / n, [0.025, 0.975]), c["interval"]
                    )
                    intervals += 1
    assert (checks, inks) == (1920, 768)
    write(
        CHECK,
        dict(
            result=pin,
            program=sha(__file__),
            replay=sha("research/replay_stream_illustrated.py"),
            titles=checks,
            illustrated=inks,
            intervals=intervals,
            resources=receipt(cg, t),
        ),
    )
    print("recounted", sha(CHECK), checks, inks, intervals)


if __name__ == "__main__":
    main(sys.argv[1])
