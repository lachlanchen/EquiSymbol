"""Check the installed optional reader on the enrolled switching prefixes."""

from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from . import study as s, release, emit as e, seal
from .study import c

ITEMS = "delivery.gz"
ARCHIVE = "delivery.zip"


def requests(doc):
    runs = release.inputs(doc["check"])
    selected = list(s.rows(doc, release.TABLE))
    done = 0
    for view in e.ORIGINAL:
        groups = {}
        for r in seal.scan(runs, "input", view):
            groups.setdefault(r["i"], []).append(r)
        for i, j, scope, linked, image, qs in e.previous.cases(e.ROSTER, view):
            for item in selected:
                if item["mode"] != view or item["i"] != i:
                    continue
                assert i == j and c.digest(image) == item["media"]
                count = item["turn"] + 1
                indices = range(count) if linked else [count - 1]
                seq = [(qs[k], groups[i][k]) for k in indices]
                assert all(
                    v["query"] == c.digest(q) and v["failure"] is None for q, v in seq
                )
                yield item, image, seq
                done += 1
    assert done == len(selected)


def extract(row, files):
    copy = dict(row)
    assert copy.pop("read_seconds") >= 0
    keys = sorted(files.keys() - {"page-marked.png"})
    if row["action"] == "declined" and row["selection"]["mode"] == "joint":
        assert row["source"] is row["answer"] is row["evidence"] is None
        assert not (
            {"answer.eqg", "source.eqg", "answer.png", "source.png", "context.png"}
            & set(keys)
        )
    else:
        assert row["source"]["packet"] == c.digest(files["source.eqg"])
        assert row["answer"]["packet"] == c.digest(files["answer.eqg"])
    return dict(reading=copy, files={k: c.digest(files[k]) for k in keys})


def compare(left, right):
    return json.loads(json.dumps(left)) == json.loads(json.dumps(right))


def direct(doc, net, save, counts):
    from equisymbol.follow_page import Book

    for case, image, seq in requests(doc):
        book = Book(net, "adaptive", image)
        moves = []
        original = None
        for k, (q, expected) in enumerate(seq):
            out = book.ask(q)
            full = book.files | out.files
            item = extract(out.record, full)
            if original is None:
                original = item
            for path, sha in item["files"].items():
                assert save(full[path]) == sha
            r = item["reading"]
            sel = r["selection"]
            assert r["number"] == sel["count"] == k + 1
            role = sel["mode"]
            moves.append(role)
            raw = None if r["source"] is None else r["source"]["packet"]
            shown = None if r["answer"] is None else r["answer"]["packet"]
            agreed = sel["rejected"] if sel.get("rejected") else False
            h = sel["proposal"] if agreed else raw
            counts["turns"] += 1
            counts["declined"] += int(r["action"] == "declined")
            counts["withheld"] += int(agreed)
            counts["route_matches"] += int(role == expected["route"])
            counts["raw_matches"] += int(h == expected["original"])
            counts["complete_matches"] += int(
                role == expected["route"]
                and (r["action"] == "declined") == expected["reject"]
                and h == expected["original"]
                and (agreed or shown == expected["display"])
            )
            yield dict(case=case, turn=k, reset=False, **item)
        if any(k.startswith("to_") for k in case["types"]):
            counts["expected_switches"] += 1
            counts["reproduced_switches"] += int(
                len(moves) >= 2
                and moves[-1] != moves[-2]
                and "to_" + moves[-1] in case["types"]
            )
        book.reset()
        call = book.ask(seq[0][0])
        actual = extract(call.record, book.files | call.files)
        assert compare(actual, original)
        counts["resets"] += 1
        yield dict(case=case, turn=0, reset=True, **actual)


def server(doc, anchor):
    import ilm_client as client

    api = client.Reader()
    assert api.capabilities()["study"] == "adaptive"
    expected = iter(s.rows(anchor, ITEMS))
    checked = 0
    with ZipFile(s.file(anchor, ARCHIVE)) as z:
        for case, image, seq in requests(doc):
            for k in range(len(seq) + 1):
                turn = k % len(seq)
                q = seq[turn][0]
                out = api.follow(q) if turn else api.ask(q, image, mode="study")
                item = next(expected)
                assert (
                    item["case"] == case
                    and item["turn"] == turn
                    and item["reset"] == (k == len(seq))
                )
                actual = extract(out.record["reading"], out.files)
                assert compare(
                    actual, dict(reading=item["reading"], files=item["files"])
                )
                for name, digest in item["files"].items():
                    assert out.files[name] == z.read(digest)
                checked += 1
    assert (
        next(expected, None) is None
        and checked == anchor["calls"]["turns"] + anchor["calls"]["resets"]
    )
    return checked


def main(released, match=None):
    stage = "live" if match else "delivery"
    t, b = s.begin(
        stage,
        s.R / "delivery.py",
        s.R / "release.py",
        s.path("release"),
        e.CODE,
        s.E / "follow_page.py",
        s.E / "document_eye/question_series.py",
        s.E / "document_eye/room.py",
        "ilm_client.py",
        s.E / "document_eye/room.js",
        c.check(s.A / "application.md", release.PLAN),
    )
    doc = s.read("release", released)
    assert doc["verified"]
    from equisymbol import follow_page

    assert follow_page.RELEASES["adaptive"] == doc["reader"]
    if match:
        cp = s.read("delivery", match)
        assert cp["verified"] and cp["release"] == released
        n = server(doc, cp)
        s.finish(
            stage,
            t,
            b,
            delivery=match,
            release=released,
            calls=n,
            verified=True,
            recommend=cp["continuity"],
        )
        return
    net = follow_page.load("adaptive")
    counts = Counter()
    with TemporaryDirectory(dir=s.W) as d:
        p = Path(d)
        with ZipFile(p / ARCHIVE, "x") as store:
            save = e.a.Payloads(store)
            stamp = c.rows(p / ITEMS, direct(doc, net, save, counts))
        for name in (ARCHIVE, ITEMS):
            assert not (s.W / name).exists()
            (p / name).rename(s.W / name)
    files = {ITEMS: stamp, ARCHIVE: c.sha(s.W / ARCHIVE)}
    s.finish(
        stage,
        t,
        b,
        release=released,
        files=files,
        calls=dict(counts),
        continuity=counts["expected_switches"] == counts["reproduced_switches"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
