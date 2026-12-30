"""Check every request, visible reply, source excerpt and turn before label access."""

from collections import Counter
from zipfile import ZipFile
import sys
from math import isfinite

from equisymbol.visual_dialogue.ink import photo
from research.stream_camera.seal import Packets, bounds, crop
from research.turn_memory import seal as legacy
from . import emit as m, study as s, reserve
from .study import c, tm


def history(event, previous, count):
    assert event["seconds"] >= 0 and isfinite(event["seconds"])
    if event["stop"] == "unavailable":
        assert set(event) == {"stop", "message", "seconds"} and event["message"]
        return 0, 0
    assert (
        event["stop"] == "complete"
        and 0 <= event["reply_time"] <= event["seconds"]
        and 0 <= event["probability"] <= 1.00001
    )
    q = event["question"]["marks"]
    assert 1 <= q <= 256 and event["turn"] == count + 1
    combine = bool(previous and previous + q < 256)
    assert event["previous"] is combine and event["combined"] == (
        q + previous + 1 if combine else q
    )
    return q, count + 1


def inspect(request, row, bank, pack, original):
    target, index, p, qs = request
    arm = row["arm"]
    assert (row["index"], row["group"], row["domain"]) == (
        target["index"],
        target["group"],
        target["domain"],
    )
    assert (row["source"], row["picture"], row["questions"]) == (
        index,
        m.digest(p),
        list(map(m.digest, qs)),
    )
    is_image = arm != "keyboard"
    left, right = m.setup(arm)
    n = Counter(pages=1)
    assert isfinite(row["capture"]) and row["capture"] >= 0
    previous = count = 0
    image = boxes = page = first = None
    for i, (e, q) in enumerate(zip(row["events"], qs, strict=True)):
        previous, count = history(e, previous, count)
        n[e["stop"]] += 1
        if target["prior"] and arm == "regions":
            old = original[target["index"], i]
            assert (
                row["picture"] == old["media"] and row["questions"][i] == old["query"]
            )
            n["replayed"] += 1
            n["text_drift"] += int(old.get("text") != e.get("answer", {}).get("text"))
            n["display_drift"] += int(
                old.get("display") != e.get("answer", {}).get("sha")
            )
            n["packet_drift"] += int(
                old.get("original") != e.get("original", {}).get("sha")
            )
            n["status_drift"] += int(
                (old["failure"] is None) != (e["stop"] == "complete")
            )
        if not count:
            continue
        assert p is not None and q is not None
        query = pack.check(e, "question", False)
        assert right == (e["query_cuts"] is not None) and is_image == (
            e["cuts"] is not None
        )
        if right:
            bounds(pack(e["query_cuts"]), len(query), photo(q))
        address = (e["page"], e["cuts"])
        if first != address:
            assert not left or first is None
            page = pack.check(e, "page", False)
            assert 1 <= len(page) <= 4096
            if is_image:
                image = photo(p)
                boxes = bounds(pack(e["cuts"]), len(page), image)
            first = address
        src = pack.check(e, "original", True)
        visible = pack.check(e, "answer", True)
        assert len(src) == len(visible) and 1 <= len(src) <= 96
        word = e["word"]
        if word is not None:
            assert e["start"] is e["end"] is e["boxes"] is None
            assert (
                isinstance(word, int)
                and not isinstance(word, bool)
                and 0 <= word < 8
                and visible == src
            )
            assert bank[word] == e["answer"]["sha"] == e["original"]["sha"]
            n["bank"] += 1
        else:
            i, j = e["start"], e["end"]
            assert 0 <= i < j <= len(page) and page.cells[i:j] == visible.cells
            if is_image:
                assert e["boxes"] == boxes[i:j] and crop(image, boxes[i:j]) == src
                n["located"] += len(src)
            else:
                assert e["boxes"] is None and src == visible
            n["quoted"] += 1
    return n


def main(pin):
    start = s.start(
        "seal",
        s.path("read"),
        s.path("sources"),
        s.R / "seal.py",
        "research/stream_camera/seal.py",
        "research/turn_memory/seal.py",
    )
    d = s.read("read", pin)
    feed = s.read("sources", d["source"])
    rows = reserve.roster(feed)
    past = tm.read("read-motion", s.CONTROL)
    assert d["weights"] == past["weights"]
    archive = {(r["index"], r["turn"]): r for r in legacy.rows(past, "archive")}
    assert len(archive) == 400
    with ZipFile(s.file(feed, reserve.ZIP)) as z, ZipFile(s.file(d, m.Z)) as a:
        pack = Packets(a)
        series = c.consume(s.W / m.RECORD, d["files"][m.RECORD])
        stats = {}
        for arm in s.ARMS:
            n = Counter()
            for request in reserve.inputs(rows, z, arm):
                r = next(series)
                assert r["arm"] == arm
                n.update(inspect(request, r, d["weights"]["bank"], pack, archive))
            assert {k: n[k] for k in d["stats"][arm]["counts"]} == d["stats"][arm][
                "counts"
            ]
            stats[arm] = n
            print(arm, dict(n), flush=True)
        assert next(series, None) is None
        assert (
            set(a.namelist()) == pack.keys
            and len(pack.keys) == len(a.namelist()) == d["unique"]
        )
        assert stats["regions"]["replayed"] == 400
    s.finish(
        "seal",
        start,
        read=pin,
        source=d["source"],
        stats=stats,
        inspected=pack.n,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
