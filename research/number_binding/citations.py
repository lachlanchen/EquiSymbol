"""Check that each recorded citation is exactly the cut claimed, on both planes."""

from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
import sys

from equisymbol.paired_stream import PairedStrip
from . import study as s, panel
from .study import c


def verify(z, records, tasks):
    @lru_cache(maxsize=8)
    def get(key):
        data = z.read(key + ".eqr")
        assert c.digest(data) == key
        return PairedStrip.loads(data)

    counts = {a: Counter() for a in ("quick", "answer")}
    captions = []
    for j, (d, req) in enumerate(zip(records, tasks, strict=True), 1):
        row, trace, blobs = d["output"], d["trace"], d["streams"]
        kind = req["mode"]
        assert row["line"] == j and row["mode"] == kind
        bucket = counts[kind]
        bucket["inputs"] += 1
        for key in ("input", "question", "reply"):
            label = "answer" if key == "reply" else key
            assert trace[key + "_sha256"] == blobs.get(label)
        if kind == "answer":
            assert trace["citation_sha256"] == blobs.get("citation")
        if not row["complete"]:
            bucket["absent"] += 1
            assert trace.get("bounds") is None and not (
                "answer" in blobs or "citation" in blobs
            )
            continue
        source, reply, cite = (get(blobs[k]) for k in ("input", "answer", "citation"))
        start, stop = trace["bounds"]
        assert len(source) == trace["page_cells"]
        assert source.select(start, stop) == cite
        bucket["cited"] += 1
        bucket["characters"] += len(cite)
        same = reply == cite
        for key, flag in dict(
            identical=same,
            raw=reply.original == cite.original,
            reading=reply.reading == cite.reading,
            bytes=blobs["answer"] == blobs["citation"],
        ).items():
            bucket[key] += int(flag)
        if req["k"] == -1:
            captions.append(
                dict(
                    case=req["form"],
                    phase=1 + req["q"],
                    mode=kind,
                    start=start,
                    stop=stop,
                    identical=same,
                    same_reading=reply.reading == cite.reading,
                    source=blobs["input"],
                    reply=blobs["answer"],
                    citation=blobs["citation"],
                )
            )
        else:
            bucket["article_differences"] += int(not same)
    return counts, captions


def main(pin):
    start, b, score = s.begin("citations", "score", pin)
    emitted = c.read(s.A / "emit.json", score["emit"])
    sample = c.read(s.A / "panel.json", score["panel"])
    paths = [
        s.R / "citations.py",
        s.A / "emit.json",
        s.A / "panel.json",
        "radial/stream_folio.py",
    ]
    b.update(c.pins(paths))
    assert emitted["panel"] == score["panel"]
    rows = list(c.consume(s.W / s.PANEL, sample["files"][s.PANEL]))
    jobs, meta, _ = panel.requests(rows)
    assert c.digest(panel.encoded(meta)) == sample["manifest"]
    with ZipFile(c.check(s.W / s.STREAMS, emitted["files"][s.STREAMS])) as z:
        assert z.read("jobs.jsonl") == panel.encoded(jobs)
        out, caps = verify(
            z, c.consume(s.W / s.RECORDS, emitted["files"][s.RECORDS]), meta
        )
    for a, d in out.items():
        assert (
            d["inputs"] == score["timing"][a]["n"]
            and d["cited"] == score["timing"][a]["has"]
        )
    assert len(caps) == 20
    print(out, flush=True)
    s.close("citations", start, b, {}, score=pin, counts=out, captions=caps)


if __name__ == "__main__":
    main(*sys.argv[1:])
