"""Close every ranked and control response before reading the answers."""

from collections import Counter
from zipfile import ZipFile
import sys

from research.reading_glance import seal as check
from . import study as b, retrieval, search, write


def records(pin):
    saved = b.read("write", pin)
    old, model, roster, units, _, ranks = retrieval.opened(saved["seal"])
    assert saved["n"] == write.K and tuple(saved["arms"]) == write.ARMS
    for k in saved["files"]:
        b.file(saved, k)
    data = list(b.rows(saved, write.LEDGER))
    assert len(data) == write.K
    return saved, old, model, roster, units, ranks, data


def main(pin):
    tick, bound = b.start(
        "gate",
        b.R / "gate.py",
        b.path("write"),
        b.R / "write.py",
        b.R / "retrieval.py",
        b.path("seal"),
        "research/reading_glance/seal.py",
        "equisymbol/visual_dialogue/reading.py",
        "equisymbol/visual_dialogue/surface.py",
    )
    saved, _, model, _, units, ranks, data = records(pin)
    docs = list(b.rows(model, search.IMAGES))
    queries = list(b.rows(model, search.QUERIES))
    counts = Counter()
    names = set()
    with ZipFile(b.file(saved, write.INK)) as z:
        for i, r in enumerate(data):
            assert (
                r["question"] == units[i]["ink"] == queries[i]["question"]
                and r["source"] == units[i]["sha"]
            )
            actual = {
                k: f"{mode}/{n}" for k, n, mode in write.requests(i, units, ranks)
            }
            assert (
                r["arms"] == actual
                and set(actual.values()) == set(r["physical"])
                and i == r["index"]
            )
            counts["logical"] += len(actual)
            for label, item in r["physical"].items():
                m = item["mode"]
                page = item["page"]
                assert (
                    label == f"{m}/{page}" and item["source"] == docs[page]["identity"]
                )
                record = item["record"]
                assert record["question"] == queries[i]["identity"]
                if m == "wide":
                    assert record["view"] == item["source"] and record["budget"] == 2560
                else:
                    assert (
                        m == "guided"
                        and page == units[i]["page"]
                        and record["budget"] == 896
                    )
                stem = f"{i}/{label}/"
                blobs = {n: z.read(stem + n) for n in write.CORE}
                names.update(stem + n for n in blobs)
                counts["decisions"] += check.replay(record, blobs)
                counts["physical"] += 1
                counts["glyphs"] += len(record["rectangles"])
        assert names == set(z.namelist()) and len(names) == len(z.namelist())
    assert all(counts[k] == saved[k] for k in ("logical", "physical"))
    b.publish(
        "gate",
        tick,
        bound,
        write=pin,
        seal=saved["seal"],
        verified=dict(counts),
        files=saved["files"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
