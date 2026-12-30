"""Verify the native inputs, ranks, pixel addresses and both reply streams without labels."""

from collections import Counter
from io import BytesIO
from zipfile import ZipFile
import sys

import numpy as np
from PIL import Image
from radial.stream_folio import Folio, Glyph, png
from radial.ilm.tokens import lexicon
from equisymbol import article, paper_reader as p
from equisymbol.optics import press
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue.print_run import recover
from research.turn_memory import seal as old

from . import inputs, emit, study as s
from .study import c


def replay(doc, path, z, register):
    items = doc["regions"]
    meta = dict(sheets=[])
    views = {}
    rec = []
    for (addr, source), item in zip(
        p._panels(path.read_bytes(), 1, None, meta, views), items, strict=True
    ):
        assert item["field"] == addr.field == len(rec)
        assert (
            item["page"] == addr.page
            and item["column"] == addr.column
            and item["lines"] == addr.lines
        )
        assert item["rectangle"] == list(addr.rectangle)
        if item["error"] is not None:
            rec.append(None)
            continue
        buf = png(source)
        assert c.digest(buf) == item["png"]
        n = item["marks"]
        assert 1 <= n <= 4096
        cuts = old.matrix(z(item["cuts"]), n, source, register)
        cells = tuple(
            register[k] if k >= 0 else Glyph.from_image(source.crop((x, y, r, b)))
            for x, y, r, b, k, _ in cuts.tolist()
        )
        flow = Folio(cells).strip_labels()
        assert article.visual.stamp(flow) == item["ink"]
        rec.append(article.Reading(flow, source, cuts))
    assert meta["sheets"] == doc["meta"]["sheets"]
    assert (
        len(rec) == doc["meta"]["segments"] == doc["meta"]["fields"]
        and rec.count(None) == doc["meta"]["lost"]
    )
    assert sum(len(r.visual) for r in rec if r is not None) == doc["meta"]["marks"]
    return article.Document(range(len(rec)), rec)


def tape(meta, get):
    v = Carrier.receive(lexicon(), get(meta["eqg"]))
    assert not v.corrections
    assert v.addresses == tuple(meta["symbols"])
    assert len(v.ink) == meta["marks"] and len(v.unidentified) == meta["missing"]
    assert (None if v.unidentified else "".join(v.characters)) == meta["text"]
    if meta.get("png") and not meta.get("photo"):
        with Image.open(BytesIO(get(meta["png"]))) as pic:
            assert recover(pic, meta["boxes"]) == v.ink
    return v.ink


def verify(q, record, doc, rankers, net, get, bank, tally):
    assert record["key"] == q["key"]
    try:
        prompt = net.query(q["body"])
    except ValueError:
        assert record["error"] == "question" and "arms" not in record
        return
    assert record["error"] is None
    assert record["ink"] == article.visual.stamp(prompt.visual)
    feat = doc.features(prompt)
    assert set(record["arms"]) == set(rankers)
    for name, ranker in rankers.items():
        trial = record["arms"][name]
        scores = article.classify(ranker, *feat)
        seq = sorted(np.flatnonzero(doc.index.valid), key=lambda i: (-scores[i], i))
        assert (
            seq
            == [r["field"] for r in trial["order"]]
            == [r["location"] for r in trial["order"]]
        )
        assert [float(scores[i]) for i in seq] == [r["score"] for r in trial["order"]]
        pack = trial["packet"]
        assert set(pack["hashes"].values())
        for digest in set(pack["hashes"].values()):
            get(digest)
        assert tape(pack["question"], get) == prompt.visual
        assert pack["reader"] == p.ROOT and pack["model"] == (
            p.MATCH if name == "match" else None
        )
        assert pack["method"] == name and pack["candidates"] == len(seq)
        for j, item in zip(seq[:5], pack["hits"], strict=True):
            assert item["field"] == item["segment"] == j
            x = doc.sources[j]
            assert tape(item["reading"], get) == x.visual
            assert x.cuts[:, :4].tolist() == item["reading"]["boxes"]
            assert item["reading"]["png"] == c.digest(png(x.original))
            tally["hits"] += 1
        reply = pack.get("reply")
        if not reply:
            assert pack.get("answer_error")
            tally["answer_error"] += 1
            continue
        x = doc.sources[seq[0]]
        original = tape(reply["original"], get)
        reading = tape(reply["proposed"], get)
        left, right = reply["start"], reply["end"]
        assert reply["rank"] == 1 and 0 < reply["probability"] <= 1.00001
        if reply["bank"] is not None:
            assert (
                reply["source"] == "learned"
                and 0 <= reply["bank"] < 8
                and reading == original
            )
            assert reply["boxes"] is None and left is None and right is None
            assert reply["proposed"]["eqg"] == bank[reply["bank"]]
        else:
            assert reply["source"] == "quote" and 0 <= left < right <= len(x.visual)
            boxes = x.cuts[left:right, :4].tolist()
            assert boxes == reply["boxes"]
            raw = Folio(tuple(Glyph.from_image(x.original.crop(b)) for b in boxes))
            assert raw == original and x.visual.cells[left:right] == reading.cells
        tally["answers"] += 1
        tally["answer_marks"] += len(reading)


def main(pin):
    t, b = s.begin(
        "seal",
        s.R / "seal.py",
        s.R / "emit.py",
        s.R / "inputs.py",
        "research/turn_memory/seal.py",
        c.check(s.path("read"), pin),
    )
    release = s.read("read", pin)
    register = article.visual.paint(" ").cells + press().cells
    bank = c.read(c.HOME / "marked-evidence/root/reader.json", p.ROOT)["weights"][
        "bank"
    ]
    net = p.Reader(
        None,
        article.decode(
            c.HOME / "scientific-reading/match.safetensors", p.MATCH, dual=False
        ),
    )
    rankers = {"bm25": None, "match": net.model}
    counts = Counter()
    with ZipFile(s.file(release, emit.BIN)) as arc:
        touched = set()

        def get(k):
            data = arc.read(k)
            assert c.digest(data) == k
            touched.add(k)
            return data

        for (row, path, qs), doc in zip(
            inputs.records(release["downloads"]),
            s.rows(release, emit.NAME),
            strict=True,
        ):
            assert row["id"] == doc["id"] and doc["count"] == len(qs)
            counts["papers"] += 1
            counts["questions"] += len(qs)
            if doc["error"]:
                assert not doc["regions"] and not doc["requests"]
                assert (path is None) == (doc["error"] == "missing-download")
                continue
            index = replay(doc, path, get, register)
            for prompt, ex in zip(qs, doc["requests"], strict=True):
                verify(prompt, ex, index, rankers, net, get, bank, counts)
                for name, run in ex.get("arms", {}).items():
                    for item in run["packet"]["hits"]:
                        line = doc["regions"][item["segment"]]
                        assert all(
                            line[k] == item[k]
                            for k in ["field", "page", "rectangle", "column", "lines"]
                        )
            counts["rendered"] += doc["meta"]["pages"]
            counts["fields"] += len(doc["regions"])
            counts["opening"] += 1
            print(counts["papers"], dict(counts), flush=True)
            del index
        assert touched == set(arc.namelist()) and len(touched) == release[
            "entries"
        ] == len(arc.namelist())
    assert counts["questions"] == 148 and counts["papers"] == 44
    assert counts["opening"] == release["counts"].get("paper_open", 0)
    assert counts["answers"] == sum(
        release["counts"].get("reply/" + r, 0) for r in emit.ARMS
    )
    s.finish("seal", t, b, source=pin, counts=dict(counts), verified=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
