"""Bind article streams to held questions only after both physical readers have finished."""

from __future__ import annotations
import sys
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import lru_cache
from collections import Counter

from radial.stream_dialogue_binding import display
from radial.stream_drawing_book import fingerprint
from research import stream_drawing_questions as data
from research import identify_stream_drawing as reader
from research import stream_dialogue_inputs as pages
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from research.stream_history_pairs import h
from research.emit_stream_inline import cpu, receipt

MODES = ("earlier", "original", "other", "given")
FOLDER = data.LOCAL / "request"
INDEX = data.OUT / "requests.json"
LOG = "jobs.jsonl.gz"
LINKS = "addresses.json"
MODULE = "research/stream_drawing_articles.py"


def articles(j, reading, donor, label):
    return {
        "earlier": reading["earlier"],
        "original": reading["original"],
        "other": donor["original"],
        "given": dict(lookup=label["head"], first=label["record"]),
    }


def requests(pin):
    if not pin or sha(INDEX) != pin:
        raise ValueError("Need the physical input release")
    doc = read(INDEX)
    assert doc["source"] == sha(MODULE) and doc["modules"] == pages.bindings()
    assert doc["readings"] == sha(reader.REPORT)
    for name, digest in doc["assets"].items():
        if sha(FOLDER / name) != digest:
            raise ValueError("Replaced document or projection")
    jobs = list(load_rows(FOLDER / LOG, doc["assets"][LOG]))
    assert len(jobs) == doc["physical"] and all(r["id"] == i for i, r in enumerate(jobs))
    table = read(FOLDER / LINKS)
    assert len(table) == doc["sources"] and len(jobs) == len(
        set((r["packet"], r["article"]) for r in jobs)
    )
    assert set(range(len(jobs))) == {
        idx for group in table for jobs2 in group.values() for idx in jobs2 if idx is not None
    }
    return doc, table, jobs


def assemble(folder, images, readings, labels):
    native, other = pages.m.lexicons()
    table = []
    jobs = []
    keys = {}
    attachments = set()
    missing = Counter()

    def save(b):
        addr = h(b)
        path = folder / addr
        if not path.exists():
            path.write_bytes(b)
        elif path.read_bytes() != b:
            raise ValueError("Ambiguous packet digest")
        return addr

    @lru_cache(maxsize=256)
    def question(text):
        packet, shown = pages.round_trip(native, native.alphabet.spelling.render(text.encode()))
        assert shown.project() == text
        return save(packet), shown

    with data.written.reader() as shelf:

        @lru_cache(maxsize=96)
        def document(title, expected):
            doc = shelf.lookup(title)
            assert doc and fingerprint(doc) == expected
            article = display(native, shelf, doc)
            packet, shown = pages.round_trip(native, article.surface)
            return save(packet), shown, [g.digest for g in article.originals.cells]

        for j, (q, reading, label) in enumerate(zip(images, readings, labels, strict=True)):
            assert label["index"] == q["index"] == reading["index"] == j
            source = articles(j, reading, readings[q["donor"]], label)
            links = {}
            for mode in MODES:
                page = source[mode]
                if page["lookup"] is None:
                    assert page["first"] is None and mode != "given"
                    links[mode] = [None, None]
                    missing[mode] += 1
                    continue
                key, shown, pictures = document(page["lookup"], page["first"])
                if mode == "given":
                    assert pictures == label["images"]
                links[mode] = []
                attachments.add(key)
                for text in q["questions"]:
                    packet, a = question(text)
                    addr = packet, key
                    if addr not in keys:
                        fields = pages.describe(native, other, shown, a)
                        assert fields["bank"] == list(dict.fromkeys(pictures))
                        keys[addr] = len(jobs)
                        # No class, corpus, mode or true/false hint in the physical job.
                        jobs.append(dict(id=len(jobs), article=key, packet=packet, **fields))
                    links[mode].append(keys[addr])
            table.append(links)
            if j % 64 == 0:
                print("pages", j, len(jobs), len(attachments), flush=True)
    write(folder / LINKS, table)
    save_rows(folder / LOG, jobs)
    stats = dict(
        sources=len(images),
        logical=len(images) * 2 * len(MODES),
        physical=len(jobs),
        missing=missing,
        pages=len(attachments),
        questions=len(set(r["packet"] for r in jobs)),
        pictures=len(set(g for r in jobs for g in r["bank"])),
        lengths={key: max(len(r[key]) for r in jobs) for key in ("native", "direct")},
    )
    return stats


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert not FOLDER.exists() and not INDEX.exists()
    images, readings = reader.open_readings(pin)
    assert sha(data.KEY) == read(data.REPORT)["references"]
    labels = read(data.KEY)
    with TemporaryDirectory(dir=data.LOCAL) as work:
        w = Path(work)
        stats = assemble(w, images, readings, labels)
        assert sha(reader.REPORT) == pin
        assets = {q.name: sha(q) for q in sorted(w.iterdir())}
        w.rename(FOLDER)
    write(
        INDEX,
        dict(
            source=sha(MODULE),
            modules=pages.bindings(),
            readings=pin,
            assets=assets,
            **stats,
            cost=receipt(cg, t),
        ),
    )
    requests(sha(INDEX))
    print(sha(INDEX), stats, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
