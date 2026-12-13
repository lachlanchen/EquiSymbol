"""Project the sealed source pages by their hashes. Never load the reference-key file."""

from __future__ import annotations
import sys
from collections import Counter
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path

from radial.stream_dialogue_binding import LAYOUTS, display, exchange
from radial.stream_exchange import dumps, loads
from radial.stream_foreign_words import bind
from research.stream_dialogue_data import PANEL, OUT, LOCAL, m
from research import stream_dialogue_panel as panel
from research.stream_dialogue_panel import cpu, receipt, sha, h, read, write
from research.stream_exam_kit import save_rows, load_rows

PROTOCOL = "c9540a80d9653bf2744caa1a5c134abdc5714671592816c362e60666a72e67ce"
TRIAL = "4f1df2e2b36bd7636af883edd52988a7518094a426bd2e44b725c3eeb13c6d8c"
SOURCE = OUT / "sources.json"
FOLDER = LOCAL / "sources"
CODES = ("direct", "handles", "native")
BIND = (
    panel.REPORT,
    OUT / "training.md",
    OUT / "single-request.md",
    "research/stream_dialogue_inputs.py",
    "radial/stream_dialogue_binding.py",
    "radial/stream_exchange.py",
    "radial/stream_local_words.py",
    "radial/stream_edition.py",
    "radial/stream_dialogue_page.py",
    "radial/stream_illustrated_writer.py",
    "radial/stream_foreign_words.py",
    "radial/stream_tape.py",
    "radial/stream_actions.py",
)


def bindings():
    if not __debug__ or sha(BIND[0]) != PANEL or sha(BIND[1]) != PROTOCOL or sha(BIND[2]) != TRIAL:
        raise RuntimeError("Unregistered projection")
    return {str(f): sha(f) for f in BIND}


def describe(joint, other, value, question, *, history=()):
    e, a = exchange(joint, other, value, question, history=history)
    b = bind(other.alphabet.encode, e.message, handles=True, history=history)
    c = e.bind(joint)
    assert not a.target and not b.target and not c.target and a.objects == b.objects == c.objects
    return dict(
        bank=[g.digest for g in e.images.cells], direct=a.prompt, handles=b.prompt, native=c.prompt
    )


def round_trip(joint, surface):
    packet = dumps(joint.encode(surface))
    tape = loads(packet, joint)
    reply = joint.read(tape)
    if reply.cells.fingerprint != surface.fingerprint:
        raise RuntimeError("Input pixels changed")
    return packet, reply.cells


def select(pin):
    # Source-only address reconstruction. The content hash, not a reference
    # character or its reading, identifies which *supplied* document to use.
    panel.inputs(pin)
    wanted = {q["record"] for q in read(panel.REPORT)["panel"]}
    out = {}
    for title, p in panel.scan(panel.SHELF / "fit.db"):
        if len(title) != 1 or p.head != title or len(p.pictures) < 2:
            continue
        key = h(p.text())
        if key in wanted:
            assert key not in out
            out[key] = title
    if set(out) != wanted:
        raise ValueError("Missing article")
    return out


def projections(pin):
    if not pin or sha(SOURCE) != pin:
        raise ValueError("Expected supplied records")
    metadata = read(SOURCE)
    if metadata["bindings"] != bindings() or any(
        sha(FOLDER / k) != v for k, v in metadata["assets"].items()
    ):
        raise ValueError("Changed page")
    questions = panel.inputs(PANEL)
    rows = list(load_rows(FOLDER / "rows.jsonl.gz", metadata["assets"]["rows.jsonl.gz"]))
    if len(rows) != 3 * len(questions):
        raise ValueError("Missing layout")
    for j, row in enumerate(rows):
        i = j // len(LAYOUTS)
        assert row["example"] == i and row["layout"] == LAYOUTS[j % len(LAYOUTS)]
        assert row["question"] == questions[i]["sha"]
    return metadata, questions, rows


def pack(folder):
    articles = select(PANEL)
    queries = panel.inputs(PANEL)
    subjects = read(panel.REPORT)["panel"]
    native, other = m.lexicons()
    width = Counter()
    lengths = Counter()
    glyphs = Counter()
    packets = {}
    rows = []
    with panel.reader() as shelf:
        for i, tag in enumerate(subjects):
            doc = shelf.lookup(articles[tag["record"]])
            assert h(doc.text()) == tag["record"]
            pages = {}
            for layout in LAYOUTS:
                shown = display(native, shelf, doc, layout)
                images = shown.originals
                physical = [g.digest for g in images.cells]
                initial = tag["images"]
                assert (
                    physical
                    == {
                        "intact": initial,
                        "reverse": initial[::-1],
                        "substitute": initial[1:] + initial[:1],
                    }[layout]
                )
                packet, source = round_trip(native, shown.surface)
                address = h(packet)
                assert address not in packets
                packets[address] = (doc.head, layout, tag["record"])
                (folder / address).write_bytes(packet)
                pages[layout] = (address, source, physical)
            for j in range(4 * i, 4 * i + 4):
                item = queries[j]
                assert item["index"] == i and item["example"] == j
                raw = native.alphabet.spelling.render(item["question"].encode())
                ink, q = round_trip(native, raw)
                assert q.project() == item["question"]
                (folder / h(ink)).write_bytes(ink)
                for layout, (addr, source, physical) in pages.items():
                    values = describe(native, other, source, q)
                    assert values["bank"] == physical
                    for k in CODES:
                        width[k] = max(width[k], len(values[k]))
                        lengths[k] += len(values[k])
                    glyphs["question"] += len(q)
                    glyphs["article"] += len(source)
                    glyphs["images"] += len(physical)
                    rows.append(
                        dict(
                            example=j,
                            record=tag["record"],
                            layout=layout,
                            article=addr,
                            question=item["sha"],
                            packet=h(ink),
                            **values,
                        )
                    )
            if i % 32 == 0:
                print("pages", i + 1, len(rows), width, flush=True)
    assert len(packets) == 3 * len(subjects) and len(rows) == len(LAYOUTS) * len(queries)
    save_rows(folder / "rows.jsonl.gz", rows)
    write(folder / "catalog.json", packets)
    return dict(
        questions=len(queries),
        pages=len(subjects),
        editions=len(packets),
        requests=len(rows),
        max_context=dict(width),
        positions=dict(lengths),
        cells=dict(glyphs),
    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    assert pin == PANEL and not SOURCE.exists() and not FOLDER.exists()
    pins = bindings()
    with TemporaryDirectory(dir=LOCAL) as tmp:
        folder = Path(tmp)
        report = pack(folder)
        assert pins == bindings()
        report.update(
            bindings=pins,
            assets={f.name: sha(f) for f in sorted(folder.iterdir())},
            cost=receipt(cg, start),
        )
        folder.rename(FOLDER)
    write(SOURCE, report)
    print("sealed", sha(SOURCE), report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
