"""Seal the visible requests without loading any held reference."""

from __future__ import annotations
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from tempfile import TemporaryDirectory
from collections import Counter, defaultdict
from functools import lru_cache
import sys

from radial.stream_selection_base import lexicon
from radial.stream_selection_input import spelling, as_query, Palette
from radial.stream_exchange import dumps, loads
from research import reserve_stream_visual_selection as panel
from research import prepare_stream_visual_selection as data
from research import marks_stream_visual_selection as marks
from research import stream_excerpt_sources as older
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

PASSAGES = panel.OUT / "surfaces.json"
COMPLETE = panel.OUT / "cases.json"
FOLDER = panel.HERE / "passages"
COURT = panel.HERE / "transfer.json"
LAYOUT = "a04a52c834f4407048d46de751974b901ad56ab443f0c6aafd80d475eafd6de4"
NATIVE = data.titles.FILE.parent / "result.json"
STUDY = panel.OUT.parent / "glyph-dialogue" / "result.json"
PINS = [
    "research/cases_stream_visual_selection.py",
    "research/reserve_stream_visual_selection.py",
    "research/marks_stream_visual_selection.py",
    "research/stream_excerpt_sources.py",
    "radial/stream_exchange.py",
    "radial/stream_tape.py",
    "radial/stream_folio.py",
    "radial/stream_selection_base.py",
    "radial/stream_selection_input.py",
    data.PROTOCOL,
    panel.REPORT,
]


def pins():
    return {str(k): sha(k) for k in PINS}


def h(x):
    return sha256(x).hexdigest()


def checked(joint, packet):
    return joint.read(loads(packet, joint)).cells


def pack(joint, folder, x):
    packet = dumps(joint.encode(x))
    k = h(packet)
    if not (folder / k).exists():
        (folder / k).write_bytes(packet)
    assert sha(folder / k) == k
    r = checked(joint, packet)
    assert r.fingerprint == x.fingerprint
    for a, b in zip(x.cells, r.cells, strict=True):
        assert (a.width, a.height, a.rgba) == (b.width, b.height, b.rgba)
    return k, r


def surfaces(folder):
    rows = panel.inputs(data.SOURCES)
    codec, joint = lexicon()
    face = marks.Face("eval")
    forms = defaultdict(set)
    align = spelling(codec)
    stats = Counter()
    receipt = []
    sizes = {}
    seen = set()

    def shape(g):
        return g.width, g.height, g.rgba

    @lru_cache(maxsize=65536)
    def shown(c):
        g = face.cell(c)
        assert joint.known(g) is None
        return shape(g)

    for article in rows:
        key = article["key"]
        raw = [article["context"], *article["questions"]]
        assert len(raw) == 3
        for mode in marks.KINDS:
            packets = []
            archive = []
            palette = Palette(joint)
            for text in raw:
                sheet = marks.paint(joint, face, key, mode, text)
                address, back = pack(joint, folder, sheet)
                ids = palette.encode(back)
                archive.append(ids)
                packets.append(address)
                seen.add(address)
                stats[mode + "_cells"] += len(back)
                for c, g in zip(text, back.cells, strict=True):
                    if mode == "print" or (mode == "mixed" and marks.mixed(key, c)):
                        assert g.text is None and shown(c) == shape(g)
                        stats[mode + "_unencoded"] += 1
                        if mode == "print":
                            forms[shown(c)].add(c)
                    else:
                        assert c == g.text
            doc = archive[0]
            for j in range(2):
                row = as_query(align, palette, archive[j + 1], doc)
                sizes[mode] = max(len(row.words), sizes.get(mode, 0))
                prompt = None
                if mode == "typed":
                    prompt, lost = panel.prior.chat_ids(
                        panel.prior.reading(raw[0], raw[j + 1], article["language"]), codec, "native", 48
                    )
                    assert not lost and len(prompt) + 48 <= 1024
                receipt.append(
                    dict(
                        index=len(receipt),
                        document=article["index"],
                        view=mode,
                        pair=j,
                        source=packets[0],
                        question=packets[j + 1],
                        title=False,
                        length=len(row.words),
                        cells=len(row.visual),
                        prompt=prompt,
                    )
                )
        if len(receipt) % 384 == 0:
            print("questions", len(receipt), flush=True)
    write(folder / "input.json", receipt)
    return dict(
        n=len(receipt),
        unique=len(seen),
        bytes=sum((folder / k).stat().st_size for k in seen),
        sha256=sha(folder / "input.json"),
        images=len(forms),
        characters=sum(map(len, forms.values())),
        aliases=sum(len(s) > 1 for s in forms.values()),
        nonblank_aliases=sum(len(s) > 1 and any(not c.isspace() for c in s) for s in forms.values()),
        stats=dict(stats),
        max_tokens=sizes,
    )


def make(panel_pin):
    start = perf_counter()
    cg = cpu()
    assert panel_pin == data.SOURCES and not PASSAGES.exists() and not FOLDER.exists()
    fixed = pins()
    with TemporaryDirectory(dir=panel.HERE) as home:
        d = Path(home)
        result = surfaces(d)
        assert fixed == pins() and sha(panel.REPORT) == panel_pin
        d.rename(FOLDER)
    write(
        PASSAGES,
        dict(
            source=panel_pin, bindings=fixed, bodies=result, font=marks.REGULAR, usage=receipt(cg, start)
        ),
    )
    print("verified", sha(PASSAGES), result, flush=True)


def paragraphs(pin):
    if not pin or sha(PASSAGES) != pin:
        raise ValueError("Passage projection")
    x = read(PASSAGES)
    assert pins() == x["bindings"] and x["source"] == data.SOURCES
    file = FOLDER / "input.json"
    assert sha(file) == x["bodies"]["sha256"]
    rows = read(file)
    assert len(rows) == x["bodies"]["n"]
    return rows


def extend(pin, dialogue, excerpts):
    start = perf_counter()
    cg = cpu()
    assert not COMPLETE.exists() and not COURT.exists()
    # These two bodies of questions may be used only after the earlier comparisons close.
    assert sha(NATIVE) == excerpts and sha(STUDY) == dialogue
    prior = paragraphs(pin)
    rows, _, _, _ = older.inputs(LAYOUT)
    codec, joint = lexicon()
    align = spelling(codec)
    q = []
    groups = Counter()
    for r in rows:
        bag = Palette(joint)
        words = older.reopen(joint, older.FOLDER, r["packet"])
        assert all(g.text is not None for g in words.cells)
        observation = as_query(align, bag, bag.encode(words))
        assert len(r["lookup"]) == len(observation.words)
        groups[r["set"]] += 1
        q.append(
            dict(
                index=len(prior) + len(q),
                document=r["article"],
                view="typed",
                pair=r["index"],
                source=None,
                question=r["packet"],
                title=True,
                length=len(observation.words),
                cells=len(words),
                prompt=None,
                group=r["set"],
            )
        )
    assert len(q) == 2688 and len(prior) == 3078
    write(COURT, q)
    write(
        COMPLETE,
        dict(
            literature=layout_fields(dialogue, excerpts),
            source=pin,
            bindings=pins(),
            tasks=dict(groups),
            n=len(q) + len(prior),
            sha256=sha(COURT),
            usage=receipt(cg, start),
        ),
    )
    print("sealed", sha(COMPLETE), len(q), len(prior), dict(groups))


def layout_fields(first, second):
    assert first == sha(STUDY) and second == sha(NATIVE) and sha(older.OUT) == LAYOUT
    return {"selection": first, "excerpts": second, "layout": LAYOUT}


def inputs(pin):
    if not pin or sha(COMPLETE) != pin:
        raise ValueError("Combined passage and title release")
    x = read(COMPLETE)
    f = x["literature"]
    assert (
        f == layout_fields(f["selection"], f["excerpts"])
        and pins() == x["bindings"]
        and sha(COURT) == x["sha256"]
    )
    rows = paragraphs(x["source"]) + read(COURT)
    assert len(rows) == x["n"] and all(i == k["index"] for i, k in enumerate(rows))
    return rows


def case(joint, row):
    loc = older.FOLDER if row["title"] else FOLDER

    def inspect(k):
        if len(k) != 64 or any(t not in "0123456789abcdef" for t in k):
            raise ValueError("Unknown packet reference")
        b = (loc / k).read_bytes()
        assert h(b) == k
        return checked(joint, b)

    return inspect(row["question"]), None if row["title"] else inspect(row["source"])


if __name__ == "__main__":
    {"passages": make, "titles": extend}[sys.argv[1]](*sys.argv[2:])
