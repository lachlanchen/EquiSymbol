"""Recover the original mixed camera input without saving a transcription.

For each admitted request all four original renderings are present in the
signed training ledger. Use its typed row to recover the printing source,
then re-paint the first mixed view. Keep every occurrence of the answer in a
separate file inaccessible to the measurement code.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from radial.stream_folio import Glyph
from radial.stream_selection_input import Palette, intervals
from research import prepare_stream_visual_selection as prior
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

HERE = prior.panel.HERE / "attention"
OUT = prior.panel.OUT / "attention"
DESIGN = OUT / "design.md"
SOURCE = OUT / "material.json"
DIR = HERE / "material"
INDEX = np.dtype(
    [
        ("example", "<u4"),
        ("old", "<u4"),
        ("family", "<u4"),
        ("task", "u1"),
        ("question", "<u2"),
        ("page", "<u2"),
        ("keys", "<u4"),
        ("start", "<u4"),
        ("count", "<u2"),
    ]
)
FILES = ("roster", "cells", "positions", "bitmaps")
PIN = "0296cdcf3dc0da7bb93dbfa11238d27ba1305867d9348294937e1f30ac159c23"
RULE = "9d8bd208f371b7d39cd21af3f5646bd7da444eb03a6d7d58d4fb34527ec9c09d"


def bind():
    if not __debug__ or sha(DESIGN) != RULE:
        raise ValueError("Use registered design with checking enabled")
    prior.authenticate(PIN)
    return {
        str(p): sha(p)
        for p in (
            DESIGN,
            prior.MATERIAL,
            "research/prepare_stream_pointer.py",
            "research/marks_stream_visual_selection.py",
            "radial/stream_folio.py",
            "radial/stream_selection_input.py",
            "radial/stream_spot.py",
            "research/emit_stream_inline.py",
            "research/stream_legend.py",
        )
    }


def images(folder=DIR):
    with (folder / "bitmaps").open("rb") as f:
        while raw := f.read(8):
            w, h = struct.unpack("<II", raw)
            yield Glyph(w, h, f.read(w * h * 4))


def rows(folder=DIR):
    return (np.memmap(folder / "roster", INDEX, "r"), np.memmap(folder / "cells", "<u2", "r"))


def signed(pin):
    if not pin or sha(SOURCE) != pin:
        raise ValueError("Missing material record")
    s = read(SOURCE)
    assert s["protocol"] == RULE and s["parent"] == PIN
    assert s["bindings"] == bind()
    assert set(s["files"]) == set(FILES) and all(sha(DIR / k) == v for k, v in s["files"].items())
    return s


def build(folder):
    old = prior.Data()
    codec, joint = prior.prior.language()
    pal = Palette(joint)
    font = prior.marks.Face("teach")
    ids = {}
    links = {}
    families = {}
    usage = Counter()
    lengths = Counter()

    @lru_cache(maxsize=64000)
    def paint(c, alternate):
        g = font.cell(c) if alternate else joint.alphabet.spelling.cell(c)
        assert g is not None
        return pal.add(g)

    roster = []
    offset = address = 0
    selected = np.nonzero((old.idx["task"] < 2) & (old.idx["turn"] == 1))[0]
    with (folder / "cells").open("wb") as data, (folder / "positions").open("wb") as targets:
        for i, k in enumerate(selected):
            ix = int(k)
            a, b = old.idx[ix - 1], old.idx[ix]
            t = int(b["task"])
            assert a["turn"] == 0 and a["view"] == 0 and b["view"] == 1
            assert all(a[n] == b[n] for n in ("source", "row", "q", "n", "task"))
            x = int(a["tokens"])
            pieces = old.words[x : x + int(a["m"])].tolist()
            q = prior.prior.content(prior.USER, pieces, codec)
            p = prior.prior.content(prior.PICTURE, pieces, codec)
            assert len(q) == int(b["q"]) and len(q) + len(p) == int(b["n"])
            task = prior.NAMES[t]
            key = prior.salt(task, int(b["source"]), int(b["row"]), 1)
            s = q + p
            present = {c: paint(c, prior.marks.mixed(key, c)) for c in sorted(set(s))}
            physical = np.asarray(list(map(present.__getitem__, s)), dtype="<u2")
            r = int(b["cells"])
            archived = old.frames[r : r + len(s), 0]
            for before, after in set(zip(archived.tolist(), physical.tolist())):
                assert (
                    ids.setdefault(before, after) == after and links.setdefault(after, before) == before
                )
            y = int(b["targets"])
            gold = old.gold[y : y + int(b["count"])]
            starts = (gold // 96).astype(int) - len(q)
            spans = (gold % 96).astype(int) + 1
            assert len(set(spans)) == 1 and min(starts) >= 0 and max(starts + spans) <= len(p)
            local = gold - (len(q) * 96)
            assert np.array_equal(
                local,
                intervals(
                    physical[len(q) :],
                    physical[int(starts[0]) + len(q) : int(starts[0] + spans[0]) + len(q)],
                ),
            )
            # Targets are offsets into the document, excluding the question.
            family = families.setdefault((t, p), len(families))
            roster.append((i, ix, family, t, len(q), len(p), offset, address, len(gold)))
            usage[task] += 1
            lengths["cells"] += len(s)
            lengths["question"] += len(q)
            lengths["page"] += len(p)
            lengths["alternative_offsets"] += len(gold) - 1
            lengths["repeated_answers"] += int(len(gold) > 1)
            offset += len(s)
            address += len(local)
            data.write(physical.tobytes())
            targets.write(local.astype("<u4").tobytes())
            if (i + 1) % 10000 == 0:
                print(i + 1, dict(usage), offset, len(links), flush=True)
    assert usage == {"en": 57820, "zh": 9622}
    np.asarray(roster, dtype=INDEX).tofile(folder / "roster")
    table = pal.table()
    assert len(links) + 1 == len(table)
    assert np.array_equal(table[1:], old.table[[links[k] for k in range(1, len(table))]])
    with (folder / "bitmaps").open("wb") as f:
        for g in pal.rows[1:]:
            f.write(struct.pack("<II", g.width, g.height))
            f.write(g.rgba)
    assert all(g.digest == p.digest for g, p in zip(images(folder), pal.rows[1:], strict=True))
    check, cells = rows(folder)
    assert len(check) == len(roster) and len(cells) == offset
    return dict(
        requests=dict(usage),
        documents=len(families),
        unique_bitmaps=len(links),
        canonical=int(table[:, 0].sum()),
        **dict(lengths),
        max_page=int(check["page"].max()),
        max_question=int(check["question"].max()),
        order="question then page",
        labels="document-relative intervals",
    )


def main(protocol):
    begin = perf_counter()
    cg = cpu()
    if protocol != RULE or DIR.exists() or SOURCE.exists():
        raise ValueError("Registration or existing input")
    sig = bind()
    HERE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp)
        counts = build(path)
        rec = dict(
            protocol=RULE,
            parent=PIN,
            bindings=sig,
            counts=counts,
            files={k: sha(path / k) for k in FILES},
            cost=receipt(cg, begin),
        )
        path.rename(DIR)
    write(SOURCE, rec)
    print(sha(SOURCE), counts, rec["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
