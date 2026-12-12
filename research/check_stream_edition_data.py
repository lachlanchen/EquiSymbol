"""Recount both sets from stored model actions and original pages, with no generation."""

from __future__ import annotations
from collections import Counter
from io import BytesIO
import sys
import time

import numpy as np
import orjson
from PIL import Image

from radial.stream_atlas import normalize, luminance
from radial.stream_folio import Glyph
from radial.stream_codec import StreamCodec, START, PICTURE, USER, END, READ, ASSISTANT, V
from research.stream_history_pairs import STAGES, h
from research.stream_legend import read, write, sha
from research.stream_shelf import reader
from research.stream_illustrated_panel import OMIT, PANEL
from research.emit_stream_inline import cpu, receipt
from research.stream_edition_data import TASKS, PUBLIC, DIR, CODEC, confirm, Schedule

REPLAY = PUBLIC / "replay.json"


def reconstruct(codec, seq, visible):
    text = []
    out = []

    def flush():
        if text:
            if codec.encode(codec.decode(text)) != text:
                raise ValueError("Noncanonical pieces")
            out.append(codec.decode(text))
            text.clear()

    for action in seq:
        if action >= V:
            flush()
            if action - V >= len(visible):
                raise IndexError("Missing picture")
            out.append(action - V)
        else:
            text.append(action)
    flush()
    return out


def audit(z, shelf, codec, block, held):
    data = Schedule(z)
    table = np.load(DIR / f"{z}.ink.npy", allow_pickle=False)
    tile = read(DIR / f"{z}.tile.json")
    checked = {}
    assert len(table) == len(tile)
    facts = Counter()
    counts = Counter()
    groups = set()
    seen = set()
    end = 0
    occurrences = 0
    with (DIR / f"{z}.jsonl").open("rb") as fp:
        for i, line in enumerate(fp):
            b = orjson.loads(line)
            p = shelf.lookup(b["head"])
            assert p.head == b["head"] and p.group == b["group"] and p.group not in block
            assert h(p.text()) == b["page"]
            groups.add(p.group)
            order = b["order"]
            raw = {}
            for item in p.pictures:
                if item["c"] == p.head and item["stage"] in STAGES:
                    raw.setdefault(item["stage"], item)
            assert len(order) == len(raw) == len(b["images"]) and set(order) == set(raw)
            page = [p.text()]
            local = []
            for j, stage in enumerate(order):
                item = raw[stage]
                if item["sha"] not in checked:
                    png = shelf.picture(item)
                    with Image.open(BytesIO(png)) as im:
                        g = Glyph.from_image(im)
                    ix = tile[g.digest]
                    assert g.digest not in held and np.array_equal(table[ix], normalize(luminance(g)))
                    checked[item["sha"]] = [ix, g.digest, h(png)]
                ix, digest, source = checked[item["sha"]]
                seen.add(digest)
                assert b["images"][j] == [ix, digest, source]
                local.append(ix)
                page.extend(["\n" + " / ".join(STAGES[stage]) + " ", j])
            page[0:3] = [page[0] + page[1], page[2]] if order else [page[0]]
            q = codec.encode(b["question"])
            assert b["subject"] in (None, p.head)
            for k in range(2):
                idx = data.idx[i * 2 + k]
                start, size, answer = int(idx["start"]), int(idx["prompt"]), int(idx["reply"])
                assert start == end and TASKS[idx["task"]] == (b["kind"] if k else "title")
                end += size + answer
                assert idx["object"] == occurrences
                words = data.ids[start:end].tolist()
                want = [START]
                if not k:
                    if b["subject"]:
                        want.extend([PICTURE, *codec.encode(p.head), END])
                    assert words == [*want, USER, *q, END, READ, *codec.encode(p.head), END]
                    assert size == len(want) + len(q) + 3 and not idx["positions"] and not idx["unique"]
                else:
                    assert words[-1] == END and words[:2] == [START, PICTURE]
                    split = words.index(END, 2)
                    assert words[split:size] == [END, USER, *q, END, ASSISTANT]
                    assert reconstruct(codec, words[2:split], order) == page
                    assert int(idx["positions"]) == int(idx["unique"]) == len(order)
                    assert data.bank[occurrences : occurrences + len(order)].tolist() == local
                    occurrences += len(order)
                    output = reconstruct(codec, words[size:-1], order)
                    text = "".join(s for s in output if isinstance(s, str))
                    assert text == "".join(s for s in b["accepted"] if isinstance(s, str))
                    assert [order[x] for x in output if isinstance(x, int)] == b["requested"]
                    for field, section in b["fields"]:
                        doc = p.sections[section - 1]
                        assert field not in doc["abridged"]
                        assert doc["facts"][field] + f" [{section}]" in text
                        facts[doc["source"]] += 1
                    counts[b["kind"]] += 1
    assert end == len(data.ids) and occurrences == len(data.bank) and len(seen) == len(table)
    assert sum(counts.values()) * 2 == len(data.idx)
    return (
        dict(
            families=len(groups),
            tiles=len(seen),
            renders=len(checked),
            image_inputs=occurrences,
            labels=facts,
            tasks=counts,
            actions=end,
        ),
        groups,
        seen,
    )


def run(pin):
    if not __debug__ or REPLAY.exists():
        raise ValueError("Integrity checks required")
    cg = cpu()
    then = time.perf_counter()
    record = confirm(pin)
    a = read(OMIT)
    assert sha(OMIT) == read(PANEL)["omitted"]
    block = set(a["families"])
    held = set(a["images"])
    codec = StreamCodec.load(CODEC)
    parts = {}
    titles = set()
    images = set()
    with reader() as shelf:
        for z in ["dev", "fit"]:
            res, g, s = audit(z, shelf, codec, block, held)
            assert not titles.intersection(g) and not images.intersection(s)
            titles.update(g)
            images.update(s)
            check = record["counts"][z]
            assert res["actions"] == check["character_pieces_and_images"]
            assert (
                res["tasks"] == check["tables"]["exercises"]
                and res["labels"] == check["tables"]["target_sources"]
            )
            parts[z] = res
            print(z, res["families"], res["tiles"], res["image_inputs"], flush=True)
    write(REPLAY, dict(parts=parts, archive=pin, script=sha(__file__), cost=receipt(cg, then)))
    print("replayed", sha(REPLAY), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
