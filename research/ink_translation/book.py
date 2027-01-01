"""Compile a small visual trie and two lookup projections at training time."""

from collections import Counter
import importlib.util
from pathlib import Path
import runpy
from functools import lru_cache

import numpy as np

from equisymbol.ink_translation.addresses import Surface, Runs
from .study import c, earlier
from . import study as s

FILE = "visual-runs.json"
FALLBACK = 1


def parser_path():
    found = importlib.util.find_spec("sentencepiece")
    if found:
        return Path(found.origin).parent / "sentencepiece_model_pb2.py"
    return (
        Path(importlib.util.find_spec("transformers").origin).parent
        / "utils/sentencepiece_model_pb2_new.py"
    )


@lru_cache(maxsize=1)
def parse():
    return runpy.run_path(str(parser_path()))["ModelProto"].FromString(
        s.teacher("source.spm").read_bytes()
    )


def compile_runs(vocab):
    model = parse()
    assert model.trainer_spec.model_type == 1
    records = []
    for piece in model.pieces:
        if piece.type != 1 or piece.piece not in vocab:
            continue
        word = piece.piece.replace("▁", " ")
        if not word.isascii() or not word.isprintable() or " " in word[1:]:
            continue
        records.append(
            [list(word.encode("ascii")), float(piece.score), vocab[piece.piece]]
        )
    seen = {w[0] for w, _, __ in records if len(w) == 1}
    floor = min(q for _, q, __ in records) - 10
    for i in range(32, 127):
        if i not in seen:
            records.append([[i], floor, vocab.get(chr(i), FALLBACK)])
    return records, 95 - len(seen)


def confusions(surface):
    # No translated text. Pool grayscale at 16 px, then use squared differences.
    a = np.stack(
        [
            np.frombuffer(x.rgba, np.uint8).reshape(32, 32, 4)[:, :, 0]
            for x in surface.picture[3:97]
        ]
    )
    a = (255.0 - a).reshape(94, 16, 2, 16, 2).mean((2, 4)).reshape(94, -1)
    d = (a**2).sum(-1)
    cost = d[:, None] + d[None, :] - 2 * (a @ a.T)
    np.fill_diagonal(cost, np.inf)
    choices = np.argsort(cost, axis=1, kind="stable")[:, :4] + 33
    assert all(i not in v for i, v in enumerate(choices, 33))
    return choices.tolist()


def compile_all(grid):
    vocab = c.read(s.teacher("vocab.json"))
    data = c.read(s.teacher("config.json"))
    assert (
        data["activation_function"] == "swish"
        and data["scale_embedding"]
        and data["vocab_size"] == len(vocab) == 65001
    )
    surface = Surface(grid)
    assert all(
        surface.address(surface.mark(i)) == i for i in range(2, len(surface.picture))
    )
    assert surface.english(latin_ink(surface)) == bytes(range(33, 127))
    records, count = compile_runs(vocab)
    runs = Runs(records)
    src = [vocab[k] for k in ("<pad>", ">>cmn_Hans<<", "</s>", "<unk>")] + [
        z for _, __, z in records
    ]
    assert len(src) == runs.size
    assert len(set(vocab.values())) == len(vocab)
    tgt = [vocab["<pad>"], vocab["</s>"]]
    breakdown = Counter()
    for key in surface.names[2:]:
        match = "▁" if key == " " else key
        if match in vocab:
            breakdown["identical"] += 1
            slot = vocab[match]
        elif "▁" + match in vocab:
            breakdown["prefixed"] += 1
            slot = vocab["▁" + match]
        else:
            breakdown["fresh"] += 1
            slot = -1
        tgt.append(slot)
    assert len(tgt) == len(surface.names)
    return dict(
        grid=grid,
        runs=records,
        source=src,
        target=tgt,
        shapes=confusions(surface),
        sizes=dict(
            source=len(src),
            target=len(tgt),
            target_initialization=dict(breakdown),
            fallback=count,
        ),
    )


def latin_ink(surface):
    from radial.stream_folio import Folio

    return Folio(tuple(surface.picture[3:97]))


def original():
    panel = earlier.read("reservation", s.PANEL)
    return c.read(earlier.file(panel, "grid.json"))


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "book",
        s.R / "book.py",
        parser_path(),
        c.check(earlier.path("reservation"), s.PANEL),
        *[s.teacher(n) for n in s.PRETRAIN],
    )
    table = compile_all(original())
    signature = c.save(s.W / FILE, table)
    saved = c.read(s.W / FILE, signature)
    assert saved == table
    ready = Surface(saved["grid"])
    test = [3, 72, 500, 2, 3, 8287]
    assert ready.reopen(ready.packet(test)) == test
    print(saved["sizes"], flush=True)
    s.finish(
        "book", t, b, files={FILE: signature}, sizes=saved["sizes"], base=s.REVISION
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
