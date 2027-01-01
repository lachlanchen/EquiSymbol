"""Represent public QA training as physical marks, layout and sets of correct cuts."""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha1
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from equisymbol import phrase_runs as runs, visual_grid as g
from equisymbol.open_reading.observations import local_ink, tiles
from radial.stream_attention_transfer import positions
from research.visual_phrases import prepare as init
from . import study as s, corpus as d, reserve as r
from .study import c

SP = "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"
BLOB = "db9af13bf09fd3028ca32be90d3fb66d5e470399"
SOURCES = [
    "radial/stream_attention_transfer.py",
    "radial/stream_pointer_vision.py",
    "radial/stream_reading_layer.py",
    "equisymbol/phrase_runs.cpp",
    "equisymbol/phrase_runs.py",
    "research/visual_phrases/prepare.py",
    "equisymbol/visual_grid.py",
    "equisymbol/line_alphabet.py",
    "equisymbol/visual_terms.py",
    "radial/ilm/tokens.py",
]
FILES = (
    "shape",
    "features",
    "geometry",
    "entries",
    "mates",
    "length",
    "gold",
    "runs",
    "owners",
)
INDEX = np.dtype([(k, "<u4") for k in ("lang", "start", "q", "p", "address", "count")])
TRIE = "runs.json"


def processor():
    wheel = c.HOME / "coordinate-teacher/python"
    if wheel.is_dir():
        sys.path.insert(0, str(wheel))
    import sentencepiece as sp

    # Either upstream spelling file works. Verify its full digest and exact Git
    # object ID. Never load any other artifacts from the tokenizer cache.
    hub = Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    names = [
        hub
        / ("models--" + init.MODEL.replace("/", "--"))
        / "snapshots"
        / init.REVISION
        / "sentencepiece.bpe.model",
        hub / "models--deepset--xlm-roberta-large-squad2/blobs" / BLOB,
    ]
    file = next(p for p in names if p.is_file())
    data = c.check(file, SP).read_bytes()
    assert sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == BLOB
    out = sp.SentencePieceProcessor(model_proto=data)
    assert out.get_piece_size() == 250000
    return out


def vocabulary(grid):
    vocabulary = processor()
    seen = Counter()
    for lang in s.LANG:
        for seq in d.strings(lang):
            seen.update(vocabulary.encode(seq, out_type=int))
    index = np.zeros(250001, dtype=np.int64)
    for i, n in seen.items():
        if i >= 3:
            index[i + 1] = n
    ids, keys, scores, dropped = init.choose(vocabulary, index, grid.codes)
    return dict(lookup=ids, keys=keys, scores=scores), dict(
        pieces=seen.total(),
        oov=seen[0],
        size=len(ids),
        removed=dropped,
        unique_source_pieces=len(seen),
    )


def layout(shape, q):
    """Unknown marks convey no repeated-pattern claim to the question."""
    index = shape.astype(np.int32)
    missing = np.flatnonzero(index == 0)
    index[missing] = np.arange(len(missing)) + 65536
    return positions(index, q)


def project(grid, lex, buffers, langs=s.LANG):
    bank = local_ink(tiles(grid))
    assert bank.shape == (len(grid.keys), 384) and bank.dtype == np.float32
    buffers["features"].write(bank.tobytes())
    start = at = n = m = u = 0
    stats = {}
    prompts = []
    sizes = []
    cuts = []
    mates = []
    sites = []

    def flush():
        nonlocal m, u
        shape = np.concatenate(prompts)
        both = lex.group(shape, np.asarray(sizes, "<u2"))
        assert (both.owners & 1023).max() < both.words.shape[-1]
        for name, x in (
            ("shape", shape),
            ("runs", both.words),
            ("owners", both.owners),
            ("length", both.lengths),
            ("entries", np.asarray(cuts, dtype=INDEX)),
            ("mates", np.asarray(mates, dtype="<u4")),
            ("gold", np.asarray(sites, dtype="<i4")),
        ):
            buffers[name].write(x.tobytes())
        m += int(both.lengths.sum())
        u += int((both.lengths > 512).sum())
        for seq in (prompts, sizes, cuts, mates, sites):
            seq.clear()

    for lang in langs:
        count = stats[lang] = Counter()
        for uid, text, items in d.lesson(lang, count):
            if len(items) == 2:
                mates.append((n, n + 1))
            for item in items:
                q = item["q"]
                locs = item["locs"]
                shape = np.fromiter((grid.codes.get(ch, 0) for ch in q + text), "<u2")
                size = len(shape)
                assert 1 < len(q) + len(text) == size <= d.CAP
                count["unknown"] += int((shape == 0).sum())
                count["cells"] += size
                buffers["geometry"].write(layout(shape, len(q)).tobytes())
                prompts.append(shape)
                sizes.append((len(q), len(text)))
                cuts.append(
                    (s.LANG.index(lang), start, len(q), len(text), at, len(locs))
                )
                sites.extend(i * d.SPAN + j - i - 1 for i, j in locs)
                at += len(locs)
                start += size
                n += 1
            if len(prompts) >= 4096:
                flush()
                print("questions", lang, n, "total cells", start, flush=True)
    if prompts:
        flush()
    return dict(
        cells=start,
        runs=m,
        oversize_positions=u,
        questions=n,
        sites=at,
        by_language=stats,
    )


def main(pin):
    t, b = s.begin(
        "course",
        s.R / "course.py",
        s.R / "corpus.py",
        s.E / "observations.py",
        *s.TILES,
        *SOURCES,
        c.check(s.path("reservation"), pin),
    )
    plan = s.read("reservation", pin)
    grid = g.Grid.load(s.W / r.GRID, plan["files"][r.GRID])
    dic, words = vocabulary(grid)
    lex = runs.Lexicon(dic["keys"], dic["scores"])
    print("runs", words, flush=True)
    with tempfile.TemporaryDirectory(dir=s.W) as scratch:
        folder = Path(scratch)
        with ExitStack() as stack:
            streams = {
                key: stack.enter_context((folder / key).open("wb")) for key in FILES
            }
            coverage = project(grid, lex, streams)
        n = coverage["questions"]
        assert n == sum(y["kept"] for y in coverage["by_language"].values())
        assert (folder / "entries").stat().st_size == INDEX.itemsize * n
        assert (folder / "runs").stat().st_size == n * runs.WIDTH * 2
        assert (folder / "geometry").stat().st_size == coverage["cells"] * 18
        files = {TRIE: c.save(s.W / TRIE, dic)}
        for name in FILES:
            os.link(folder / name, s.W / name)
            files[name] = c.sha(s.W / name)
    s.finish(
        "course",
        t,
        b,
        reservation=pin,
        files=files,
        tokenizer=SP,
        lexicon=words,
        method=lex.compilation,
        coverage=coverage,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
