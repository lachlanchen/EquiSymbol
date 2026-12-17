"""Convert training and calibration pages to the model's physical input."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import torch

from equisymbol.visual_cache import Table, references
from radial.ilm.paper import BookInput
from radial.stream_thumbnail import Thumbnail
from radial.stream_unlabelled_reader import camera
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.reading_transfer import geometry, corpus
from research.visual_language import cache
from . import pictures as printset, sources as data


OUT = data.PUBLIC / "projection.json"
BASE = data.PRIVATE / "course"
SPLITS = ("train", "calibration")
TABLE = "b9e41116832f4373e2ec4f7ae75f746aa997f830d2d82d540b14e0f1ffa27d16"
NAMES = ("bank.npy", *(s + "/" + n for s in SPLITS for n in ("index", "sites", "keys", "layout")))


def rows(part, stamp):
    if part not in SPLITS:
        raise ValueError("Only publisher training records can enter the course")
    name = f"{part}.rows.gz"
    return load_rows(data.PRIVATE / name, stamp["private"][name])


def optical(charset, binding, folder):
    symbols = BookInput("trained")
    vocabulary = symbols.symbols.alphabet.spelling
    chars = sorted(charset)
    assert 0 < len(chars) < 65536
    glyphs = [vocabulary.cell(c) for c in chars]
    assert all(g.width == g.height == 32 for g in glyphs)
    assert len({g.rgba for g in glyphs}) == len(glyphs)
    for j in range(0, len(chars), 600):
        sheet = symbols.stream("".join(chars[j : j + 600])).blind()
        assert tuple(g.rgba for g in sheet.visual.cells) == tuple(g.rgba for g in glyphs[j : j + 600])
    table = Table.restore(references(), cache.PATH.read_bytes(), binding["table"])
    raw, unknown = table.lookup(camera(device="cpu"), glyphs)
    assert raw.shape == (len(chars), 384) and torch.isfinite(raw).all()
    pixels = Thumbnail(compiled=False)(glyphs)
    assert np.array_equal(np.rint(raw[:, 128:].numpy() * 255).astype("u1"), pixels)
    f = np.zeros((len(chars) + 1, 384), "<f2")
    f[1:] = raw.numpy()
    assert np.array_equal(raw.numpy(), f[1:].astype("f4"))
    np.save(folder / "bank.npy", f, allow_pickle=False)
    # Index zero is reserved for padding. Text does not cross this boundary.
    return {ord(c): i + 1 for i, c in enumerate(chars)}, dict(
        distinct=len(chars),
        computed=int(unknown),
        thumbnail_classes=len(set(map(bytes, pixels))),
        escaped=sum(c not in vocabulary.tiles.table for c in chars),
    )


def sites(r):
    s = r["sites"]
    if not s:
        if not r["absent"]:
            raise ValueError("A positive question needs its own evidence")
        return [-1]
    if r["absent"] or s != sorted([list(k) for k in set(map(tuple, s))]):
        raise ValueError("Annotations and absence disagree")
    if not all(0 <= a < b <= len(r["passage"]) and b - a <= data.SPAN for a, b in s):
        raise ValueError("Illegal answer")
    return [a * data.SPAN + (b - a) - 1 for a, b in s]


def encode(folder, source, ids):
    folder.mkdir()
    records = []
    offset = pointer = 0
    summary = Counter()
    with (folder / "keys").open("xb") as f, (folder / "sites").open("xb") as y:
        for row in source:
            q, p = row["question"], row["passage"]
            source_text = q + p
            stream = source_text.translate(ids)
            assert 0 < len(q) < len(stream) == len(source_text) <= data.LIMIT
            buf = stream.encode("utf-16le", "surrogatepass")
            assert len(buf) == len(stream) * 2
            gold = sites(row)
            f.write(buf)
            y.write(np.asarray(gold, "<i4").tobytes())
            records.append(
                (data.LANG.index(row["language"]), offset, len(q), len(p), pointer, len(gold))
            )
            summary[row["language"] + ("_absent" if row["absent"] else "_present")] += 1
            offset += len(stream)
            pointer += len(gold)
    assert records and offset < 2**32 and pointer < 2**32
    index = np.asarray(records, corpus.FORMAT)
    index.tofile(folder / "index")
    keys = np.memmap(folder / "keys", "<u2", "r")
    assert len(keys) == offset and 1 <= keys.min() <= keys.max() <= len(ids)
    with (folder / "layout").open("xb") as f:
        assert geometry.produce(index, keys, f) == offset
    return dict(
        rows=len(index),
        positions=offset,
        labels=pointer,
        max_labels=int(index["count"].max()),
        counts=dict(summary),
    )


def verify(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Expected training image receipt")
    r = read(OUT)
    if r["code"] != code() or any(sha(BASE / n) != r["files"][n] for n in NAMES):
        raise ValueError("Training inputs changed")
    return r


def code():
    return {
        k: sha(k)
        for k in sorted(
            set(
                (
                    "research/visual_evidence/project.py",
                    "research/visual_evidence/pictures.py",
                    "research/visual_evidence/sources.py",
                    "research/reading_transfer/corpus.py",
                    *geometry.CODE,
                )
            )
        )
    }


def main(photo, table):
    clock = perf_counter()
    root = cpu()
    if table != TABLE or OUT.exists() or BASE.exists():
        raise ValueError("Prepare the training course once")
    code_pin = code()
    original = cache.audit(table)
    prior = printset.verify(photo)
    src = printset.eligibility(prior["population"])
    langs = sorted(k for k in data.LANG if src["qualified"][k])

    def source(part):
        return (r for r in rows(part, src) if r["language"] in langs)

    values = set()
    for split in SPLITS:
        for r in source(split):
            values.update(r["question"])
            values.update(r["passage"])
    parts = {}
    with TemporaryDirectory(dir=data.PRIVATE) as tmp:
        path = Path(tmp) / "course"
        path.mkdir()
        ids, inventory = optical(values, original, path)
        for split in SPLITS:
            parts[split] = encode(path / split, source(split), ids)
            assert parts[split]["rows"] == sum(src["count"][split][k]["all"] for k in langs)
            print("encoded", split, parts[split], flush=True)
        files = {n: sha(path / n) for n in NAMES}
        assert code_pin == code() and printset.verify(photo) == prior
        cost = receipt(root, clock)
        assert cost["seconds"] < 3600 and not cost["swap_bytes"]
        path.rename(BASE)
    write(
        OUT,
        dict(
            views=photo,
            population=prior["population"],
            table=table,
            code=code_pin,
            alphabet=inventory,
            splits=parts,
            files=files,
            cost=cost,
            languages=langs,
        ),
    )
    print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
