"""Signed direct offsets into all admitted source records. No test file access."""

from __future__ import annotations

from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path
import os
import numpy as np
import torch
from safetensors.torch import save_file
from radial.stream_selection_base import lexicon, CARD, PIN, CODEC
from radial.stream_folio import Folio
from radial.stream_optical_words import OpticalReader
from radial.stream_unlabelled_reader import camera, CAMERA, CAMERA_SHA
from radial.stream_codec import START, END, LIMIT
from research.stream_legend import read, write, sha, ROOT, EVIDENCE
from research.stream_page_index import Index, EDGE, WINDOW, FILE, PRIVATE, PUBLIC
from research import stream_mixture as original
from research.emit_stream_inline import cpu, receipt

HERE = "research/prepare_stream_pages.py"
HISTORY = original.PUBLIC / "mixture.json"
DROPPED = original.BASE / "excluded.json"
EYE = EVIDENCE / "reading-layer"
ATLAS = ROOT / "reading-layer/observations/fit.safetensors"
LETTERS = ROOT / "reading-layer/sources/alphabet.txt"
METHOD = PUBLIC / "preparation.md"
SOURCE = PUBLIC / "source.json"
DATA = PRIVATE / "source"
SEED = 685213
GROUPS = original.SOURCES
FILES = (
    HERE,
    "research/stream_page_index.py",
    str(FILE),
    "research/emit_stream_inline.py",
    "research/stream_legend.py",
    "research/stream_mixture.py",
    *(
        "radial/stream_" + k + ".py"
        for k in (
            "selection_base",
            "optical_words",
            "reading_pixels",
            "typebank",
            "unlabelled_reader",
            "raster",
            "atlas",
            "codec",
            "actions",
            "folio",
        )
    ),
)
PRIOR = {
    HISTORY: "2bfb5ccbd70a3afcc8498bc792006c90ac34a37284b61a5232d864c895ecc71a",
    DROPPED: "130f36edf7b4fbd9068cc0441a9ed7acbd6b6f1804fedb80049dc110beabd62c",
    CARD: PIN,
    CODEC: "98de8154a5583711163b1229caeb972dcd8a5fa31c4a4e8e209cad2c9d7ed4ed",
    CAMERA: CAMERA_SHA,
    EYE / "sources.json": "f055644cdfb530f9c3dfcb332bdfdec8864a860eb7a29dc52ed34519e4b40bf3",
    EYE / "paint.json": "49cc9977112cbca6a262332f6601f216b73db9b1cdc6b86580b35989f12ee2d3",
    EYE / "features.json": "29c45d869e0f48cccd8a4af93484311500e03a0744b31aadc0025eb7ee469d61",
    EVIDENCE
    / "ancient/manuscripts/reading/adaptation/fit.json": "b00e8e63379ea75fd65d0199ad44e24e09a35af2b9e13c2bf30bbbffe7e25325",
    METHOD: "d4a57a9c24e03154927049d6037490697d0b2d2a09e49fc6b308d7a23dbb8277",
}


def source_files():
    if not __debug__:
        raise ValueError("Verification required")
    pins = {p: sha(p) for p in FILES}
    for path, digest in PRIOR.items():
        if sha(path) != digest:
            raise ValueError("Source changed " + str(path))
        pins[str(path)] = digest
    book = read(HISTORY)
    assert book["sources"] == list(GROUPS) and book["files"][DROPPED.name] == PRIOR[DROPPED]
    for k in GROUPS:
        card = original.CARDS / (k + ".json")
        pins[str(card)] = book["bindings"][str(card)]
        assert sha(card) == pins[str(card)]
        files = read(card)["files"]
        for part in ("fit", "dev"):
            for ext in (".u16", ".idx"):
                path = original.STORE / k / (part + ext)
                pins[str(path)] = files[path.name]
                assert sha(path) == files[path.name]
    assert read(EYE / "features.json")["plates"] == PRIOR[EYE / "paint.json"]
    assert read(EYE / "paint.json")["data"] == PRIOR[EYE / "sources.json"]
    eye = EVIDENCE / "ancient/manuscripts/reading/adaptation/fit.json"
    assert read(EYE / "features.json")["eye"] == PRIOR[eye] and read(eye)["weights"] == CAMERA_SHA
    for path, card in ((ATLAS, "features.json"), (LETTERS, "sources.json")):
        pin = read(EYE / card)["files"][path.name]
        assert sha(path) == pin
        pins[str(path)] = pin
    return pins


def reader(codec, part):
    if part not in ("fit", "dev"):
        raise ValueError("Unknown partition")
    pools = [np.memmap(original.STORE / g / (part + ".u16"), "<u2", "r") for g in GROUPS]
    return Index(codec, pools)


def samples(engine, k, rows, corpus, omitted, codec, seed):
    # Starting inside a multibyte sequence or at a wrong repeated word would
    # slip past a spot check of decodability. Recover complete original records
    # with the independent byte decoder, then align their first and last cells.
    starts = corpus["position"]
    size = corpus["size"]
    assert starts[0] == 0 and np.array_equal(starts[1:], (starts + size)[:-1])
    assert int(starts[-1] + size[-1]) == len(engine.inputs[k])
    for a, n in omitted:
        j = int(starts.searchsorted(a))
        assert int(starts[j]) == a and int(size[j]) == n
    drop = set(a for a, _ in omitted)
    n = min(len(corpus), 80)
    order = [
        0,
        len(corpus) - 1,
        *np.random.default_rng(seed).choice(len(corpus), n, replace=False).tolist(),
    ]
    tokens = engine.inputs[k]
    located = (rows & 0xFFFFFFFF) << 8 | ((rows >> 32) & 255)
    assert (located[1:] > located[:-1]).all()
    checked = cells = 0
    for j in dict.fromkeys(order):
        a, u = int(starts[j]), int(size[j])
        if a in drop:
            continue
        record = tokens[a : a + u]
        assert record[0] == START and record[-1] == END and max(record[1:-1], default=0) < LIMIT
        decoded = codec.decode(record[1:-1].tolist())
        expected = np.empty(len(decoded) + 2, np.int32)
        expected[[0, -1]] = EDGE
        expected[1:-1] = np.frombuffer(decoded.encode("utf-32-le"), "<i4")
        lo = int(located.searchsorted(a << 8, side="right")) - 1
        hi = int(located.searchsorted((a + u) << 8))
        assert 0 <= lo < hi and hi - lo <= 32768
        batch = np.stack((np.full(hi - lo, k, np.uint64), rows[lo:hi]), 1)
        observed = engine.get(batch).reshape(-1)
        offset = 0
        # The two boundary events have the same value. When the previous page
        # includes complete records, use its byte location rather than searching.
        first = int(located[lo]) >> 8
        off = int(located[lo]) & 255
        if first < a:
            for z in tokens[first:a].tolist():
                if z in (START, END):
                    offset += 1
                else:
                    offset += sum((b & 192) != 128 for b in codec.vocabulary[z][off:])
                off = 0
        assert np.array_equal(observed[offset : offset + len(expected)], expected)
        checked += 1
        cells += len(expected)
    assert checked > 0
    return dict(records=checked, positions=cells)


def index_all(folder, codec, part):
    begin = perf_counter()
    pools = reader(codec, part)
    numbers = np.zeros(EDGE + 1, dtype="<u8")
    original_counts = read(HISTORY)["statistics"]
    skipped = read(DROPPED)
    details = {}
    for j, name in enumerate(GROUPS):
        source = read(original.CARDS / (name + ".json"))
        book = np.memmap(original.STORE / name / (part + ".idx"), original.INDEX, "r")
        removed = skipped[name] if part == "fit" else []
        ids, freq = pools.enumerate(j, removed)
        encounters = samples(pools, j, ids, book, removed, codec, SEED + j + 42 * (part == "dev"))
        assert source["documents"][part] == len(book)
        assert int(freq[EDGE]) == 2 * (len(book) - len(removed))
        # Recount excluded text separately, never save it as an input.
        pool = pools.inputs[j]
        excluded = sum(len(codec.decode(pool[a + 1 : a + n - 1].tolist())) for a, n in removed)
        assert int(freq[:EDGE].sum()) + excluded == source["characters"][part]
        if part == "fit":
            assert len(pool) - sum(n for a, n in removed) == original_counts[name]["unique_tokens"]
            assert int(freq[EDGE]) == 2 * original_counts[name]["records"]
        ids.tofile(folder / (part + "-" + name + ".idx"))
        numbers += freq
        details[name] = dict(
            records=int(freq[EDGE] // 2),
            glyphs=int(freq[:EDGE].sum()),
            positions=int(freq.sum()),
            padding=len(ids) * WINDOW - int(freq.sum()),
            pages=len(ids),
            excluded=len(removed),
            windows_checked=encounters,
        )
        print(part, name, len(ids), int(freq.sum()), round(perf_counter() - begin, 2), flush=True)
    numbers.tofile(folder / (part + ".counts"))
    return numbers, dict(
        groups=details,
        records=int(numbers[EDGE] // 2),
        glyphs=int(numbers[:EDGE].sum()),
        pages=sum(x["pages"] for x in details.values()),
        seconds=perf_counter() - begin,
        binary=pools.binary,
    )


@torch.inference_mode()
def create_views(folder, joint, fit, dev):
    from types import SimpleNamespace
    from radial.stream_intermediate import data_matrix

    begin = perf_counter()
    marks = np.frombuffer(LETTERS.read_bytes().decode().encode("utf-32-le"), "<i4")
    assert len(marks) == len(np.unique(marks)) == 34840
    present = np.zeros(EDGE + 2, bool)
    present[marks] = True
    present[EDGE:] = True
    extra = np.flatnonzero((fit[:EDGE] > 0) & ~present[:EDGE])
    present[extra] = True
    evaluation = np.flatnonzero((dev[:EDGE] > 0) & ~present[:EDGE])
    cells = np.concatenate((marks, extra, evaluation)).astype("<i4")
    canonical = torch.empty((len(cells), 384), dtype=torch.float16)
    lens = SimpleNamespace(camera=camera())
    spelling = joint.alphabet.spelling
    calls = 0
    for a in range(0, len(cells), 512):
        keys = cells[a : a + 512].tolist()
        q = Folio(tuple(spelling.cell(chr(z)) for z in keys))
        assert all(
            spelling.read(c.rgba) == chr(code).encode() for c, code in zip(q.cells, keys, strict=True)
        )
        (vec,) = OpticalReader.observe(lens, [q.strip_labels()])
        canonical[a : a + len(q)] = data_matrix(vec, len(q))
        calls += 1
        if calls % 32 == 0:
            print("typed", a + len(q), round(perf_counter() - begin, 2), flush=True)
    save_file(
        {"canonical": canonical, "keys": torch.from_numpy(cells)}, str(folder / "typed.safetensors")
    )
    return dict(
        typed=len(cells),
        alphabet=len(marks),
        additional_fit=len(extra),
        additional_dev=len(evaluation),
        distinct_fit=int(np.count_nonzero(fit[:EDGE])),
        distinct_dev=int(np.count_nonzero(dev[:EDGE])),
        training_face_glyphs=int(fit[marks].sum()),
        unavailable_fit=int(fit[extra].sum()),
        checks=len(cells),
        seconds=perf_counter() - begin,
    )


def authenticated(pin):
    if not __debug__ or not pin or sha(SOURCE) != pin:
        raise ValueError("Supply the original receipt")
    info = read(SOURCE)
    assert info["window"] == WINDOW and info["bindings"] == source_files()
    assert all(sha(DATA / k) == v for k, v in info["files"].items())
    return info


def main():
    begin = perf_counter()
    root = cpu()
    if SOURCE.exists() or DATA.exists():
        raise FileExistsError("Do not regenerate")
    if os.sys.byteorder != "little":
        raise ValueError("Requires little-endian expansion")
    pins = source_files()
    codec, joint = lexicon()
    PRIVATE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=PRIVATE) as temp:
        folder = Path(temp)
        fits, a = index_all(folder, codec, "fit")
        assert a["records"] == read(HISTORY)["documents"]
        dev, b = index_all(folder, codec, "dev")
        assert a["binary"] == b["binary"]
        pictures = create_views(folder, joint, fits, dev)
        files = {p.name: sha(p) for p in sorted(folder.iterdir())}
        costs = receipt(root, begin)
        assert costs["swap_bytes"] == 0 and costs["seconds"] <= 3600
        folder.rename(DATA)
        write(
            SOURCE,
            dict(
                bindings=pins,
                files=files,
                window=WINDOW,
                seed=SEED,
                fit=a,
                dev=b,
                pictures=pictures,
                cost=costs,
            ),
        )
    print("Complete", sha(SOURCE), pictures, costs, flush=True)


if __name__ == "__main__":
    main()
