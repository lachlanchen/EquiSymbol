"""Evaluate the selected visual directions against unlabelled archived crop streams."""

from __future__ import annotations
from base64 import b64encode, b64decode
from collections import Counter
import itertools
import time
import sys
import numpy as np
import torch

from radial.stream_exchange import loads
from radial.stream_factor_code import Factors
from radial.stream_folio import Folio, Glyph
from radial.stream_nom_reader import Index, Reader, quantize, reconstruct
from research import build_stream_nom_reader as fit
from research.build_stream_nom_reader import first, corpus, data, PRIOR
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

FREEZE = data.PUB / "freeze.json"
ROWS = data.PRIVATE / "predictions.jsonl.gz"
ACTIVE = ("archived", "prior", *fit.ARMS, "float", "shuffled")
M = 112


def software():
    return {
        s: sha(s)
        for s in (
            "research/emit_stream_nom_reader.py",
            "radial/stream_exchange.py",
            "radial/stream_tape.py",
            "radial/stream_actions.py",
            "radial/stream_codec.py",
            "radial/stream_raster.py",
        )
    }


def original():
    if sha(first.FREEZE) != fit.PREVIOUS:
        raise ValueError("missing earlier release")
    bank = read(first.FREEZE)
    assert bank["choice"] == fit.CAMERA and bank["symbols"] == fit.contract()["original"]["symbols"]
    prev = itertools.islice(load_rows(first.ROWS, bank["records"]), M)
    for record, (meta, blob, _) in zip(prev, corpus.examples(fit.INVENTORY, "test"), strict=True):
        assert (
            all(meta[k] == v for k, v in record["input"].items()) and record["input"]["split"] == "test"
        )
        yield meta, blob, record["results"]["adapted"]


def restore_image(joint, blob, old):
    raw = old["transfer"]["native"]
    path = first.location(raw["sha"])
    if raw["sha"] != sha(path):
        raise ValueError("altered original crop stream")
    stream = joint.read(loads(path.read_bytes(), joint))
    assert not any(a or b for a, b in stream.errors)
    assert old["surface"] == stream.cells.fingerprint
    scan = corpus.open_page(blob)
    cells = []
    for g, b in zip(stream.cells.cells, old["marks"], strict=True):
        rect = tuple(b["rect"])
        left, top, right, bottom = rect
        assert 0 <= left < right <= scan.width and 0 <= top < bottom <= scan.height
        fresh = Glyph.from_image(scan.crop(rect), line=b["column"], box=rect)
        assert g.rgba == fresh.rgba and (g.width, g.height) == (fresh.width, fresh.height)
        cells.append(fresh)
    full = Folio(tuple(cells))
    assert full.fingerprint == old["surface"] and len(cells) == len(old["text"])
    return full


def make_indices(doc):
    metadata, tiles, idx, f, book = data.read_assets(fit.SOURCE, names=True)
    del tiles
    draws = torch.from_numpy(np.load(fit.DESCRIPTORS, allow_pickle=False))
    mode = doc["policy"]["arm"]
    engines = {}
    optical, matcher = fit.models()
    del optical
    for arm in ("prior", *fit.ARMS):
        v = fit.vectors(arm, draws, idx, f, metadata["sizes"])
        if arm == "prior":
            engines[arm] = Reader(matcher, Index(v, PRIOR), 0.0, (None, None))
            continue
        z = doc["policy"]["choices"][arm]
        offset = z["offset"]
        cut = tuple(c["cut"] for c in z["cutoffs"])
        code = quantize(v)
        keys = reconstruct(code)
        engines[arm] = Reader(matcher, Index(keys, PRIOR), offset, cut)
        if arm == mode:
            with np.load(fit.CODES, allow_pickle=False) as obj:
                assert obj["letters"].tobytes().decode() == book[: len(keys)] and np.array_equal(
                    code.numpy(), obj["rows"]
                )
            shuffled = keys.clone()
            shuffled[PRIOR:] = keys[PRIOR:].roll(1, 0)
            engines["float"] = Reader(matcher, Index(v, PRIOR), offset, cut)
            engines["shuffled"] = Reader(matcher, Index(shuffled, PRIOR), offset, cut)
    return engines, book


def describe(net):
    return dict(
        size=net.index.n,
        sha=net.index.bank.sha,
        threshold=list(net.cutoffs),
        displacement=net.displacement,
        bytes=net.index.n * 128 * 4,
    )


def choice(engine, desc, book, marks):
    ranks = engine.index.ranks(desc)
    d = ranks.decide(engine.displacement, engine.cutoffs)
    labels = book[: engine.index.n]
    visual = engine.attach(marks, d, labels, hide_uncertain=True)
    raw = engine.attach(marks, d, labels, hide_uncertain=False)
    assert all(
        a.rgba == b.rgba == c.rgba for a, b, c in zip(visual.cells, raw.cells, marks.cells, strict=True)
    )
    assert all((a.suggested is not None) == t for a, t in zip(visual.cells, d.accepted, strict=True))
    return dict(
        address=b64encode(d.packet).decode("ascii"),
        first=list(d.cosines),
        margin=list(d.leads),
        mask=list(d.accepted),
        text="".join(g.suggested for g in raw.cells),
    )


def authenticate(pin):
    """Verify all test responses before any label joins."""
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("require complete emission receipt")
    meta = read(FREEZE)
    assert meta["software"] == software()
    doc = fit.verify(meta["choice"])
    winner = doc["policy"]["arm"]
    assert doc["rows"] == meta["studies"][winner]["size"] and meta["arm"] == winner
    assert set(meta["studies"]) == set(ACTIVE[1:]) and meta["rows"] == M
    if sha(data.BOOK) != read(data.DATA)["letters"]:
        raise ValueError("altered names")
    book = data.BOOK.read_text()
    observed = list(load_rows(ROWS, meta["emissions"]))
    assert len(observed) == M
    n = 0
    for row, (record, _, old) in zip(observed, original(), strict=True):
        assert (
            row["source"] == record["source"]
            and row["id"] == record["row"]
            and row["group"] == record["group"]
        )
        assert row["visual"] == old["surface"] and row["rect"] == [b["rect"] for b in old["marks"]]
        assert row["arms"]["archived"] == dict(text=old["text"])
        assert set(row["arms"]) == set(ACTIVE)
        length = len(old["marks"])
        n += length
        for name, info in meta["studies"].items():
            d = row["arms"][name]
            wire = Factors(info["size"])
            packet = b64decode(d["address"], validate=True)
            rec = wire.recover(packet)
            assert wire.pack(rec.ids) == packet and d["text"] == "".join(book[z] for z in rec.ids)
            assert len(rec.ids) == length == len(d["first"]) == len(d["margin"]) == len(d["mask"])
            for j, v, m, keep in zip(rec.ids, d["first"], d["margin"], d["mask"], strict=True):
                cut = info["threshold"][int(j >= PRIOR)]
                assert (
                    -0.0001 <= m <= 2.13
                    and abs(v) <= 1.0001
                    and (cut is not None and v + 2 * m >= cut) == keep
                )
    assert n == meta["crops"]
    return meta, observed, book


def main(choice_sha):
    start = time.perf_counter()
    cg = cpu()
    if FREEZE.exists() or ROWS.exists():
        raise FileExistsError("emissions present")
    b = software()
    doc = fit.verify(choice_sha)
    engines, book = make_indices(doc)
    lens = engines["prior"].matcher
    joint = first.Joint(
        first.Alphabet.native(
            first.Spellings(first.Tiles.load()), first.StreamCodec.load(first.ASSETS / "bytes.json")
        )
    )
    observations = []
    costs = Counter()
    costs["initialization"] = time.perf_counter() - start
    n = 0
    for meta, blob, old in original():
        t = time.perf_counter()
        physical = restore_image(joint, blob, old)
        costs["crop_replay"] += time.perf_counter() - t
        t = time.perf_counter()
        desc = lens.views(physical)["central"] if len(physical) else torch.empty((0, 128))
        costs["encoder"] += time.perf_counter() - t
        n += len(physical)
        arms = dict(archived=dict(text=old["text"]))
        for name, engine in engines.items():
            t = time.perf_counter()
            arms[name] = choice(engine, desc, book, physical)
            costs[name] += time.perf_counter() - t
        observations.append(
            dict(
                source=meta["source"],
                id=meta["row"],
                group=meta["group"],
                visual=physical.fingerprint,
                rect=[m["rect"] for m in old["marks"]],
                arms=arms,
            )
        )
        if not len(observations) % 16:
            print(len(observations), n, round(time.perf_counter() - start, 3), flush=True)
    assert len(observations) == M and software() == b
    write(
        FREEZE,
        dict(
            software=b,
            choice=choice_sha,
            arm=doc["policy"]["arm"],
            emissions=save_rows(ROWS, observations),
            rows=M,
            crops=n,
            studies={a: describe(v) for a, v in engines.items()},
            seconds=dict(costs),
            cost=receipt(cg, start),
        ),
    )
    authenticate(sha(FREEZE))
    print(sha(FREEZE), n, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
