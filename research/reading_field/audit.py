"""Open every return, recompute its evidence on CPU, and re-read every visual reply."""

from math import prod
import sys
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol.visual_dialogue import ink
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.visual_dialogue import responses
from . import emit, material, study as d, train
from .study import c, model as f


def probability(scale, archive, mode, table):
    """Recalculate direct head weights, then handle neighbourhoods by scalar slices."""
    h, w = archive["hw"]
    first, second = archive["array"].astype(np.float64)
    if mode == "centre":
        return np.ones((h, w)) / (h * w)
    signal = second if mode == "after" else second - first
    coef = table[mode].double().numpy()
    out = (signal @ coef.T).reshape(h, w, -1)
    scores = out[..., 0].copy()
    if mode != "difference":
        padded = np.pad(out[..., 1], 1, constant_values=np.nan)
        window = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
        scores += out[..., 1] - np.nanmean(window, axis=(-1, -2))
    p = np.exp(scores - scores.max())
    return p / p.sum()


def read_tape(tape, row, scale):
    entry = row["rows"]
    assert entry["offset"] == tape.tell()
    h, w = row["hw"]
    count = prod(f.HEADS[scale])
    assert entry["n"] == 8 * h * w * count
    raw = tape.read(entry["n"])
    if c.digest(raw) != entry["digest"]:
        raise ValueError("Different activations")
    data = np.frombuffer(raw, dtype="<f4").reshape(2, h * w, count)
    assert np.isfinite(data).all()
    return dict(hw=(h, w), array=data.astype("<f2"), observed=data)


def check_visual(page, picture, name, prediction, z, known):
    original = np.asarray(picture["probability"], dtype=np.float64)
    diff = float(np.max(np.abs(original - prediction)))
    if prediction.shape != original.shape or diff > 5.0e-5:
        raise ValueError("Evidence does not follow the trained field")
    box, mass = f.window(original, page.size, centre=name == "centre")
    if tuple(picture["box"]) != box or abs(mass - picture["mass"]) > 1e-12:
        raise ValueError("Incorrect evidence rectangle or mass")
    crop = page.crop(box)
    if ink.visual_hash(crop) != picture["pixels"]:
        raise ValueError("Evidence is not a region of the original")
    h = picture["packet"]
    payload = z.read(h + ".eqg")
    assert h == c.digest(payload)
    got = Carrier.receive(lexicon(), payload)
    assert (
        not got.corrections
        and len(got.ink) == 1
        and bool(got.unidentified) == picture["unidentified"]
    )
    cell = got.ink.cells[0].original()
    assert cell.size == crop.size and cell.tobytes() == crop.convert("RGBA").tobytes()
    known.add(h)
    return crop, diff


def inspect(proc, scale, table, item, page, row, z, known, tape):
    assert all(row[k] == item[k] for k in ("id", "rgb", "encoded", "index"))
    assert c.digest(item["question"]) == row["question"]
    coarse = f.plane(proc, page, f.OVERVIEW)
    assert list(f.shape(coarse)) == row["hw"]
    archive = read_tape(tape, row, scale)
    checked = set()
    counts = 0
    high = 0.0
    for name in emit.order(scale, item["index"]):
        arm = row["arms"][name]
        picture = arm["region"]
        if emit.stages(name) == 2:
            prediction = probability(scale, archive, name, table)
            crop, diff = check_visual(page, picture, name, prediction, z, known)
            high = max(high, diff)
            counts += 1
            pictures = (coarse, f.plane(proc, crop, f.ZOOM))
        else:
            assert picture is None
            pictures = (coarse if name == "overview" else f.plane(proc, page, f.WHOLE),)
        req = f.ask(proc, item["question"], *pictures)
        assert emit.checksum(req) == arm["request"] and len(req.ids) == arm["prefix"]
        assert list(map(list, map(f.shape, pictures))) == arm["grid"]
        source = arm["reused"]
        if source is not None:
            prior = row["arms"][source]
            assert source in checked and prior["reused"] is None
            assert (
                arm["output"] == prior["output"] and prior["request"] == arm["request"]
            )
            assert prior["region"]["packet"] == picture["packet"]
        assert arm["output"]["limit"] == f.CAP
        responses.replay(z, arm["output"], known)
        checked.add(name)
    assert set(row["arms"]) == checked
    return counts, high


def records(scale, receipt):
    base = emit.location(scale)
    assert set(receipt["files"]) == set(emit.FILES)
    for k in emit.FILES[1:]:
        c.check(base / k, receipt["files"][k])
    return list(c.consume(base / emit.FILES[0], receipt["files"][emit.FILES[0]]))


def verify(scale, pin):
    from transformers import AutoProcessor

    name = d.label(scale, "verified")
    t = d.begin(name, cuda=False)
    record = d.read(d.label(scale, "emit"), pin)
    fit = d.read(d.label(scale, "fit"), record["fit"])
    d.original(fit["data"])
    assert record["data"] == fit["data"]
    bound = d.bind()
    if not bound.items() <= record["bindings"].items():
        raise ValueError("Source changed")
    root, revision = d.folder(scale)
    assert revision == record["state"]["revision"]
    proc = AutoProcessor.from_pretrained(root, local_files_only=True)
    torch.set_num_threads(1)
    table = f.parameters(c.check(train.filename(scale), fit["tables"]), scale, "cpu")
    rows = records(scale, record)
    assert len(rows) == d.TEST_COUNT
    for key, v in emit.accounting(rows, scale).items():
        assert v == record[key]
    base = emit.location(scale)
    known = set()
    total = 0
    maximum = 0.0
    with ZipFile(base / emit.FILES[1]) as archive, (base / emit.FILES[2]).open(
        "rb"
    ) as source:
        for i, ((item, raw), row) in enumerate(
            zip(material.originals(fit["data"], "transfer"), rows, strict=True), 1
        ):
            count, diff = inspect(
                proc,
                scale,
                table,
                item,
                material.picture(raw),
                row,
                archive,
                known,
                source,
            )
            total += count
            maximum = max(maximum, diff)
            if i % 100 == 0:
                print("verified", i, total, maximum, flush=True)
        assert source.read(1) == b""
        assert len(known) == record["distinct_packets"] == len(
            archive.namelist()
        ) and set(archive.namelist()) == {h + ".eqg" for h in known}
    assert total == d.TEST_COUNT * (len(f.ORDER[scale]) - 2)
    d.publish(
        name,
        dict(
            emit=pin,
            fit=record["fit"],
            data=fit["data"],
            packets=len(known),
            regions=total,
            max_probability_drift=maximum,
            calls=record["tally"],
        ),
        t,
        bound,
        d.E / (d.label(scale, "emit") + ".json"),
    )


if __name__ == "__main__":
    verify(*sys.argv[1:])
