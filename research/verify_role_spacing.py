"""Replay decisions from frozen rectangular arrays and held question directions."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import sys

import numpy as np
import fitz
from numcodecs import blosc
import torch
from radial.ilm import paired
from radial.stream_folio import Glyph, Folio
from research import emit_role_spacing as producer
from research.ilm_biography_data import check, sha, write, read, unpack

early = producer.early
local = producer.local
FINAL = producer.PUBLIC / "verified.json"


def scores(sheet, prior, lines, stats):
    f = producer.archive(sheet["page"])
    check(sha(f) == sheet["scores"], "scores")
    _, mask = producer.prev.audit.partition(lines)
    count = 0
    keys = list(prior["fresh"])
    check(keys == list(sheet["fresh"]), "all new wordings")
    with f.open("rb") as stream:
        for cut in early.batch(len(lines), len(keys)):
            n = len(keys[cut])
            values = early.old.get_array(stream, (n, 2, len(mask)))
            stats["potentials"] += values.size
            check(
                np.isfinite(values[:, :, mask]).all() and np.isneginf(values[:, :, ~mask]).all(),
                "support",
            )
            for k, r in zip(keys[cut], values, strict=True):
                expected = sheet["fresh"][k]
                check(expected["stop"] == "complete", "terminated")
                a = r.argmax(axis=1)
                check(
                    expected["positions"] == [int(j) if j != len(mask) - 1 else -2 for j in a], "maxima"
                )
                check(expected["logits"] == r.max(axis=1).tolist(), "winning scores")
                p = np.exp(r.astype(float) - r.max(axis=1)[:, None])
                p = p / p.sum(axis=1, keepdims=True)
                check(np.max(np.abs(p.max(axis=1) - expected["probabilities"])) < 0.0003, "confidences")
                check(np.max(np.abs(p[:, -1] - expected["absence"])) < 0.0003, "refusal")
                count += 1
        check(not stream.read(1), "full file")
    stats["new"] += count


def candidates(sheet, alt):
    return {**{k: d["independent"] for k, d in alt["answers"].items()}, **sheet["fresh"]}


def restore(j, photo, boxes, lines, sheet, alt):
    i, n = divmod(j, 32)
    check(i + n < len(boxes) and lines[i] == lines[i + n], "line")
    k = str(j)
    table, base = (alt, local.emit.HERE) if k in alt["cells"] else (sheet, producer.PRIVATE)
    ids = table["cells"][k]
    frames = []
    for digest in ids["frames"]:
        content = (base / "pixels" / (digest + ".png")).read_bytes()
        check(sha256(content).hexdigest() == digest, "PNG")
        frames.append(content)
    marks = tuple(Glyph.from_image(photo.crop(tuple(map(int, a)))) for a in boxes[i : i + n + 1])
    check(Folio.join(frames) == Folio(marks) and len(marks) == ids["length"] == n + 1, "complete ink")
    return n + 1


def one(s, fields, sheet, doc, scales, model, stats, drift):
    p, c, prior, alt, orig = fields
    n = p["page"]
    check(
        sheet["page"] == n
        and sheet["source"] == early.book.code(orig)
        and sheet["fixed"] == early.book.code(alt),
        "whole page",
    )
    stats["pages"] += 1
    stats["logical"] += len(orig["queries"])
    if not c["changed"]:
        check(set(sheet) == {"page", "source", "fixed"}, "reuse unchanged")
        stats["reused"] += len(orig["queries"])
        return
    stats["changed"] += 1
    x, bounds, lines = local.images.retrieve(s, c, p)
    scores(sheet, orig, lines, stats)
    check(sha(early.block(n)) == orig["directions"], "identical directions")
    predictions = np.load(early.block(n), allow_pickle=False)
    z = model(torch.from_numpy(x[:, :256]).float() / 255.0)[0].double().numpy()
    visible = np.any(x[:, :256], 1)

    def feature(pos):
        start, m = divmod(pos, 32)
        i = slice(start, start + m + 1)
        return z[i][visible[i]].sum(0) / max(1, visible[i].sum())

    photo = early.book.optics.original(doc[n - 1]).convert("RGBA")
    check(sha256(photo.tobytes()).hexdigest() == p["photo"], "original")
    h = candidates(sheet, alt)
    cells = {p for hit in h.values() for p in hit["positions"] if p != -2}
    for k in cells:
        stats["glyphs"] += restore(k, photo, bounds, lines, sheet, alt)
    stats["strips"] += len(cells)
    check(set(sheet["cells"]) == set(map(str, cells)) - set(alt["cells"]), "new pictures")
    check(list(h) == list(orig["ordered"]) == list(sheet["ordered"]), "order")
    for t, (k, hit) in enumerate(h.items()):
        addresses = hit["positions"]
        check(hit["stop"] == "complete" and list(sheet["ordered"][k]) == list(early.ITEMS), "conditions")
        for j, a in enumerate(early.ITEMS):
            row = sheet["ordered"][k][a]
            post = row["positions"]
            check(sorted(post) == sorted(addresses), "indisputable addresses")
            if -2 in addresses:
                check(post == addresses and row["agreement"] is None, "refusals")
                stats["with_refusal"] += 1
            else:
                r = feature(addresses[0]) - feature(addresses[1])
                y = r @ scales[j]
                v = float(y @ predictions[j, t]) / max(1.0e-12, np.linalg.norm(y))
                err = abs(row["agreement"] - v)
                check(err < 1.0e-10 and post == (addresses[::-1] if v < 0 else addresses), "sign")
                drift["agreement"] = max(drift["agreement"], err)
                stats["reversals"] += int(post != addresses)
            stats["checked"] += 1


@torch.inference_mode()
def run(pin):
    t = early.book.optics.begin()
    check(__debug__ and not FINAL.exists(), "new verification")
    blosc.set_nthreads(1)
    report = producer.verified(pin)
    cfg = report["config"]
    cpu = paired.Reader.load(early.data.WEIGHT, cfg["weight"])
    scales = [m.compass.scale.numpy() for m in early.sensors(cpu)]
    check(all(np.array_equal(w, scales[0]) for w in scales), "identical scale")
    splits = {}
    drift = Counter()
    with fitz.open(early.book.source.BOOK) as doc:
        for s in early.SPLITS:
            stats = Counter()
            relevant = []
            controls = []
            for data, row in zip(producer.entries(s, cfg), unpack(producer.filename(s)), strict=True):
                one(s, data, row, doc, scales, cpu.model.visual, stats, drift)
                if data[1]["changed"]:
                    relevant.append(row["page"])
                if row.get("control"):
                    controls.append(row["page"])
            check(controls == [relevant[0], relevant[-1]], "first and last")
            check(
                all(stats[k] == v for k, v in report["counts"][s].items() if k != "controls"), "roster"
            )
            splits[s] = stats
            print(s, stats, flush=True)
    info = dict(
        freeze=pin, code=sha(__file__), counts=splits, drift=drift, cost=early.book.optics.cost(t, 7200)
    )
    write(FINAL, info)
    print(sha(FINAL), info["cost"])


def verify(pin, proof):
    check(sha(FINAL) == proof, "audit")
    r = read(FINAL)
    check(r["freeze"] == pin and r["code"] == sha(__file__), "audit closure")
    return producer.verified(pin)


if __name__ == "__main__":
    run(*sys.argv[1:])
