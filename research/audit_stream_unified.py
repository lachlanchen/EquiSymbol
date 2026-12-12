"""Replay the book camera in the language model. Check the full CTC law separately."""

import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from radial.stream_folio import Folio
from radial.stream_unified import Model, MOUNT, IDENTITY
from radial.stream_book_camera import Plate
from radial.stream_letter import letter_bounds, letter_plane, conditional
from radial.stream_column import single_logmass
from research.mount_stream_books import PUBLIC, LOCAL, issue
from research.emit_stream_agreement import (
    PARTS,
    FREEZE,
    ANSWERS,
    rows,
    acquire,
    read,
    write,
    sha,
    expense,
)

BASE = "evidence/stream-v1/preview/camera.json"
CAMERA = "801ea2a03bb5b0243d4fd244fae727d638da44bace2d44f32a3c23c38462015c"
PREVIOUS = "57ac49ca7aa18250ea66520ff12332ab834f8156176620c44ff09a09371a6cdf"
LEDGER = LOCAL / "mount-replay.json"
OUT = PUBLIC / "mount-replay.json"


def sealed():
    if sha(BASE) != CAMERA or sha(MOUNT) != IDENTITY or issue() != read(Path(MOUNT)):
        raise ValueError("Invalid camera or assembly")
    if sha(FREEZE) != PREVIOUS or sha(ANSWERS) != read(FREEZE)["answers"]:
        raise ValueError("Unverified previous observations")
    return read(ANSWERS)


def pagecheck(agent, x, before):
    t = time.perf_counter()
    source = acquire(x)
    load = time.perf_counter() - t
    q = "Show every form as an image. 字形"
    begin = time.perf_counter()
    inp = agent.see(source, q)
    dt = time.perf_counter() - begin
    view = inp.seen
    assert inp.question.view.text == q and not inp.carriers[1]["objects"]
    assert x["id"] == before["id"] and x["png"] == before["png"]
    isplate = isinstance(view, Plate)
    assert isplate == bool(before["stream"])
    view.verify()
    rec = dict(
        id=x["id"],
        source=x["png"],
        picture=view.folio.fingerprint,
        active=isplate,
        load_s=load,
        read_s=dt,
        kind=view.kind,
        count=len(view.folio),
    )
    if not isplate:
        return rec, ()
    v = view.folio
    assert view.vote.turns == before["vote"]["turns"]
    assert [n.spelling for n in view.names] == [n["spelling"] for n in before["names"]]
    assert [g.digest for g in v.cells] == [g["digest"] for g in before["stream"]]
    for title, old in zip(view.titles, before["replies"], strict=True):
        assert (
            title.index == old["index"] and title.whole.label == old["old"] and title.open == old["open"]
        )
        assert [c.digest for c in title.letters.cells] == [g["digest"] for g in old["letters"]]
    # Transport with no reference numbers, labels, transcript or filename.
    received = agent.see(v.framed()).seen
    assert received.folio.fingerprint == v.fingerprint and not any(c.text for c in received.folio.cells)
    mixed = Folio((*inp.question.folio.cells, *v.cells, *reversed(v.cells)))
    tape = agent.joint.encode(mixed)
    readback = agent.see(tape)
    assert readback.seen.folio.fingerprint == mixed.fingerprint
    assert readback.seen.view.text == q + "\ufffc" * (len(v) * 2)
    assert readback.carriers[0]["distinct"] == len(set(g.digest for g in v.cells))
    assert all(x.rgba == y.rgba for x, y in zip(mixed.cells, readback.seen.folio.cells, strict=True))
    literal = list(agent.joint.code.recover(tape.words).ids)
    # Modify one local selection, reconstruct in the new order, verify raw pixels.
    assert tuple(literal[-len(v) :]) == tuple(reversed(literal[-len(v) * 2 : -len(v)]))
    # Arbitrary extraction repeats one symbol and drops intervening positions.
    pick = (len(v) - 1, 0, len(v) - 1)
    echoed = agent.see(v.take(pick)).seen.folio
    assert all(echoed.cells[i].digest == v.cells[j].digest for i, j in enumerate(pick))
    rec.update(mixed=tape.surface_hash, symbol_bytes=len(tape.words), returned=echoed.fingerprint)
    return rec, tuple(
        (g, t.lower[k], t.upper[k], t.groups[k])
        for t in view.titles
        for k, g in enumerate(t.letters.cells)
    )


@torch.inference_mode()
def optical(reader, cases):
    net = reader.eye.net
    w = net.weight.double()
    grouped, within, dim = w.shape
    tests = []
    for c in cases:
        imgs = [letter_plane(g.original(), reader.stretch) for g, _, _, _ in c]
        for k in range(0, len(c), 12):
            f = net.optical_features(torch.from_numpy(np.stack(imgs[k : k + 12])).unsqueeze(1))
            tests.append((f, c[k : k + 12]))
    # Identical convolution outputs and batch sizes. Rebuild all frame
    # probabilities in double precision, then use a three-state forward sum.
    checked = []
    for f, group in tests:
        gate, buckets, query = [v.double() for v in f]
        slots = (query @ w.flatten(0, 1).T).view(*buckets.shape, within)
        by_group = buckets.log_softmax(-1).unsqueeze(-1) + slots.log_softmax(-1)
        lp = torch.cat(
            (
                torch.nn.functional.logsigmoid(gate).unsqueeze(-1),
                torch.nn.functional.logsigmoid(-gate).unsqueeze(-1) + by_group.flatten(-2),
            ),
            dim=-1,
        )
        ref = single_logmass(lp).softmax(-1)
        prod = conditional(net.dense(f))
        got = letter_bounds(f, net.weight)
        for r, (pred, (glyph, lo, hi, n)) in enumerate(zip(got, group, strict=True)):
            assert reader.eye.alphabet[pred.code] == glyph.suggested
            assert (pred.low, pred.high, pred.groups) == (lo, hi, n)
            a = int(ref[r].argmax())
            b = int(prod[r].argmax())
            p = float(ref[r, pred.code])
            checked.append(
                dict(
                    key=glyph.digest,
                    used=n,
                    p=p,
                    on_bound=lo - 1e-11 <= p <= hi + 1e-11,
                    gap=max(0.0, lo - p, p - hi),
                    width=hi - lo,
                    ok=a == pred.code,
                    fp32=b == pred.code,
                    dense_drift=abs(float(prod[r, pred.code]) - p),
                )
            )

    def cost(kind):
        t = time.perf_counter()
        if kind == "all":
            for f, _ in tests:
                conditional(net.dense(f)).max(-1)
        else:
            for f, _ in tests:
                letter_bounds(f, net.weight)
        return time.perf_counter() - t

    order = [["all", "bounds"], ["bounds", "all"]] * 2
    clock = [{k: cost(k) for k in ks} for ks in order]
    return dict(
        cells=len(checked),
        batches=len(tests),
        alphabet=grouped * within,
        groups=grouped,
        means_used=float(np.mean([z["used"] for z in checked])),
        hits={k: sum(z[k] for z in checked) for k in ("ok", "fp32", "on_bound")},
        max={k: max(z[k] for z in checked) for k in ("gap", "width", "dense_drift")},
        seconds=clock,
        median={k: float(np.median([entry[k] for entry in clock])) for k in clock[0]},
    ), checked


def run():
    start, base = time.perf_counter(), time.process_time()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert not OUT.exists() and not LEDGER.exists()
    prior = sealed()
    agent, _ = Model.load(BASE, expected=CAMERA, with_shelf=False, books=True)
    records = []
    batches = []
    try:
        for part in PARTS:
            for x, old in zip(rows(part), prior[part], strict=True):
                row, g = pagecheck(agent, x, old)
                records.append(dict(split=part, **row))
                if g:
                    batches.append(g)
            print(part, len(records), round(time.perf_counter() - start, 3))
        stats, trace = optical(agent.books.print_reader, batches)
    finally:
        agent.close()
    write(LEDGER, dict(pages=records, decisions=trace))
    positives = [x for x in records if x["active"]]
    media = {
        p: dict(
            pages=sum(z["split"] == p for z in records),
            identified=sum(z["split"] == p for z in positives),
            forms=sum(z["count"] for z in positives if z["split"] == p),
        )
        for p in PARTS
    }
    bindings = {
        p: sha(p)
        for p in (
            MOUNT,
            BASE,
            str(FREEZE),
            "radial/stream_unified.py",
            "radial/stream_tape.py",
            "radial/stream_book_camera.py",
            "research/mount_stream_books.py",
            "research/audit_stream_unified.py",
            "radial/stream_column.py",
            "radial/stream_letter.py",
        )
    }
    res = dict(
        pages=media,
        decisions=stats,
        sha256=sha(LEDGER),
        params=142285 + 962 + 32 + 39304,
        median_read=float(np.median([r["read_s"] for r in positives])),
        bytes=sum(issue()["sizes"].values()),
        cost=expense(start, base),
        bindings=bindings,
    )
    write(OUT, res)
    print(sha(OUT), json.dumps({k: v for k, v in res.items() if k != "bindings"}))


if __name__ == "__main__":
    run()
