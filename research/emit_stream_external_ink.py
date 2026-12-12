"""Expose only pictures to the model. Freeze all image answers without opening character labels."""

from __future__ import annotations
from zipfile import ZipFile
import sys
import time
import numpy as np
from torch.nn.functional import normalize

from radial.stream_factor_code import Factors
from radial.stream_folio import Folio
from radial.stream_typebank import Table, Matcher, pair, embed
from research.stream_external_ink import OUT, LOG, inputs, packed, sha, read, write, cpu, receipt
from research.stream_exam_kit import save_rows
from research.train_stream_typebank import STATE, FIT

PIN = "53044aaf53a235a4d23ec70ccd04a2444f0f3e15ba5c2ae1aeb1645b8650c34e"
WEIGHTS = "aaca07ed7c7d008590ad59228fbf0ba0997d79257bc9079967f8f343f326f331"
FREEZE = LOG / "freeze.json"
LEDGER = OUT / "answers.jsonl.gz"
ARMS = ("learned", "raw", "moved", "revalue")


def engine(expected):
    if expected != WEIGHTS or sha(FIT) != expected:
        raise ValueError("wrong feature bank")
    record = read(FIT)
    if any(sha(k) != v for k, v in record["bindings"].items()):
        raise ValueError("changed implementation")
    return Matcher.restore(STATE, record["state"])


def raw(bank):
    values = np.stack([pair(c) for c in bank.cells]).reshape(-1, 48, 48)
    x = embed(None, values).reshape(len(bank), 2, -1)
    return normalize(x.sum(1), dim=1)


def rotated(folio):
    return Folio(folio.cells[-1:] + folio.cells[:-1])


def readback(name, record):
    path = OUT / (name + ".zip")
    if sha(path) != record["sha"]:
        raise ValueError("pixel archive mismatch")
    with ZipFile(path) as z:
        f = Folio.join(z.read(k) for k in z.namelist())
    if f.fingerprint != record["fingerprint"]:
        raise ValueError("pixel transport failed")
    return f


def run(pin, weights):
    start = time.perf_counter()
    cg = cpu()
    if pin != PIN or FREEZE.exists():
        raise ValueError("unrecognized input or duplicate")
    bank, probe = inputs(pin)
    net = engine(weights)
    outputs = {}
    arms = {}

    def score(arm, ref, values=None):
        clock = time.perf_counter()
        if arm == "raw":
            decision = Table(raw(ref)).predict(raw(probe))
            selected = ref.take(decision.addresses)
        else:
            answer = net.reference((Folio((g,)) for g in ref.cells), probe, values=values)
            assert answer.query.fingerprint == probe.fingerprint
            decision = answer.decision
            selected = answer.selected
        elapsed = time.perf_counter() - clock
        channel = Factors(len(ref))
        ids = channel.recover(decision.packet).ids
        path = OUT / (arm + ".bin")
        with path.open("xb") as f:
            f.write(decision.packet)
        if tuple(ids) != decision.addresses:
            raise ValueError("balanced channel failed")
        record = packed(arm, selected)
        pixels = readback(arm, record)
        if (
            any(g.text is not None for g in pixels.cells)
            or (values or ref).take(ids).fingerprint != pixels.fingerprint
        ):
            raise ValueError("output drift")
        arms[arm] = dict(
            seconds=elapsed,
            keys=decision.bank,
            frame=record,
            packet=sha(path),
            code_bytes=len(decision.packet),
        )
        outputs[arm] = [
            dict(address=a, score=s, gap=d, image=cell.digest)
            for a, s, d, cell in zip(ids, decision.scores, decision.leads, selected.cells, strict=True)
        ]
        print(arm, round(elapsed, 3), len(ids), flush=True)

    score("learned", bank)
    score("raw", bank)
    score("moved", rotated(bank))
    score("revalue", bank, rotated(bank))
    assert tuple(outputs) == ARMS
    proof = save_rows(
        LEDGER,
        (
            dict(query=x.digest, answers={k: v[i] for k, v in outputs.items()})
            for i, x in enumerate(probe.cells)
        ),
    )
    write(
        FREEZE,
        dict(
            sources=pin,
            fit=weights,
            program=sha(__file__),
            n=len(probe),
            roster=proof,
            arms=arms,
            cost=receipt(cg, start),
        ),
    )
    print(sha(FREEZE), proof, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
