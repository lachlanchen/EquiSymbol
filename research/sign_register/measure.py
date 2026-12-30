"""Bounded-register delivery of archived unspelled proposals and original typed pages."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import os
from time import perf_counter_ns
from zipfile import ZipFile
import sys

import numpy as np
import torch
from equisymbol import sign_register as wire, scan_plane as plane
from equisymbol.visible_reply import Carrier
from radial.ilm.paper import BookInput
from radial.ilm.tokens import lexicon
from research.document_reading import witness
from research.one_field import common as cap
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from research.two_questions import reserve as corpus
from research.unnamed_reading import emit as edited, grade

PLAN = "b9fe3b72481687acd34d38d6bcee7ffc83cbae25f31383b1ab45d560d4e45cb0"
SOURCE = "a1668942c08828ea539ce3abc4f95eb901b1bf9762268c38c29164d81b33c211"
ROOT = Path("evidence/stream-v1/sign-register")
WORK = Path(".local/stream-v1/sign-register")
OUT = ROOT / "result.json"
LEDGER = WORK / "messages.jsonl.gz"
SEED = 30270161


def bind():
    assert __debug__ and sha(ROOT / "protocol.md") == PLAN
    paths = (
        ROOT / "protocol.md",
        ROOT / "kernel.json",
        "research/formal/SignRegister.lean",
        "equisymbol/picture_register.py",
        "equisymbol/sign_register.py",
        "equisymbol/scan_plane.py",
        "equisymbol/exchange_ink.py",
        "tools/ilm-ink",
        "equisymbol/visible_reply.py",
        "radial/stream_folio.py",
        "radial/stream_exchange.py",
        "radial/stream_tape.py",
        "radial/ilm/paper.py",
        "research/unnamed_reading/emit.py",
        "research/unnamed_reading/grade.py",
        "research/document_reading/witness.py",
        "research/two_questions/reserve.py",
        "research/sign_register/measure.py",
    )
    return {str(p): sha(p) for p in paths}


def flip(raw, rng):
    rows = wire.signs(raw)
    n = len(rows) // 16
    # The first 31 columns in each independently permuted index row.
    cols = rng.permuted(np.tile(np.arange(128, dtype="u1"), (n, 1)), axis=1)[:, :31]
    m = np.zeros((n, 128), dtype="u1")
    m[np.arange(n)[:, None], cols] = 1
    assert (m.sum(1) == 31).all()
    change = np.packbits(m, axis=1)
    begin = wire.HEADER.size
    noisy = np.bitwise_xor(np.frombuffer(rows, "u1"), change.ravel()).tobytes()
    return raw[:begin] + noisy + raw[begin + 16 * n :]


def legacy(payload):
    bits = np.frombuffer(wire.signs(payload), dtype="u1").reshape(-1, 16)
    return plane.terminal(
        torch.from_numpy(np.unpackbits(bits, axis=1).astype("i1") * 2 - 1)
    )


def measure(tag, folio, rng, *, unknown=(), old=None):
    v = folio.strip_labels()
    before = plane.project(v.cells, unknown=unknown)
    prior = plane.terminal(before)
    if old is not None:
        assert witness.codes(before) == old["codes"] and prior == old["text"]
    start = perf_counter_ns()
    a = wire.pack(v, unknown=unknown)
    middle = perf_counter_ns()
    result = wire.unpack(a.payload)
    end = perf_counter_ns()
    assert (
        a.peak == result.peak and a.unknown == result.unknown and not sum(result.errors)
    )
    assert tuple(j for j, c in enumerate(prior) if c == plane.UNKNOWN) == a.unknown
    noise = flip(a.payload, rng)
    repaired = wire.unpack(noise)
    assert len(repaired.errors) == len(v) and all(j == 31 for j in repaired.errors)
    assert repaired.unknown == a.unknown and repaired.peak == a.peak
    assert repaired.folio == result.folio == v
    assert legacy(a.payload) == legacy(noise) == prior
    # An existing, lossless but different vocabulary and symbol code.
    other = Carrier.make(lexicon(), v)
    assert other.ink == v
    assert a.unbounded <= len(a.payload) <= a.recent <= a.literal
    return dict(
        tag=tag,
        marks=len(v),
        unspelled=len(a.unknown),
        distinct=a.distinct,
        loads=a.loads,
        peak=a.peak,
        saved=a.plan.saved,
        prices=list(a.plan.prices),
        keep=list(a.plan.keep),
        eqw=len(a.payload),
        eqg=len(other.payload),
        literal=a.literal,
        lru=a.recent,
        one=a.unbounded,
        encode_ns=middle - start,
        decode_ns=end - middle,
        corrected=sum(repaired.errors),
        raw=v.fingerprint,
        word=sha256(a.payload).hexdigest(),
        after=repaired.folio.fingerprint,
    )


def probes(emit_pin, grade_pin, rng):
    assert sha(edited.OUT) == emit_pin and sha(grade.OUT) == grade_pin
    signal = read(edited.OUT)
    approved = read(grade.OUT)
    assert (
        signal["complete"]
        and approved["responses"] == emit_pin
        and approved["verified"]
    )
    assert sha(edited.IMAGES) == signal["files"]["pictures"]
    fields = list(load_rows(edited.ROWS, signal["files"]["rows"]))
    assert len(fields) == approved["queries"] == 256
    checked = []
    status = Counter()
    pairs = common = recovered = 0
    with ZipFile(edited.IMAGES) as img:
        for j, item in enumerate(fields):
            saved = {}
            trials = [("original", item["first"])] + [
                (name, item["runs"][name]["answer"]) for name in sorted(item["runs"])
            ]
            for name, z in trials:
                status[z["camera"] + "." + z["status"]] += 1
                if z["status"] != "ok" or z["camera"] != "scan":
                    continue
                for key in ["visual", "original"]:
                    blob = img.read(z[key])
                    assert sha256(blob).hexdigest() == z[key]
                    proposals = key == "visual"
                    m = measure(
                        "proposed" if proposals else "observed",
                        witness.restore(blob),
                        rng,
                        unknown=z["unknown"] if proposals else (),
                        old=z if proposals else None,
                    )
                    m.update(ordinal=j, mode=name)
                    checked.append(m)
                    if proposals:
                        saved[name] = m
            if "foreign" in item["runs"]:
                pairs += 1
                a, b = [item["runs"][k]["answer"] for k in ("own", "foreign")]
                if (
                    a["status"] == b["status"] == "ok"
                    and a["codes"] == b["codes"]
                    and a["visual"] != b["visual"]
                ):
                    common += 1
                    u, v = saved["own"], saved["foreign"]
                    assert u["word"] != v["word"] and u["after"] != v["after"]
                    recovered += 1
    obs = approved["obstruction"]
    assert sum(status.values()) == 256 + signal["changes"]
    assert pairs == obs["pairs"] and recovered == common == obs["anywhere"]["total"]
    return checked, dict(
        pairs=pairs,
        previous_collisions=common,
        recovered=recovered,
        outcomes=dict(status),
    )


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["tag"]].append(r)
    answer = {}
    for k, v in groups.items():
        sums = {
            key: sum(x[key] for x in v)
            for key in [
                "marks",
                "unspelled",
                "distinct",
                "loads",
                "saved",
                "eqw",
                "eqg",
                "literal",
                "lru",
                "one",
                "encode_ns",
                "decode_ns",
                "corrected",
            ]
        }
        assert (
            sums["corrected"] == 31 * sums["marks"]
            and sums["saved"] == sums["literal"] - sums["eqw"]
        )
        answer[k] = dict(
            **sums,
            streams=len(v),
            max_peak=max(y["peak"] for y in v),
            at_capacity=sum(y["peak"] == 32 for y in v),
            saves_over_lru=sum(y["eqw"] < y["lru"] for y in v),
        )
    return answer


def main(emit_pin, grade_pin, source):
    os.umask(0o077)
    cg, t = cap.setup((OUT, LEDGER), cpu=True)
    bound = bind()
    assert source == SOURCE
    bank = wire.installed()
    rng = np.random.default_rng(SEED)
    rows, counts = probes(emit_pin, grade_pin, rng)
    state = corpus.s.read("source", source)
    docs = corpus.sources(state)
    assert len(docs) == 256 and Counter(d["key"] for d in docs) == {
        k: 64 for k in corpus.NAMES
    }
    tool = BookInput("trained")
    fail = Counter()
    for j, d in enumerate(docs):
        try:
            sheet = tool.stream(d["passage"]).visual.strip_labels()
        except ValueError:
            fail[d["key"]] += 1
            continue
        assert len(sheet) == len(d["passage"])
        item = measure(d["key"], sheet, rng)
        rows.append(dict(**item, ordinal=j, mode="page"))
        if (j + 1) % 32 == 0:
            print("passages", j + 1, flush=True)
    totals = summary(rows)
    gain = all(totals[k]["saved"] > 0 for k in corpus.NAMES if k.startswith("zh-"))
    traced = save_rows(LEDGER, rows)
    assert LEDGER.stat().st_size < 1 << 30 and list(load_rows(LEDGER, traced)) == rows
    cost = cap.cpu_cost(cg, t)
    assert cost["seconds"] < 2700 and bind() == bound
    write(
        OUT,
        dict(
            bindings=bound,
            inputs=dict(intervention=emit_pin, comparison=grade_pin, passages=source),
            schedule=traced,
            totals=totals,
            archive=counts,
            missing=dict(fail),
            seed=SEED,
            atlas=bank.key.hex(),
            matched=True,
            eligible=bool(not fail and gain),
            cost=cost,
        ),
    )
    print("measured", len(rows), sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
