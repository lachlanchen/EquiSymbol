"""Select a reading policy on old development scans, then emit before opening references."""

from __future__ import annotations
from base64 import b64decode
from dataclasses import asdict
from hashlib import sha256
import sys
import time

import numpy as np
import torch
from radial.stream_nom_reader import Index, Reader
from radial.stream_typebank import pair, embed
from radial.stream_factor_code import Factors
from research import emit_stream_nom_reader as original
from research import train_stream_nom_adaptation as train
from research import prepare_stream_nom_adaptation as data
from research.prepare_stream_nom_adaptation import fixed, cpu, receipt, corpus, PUBLIC, PRIVATE
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha

DEV = PUBLIC / "validation.json"
SEAL = PUBLIC / "freeze.json"
LEDGER = PRIVATE / "predictions.jsonl.gz"


def validation_key(row):
    return (row["rate"], -row["matched"], abs(row["offset"]), row["offset"])


def inputs(fit):
    trained, meta, matcher = train.restore(fit)
    x, letters, keys = data.inventory(meta["bindings"]["bank"])
    baseline = x["policy"]["choices"][x["policy"]["arm"]]
    index = Index(keys, fixed.PRIOR)
    record = dict(
        fit=fit,
        bank=meta["bindings"]["bank"],
        weights=trained["weights"],
        sizes=[fixed.PRIOR, index.n],
        visual=index.bank.sha,
        implementation=sha("research/emit_stream_nom_adaptation.py"),
        emission=sha("research/emit_stream_nom_reader.py"),
        optics=sha("radial/stream_typebank.py"),
    )
    return record, matcher, index, letters, baseline


def validate(fit):
    begin = time.perf_counter()
    group = cpu()
    if DEV.exists():
        raise FileExistsError("already chosen")
    record, matcher, index, letters, baseline = inputs(fit)
    detector, _ = fixed.models()
    docs = []
    queries = []
    for rec, blob, row in corpus.examples(fixed.INVENTORY, "dev", targets=True):
        result = detector(corpus.open_page(blob))
        text, reading = fixed.aligned(row["chars"], [asdict(p) for p in result.boxes])
        docs.append((rec["group"], text, reading))
        queries.append(matcher.views(result.glyphs)["central"])
    q = torch.cat(queries)
    first = read(fixed.CHOICE)
    assert len(docs) == first["development_pages"] == 25 and len(q) == first["development_crops"]
    ranks = index.ranks(q)
    scores = [dict(offset=a, **fixed.decide(docs, letters, ranks.decide(a))) for a in fixed.OFFSET]
    choice = min(scores, key=validation_key)
    write(
        DEV,
        dict(
            bindings=record,
            baseline=baseline,
            pages=len(docs),
            crops=len(q),
            changes=scores,
            chosen=choice,
            cost=receipt(group, begin),
        ),
    )
    print(sha(DEV), choice, flush=True)


def restore(dev):
    if not __debug__ or sha(DEV) != dev:
        raise ValueError("external development digest required")
    s = read(DEV)
    record, matcher, index, letters, base = inputs(s["bindings"]["fit"])
    assert (
        s["bindings"] == record
        and s["baseline"] == base
        and [a["offset"] for a in s["changes"]] == list(fixed.OFFSET)
    )
    assert s["chosen"] == min(s["changes"], key=validation_key)

    def reader(row):
        return Reader(matcher, index, row["offset"], tuple(d["cut"] for d in row["cutoffs"]))

    return s, letters, dict(previous_offset=reader(base), trained=reader(s["chosen"]))


def run(dev, earlier_release):
    t = time.perf_counter()
    cg = cpu()
    if SEAL.exists() or LEDGER.exists():
        raise FileExistsError("existing release")
    policy, letters, systems = restore(dev)
    parent = read(original.FREEZE)
    if sha(original.FREEZE) != earlier_release or parent["choice"] != policy["bindings"]["bank"]:
        raise ValueError("different inventory")
    assert parent["studies"][parent["arm"]]["sha"] == systems["trained"].index.bank.sha
    joint = original.first.Joint(
        original.first.Alphabet.native(
            original.first.Spellings(original.first.Tiles.load()),
            original.first.StreamCodec.load(original.first.ASSETS / "bytes.json"),
        )
    )
    rows = []
    io = feature = cost = 0.0
    total = 0
    for meta, blob, old in original.original():
        s = time.perf_counter()
        physical = original.restore_image(joint, blob, old)
        io += time.perf_counter() - s
        s = time.perf_counter()
        n = len(physical)
        if n:
            tiles = np.stack([pair(g)[1] for g in physical.cells])
            digests = [sha256(tile.tobytes()).hexdigest() for tile in tiles]
            desc = embed(systems["trained"].matcher.net, tiles)
        else:
            digests = []
            desc = torch.empty((0, 128))
        total += n
        feature += time.perf_counter() - s
        s = time.perf_counter()
        result = {k: original.choice(model, desc, letters, physical) for k, model in systems.items()}
        cost += time.perf_counter() - s
        rows.append(
            dict(
                source=meta["source"],
                id=meta["row"],
                group=meta["group"],
                visual=physical.fingerprint,
                central=digests,
                rect=[m["rect"] for m in old["marks"]],
                arms=result,
            )
        )
    assert len(rows) == parent["rows"] == 112 and total == parent["crops"] and sha(DEV) == dev
    write(
        SEAL,
        dict(
            validation=dev,
            control=earlier_release,
            bindings=policy["bindings"],
            modes={k: original.describe(net) for k, net in systems.items()},
            emissions=save_rows(LEDGER, rows),
            pages=len(rows),
            crops=total,
            seconds=dict(images=io, central=feature, both=cost),
            cost=receipt(cg, t),
        ),
    )
    print(sha(SEAL), total, flush=True)


def check_wire(d, size, letters, policy, n):
    channel = Factors(size)
    wire = b64decode(d["address"], validate=True)
    idx = channel.recover(wire).ids
    if n != len(idx) or channel.pack(idx) != wire or d["text"] != "".join(letters[j] for j in idx):
        raise ValueError("address loss")
    for j, s, gap, accepted in zip(idx, d["first"], d["margin"], d["mask"], strict=True):
        a = policy[int(j >= fixed.PRIOR)]
        if not (
            -1.0001 <= s <= 1.0001
            and 0 <= gap <= 2.13
            and accepted == (a is not None and s + 2 * gap >= a)
        ):
            raise ValueError("invalid confidence or retention")


def verify(pin):
    if not __debug__ or sha(SEAL) != pin:
        raise ValueError("external release required")
    doc = read(SEAL)
    p, letters, modes = restore(doc["validation"])
    old, control, book = original.authenticate(doc["control"])
    assert doc["bindings"] == p["bindings"] and doc["modes"] == {
        k: original.describe(net) for k, net in modes.items()
    }
    assert book.startswith(letters) and old["choice"] == doc["bindings"]["bank"]
    rows = list(load_rows(LEDGER, doc["emissions"]))
    assert len(rows) == doc["pages"] == len(control) == 112
    count = 0
    for row, source in zip(rows, control, strict=True):
        for k in ("id", "source", "group", "visual", "rect"):
            assert row[k] == source[k]
        n = len(source["rect"])
        assert n == len(row["central"]) and all(len(bytes.fromhex(x)) == 32 for x in row["central"])
        assert set(row["arms"]) == set(modes)
        for key, engine in modes.items():
            check_wire(row["arms"][key], engine.index.n, letters, engine.cutoffs, n)
        count += n
    assert count == doc["crops"] == old["crops"]
    return doc, letters, rows, old, control


if __name__ == "__main__":
    {"develop": validate, "emit": run}[sys.argv[1]](*sys.argv[2:])
