"""Rebuild all visual comparisons using sets of literal slices and readdress the ink."""

from base64 import b64decode
from collections import Counter
from math import fsum, log
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import sys

import numpy as np
from equisymbol import ILM
from radial.stream_horizon import Span
from radial.stream_folio import Folio
from research import emit_ilm_lines as emit
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

data = emit.data
CHECK = data.HOME / "audit.json"


def inventory(x, width):
    return [x[i : i + width] for i in range(len(x) - width + 1)]


def facts(q, choices):
    """Each one-character key represents exactly one original image, with no linguistic order."""
    n = len(choices)
    r = fsum(len(p) for p in choices) / n
    observed = [
        [float(i == 0), float(i == n - 1), i / max(1, n - 1), 1 / (i + 1), log(len(p)), len(p) / r]
        for i, p in enumerate(choices)
    ]
    for w in (1, 2, 3, 4, 6, 8, 12, 16):
        question = inventory(q, w)
        if not question:
            for columns in observed:
                columns.extend([0.0] * 8)
            continue
        qset = set(question)
        words = [inventory(p, w) for p in choices]
        hits = [set(u) & qset for u in words]
        df = Counter(x for examples in hits for x in examples)
        for j, c in enumerate(hits):
            half = (len(question) + 1) // 2
            flags = [x in c for x in question]
            count = len(flags)
            observed[j].extend(
                [
                    sum(flags) / count,
                    sum(x in qset for x in words[j]) / max(1, len(words[j])),
                    fsum(log((1 + n) / (1 + df[x])) for x in question if x in c) / count,
                    sum(df[x] == 1 for x in question if x in c) / count,
                    sum(flags[:half]) / half,
                    sum(flags[-half:]) / half,
                    float(flags[0]),
                    float(flags[-1]),
                ]
            )
    return np.asarray(observed)


def mirror(mat):
    c = mat.copy()
    c[:, :4] = mat[::-1, :4]
    return c


def array(r, basis):
    return "".join(chr(basis - i) for i in r)


def check_arm(points, rows, answer, page, ref, stored, found, backwards):
    n = len(points)
    values = np.array(answer["scores"], dtype=np.float64)
    assert values.shape == (n,) and np.all(np.isfinite(values))
    drift = float(np.max(np.abs(values - points)))
    assert drift < 1e-10
    rank = sorted(range(n), key=lambda k: (-values[k], -k if backwards else k))
    assert rank == answer["order"]
    i = rank[0]
    a, b = rows[i]
    assert (a, b) == (answer["start"], answer["end"])
    packet = b64decode(answer["packet"], validate=True)
    assert sha256(packet).hexdigest() == answer["address"]
    pos, errors = Span.receive(packet)
    assert not any(errors) and (pos.start, pos.stop) == (a, b)
    ink = Folio(page.cells[a:b])
    assert stored[answer["answer"]] == ref["p"][a:b] and ink.fingerprint == answer["answer"]
    found.add(ink.fingerprint)
    return drift


def verify(inputs, release, name, weights, stored, found):
    file = name + ".gz"
    rows = load_rows(emit.DEST / file, release["files"][file])
    totals = Counter()
    max_discrepancy = 0.0
    for ref, rec in zip(data.load_rows(data.SOURCE / file, inputs["files"][file]), rows, strict=True):
        for k in ("status", "bounds", "doc", "index"):
            assert ref[k] == rec[k]
        totals["requests"] += 1
        if ref["status"] != "ok":
            assert rec["arms"] is None
            continue
        page = Folio(tuple(stored["bank"][i] for i in ref["p"]))
        query = Folio(tuple(stored["bank"][i] for i in ref["q"]))
        assert page.fingerprint == rec["page"] and query.fingerprint == rec["question"]
        bounds = rec["bounds"]
        n = len(bounds)
        totals["candidates"] += n
        totals["read"] += 1
        full = array(ref["p"], 0xF0000)
        q = array(ref["q"], 0xF0000)
        fragments = [full[a:b] for a, b in bounds]
        core = facts(q, fragments)
        if rec["index"] % 37 == 0:
            # Compare with the public API on actual anonymous images and a complete renaming.
            model = ILM()
            view = emit.method.RegionPage(model, page, bounds, weights["ordered"])
            real = view.rank(query)
            assert list(real.scores) == rec["arms"]["ordered"]["scores"]
            route = real.reply(view.tape)
            assert route.visual.fingerprint == rec["arms"]["ordered"]["answer"]
            alter = emit.method.features(q, fragments)
            assert np.allclose(core, alter, rtol=0.0, atol=1e-12)
            assert np.array_equal(real.scores, weights["ordered"].predict(alter))
            totals["public_calls"] += 1
        shift = mirror(core)
        blank = core.copy()
        blank[:, 6:] = 0
        backward = facts(q[::-1], fragments)
        for arm in emit.ARMS:
            alt = {
                "blank": blank,
                "reverse": backward,
                "backwards": shift,
                "backwards_single": shift,
            }.get(arm, core)
            group = {"single": "single", "layout": "layout", "backwards_single": "single"}.get(
                arm, "ordered"
            )
            w = weights[group].coefficient
            points = (
                np.zeros(n)
                if arm == "first"
                else np.array([fsum(x * y for x, y in zip(line, w)) for line in alt])
            )
            d = check_arm(
                points, bounds, rec["arms"][arm], page, ref, stored, found, arm.startswith("backwards")
            )
            max_discrepancy = max(d, max_discrepancy)
            totals["answers"] += 1
            totals["scores"] += n
    assert all(
        totals[key] == release["counts"][name][key]
        for key in ("requests", "read", "answers", "candidates")
    )
    return dict(counts=totals, drift=max_discrepancy)


def checked(pin, audit):
    if not __debug__ or sha(CHECK) != audit:
        raise ValueError("Missing verification")
    receipt = read(CHECK)
    assert receipt["freeze"] == pin and receipt["code"] == sha(Path(__file__))
    return emit.sealed(pin)


def main(pin):
    start = perf_counter()
    owner = cpu()
    assert __debug__ and not CHECK.exists()
    release = emit.sealed(pin)
    config = release["bindings"]
    inputs = data.collected(config["data"])
    weights = emit.training.available(config["data"], config["fit"])
    bank = data.restore(data.SOURCE / "ink.bin")
    stored = dict(load_rows(emit.DEST / "returned.gz", release["files"]["returned.gz"]))
    assert len(stored) == release["unique"]
    for fingerprint, cells in stored.items():
        assert all(0 < i < len(bank) for i in cells)
        assert Folio(tuple(bank[i] for i in cells)).fingerprint == fingerprint
    found = set()
    actual = {
        name: verify(inputs, release, name, weights, stored | {"bank": bank}, found)
        for name in data.SETS
    }
    assert found == set(stored)
    cost = receipt(owner, start)
    assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
    write(CHECK, dict(freeze=pin, code=sha(Path(__file__)), panels=actual, unique=len(found), cost=cost))
    print(sha(CHECK), actual, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
