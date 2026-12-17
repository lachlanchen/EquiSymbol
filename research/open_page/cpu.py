"""Replay the first 32 FIT questions in both print conditions after grouping CPU queries."""

from collections import Counter
from hashlib import sha256
from itertools import islice
import json
import sys
from time import perf_counter

import torch
import numpy as np
from equisymbol.cpu_evidence import CpuReader, lookup
from equisymbol.visual_runs import expected
from equisymbol.open_page import _look
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read
from .compare import CPU, GPU, authenticate, earlier, base, reserve, field_bytes, finish


def bindings(pin, gpu):
    release, b = authenticate(pin)
    assert sha(GPU) == gpu and read(GPU)["bindings"] == b
    return release, dict(
        original=b,
        gpu=gpu,
        code={f: sha(f) for f in ("equisymbol/cpu_evidence.py", "research/open_page/cpu.py")},
    )


def diagnose(reader, page, q, counters, max_error):
    labels, query, keep, _ = reader._question(q)
    state = page._state
    old = _look(state, reader.keys, reader.scale, query, keep)
    same = lookup(state, reader.keys, reader.scale, query, keep)
    counters["out_of_range"] += int(((old < 0) | (old > 1) | ~old.isfinite()).any())
    first = {}
    err = 0.0
    for i, k in enumerate(labels):
        j = first.setdefault(k, i)
        if j == i:
            continue
        assert torch.equal(same[i], same[j])
        delta = float((old[i] - old[j]).abs().max())
        err = max(delta, err)
        counters["inconsistent_rows"] += int(delta > 0)
    max_error["old_repeat"] = max(err, max_error["old_repeat"])
    counters["inconsistent_requests"] += int(err > 0)
    try:
        expected(labels, old.numpy())
    except ValueError as exc:
        if "Invalid visual probabilities" not in str(exc):
            raise
        counters["prior_invalid"] += 1
        counters["prior_invalid_without_duplicate_error"] += int(not err)
    for start in range(0, len(page), 32):
        part = slice(start, start + 32)
        p = ((state.keys[part] @ reader.keys.T).float() * reader.scale).softmax(-1)
        p[state.gaps[part]] = 0
        p[state.gaps[part], 0] = 1
        dense = p.index_select(1, query) * keep[None, :]
        counters["coordinates"] += dense.numel()
        for k, score in (("grouped", same), ("old", old)):
            diff = float((dense - score[:, part].T).abs().max())
            assert np.isfinite(diff)
            max_error[k] = max(max_error[k], diff)


def check(reader):
    faces = {k: reserve.Print(k) for k in reserve.FONTS}
    c = Counter()
    maximum = {"old_repeat": 0.0, "grouped": 0.0, "old": 0.0}
    details = []
    for group, j, q, body in islice(earlier.index.original(), 32):
        pic = faces["en" if not group else "zh"].print(body)[0]
        for view in reserve.VIEWS:
            raw = reserve.encode(pic, view)
            page = reader.open(raw)
            a = page.observe(q)
            b = reader.observe(q, raw, controls=False)
            assert field_bytes(a.field) == field_bytes(b.field)
            c["fields"] += 1
            if a.head is None:
                assert b.head is None
                c["oversize"] += 1
                continue
            diagnose(reader, page, a.question, c, maximum)
            assert torch.equal(a.head, b.head) and torch.equal(a.mean, b.mean)
            assert np.array_equal(a.expected, b.expected)
            assert page.stream().fingerprint == b.field.stream().fingerprint
            ans = page.ask(q)
            other = b.answer(reader.attention)
            assert (ans.left, ans.right, ans.probability) == (other.left, other.right, other.probability)
            for k in ("visual", "evidence"):
                assert base.serialize(getattr(ans, k)) == base.serialize(getattr(other, k))
            probe = page.stream(ans.left, min(ans.right, ans.left + 3))
            if len(probe) + len(page) <= 960:
                assert torch.isfinite(page.observe(probe).head).all()
                c["reentry"] += 1
            again = page.observe(q)
            assert torch.equal(again.mean, b.mean) and np.array_equal(again.expected, b.expected)
            c["answers"] += 1
            details.append(
                [j, view, ans.left, ans.right, ans.evidence.fingerprint, ans.visual.fingerprint]
            )
    assert c["fields"] == 64 and c["answers"] > 0 and c["reentry"] > 0 and maximum["grouped"] < 0.02
    return dict(counts=c, max_abs=maximum, signatures=sha256(json.dumps(details).encode()).hexdigest())


@torch.inference_mode()
def main(pin, gpu):
    start = perf_counter()
    if CPU.exists():
        raise FileExistsError(CPU)
    root = cpu()
    base.numerical()
    release, b = bindings(pin, gpu)
    before = perf_counter()
    model, inventory = earlier.transfer.load(
        release["bindings"]["assembly"], "interaction", torch.device("cpu")
    )
    reader = CpuReader(model)
    setup = dict(inventory=inventory, seconds=perf_counter() - before, aux_bytes=reader.aux_bytes)
    assert inventory["total"] == 21_156_826
    assert base.hash_cells(reader.register) == release["register"]
    practice = check(reader)
    print(practice, flush=True)
    assert bindings(pin, gpu)[1] == b
    cost = receipt(root, start)
    assert cost["seconds"] < 1200 and not cost["swap_bytes"]
    finish(CPU, dict(bindings=b, setup=setup, practice=practice, cost=cost))


if __name__ == "__main__":
    main(*sys.argv[1:])
