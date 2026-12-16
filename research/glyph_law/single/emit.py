"""Record a single-mark response and every log mass, without consulting the answer.

Run once per frozen writer, then authenticate both sets before scoring.
"""

from __future__ import annotations
from base64 import b64encode
from hashlib import sha256
from math import inf
from time import perf_counter
import os
import sys

import numpy as np
import torch

from equisymbol import one, one_law, quotation
from radial import stream_visible_reply, stream_visible_steps, stream_written_page
from radial.ilm.surfaces import BANK
from research.glyph_law import inputs as src, emit as base
from research.glyph_law.emit import old
from research.glyph_law.quotation import data as d, fit, emit, compare, ceiling, ceiling_recount
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write


PLAN = "520de4e5c893d5d5ed62b830c4f06a703a8212aff6de4259bd630c708e0c8ad5"
PUBLIC = ceiling.PUBLIC.parent / "single"
HOME = d.HOME / "single"
SEAL = PUBLIC / "freeze.json"
ARMS = ("shared", "switch")
METHODS = ("individual", "prefix", "single", "completed")
OPTIONS = dict(block=8, limit=64, request_batch=1, margin=1e-6)
TOTAL = 1440


def bind(comparison, limit, verification, patch):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PLAN or one_law.MARGIN != OPTIONS["margin"]:
        raise ValueError("Authenticate protocol and strict margin")
    # Bind the earlier results by digest. Do not open grades or targets here.
    for p, pin in (
        (compare.RESULT, comparison),
        (ceiling.RESULT, limit),
        (ceiling_recount.DEST, verification),
    ):
        if not pin or sha(p) != pin:
            raise ValueError("The prior reading and both checks must be complete")
    writer = base.validated("shared", d.PARENT)
    variant = emit.validated("switch", patch)
    if variant["base"] != writer:
        raise ValueError("Different initial writer")
    code = (one, one_law, quotation, stream_visible_steps, stream_visible_reply, stream_written_page)
    return dict(
        protocol=PLAN,
        comparison=comparison,
        ceiling=limit,
        check=verification,
        weights=writer,
        fit=d.PARENT,
        update=patch,
        patch=variant["weights"],
        bank=BANK,
        source=emit.binding(),
        program=sha(__file__),
        implementation={m.__name__: sha(m.__file__) for m in code},
        precision=dict(network="float32", tf32=False, reduction="float64", numpy=np.__version__),
        options=OPTIONS,
    )


def public(name):
    if name not in ARMS:
        raise ValueError(name)
    return PUBLIC / (name + ".json")


def files(name):
    return (HOME / (name + ".jsonl.gz"), HOME / (name + ".f64"))


def request_ids(roster):
    return [r["uid"] for r in roster["transfer"] if r["uid"].split("/")[2] != "original"]


def pages(source, roster):
    queries = source.cases("transfer", old.sweep.TRANSFER)
    for q in old.sweep.verify("transfer", queries, roster):
        part = q.uid.split("/")[2]
        if part == "original":
            continue
        if part not in ("pictures", "exchange") or q.limit != 48:
            raise ValueError("Unexpected role task")
        yield q


def candidate(entry):
    if entry is None:
        return None
    image = entry.image
    return dict(
        shape=[image.width, image.height],
        pixels=b64encode(image.rgba).decode("ascii"),
        route=[entry.route.origin, entry.route.index],
        logp=entry.logp,
        routes=entry.routes,
    )


def block(d):
    # There is no rival in a completely exhausted one-picture support.
    return dict(
        **{k: candidate(getattr(d, k)) for k in (*METHODS, "leading")},
        inspected=d.inspected,
        tested_routes=d.tested_routes,
        outcomes=d.outcomes,
        aliases=d.aliases,
        cross_kind=d.cross_kind,
        unrestricted=d.unrestricted,
        singleton_rival=None if d.singleton_rival == -inf else d.singleton_rival,
        unrestricted_rival=None if d.unrestricted_rival == -inf else d.unrestricted_rival,
    )


def save(f, evidence):
    """Append binary64 in order DRAW, onset, short, HALT/FIND/BREAK. No rounding."""
    data = np.concatenate((evidence.draw, evidence.start, evidence.single, evidence.control)).astype(
        "<f8"
    )
    assert np.isfinite(data).all()
    start = f.tell()
    f.write(data.tobytes())
    return dict(
        offset=start,
        cells=len(evidence.start),
        drawings=len(evidence.draw),
        stops=[[[r.origin, r.index, v] for r, v in group] for group in evidence.stops],
    )


def emit_rows(s, bank, cache, source, roster, handle, counts):
    for j, q in enumerate(pages(source, roster), 1):
        if q.page is None:
            yield dict(id=q.uid, page=None)
            continue
        visible = q.page
        observation = cache.observe([visible], s.device)
        d, e = s.measured(
            visible, observation, audit=True, limit=OPTIONS["limit"], block=OPTIONS["block"]
        )
        assert len(e.draw) == bank
        counts["pages"] += 1
        counts["neural_calls"] += 1 + len(e.stops)
        counts["responses_checked"] += d.inspected
        counts["conditional_stops"] += d.tested_routes
        yield dict(id=q.uid, page=old.record.original(visible), decision=block(d), raw=save(handle, e))
        if j % 180 == 0:
            print("pictures", j, round(perf_counter() - counts["since"], 2), flush=True)


def collect(name, *pins):
    started = perf_counter()
    src.bounds(16, True)
    output = public(name)
    log, array = files(name)
    tmp = array.with_suffix(".f64.writing")
    if any(f.exists() for f in (SEAL, output, log, array, tmp)):
        raise FileExistsError(name)
    binding = bind(*pins)
    roster = base.roster(emit.TASK)
    order = request_ids(roster)
    assert len(order) == len(set(order)) == TOTAL
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        initial = old.energy(owner.gpus)
        pen, params = base.restore("shared", d.PARENT, owner.device)
        if name == "switch":
            quotation.restore(
                pen.writer.model, binding["weights"], fit.patch(name).read_bytes(), binding["patch"]
            )
            assert src.state(pen.writer.model) == d.read(fit.paper(name))["variant"]
        s = one.Single(pen.writer)
        n = len(s.bank.tiles)
        assert n == 37729
        assert {p.dtype for p in pen.writer.model.parameters()} == {torch.float32}
        bank = sha256(b"".join(s.bank.tiles)).hexdigest()
        cache = old.CameraCache(
            pen.writer.camera, capacity=old.OPTIONS["cache_bytes"], maximum=old.OPTIONS["max_items"]
        )
        source = old.plan.Sources()
        HOME.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        tally = dict(
            neural_calls=0, conditional_stops=0, pages=0, responses_checked=0, since=perf_counter()
        )
        with tmp.open("xb") as handle:
            digest = save_rows(log, emit_rows(s, n, cache, source, roster, handle, tally))
        os.replace(tmp, array)
        torch.cuda.synchronize()
        elapsed = perf_counter() - tally.pop("since")
        final = old.energy(owner.gpus)
        assert [r["id"] for r in load_rows(log, digest)] == order
        masses = sha(array)
        cost = old.resources(started)
        base.limits(cost)
        assert cost["wall_seconds"] < 3600
        write(
            output,
            dict(
                binding=binding,
                arm=name,
                parameters=params,
                ledger=digest,
                masses=masses,
                bank_bytes=bank,
                bytes=array.stat().st_size,
                rows=len(order),
                work=tally,
                inference_with_io=elapsed,
                start=initial,
                end=final,
                board_joules=emit.base.joules(initial, final),
                cost=cost,
            ),
        )
        print("terminal", sha(output), name, round(elapsed, 3), flush=True)


def closed(pins):
    if list(pins) != list(ARMS):
        raise ValueError("Both arms must close")
    records = {a: d.checked(public(a), pin) for a, pin in pins.items()}
    common = records["shared"]["binding"]
    assert common == bind(*(common[k] for k in ("comparison", "ceiling", "check", "update")))
    roster = base.roster(emit.TASK)
    order = request_ids(roster)
    assert len(set(order)) == len(order) == TOTAL
    indexed = {r["uid"]: r["input"] for r in roster["transfer"]}
    for a, row in records.items():
        assert row["arm"] == a and row["binding"] == common and row["rows"] == TOTAL
        assert row["bank_bytes"] == records["shared"]["bank_bytes"]
        base.limits(row["cost"])
        assert row["cost"]["wall_seconds"] < 3600
        log, binary = files(a)
        assert sha(binary) == row["masses"] and binary.stat().st_size == row["bytes"]
        offset = 0
        for uid, r in zip(order, load_rows(log, row["ledger"]), strict=True):
            assert r["id"] == uid and r["page"] == indexed[uid]
            if r["page"] is None:
                assert set(r) == {"id", "page"}
                continue
            stats = r["raw"]
            assert stats["drawings"] == 37729 and stats["offset"] == offset
            assert 1 <= stats["cells"] <= 4096 and 1 <= r["decision"]["inspected"] <= 64
            assert 1 <= len(stats["stops"]) <= 8 and len(stats["stops"][-1]) <= 16
            offset += 8 * (stats["drawings"] + stats["cells"] * 2 + 3)
        assert offset == row["bytes"]
    return common, records, roster


def seal(*pins):
    current = perf_counter()
    root = src.bounds(8, False)
    if SEAL.exists():
        raise FileExistsError(SEAL)
    signals = dict(zip(ARMS, pins, strict=True))
    common, _, _ = closed(signals)
    cost = src.receipt(root, current)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(SEAL, dict(binding=common, arms=signals, cost=cost))
    print("terminal", sha(SEAL))


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        collect(*sys.argv[1:])
