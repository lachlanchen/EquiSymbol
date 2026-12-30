"""Compute fresh mode and utility on one shared dense band. No substitution."""

from dataclasses import asdict
import sys
import orjson
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipInfo, ZipFile
from collections import Counter

import torch
import numpy as np
from equisymbol import list_reader as app, list_choice as policy
from research.answer_sets import emit as original, pictures
from . import study as s
from .study import old, c

from .emit import LEDGER, PACKET, files as legacy, encode

RECOVERY = "db609eae803be13510343d064d66249f1e22a012475e96df0542130a9b0afe12"
REVIEW = "0917b544171fa64c1118dd2fa8e8df8b696b8f4bb9a5ed97f080e716723f660e"


def files():
    return [
        *legacy(),
        s.R / "paired.py",
        c.check(s.A / "recovery.md", RECOVERY),
        c.check(s.path("parity"), REVIEW),
    ]


def actions(record):
    """Retain all discrete payload and witness fields, including the selected lengths."""

    def strip(data):
        if isinstance(data, dict):
            return {
                k: strip(v) for k, v in data.items() if k not in {"rates", "timings"}
            }
        if isinstance(data, (list, tuple)):
            return [strip(v) for v in data]
        if isinstance(data, (float, np.floating)):
            return None
        return data

    return orjson.dumps(strip(record), option=orjson.OPT_SORT_KEYS)


def retained(archive, prior, computed, state):
    assert set(computed) == set(prior)
    assert actions(computed) == actions(prior), "Discrete mode or witness changed"
    wanted = archive.read(prior["rates"])
    assert c.digest(wanted) == prior["rates"]
    actual = original.table(state.proposal, state.mode)
    assert c.digest(actual) == computed["rates"] and len(actual) == len(wanted)
    return int(wanted != actual)


def visit(net, req, prev, archive, save):
    assert prev["source"] == (None if req is None else list(map(c.digest, req)))
    if req is None:
        assert prev["error"] == "unsupported" and prev["answer"] is None
        return dict(error=prev["error"], answer=None, elapsed=None)
    tic = perf_counter()
    state = net.ask(*req)
    eyes = perf_counter() - tic
    failure = None
    try:
        result = app.decode(state)
    except policy.BudgetExceeded as ex:
        failure = str(ex)
    estimates = perf_counter() - tic - eyes
    files = {}
    items = []
    if failure is None:
        for a, r in zip(result.answers, result.policy.ranking, strict=True):
            row, blobs = encode(a, r)
            files.update(blobs)
            items.append(dict(row, n=state.page))
        assert tuple((p.left, p.right) for p in result.select("mode")) == tuple(
            (x.left, x.right) for x in state.items
        )
    elapsed = perf_counter() - tic

    # Produce before comparison. Match every archived cut and both views of each item.
    store = {}

    def digest(blob):
        h = c.digest(blob)
        store[h] = blob
        return h

    mode = original.response(state, digest)
    before = prev["answer"]
    assert not prev["error"] and before
    drift = retained(archive, before, mode, state)
    for h, blob in store.items():
        if h != mode["rates"]:
            assert archive.read(h) == blob
    for name, blob in files.items():
        assert name == save(blob)
    address = save(state.proposal.astype("<f8", copy=False).tobytes())
    if failure is None:
        picked = sorted(
            items[: result.policy.sizes["mode"]], key=lambda x: (x["start"], x["stop"])
        )
        assert picked == mode["items"]
        answer = dict(policy=asdict(result.policy), items=items)
    else:
        answer = None
    return dict(
        answer=answer,
        n=state.page,
        prompt=state.prompt,
        cut=mode["cut"],
        error=failure,
        eyes=eyes,
        choice=estimates,
        elapsed=elapsed,
        rates=address,
        numeric=mode["mode"],
        changed=drift,
        mode_items=mode["items"],
    )


def reconcile(count, prior):
    """Permit absent zero bins only if accounted for by the complete partition."""
    assert count["records"] == prior["all"] == 4634
    assert count["rates"] == 96 * prior["sites"]
    assert count["answers"] == prior["answers"]
    assert count["budget"] + count["missing"] == prior.get("errors", 0)
    assert count["missing"] == prior.get("missing", 0)
    assert count["answers"] + count["budget"] + count["missing"] == 4634


def main(stock_pin):
    assert stock_pin == s.READ and __debug__
    t, b = s.begin("read", *files(), gpu=True)
    assert s.read("parity", REVIEW)["prior"] == stock_pin
    meter = s.energy.energy()
    prior = old.read("read-pooled", stock_pin)
    verify = old.read("seal", s.STOCK)
    assert verify["verified"] and verify["runs"]["pooled"] == stock_pin
    book, fits, camera = original.inputs(
        prior["pictures"], prior["first"], prior["pooled"]
    )
    data = list(old.rows(book, pictures.INDEX))
    assert book["questions"] == len(data) == 4634
    fit = fits["pooled"]
    name = "pooled.safetensors"
    tick = perf_counter()
    net = original.product.Reader.restore(
        old.file(fit, name),
        expected=fit["files"][name],
        joint=original.previous.RELEASE,
        camera=camera,
        device="cuda",
        graphs=True,
    )
    torch.cuda.synchronize()
    restore = perf_counter() - tick
    assert (
        dict(model=fit["files"][name], joint=original.previous.RELEASE, camera=camera)
        == prior["weights"]
    )
    logs = {}
    outputs = {}
    seen = set()

    def emit(f):
        with ZipFile(old.file(book, pictures.PAPER)) as z, ZipFile(
            old.file(prior, original.packet("pooled"))
        ) as retained, ZipFile(f, "w", allowZip64=True) as archive:

            def save(blob):
                h = c.digest(blob)
                if h not in seen:
                    archive.writestr(
                        ZipInfo(h), blob, compress_type=ZIP_DEFLATED, compresslevel=1
                    )
                    seen.add(h)
                    assert f.tell() < 14.5 * (1 << 30)
                return h

            def generate():
                counts = {k: Counter() for k in pictures.VIEWS}
                wall = {k: [] for k in counts}
                base = {k: [] for k in counts}
                choose = {k: [] for k in counts}
                for (item, passage, prompt), prev in zip(
                    pictures.pairs(data),
                    old.rows(prior, original.listing("pooled")),
                    strict=True,
                ):
                    k = item["mode"]
                    assert item == {j: prev[j] for j in item}
                    req = pictures.material(z, passage, prompt, k)
                    row = visit(net, req, prev, retained, save)
                    v = counts[k]
                    v["records"] += 1
                    if req is not None:
                        wall[k].append(row["elapsed"])
                        base[k].append(row["eyes"])
                        choose[k].append(row["choice"])
                        v["rates"] += row["n"] * 96
                    if row["error"]:
                        v["missing"] += int(req is None)
                        v["budget"] += int(req is not None)
                    else:
                        decision = row["answer"]["policy"]
                        v["answers"] += 1
                        v["classes"] += decision["types"]
                        for key, count in decision["sizes"].items():
                            v[key + "/returned"] += count
                            v[key + "/empty"] += int(count == 0)
                    if item["ordinal"] % 250 == 0:
                        print(
                            k,
                            item["ordinal"],
                            v["records"],
                            v["budget"],
                            round(f.tell() / 1e6),
                            flush=True,
                        )
                    yield dict(**item, **row, source=prev["source"])
                for k, h in counts.items():
                    reconcile(h, verify["counts"]["pooled"][k])
                    logs[k] = dict(
                        counts=dict(h),
                        elapsed=original.describe(wall[k]),
                        reader=original.describe(base[k]),
                        decision=original.describe(choose[k]),
                    )

            outputs[LEDGER] = c.rows(s.W / LEDGER, generate())

    outputs[PACKET] = c.install(s.W / PACKET, emit)
    sizes = {k: (s.W / k).stat().st_size for k in outputs}
    assert sum(sizes.values()) < 14.8 * (1 << 30)
    s.finish(
        "read",
        t,
        b,
        board=meter,
        weights=prior["weights"],
        restore=restore,
        logs=logs,
        files=outputs,
        bytes=sizes,
        packets=len(seen),
        prior=stock_pin,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
