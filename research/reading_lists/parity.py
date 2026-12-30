"""Localize a saved rate discrepancy before comparing alternative list decisions."""

import sys
from collections import Counter
from itertools import islice
from time import perf_counter
from zipfile import ZipFile

import orjson
import torch
import numpy as np
from .emit import original, old, c, s, app, pictures, files

PRIOR_FAILURE = "c398b13046350bb09c899db8b240ebd3921b4e06c6790091ae8547dcb9608ea9"


def differences(record, prev):
    return [
        k
        for k in record
        if k != "timings"
        and orjson.dumps(record[k], option=orjson.OPT_SORT_KEYS)
        != orjson.dumps(prev[k], option=orjson.OPT_SORT_KEYS)
    ]


def run(stock_pin):
    assert stock_pin == s.READ
    t, binding = s.begin("parity", *files(), s.R / "parity.py", gpu=True)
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
    changes = Counter()

    def actions(row):
        def remove_numbers(x):
            if isinstance(x, dict):
                return {
                    k: remove_numbers(v)
                    for k, v in x.items()
                    if k not in ("rates", "timings")
                }
            if isinstance(x, (list, tuple)):
                return [remove_numbers(v) for v in x]
            if isinstance(x, (float, np.floating)):
                return "<number>"
            return x

        return orjson.dumps(remove_numbers(row), option=orjson.OPT_SORT_KEYS)

    first = None
    touched = rows = 0
    maximum = relative = 0.0
    with ZipFile(old.file(book, pictures.PAPER)) as z, ZipFile(
        old.file(prior, original.packet("pooled"))
    ) as stored:
        for i, ((item, passage, prompt), prev) in enumerate(
            islice(
                zip(
                    pictures.pairs(data),
                    old.rows(prior, original.listing("pooled")),
                    strict=True,
                ),
                250,
            )
        ):
            assert item == {k: prev[k] for k in item}
            req = pictures.material(z, passage, prompt, item["mode"])
            if req is None:
                assert prev["error"] == "unsupported"
                continue
            rows += 1
            state = net.ask(*req)
            before = original.response(state, c.digest)
            old_hash = c.digest(state.proposal.tobytes())
            pick = app.decode(state)
            for answer in pick.answers:
                answer.packets()
            after = original.response(state, c.digest)
            if c.digest(state.proposal.tobytes()) != old_hash or differences(
                before, after
            ):
                changes["mutation"] += 1
            wanted = prev["answer"]
            changed = differences(before, wanted)
            if actions(before) != actions(wanted):
                changes["actions"] += 1
            if i < 16:
                duplicate = net.ask(*req)
                aux = original.response(duplicate, c.digest)
                if differences(before, aux):
                    changes["second"] += 1
                if actions(before) != actions(aux):
                    changes["other_actions"] += 1
                if c.digest(duplicate.proposal.tobytes()) != old_hash:
                    changes["dense"] += 1
            changes.update(changed)
            actual = original.table(state.proposal, state.mode)
            assert before["rates"] == c.digest(actual)
            goal = stored.read(wanted["rates"])
            assert c.digest(goal) == wanted["rates"]
            if not changed:
                assert actual == goal
                continue
            detail = dict(
                i=i,
                fields=changed,
                recomputed=before["rates"],
                original=wanted["rates"],
                bytes=[len(actual), len(goal)],
            )
            if len(actual) == len(goal):
                a, b = [np.frombuffer(t, "<f8") for t in [actual, goal]]
                assert np.isfinite(a).all() and np.isfinite(b).all()
                diff = np.abs(a - b)
                scale = np.maximum(np.maximum(abs(a), abs(b)), 1.0e-300)
                delta = float(diff.max())
                rel = float(np.max(diff / scale))
                touched += int((diff != 0).sum())
                maximum = max(maximum, delta)
                relative = max(relative, rel)
                detail.update(
                    count=int((diff != 0).sum()), max_delta=delta, relative=rel
                )
            if first is None:
                first = detail
                print("first", first, flush=True)
    print(rows, dict(changes), touched, maximum, relative, flush=True)
    s.finish(
        "parity",
        t,
        binding,
        board=meter,
        prior=stock_pin,
        restore=restore,
        first=first,
        changed=dict(changes),
        records=rows,
        differences=touched,
        max_delta=maximum,
        relative=relative,
        initial_log=PRIOR_FAILURE,
    )


if __name__ == "__main__":
    run(sys.argv[1])
