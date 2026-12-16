"""Freeze both address updates on all original requests before scoring either."""

from __future__ import annotations

from collections import Counter
import sys
from time import perf_counter

import torch

from equisymbol.quotation import restore
from research.glyph_law import inputs as src, emit as original, fit as base
from research.glyph_law.emit import raw, suites, old, limits, roster
from research.glyph_law.quotation import data as d, fit, objective
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

TASK = "retention"
DEST = d.PUBLIC / TASK
JOINT = DEST / "freeze.json"


def binding():
    return dict(original=original.declarative(TASK), adaptation=d.PLAN, code=sha(__file__))


def validated(arm, pin):
    if arm not in d.ARMS or not pin:
        raise ValueError("Require the registered adapter and external signature")
    doc = d.checked(fit.paper(arm), pin)
    trial = fit.agree(doc["trial"])
    assert doc["parent"] == d.PARENT and doc["arm"] == arm
    assert doc["base"] == original.validated("shared", d.PARENT)
    assert doc["frozen"] == trial["frozen"] and doc["features"] == trial["features"]
    assert doc["weights"] == sha(fit.patch(arm)) and doc["plan"] == trial["plan"][arm]
    assert doc["curve"][-1]["until"] == doc["plan"]["updates"]
    assert sum(c["decisions"] for c in doc["curve"]) == doc["plan"]["questions"]
    return doc


def public(arm):
    return DEST / (arm + ".json")


def verify(arm, pin, registry, bindings):
    r = d.checked(public(arm), pin)
    assert r["arm"] == arm and r["binding"] == bindings
    assert r["variant"] == validated(arm, r["release"])["variant"]
    assert set(r["outputs"]) == set(registry) == set(suites(TASK))
    for name, result in r["outputs"].items():
        j = 0
        for j, (row, record) in enumerate(
            zip(load_rows(raw(TASK, arm, name), result["file"]), registry[name], strict=True), 1
        ):
            if row["uid"] != record["uid"]:
                raise ValueError("Unaligned source")
        assert j == result["n"]
    limits(r["cost"])
    return r


def combined(prior, signals):
    if tuple(signals) != d.ARMS:
        raise ValueError("Both terminal fits must be preserved")
    registry, prior_outputs = original.check(TASK, prior)
    bindings = binding()
    assert read(original.sealed(TASK))["binding"] == bindings["original"]
    assert prior_outputs["shared"]["release"] == d.PARENT
    reports = {a: verify(a, s, registry, bindings) for a, s in signals.items()}
    assert all(r["parameters"] == prior_outputs["shared"]["parameters"] for r in reports.values())
    return registry, {**prior_outputs, **reports}


def check(freeze):
    data = d.checked(JOINT, freeze)
    assert data["binding"] == binding()
    return combined(data["prior"], data["arms"])


def seal(prior, *signals):
    src.bounds(8, False)
    if JOINT.exists():
        raise FileExistsError(JOINT)
    signals = dict(zip(d.ARMS, signals, strict=True))
    combined(prior, signals)
    write(JOINT, dict(prior=prior, binding=binding(), arms=signals))
    print("terminal", sha(JOINT), TASK, flush=True)


def generation(arm, pin):
    started = perf_counter()
    src.bounds(16, True)
    if arm not in d.ARMS or JOINT.exists() or public(arm).exists():
        raise ValueError("Require an unexecuted registered address arm")
    if any(raw(TASK, arm, name).exists() for name in suites(TASK)):
        raise FileExistsError("Existing raw responses")
    expected = binding()
    fit_record = validated(arm, pin)
    reg = roster(TASK)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        first = old.energy(owner.gpus)
        model, counts = original.restore("shared", d.PARENT, owner.device)
        network = model.writer.model
        restore(network, fit_record["base"], fit.patch(arm).read_bytes(), fit_record["weights"])
        assert src.state(network) == fit_record["variant"]
        assert objective.frozen_state(model.writer) == fit_record["frozen"]
        source = old.plan.Sources()
        cache = old.CameraCache(
            model.writer.camera, capacity=old.OPTIONS["cache_bytes"], maximum=old.OPTIONS["max_items"]
        )
        torch.cuda.synchronize()
        init = perf_counter() - started
        print("restored", arm, round(init, 3), flush=True)
        outputs = {}
        for name in suites(TASK):
            note = {k: Counter() for k in ("initial", "visits", "follow")}
            cache.clear()
            rows = old.calls(name, model.writer, source, cache, reg, note)
            start = perf_counter()
            digest = save_rows(raw(TASK, arm, name), rows)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            outputs[name] = dict(
                file=digest,
                seconds=elapsed,
                n=len(reg[name]),
                events={k: dict(v) for k, v in note.items()},
            )
            print("closed", name, len(reg[name]), round(elapsed, 3), digest, flush=True)
        last = old.energy(owner.gpus)
        cost = old.resources(started)
        limits(cost)
        assert expected == binding() and fit_record == validated(arm, pin)
        assert src.state(network) == fit_record["variant"]
        f = public(arm)
        write(
            f,
            dict(
                arm=arm,
                release=pin,
                variant=fit_record["variant"],
                binding=expected,
                init=init,
                outputs=outputs,
                parameters=counts,
                cost=cost,
                start=first,
                end=last,
                board_joules=base.joules(first, last),
            ),
        )
        signature = sha(f)
        verify(arm, signature, reg, expected)
        print("terminal", signature, arm, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        generation(*sys.argv[1:])
