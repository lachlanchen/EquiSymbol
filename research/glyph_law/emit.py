"""Signed source-only output streams for free translation and retention."""

from __future__ import annotations

from collections import Counter
from time import perf_counter
import sys

import torch
from radial.ilm.surfaces import SurfacePen
from research import emit_ilm_external as external
from research import emit_stream_written_answers as old
from research.glyph_law import inputs as src, fit
from research.glyph_law.inputs import reserve
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write

SELECTION = "5b6727d4327461ccf24a0b97970cadafdd371bd4d916fbe6f157f82901defb69"
VISUAL = ("address", *src.ARMS)
COHORTS = {"translations": (*VISUAL, "assistant"), "retention": VISUAL}
PERIOD = 5400
SOFTWARE = (
    "research/glyph_law/emit.py",
    "research/glyph_law/fit.py",
    "radial/ilm/surfaces.py",
    "research/stream_legend.py",
    "radial/stream_written_log.py",
    "radial/stream_illustrated_writer.py",
    "radial/stream_written_cache.py",
    "radial/stream_print_feedback.py",
    "radial/ilm/tokens.py",
    "radial/ilm/language.py",
    "research/stream_exam_kit.py",
    "research/stream_exam_runtime.py",
    "research/glyph_law/reserve.py",
    "research/score_ilm_external.py",
    "research/grade_stream_replies.py",
    "research/read_stream_renderings.py",
    "research/read_stream_written_answers.py",
    "research/score_stream_written_answers.py",
)


def suites(task):
    if task not in COHORTS:
        raise ValueError("Unknown suite")
    return ("translations",) if task == "translations" else old.plan.SUITES


def roster(task):
    if task == "translations":
        return {task: reserve.prompts(src.PANEL)}
    groups = old.sweep.load(SELECTION)
    assert sum(len(v) for v in groups.values()) == 15280
    return groups


def declarative(task):
    assert (
        __debug__
        and sha(src.PUBLIC / "evaluation.md") == fit.EVAL
        and sha(src.PUBLIC.parent / "fit.json") == src.PARENT
    )
    code = {p: sha(p) for p in SOFTWARE + old.plan.CODE + old.BIND}
    return dict(
        task=task,
        source=src.PANEL if task == "translations" else SELECTION,
        evaluation=fit.EVAL,
        inputs=fit.train.SOURCE,
        code=code,
        controls=external.binding(reserve.PRIOR),
        torch=str(torch.__version__),
        assets={} if task == "translations" else old.plan.bindings(old.sweep.TRANSFER),
    )


def validated(arm, pin):
    if arm == "assistant":
        assert pin == sha(external.older.DECISION)
        return pin
    if arm == "address":
        assert pin == src.PARENT and sha(src.INITIAL) == src.redraw.WEIGHTS
        return src.redraw.WEIGHTS
    if arm not in src.ARMS:
        raise ValueError(arm)
    path = src.PUBLIC / arm / "fit.json"
    assert pin == sha(path)
    card = read(path)
    assert all(card[k] == v for k, v in fit.contract(arm).items())
    assert card["weights"] == sha(src.LOCAL / arm / "writer.safetensors")
    assert card["curve"] == sha(path.parent / "curve.json")
    return card["weights"]


def restore(arm, pin, device):
    if arm == "assistant":
        model = external.restore("ordinary", pin, device)
        count = model.census()
        assert count == read(external.older.path("ordinary", "translate")[2])["system"]
        return model, count
    if arm == "address":
        model = src.redraw.FeedbackPen(device=device, mode="address")
    else:
        model = SurfacePen(arm, pin, device=device)
    model.writer.spec = dict(replay=read(src.PUBLIC.parent / "fit.json")["replay"])
    counts = dict(
        writer=sum(p.numel() for p in model.writer.model.parameters()),
        camera=sum(p.numel() for p in model.writer.camera.parameters()),
    )
    if arm in ("address", "repeat"):
        counts.update(
            in_loop_projection=sum(p.numel() for p in model.readout.net.parameters()),
            surfaces=len(model.ink),
        )
    else:
        counts.update(in_loop_projection=0, surfaces=model.writer.model.paint.total)
        assert len({"readout", "exact"} & set(vars(model))) == 0
    return model, counts


def public(task, arm):
    return src.PUBLIC / task / (arm + ".json")


def raw(task, arm, suite):
    return src.LOCAL / "generation" / task / arm / (suite + ".jsonl.gz")


def verify(task, arm, signal, registry, binding):
    document = public(task, arm)
    if not signal or sha(document) != signal:
        raise ValueError("Missing external arm signature")
    report = read(document)
    assert report["binding"] == binding and report["arm"] == arm and arm in COHORTS[task]
    assert report["model"] == validated(arm, report["release"])
    assert set(report["outputs"]) == set(suites(task)) == set(registry)
    for suite, r in report["outputs"].items():
        field = "id" if task == "translations" else "uid"
        count = 0
        for result, case in zip(
            load_rows(raw(task, arm, suite), r["file"]), registry[suite], strict=True
        ):
            if result[field] != case[field]:
                raise ValueError("Mismatched request address")
            count += 1
        assert count == r["n"]
    limits(report["cost"])
    return report


def sealed(task):
    return src.PUBLIC / task / "freeze.json"


def check(task, freeze):
    if not freeze or not __debug__ or sha(sealed(task)) != freeze:
        raise ValueError("Joint external signature required")
    j = read(sealed(task))
    b = declarative(task)
    reg = roster(task)
    assert j["binding"] == b and tuple(j["arms"]) == COHORTS[task]
    return reg, {a: verify(task, a, j["arms"][a], reg, b) for a in COHORTS[task]}


def join(task, *signals):
    if sealed(task).exists():
        raise FileExistsError("Already closed")
    src.bounds(8, False)
    reg = roster(task)
    b = declarative(task)
    receipts = dict(zip(COHORTS[task], signals, strict=True))
    for a, d in receipts.items():
        verify(task, a, d, reg, b)
    write(sealed(task), dict(binding=b, arms=receipts))
    print("terminal", sha(sealed(task)), task, flush=True)


def limits(r):
    assert not r["swap"] and r["allocated"] <= 19 * src.FACTOR and r["cgroup_peak"] <= 16 * src.FACTOR
    assert r["wall_seconds"] < PERIOD


def generation(task, arm, pin):
    started = perf_counter()
    assert not sealed(task).exists() and arm in COHORTS[task] and not public(task, arm).exists()
    src.bounds(16, True)
    for name in suites(task):
        if raw(task, arm, name).exists():
            raise FileExistsError(name)
    binding = declarative(task)
    weights = validated(arm, pin)
    reg = roster(task)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        first = old.energy(owner.gpus)
        model, params = restore(arm, pin, owner.device)
        if task == "retention":
            source = old.plan.Sources()
            cache = old.CameraCache(
                model.writer.camera,
                capacity=old.OPTIONS["cache_bytes"],
                maximum=old.OPTIONS["max_items"],
            )
        torch.cuda.synchronize()
        init = perf_counter() - started
        print("restored", task, arm, round(init, 3), flush=True)
        outputs = {}
        for name in suites(task):
            note = {k: Counter() for k in ("initial", "visits", "follow")}
            if task == "translations":
                work = external.sentences if arm == "assistant" else external.pictures
                rows = work(reg[task], model)
            else:
                cache.clear()
                rows = old.calls(name, model.writer, source, cache, reg, note)
            start = perf_counter()
            digest = save_rows(raw(task, arm, name), rows)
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
        usage = old.resources(started)
        limits(usage)
        assert binding == declarative(task) and weights == validated(arm, pin)
        dest = public(task, arm)
        write(
            dest,
            dict(
                arm=arm,
                release=pin,
                model=weights,
                binding=binding,
                init=init,
                outputs=outputs,
                parameters=params,
                cost=usage,
                start=first,
                end=last,
                board_joules=fit.joules(first, last),
            ),
        )
        signature = sha(dest)
        verify(task, arm, signature, reg, binding)
        print("terminal", signature, task, arm, flush=True)


if __name__ == "__main__":
    task, arm, *pins = sys.argv[1:]
    if arm == "seal":
        join(task, *pins)
    else:
        generation(task, arm, *pins)
