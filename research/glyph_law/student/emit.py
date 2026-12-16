"""Collect both small writers on the original prompts and four on the additional sample."""

from collections import Counter
import sys
from time import perf_counter
import torch

from radial.ilm.small_pen import ARMS as VISUAL, SmallPen
from research.glyph_law import inputs as src, emit as parent, fit as base
from research.glyph_law.emit import raw, old, external, limits
from research.glyph_law.student import engine, fit, reserve
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

# The original private file layout keys raw and readback records by distinct
# arm names. The old readings and all other public releases remain immutable.
if set(VISUAL) & set(parent.COHORTS["translations"]) or VISUAL != engine.ARMS:
    raise ValueError("Ambiguous physical release names")


EXTRA = "additional"
COMPARISON = ("address", "shared", *VISUAL)


def names(task):
    return COMPARISON if task == EXTRA else VISUAL


def suites(task):
    return (EXTRA,) if task == EXTRA else parent.suites(task)


def roster(task):
    return {EXTRA: reserve.prompts(engine.PANEL)} if task == EXTRA else parent.roster(task)


def declarative(task):
    code = (
        "radial/ilm/small_pen.py",
        "research/glyph_law/student/fit.py",
        "research/glyph_law/student/emit.py",
    )
    return dict(
        base=parent.declarative("translations" if task == EXTRA else task),
        task=task,
        protocol=engine.PROTOCOL,
        extra_panel=engine.PANEL,
        extras={k: sha(k) for k in code},
    )


def public(task, arm):
    return engine.PUBLIC / task / (arm + ".json")


def sealed(task):
    return public(task, "freeze")


def validated(arm, pin):
    if arm in ("address", "shared"):
        return parent.validated(arm, pin)
    if not __debug__ or not pin or arm not in VISUAL:
        raise ValueError("Require a signed terminal student")
    root = engine.PUBLIC / arm
    doc = root / "fit.json"
    assert sha(doc) == pin
    r = read(doc)
    contract = fit.contract(arm, r["trial"])
    assert all(r[k] == v for k, v in contract.items())
    assert r["curve"] == sha(root / "curve.json")
    assert r["weights"] == sha(engine.LOCAL / arm / "writer.safetensors")
    assert r["schedule"] == read(engine.PROBE)["design"]
    assert r["updates"] == r["schedule"]["updates"]
    return r["weights"]


def restore(arm, pin, device):
    if arm in ("address", "shared"):
        return parent.restore(arm, pin, device)
    model = SmallPen(arm, pin, device=device)
    model.writer.spec = dict(replay=read(src.PUBLIC.parent / "fit.json")["replay"])
    counts = dict(
        writer=sum(p.numel() for p in model.writer.model.parameters()),
        camera=sum(p.numel() for p in model.writer.camera.parameters()),
        in_loop_projection=0,
        surfaces=model.writer.model.paint.total,
    )
    assert not {"readout", "exact"} & set(vars(model))
    return model, counts


def verify(task, arm, signal, registry, binding):
    document = public(task, arm)
    if not signal or sha(document) != signal:
        raise ValueError("Missing external arm signature")
    report = read(document)
    assert report["binding"] == binding and report["arm"] == arm and arm in names(task)
    assert report["model"] == validated(arm, report["release"])
    assert set(report["outputs"]) == set(suites(task)) == set(registry)
    for suite, r in report["outputs"].items():
        field = "id" if task != "retention" else "uid"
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


def combined(task, original, signals):
    if tuple(signals) != names(task):
        raise ValueError("All required arms must be present in roster order")
    binding = declarative(task)
    if task == EXTRA:
        if original != engine.PANEL:
            raise ValueError("Supply the independent base cohort signature")
        registry, reports = roster(task), {}
    else:
        registry, reports = parent.check(task, original)
        assert binding["base"] == read(parent.sealed(task))["binding"]
    additions = {k: verify(task, k, pin, registry, binding) for k, pin in signals.items()}
    counts = dict(writer=engine.small.PARAMETERS, camera=908352, in_loop_projection=0, surfaces=37729)
    assert all(additions[a]["parameters"] == counts for a in VISUAL)
    if task == EXTRA:
        assert additions["shared"]["release"] == engine.small.TEACHER
        assert additions["address"]["release"] == src.PARENT
    return registry, {**reports, **additions}


def check(task, freeze):
    if not freeze or not __debug__ or sha(sealed(task)) != freeze:
        raise ValueError("Need a joint external seal for the compression comparison")
    r = read(sealed(task))
    assert r["binding"] == declarative(task)
    return combined(task, r["prior"], r["arms"])


def join(task, prior, *signals):
    src.bounds(8, False)
    if sealed(task).exists():
        raise FileExistsError("Already closed")
    pins = dict(zip(names(task), signals, strict=True))
    combined(task, prior, pins)
    write(sealed(task), dict(prior=prior, binding=declarative(task), arms=pins))
    print("terminal", sha(sealed(task)), task, flush=True)


def generation(task, arm, pin):
    started = perf_counter()
    assert not sealed(task).exists() and arm in names(task) and not public(task, arm).exists()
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
            if task != "retention":
                work = external.pictures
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
                board_joules=base.joules(first, last),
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
