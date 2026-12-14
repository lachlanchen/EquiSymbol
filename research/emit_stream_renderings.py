"""Frozen requests, new causal images. Never reconstruct an answer from its address."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
import sys
import torch

from radial import stream_print_feedback as painter, stream_strip_order as axis
from research import emit_stream_written_answers as first
from research import stream_written_cases as plan
from research.stream_exam_kit import save_rows, load_rows
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.stream_legend import write, sha, read

BIND = first.BIND + (
    "research/emit_stream_renderings.py",
    "radial/stream_print_feedback.py",
    "radial/stream_strip_order.py",
    "radial/stream_scalar.py",
)
OPTIONS = first.OPTIONS
REFERENCE = "d375cfbe79af1487741b751b96b61147aadc6c806d31cf3042878e67905d270e"
DESIGNS = {
    "feedback": "fb7d25a2b671151fcc01c2aba8c126cfa57b8ed212f3722ee60d084b7c35b5f7",
    "direction": "728ba2cf38841a00855b1e49822029d332e87efc69031fcd13aa10b7a1d141cb",
}
SLOPE = {"first": -1, "uniform": 0, "last": 1}
STUDIES = {"feedback": painter.MODES, "direction": tuple(SLOPE)}
SIZES = {"exam": 6976, "search": 1024, "illustrated": 3072}


def policy(arm):
    for name, modes in STUDIES.items():
        if arm in modes:
            return name
    raise ValueError("Invalid rendering")


def tasks(arm):
    return ("exam", "search") if policy(arm) == "feedback" else ("illustrated",)


def folder(arm):
    return plan.PUBLIC.parent / policy(arm) / arm


def directory(arm):
    return plan.FOLDER.parent / policy(arm) / arm


def paths(arm, suite):
    if suite not in tasks(arm):
        raise ValueError("Unknown task")
    return folder(arm) / (suite + ".json"), directory(arm) / (suite + ".jsonl.gz")


def freeze(arm):
    return folder(arm) / "freeze.json"


def bindings(arm, parent, design, *, weights=True):
    key = policy(arm)
    if (
        not __debug__
        or parent != REFERENCE
        or design != DESIGNS[key]
        or sha(folder(arm).parent / "design.md") != design
    ):
        raise ValueError("Authenticate the parent study and rendering rule")
    prior, registry = first.live(parent, verify_weights=weights)
    for suite in tasks(arm):
        if len(registry[suite]) != SIZES[suite]:
            raise ValueError("Changed sample size")
    return dict(
        arm=arm,
        parent=parent,
        design=design,
        slope=SLOPE.get(arm),
        study=key,
        options=OPTIONS,
        model=prior["model"],
        fit=prior["fit"],
        interpreter=prior["interpreter"],
        census=prior["census"],
        atlas={str(k): v for k, v in painter.CARDS.items()} if key == "feedback" else None,
        software={k: sha(k) for k in BIND},
    ), registry


class DirectionalCache(first.CameraCache):
    def __init__(self, eye, slope, **kwargs):
        axis.check(slope)
        super().__init__(eye, **kwargs)
        self.slope = slope

    @torch.inference_mode()
    def write_batch(self, writer, pages, **options):
        if writer.camera is not self.eye:
            raise ValueError("Changed source eye")
        series = axis.decode(
            writer.model, *self.observe(pages, writer.device), slope=self.slope, **options
        )
        return [first.pen.Answer.render(p, r) for p, r in zip(pages, series, strict=True)]


def rendering(arm, writer):
    kwargs = dict(capacity=OPTIONS["cache_bytes"], maximum=OPTIONS["max_items"])
    if policy(arm) == "direction":
        return DirectionalCache(writer.camera, SLOPE[arm], **kwargs)
    reader = (
        first.pen.visual.Interpreter.load(writer.spec["replay"], device=writer.device).net
        if arm == "address"
        else None
    )
    painter.attach(writer, arm, reader)
    return first.CameraCache(writer.camera, **kwargs)


def checked(suite, spec, registry):
    path, raw = paths(spec["arm"], suite)
    seal = read(path)
    if (
        seal["suite"] != suite
        or seal["n"] != len(registry[suite])
        or seal["bind"] != spec
        or sha(raw) != seal["outputs"]
    ):
        raise ValueError("Invalid completed suite")
    return seal


def live(arm, pin, *, verify_weights=False):
    FREEZE = freeze(arm)
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Authenticate the complete visual output")
    manifest = read(FREEZE)
    spec = manifest["bind"]
    expected, registry = bindings(arm, spec["parent"], spec["design"], weights=verify_weights)
    if spec != expected:
        raise ValueError("Changed projection, writer, or observation set")
    if set(manifest["suites"]) != set(tasks(arm)):
        raise ValueError("Incomplete freeze")
    for name in tasks(arm):
        if sha(paths(arm, name)[0]) != manifest["suites"][name]:
            raise ValueError("Unsigned suite")
        checked(name, spec, registry)
    return spec, registry


def saved(arm, suite, registry):
    path, raw = paths(arm, suite)
    for result, target in zip(load_rows(raw, read(path)["outputs"]), registry[suite], strict=True):
        if result["uid"] != target["uid"] or (target["input"] is None) != (result["call"] is None):
            raise ValueError("Prediction missing")
        if result["call"] is not None and result["call"]["page"] != target["input"]:
            raise ValueError("Response on a foreign input")
        if (
            suite != "search"
            and result["visit"] is not None
            or ((result["visit"] or {}).get("status") == "found") != (result["continuation"] is not None)
        ):
            raise ValueError("Incomplete search")
        yield result


def main(arm, parent, design):
    FREEZE = freeze(arm)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    spec, registry = bindings(arm, parent, design)
    with job(0.69) as gpu:
        if gpu.world != 1:
            raise ValueError("Use one board")
        prior = energy(gpu.gpus)
        source = plan.Sources()
        writer = first.pen.Writer.load(spec["fit"], device=gpu.device)
        cache = rendering(arm, writer)
        ready = perf_counter() - start
        signatures = {}
        print("restored", spec["model"], round(ready, 3), flush=True)
        for suite in tasks(arm):
            path, raw = paths(arm, suite)
            if not path.exists():
                if raw.exists():
                    raise FileExistsError(raw)
                t = perf_counter()
                cache.clear()
                counts = {k: Counter() for k in ("initial", "visits", "follow")}
                before = cache.info()
                outputs = save_rows(raw, first.calls(suite, writer, source, cache, registry, counts))
                torch.cuda.synchronize()
                cost = resources(t)
                if cost["swap"] or cost["allocated"] > 18 * 2**30 or cost["cgroup_peak"] > 14 * 2**30:
                    raise RuntimeError(cost)
                write(
                    path,
                    dict(
                        suite=suite,
                        n=len(registry[suite]),
                        bind=spec,
                        cache_before=before,
                        cache_after=cache.info(),
                        outputs=outputs,
                        cost=cost,
                        events={k: dict(v) for k, v in counts.items()},
                    ),
                )
            checked(suite, spec, registry)
            signatures[suite] = sha(path)
        assert bindings(arm, parent, design)[0] == spec
        for suite in tasks(arm):
            assert sum(1 for _ in saved(arm, suite, registry)) == len(registry[suite])
        cost = resources(start)
        assert not cost["swap"] and cost["wall_seconds"] < 5400
        write(
            FREEZE,
            dict(
                bind=spec,
                suites=signatures,
                device=gpu.usage(),
                cost=cost,
                preparation=ready,
                board=[prior, energy(gpu.gpus)],
                precision=torch.get_float32_matmul_precision(),
            ),
        )
        print("Terminal predictions", sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
