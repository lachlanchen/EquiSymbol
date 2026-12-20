"""Require full-grid agreement first. Collect physical replies with zero label access."""

from collections import Counter
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from statistics import median
import sys
import cv2
import torch

from equisymbol.visual_dialogue import runtime, surface, flow, sampled_reading as scan
from research.visual_dialogue import device, responses
from research.mixed_reading import collect as earlier
from . import sources as s, fit
from .sources import E, R, W, c, reading, DECISIONS

CODE = (
    R / "collect.py",
    c.M / "sampled_reading.py",
    *fit.FILES,
    *earlier.CODE,
    s.previous.R / "collect.py",
)


def common(pin, reference):
    weights = c.read(c.E / "predict.json", reference)
    assert weights["arm"] == "predict"
    up = s.verified("fit", pin)
    files = {
        **up["bindings"],
        **c.pins(CODE),
        str(E / "fit.json"): pin,
        str(c.E / "predict.json"): reference,
    }
    c.verify(files)
    return up, files, weights


@contextmanager
def active(pin, weights, stats):
    cv2.setNumThreads(1)
    with device.job(0.78) as owner:
        assert tuple(owner.gpus) == (0,)
        first = device.energy(owner.gpus)
        before = device.tick()
        model = runtime.load(
            "predict", device=owner.device, expected=weights["weights"]
        )
        assert model.about["base"] == weights["gpu"]["base"]["sha256"]
        surface.partner()
        fast = flow.Reader(model)
        ready = device.tick()
        net, _ = fit.load(pin, owner.device)
        begin = device.tick()
        yield fast, net
        end = device.tick()
        last = device.energy(owner.gpus)
        stats.update(
            name=torch.cuda.get_device_name(),
            load_s=ready - before,
            predictor_s=begin - ready,
            wall_s=end - begin,
            peak=torch.cuda.max_memory_allocated(),
            initial=first,
            final=last,
            board_j=device.difference(first, last),
        )
        assert stats["peak"] <= 19 << 30


def direct(model, q):
    with model.stream() as line:
        result, view = scan.mixed.write(line, q, limit=DECISIONS)
    return result.answer, view


def equivalent(a, b):
    return (
        a.record() == b.record()
        and a.displayed.payload == b.displayed.payload
        and a.raw.strip_labels().fingerprint == b.raw.strip_labels().fingerprint
    )


def pilot(pin, reference):
    t = c.start()
    out = E / "trial.json"
    s.check_new(out)
    up, files, weights = common(pin, reference)
    gpu, groups = {}, {}
    with active(pin, weights, gpu) as (model, net):
        for name in s.BENCHMARKS:
            pairs = []
            for item, data in islice(s.packets(up["source"], name), 8):
                if data is None:
                    continue
                q = reading.restore({"glyphs.eqg": data})
                baseline, view = direct(model, q)
                full = scan.read(model, q, "full", net, limit=DECISIONS)
                expanded = scan.read(
                    model, q, "full", net, reconstruct=True, limit=DECISIONS
                )
                assert equivalent(baseline, expanded.output) and equivalent(
                    baseline, full.output
                )
                assert (
                    view == full.plan.receipt() == expanded.plan.receipt()
                    and full.receipt() == expanded.receipt()
                )
                shorter = []
                for mode in ("grid", "linear", "predict", "small"):
                    o = scan.read(model, q, mode, net, limit=DECISIONS)
                    record = o.receipt()
                    assert full.original == o.original
                    shorter.append(record["kept"])
                assert len(set(shorter[:-1])) == 1 and shorter[-1] <= shorter[0]
                pairs.append(
                    dict(
                        request=c.digest(data),
                        answer=c.digest(full.output.displayed.payload),
                        n=full.receipt()["kept"],
                        other=shorter,
                    )
                )
            assert len(pairs) >= 4
            groups[name] = pairs
            print(name, len(pairs), flush=True)
    c.verify(files)
    info = dict(
        bindings=files,
        fit=pin,
        source=up["source"],
        reference=reference,
        checks=groups,
        gpu=gpu,
        cost=c.cost(t),
    )
    print("full grid", c.save(out, info), flush=True)


def run_one(model, net, q, mode):
    return scan.read(model, q, mode, net, limit=DECISIONS)


def reply(model, net, sample, mode, z, known):
    item, data = sample
    request = item["donor" if mode == "displaced" else "original"]
    version = dict(id=item["id"], request=request.get("sha"), mode=mode)
    if data is None:
        return dict(**version, status="no_packet")
    start = device.tick()
    q = reading.restore({"glyphs.eqg": data})
    entered = device.tick()
    try:
        value = run_one(model, net, q, mode)
    except ValueError as err:
        # Only input representation failures can remain unanswered. Never
        # downgrade a model execution failure to a refusal.
        try:
            scan.prepare(model.proc, q, mode)
        except ValueError:
            return dict(
                **version,
                status="unprojectable",
                reason=str(err),
                wall_s=device.tick() - start,
            )
        raise
    end = device.tick()
    return dict(
        **version,
        status="emitted",
        read_s=entered - start,
        model_s=end - entered,
        wall_s=end - start,
        view=value.receipt(),
        proof=earlier.witness(value.plan.target),
        **responses.archive(z, known, value.output),
    )


def summary(results):
    rows = [r for r in results if r["status"] == "emitted"]
    if not rows:
        raise RuntimeError("No actual output")
    times = {}
    for key in ("read_s", "model_s", "wall_s"):
        values = [r[key] for r in rows]
        times[key] = dict(
            total=sum(values), median=median(values), mean=sum(values) / len(values)
        )
    return dict(
        count=len(results),
        status=Counter(r["status"] for r in results),
        times=times,
        stops=Counter(r["record"]["stop"] for r in rows),
        decisions=sum(len(r["record"]["feedback"]) for r in rows),
        kept=sum(r["view"]["kept"] for r in rows),
        visual=sum(sum(r["view"]["pictures"]) for r in rows),
        positions=sum(r["view"]["model_positions"] for r in rows),
        fallbacks=sum(r["view"]["fallback"] is not None for r in rows),
    )


def receipt(name, mode):
    if name not in s.BENCHMARKS or mode not in s.MODES:
        raise ValueError("Unregistered panel")
    return "replies/" + name + "-" + mode


def collect(name, mode, trial):
    t = c.start()
    stem = receipt(name, mode)
    out = E / (stem + ".json")
    root = W / stem
    s.check_new(root, out)
    manifest = s.verified("trial", trial)
    pin = manifest["fit"]
    up, files, weights = common(pin, manifest["reference"])
    files[str(E / "trial.json")] = trial
    assert manifest["source"] == up["source"] and all(
        len(v) >= 4 for v in manifest["checks"].values()
    )
    gpu, known, rows = {}, set(), []
    sample = s.packets(up["source"], name, mode == "displaced")
    with TemporaryDirectory(dir=root.parent) as folder:
        base = Path(folder) / "answers"
        base.mkdir()
        pictures = base / "pixels.zip"
        with active(pin, weights, gpu) as (model, net), ZipFile(pictures, "x") as z:
            start = device.tick()
            for item in sample:
                rows.append(reply(model, net, item, mode, z, known))
                if len(rows) % 128 == 0 or len(rows) == 1:
                    print(
                        name,
                        mode,
                        len(rows),
                        round(device.tick() - start, 3),
                        flush=True,
                    )
        assert len(rows) == s.BENCHMARKS[name]
        index = c.rows(base / "rows.jsonl.gz", rows)
        stats = summary(rows)
        ink = c.sha(pictures)
        c.verify(files)
        base.rename(root)
    result = dict(
        bindings=files,
        trial=trial,
        fit=pin,
        source=manifest["source"],
        reference=manifest["reference"],
        name=name,
        mode=mode,
        summary=stats,
        gpu=gpu,
        pixels=ink,
        ledger=index,
        cost=c.cost(t),
    )
    print("answers", c.save(out, result), stats, flush=True)


if __name__ == "__main__":
    (pilot if sys.argv[1] == "trial" else collect)(*sys.argv[2:])
