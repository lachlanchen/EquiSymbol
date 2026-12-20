"""Record only decisions from the request photograph. No book is opened by the policy."""

from collections import Counter
import sys
import cv2
import torch

from equisymbol import ordered_history as original
from equisymbol.visual_dialogue import consult, runtime, chronology as e, surface
from research.consultation import read as text
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import fit
from .fit import device, c, d, p, m

DECISIONS = d.E / "routing.json"
LOG = d.W / "routing.jsonl.gz"
ORDERS = ("fresh", "reused")


def pins(pin, foundation):
    card, train = fit.release(pin)
    other, expected = text.dependencies(d.FACTS, foundation)
    bindings = {
        **card["bindings"],
        **other,
        **c.pins(
            [
                d.R / "capture.py",
                c.M / "chronology.py",
                c.M / "visual_order.py",
                c.M / "spot_ink.py",
                "equisymbol/ordered_history.py",
            ]
        ),
        str(fit.FIT): pin,
        str(e.PREFIX): c.read(e.INDEX, d.ORIGINAL)["weights"],
        **{
            str(fit.SAVE / (k + ".safetensors")): card["models"][k]["weights"]
            for k in p.ROUTES
        },
    }
    c.verify(bindings)
    return card, train, bindings, expected


def restore(card):
    return {
        name: m.Intent.restore(
            fit.SAVE / (name + ".safetensors"), card["models"][name]["weights"]
        )
        for name in p.ROUTES
    }


@torch.inference_mode()
def decide(reader, heads, baseline, im, *, heading):
    # No other question, script identity or action flag is used by a predictor.
    start = device.tick()
    view, z = e.prefix(reader.model, im)
    result = {k: head.decide(z).pop().record() for k, head in heads.items()}
    read = device.tick()
    valid = e.compact(im)
    if valid:
        old = baseline.interpret(im)
        result["convolution"] = dict(
            action="ordinary" if old.task == "other" else old.task,
            reverse=bool(old.reverse),
            probabilities=old.probabilities,
        )
    else:
        result["convolution"] = dict(
            action="ordinary", reverse=False, probabilities=None
        )
    convolved = device.tick()
    readings = {}
    if heading and valid:
        point, title = reader.eye.first(view)
        readings = dict(
            checked=e.key(title),
            local=e.key(old.point.title),
            audit=point.record(),
            heading=title.record(),
            earlier=old.record(),
        )
    after = device.tick()
    time = dict(
        read=read - start, convolution=convolved - read, heading=after - convolved
    )
    return dict(actions=result, compact=valid, titles=readings, timing=time)


def run(pin, foundation):
    start = c.start()
    if DECISIONS.exists() or LOG.exists():
        raise FileExistsError(DECISIONS)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    card, train, files, adapter = pins(pin, foundation)
    source = p.roster(train, "held")
    heads = restore(card)
    cpu = original.Reader.load(d.ORIGINAL)
    records = []
    with job(0.78) as run, p.archive(train) as z:
        if tuple(run.gpus) != (0,):
            raise ValueError("Expected the first single GPU")
        pre = energy(run.gpus)
        before = device.tick()
        model = runtime.load("predict", device=run.device, expected=adapter)
        if (
            model.about["base"] != card["base"]
            or model.about["revision"] != card["revision"]
        ):
            raise ValueError("Different model than for fitting")
        surface.partner()
        with consult.Books(model) as reader:
            identity = reader.about
            loaded = device.tick()
            for src in source:
                picture = p.picture(z, src)
                record = decide(
                    reader, heads, cpu, picture, heading=src["group"] in ORDERS
                )
                records.append(dict(i=src["i"], picture=src["picture"], **record))
                if len(records) % 128 == 0 or len(records) == 1:
                    print(
                        "question",
                        len(records),
                        round(device.tick() - loaded, 2),
                        flush=True,
                    )
        after = device.tick()
        post = energy(run.gpus)
        peak = torch.cuda.max_memory_allocated()
        if peak > 19 * device.GIB:
            raise MemoryError("Outside device ceiling")
        stats = dict(
            initial=pre,
            final=post,
            allocated_peak=peak,
            whole_board_j=device.difference(pre, post),
            load_s=loaded - before,
            run_s=after - loaded,
        )
    steps = {
        k: sum(item["timing"][k] for item in records) for k in records[0]["timing"]
    }
    big = Counter(
        r["group"] for r, s in zip(source, records, strict=True) if not s["compact"]
    )
    c.verify(files)
    doc = dict(
        fit=pin,
        foundation=foundation,
        bindings=files,
        writer=identity,
        baseline=cpu.details,
        steps=steps,
        questions=len(records),
        oversize=big,
        log=c.rows(LOG, records),
        gpu=stats,
        cost=c.cost(start),
    )
    print("routing", c.save(DECISIONS, doc), big, flush=True)


def verify(pin):
    info = c.read(DECISIONS, pin)
    card, t, files, _ = pins(info["fit"], info["foundation"])
    if files != info["bindings"]:
        raise ValueError("Routing dependency changed")
    source = p.roster(t, "held")
    rows = list(c.consume(LOG, info["log"]))
    if len(rows) != len(source) or len(rows) != info["questions"]:
        raise ValueError("Missing request")
    for s, r in zip(source, rows, strict=True):
        if (r["i"], r["picture"]) != (s["i"], s["picture"]) or set(r["actions"]) != {
            "convolution",
            *p.ROUTES,
        }:
            raise ValueError("Wrong question or missing arm")
        for k in p.ROUTES:
            result = r["actions"][k]
            act = m.Decision(tuple(result["probabilities"]))
            if result["action"] != act.action or result["reverse"] != act.reverse:
                raise ValueError("Missing operational decision")
    return info, card, t, source, rows


if __name__ == "__main__":
    run(*sys.argv[1:])
