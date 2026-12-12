"""Isolate the learned correspondence in two closed streams of ordinary model replies."""

from __future__ import annotations
import sys
import time
import torch

from radial.stream_affinity import joined, second
from research import emit_stream_practice as first
from research.emit_stream_practice import model, resources, sha, read, write, save_rows

PUBLIC = first.OUTPUT / "affinity"
LOCAL = first.LOCAL / "affinity"
PLAN = PUBLIC / "plan.md"
CHECK = PUBLIC / "freeze.json"
SCORED = first.OUTPUT / "result.json"
FILES = {s: LOCAL / (s + ".jsonl.gz") for s in ("practice", "regression")}


def verify(pin, base):
    if (
        pin != "d57fdb27914fa2bbb063326d01950e794bb0054b5faff5cc6e54183ff9b724d3"
        or sha(PLAN) != pin
        or base != "7582a8b8441b0ac8069ecfe817e6f6c328ab29086767db7100eb120fbb95990c"
        or sha(SCORED) != base
    ):
        raise ValueError("Expected primary study and registration")
    h = read(first.FREEZE)
    if (
        sha(first.FREEZE) != read(SCORED)["freeze"]
        or sha(first.__file__) != h["source"]
        or model.sources() != h["bindings"]
    ):
        raise ValueError("Primary release changed")
    if any(sha(first.output(k)) != v for k, v in h["files"].items()):
        raise ValueError("Primary answers changed")
    pins = {
        **model.sources(),
        **{
            str(p): sha(p)
            for p in (
                PLAN,
                SCORED,
                first.FREEZE,
                first.FIT,
                "radial/stream_affinity.py",
                "radial/stream_mixed_writer.py",
                "research/emit_stream_affinity.py",
                "research/emit_stream_practice.py",
            )
        },
    }
    return h, pins


def cohorts(h):
    fit, q, ink, cases, old = first.verify(h["fit"], h["panel"], h["test"])
    letters = model.images(old)
    return fit, q, old, dict(practice=(ink, cases), regression=(letters, model.requests(old, letters)))


@torch.inference_mode()
def responses(sys_, adapter, items, a, b):
    records = model.prepare(items, "visual")
    check = model.FieldComparison(adapter)
    head = model.Decoder(sys_.net, check)
    wire = model.Feedback()
    rows = [None] * len(items)
    count = 0
    start = time.perf_counter()
    for ids in model.batches(records):
        subset = [records[k] for k in ids]
        prompt = joined(subset, head.device, a, b)
        answers = head.generate(prompt, model.LIMIT, field=True, wire=wire)
        for i, actions, delta in zip(ids, answers, check.pop(answers), strict=True):
            rows[i] = dict(id=i, actions=list(actions), stop=model.reference_stop(actions), basis=delta)
        count += 1
        if count % 20 == 0:
            print(count, round(time.perf_counter() - start, 2), flush=True)
    if wire.count != sum(len(x["actions"]) for x in rows):
        raise ValueError("feedback error")
    return rows, dict(
        wall=time.perf_counter() - start, requests=len(rows), actions=wire.count, batches=count
    )


def main(pin, base):
    if CHECK.exists() or LOCAL.exists():
        raise FileExistsError(CHECK)
    start = time.perf_counter()
    model.cv2.setNumThreads(1)
    h, code = verify(pin, base)
    fit, _, _, panels = cohorts(h)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with model.job(0.56) as owner:
        if owner.world != 1:
            raise ValueError("one GPU required")
        device = owner.device
        system = model.restore("chosen", h["language"], device)
        adapter = model.load_fit(
            "visual", h["adapter"], h["language"], first.STROKE, system.net.cfg, device
        )
        initial = first.encoder(fit, "original", device)
        metric = second(device)
        ref = first.encoder(fit, h["chosen"], device)
        if any(not torch.equal(w, ref.state_dict()[k]) for k, w in metric.state_dict().items()):
            raise ValueError("wrong trained optical state")
        stats = {}
        files = {}
        LOCAL.mkdir()
        for tag, (drawings, items) in panels.items():
            t = time.perf_counter()
            x = first.descriptor(initial, drawings)
            y = first.descriptor(metric, drawings)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t
            out, report = responses(system, adapter, items, x, y)
            stats[tag] = dict(**report, descriptors=seconds)
            files[tag] = save_rows(FILES[tag], out)
        cost = resources(start)
        if cost["swap"] or cost["allocated"] > 14 * 2**30 or cost["wall_seconds"] > 5400:
            raise MemoryError(cost)
        if verify(pin, base) != (h, code):
            raise ValueError("implementation changed")
        write(CHECK, dict(plan=pin, base=base, pins=code, stats=stats, cost=cost, files=files))
        print("frozen", sha(CHECK), stats, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
