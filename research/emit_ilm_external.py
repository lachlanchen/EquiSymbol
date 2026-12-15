"""Generate from prompts alone. Commit each answer in its native medium."""

from pathlib import Path
from time import perf_counter
import sys

import torch
from radial import stream_written_log as record
from radial.ilm import redraw, tokens
from research import reserve_ilm_external as registry, emit_stream_written_answers as original
from research import emit_stream_replies as older, grade_stream_replies as text
from research.stream_exam_kit import load_rows, save_rows, restore
from research.stream_exam_runtime import Evaluation
from research.stream_legend import read, write, sha

ARMS = ("raw", "address", "assistant")
OUT = registry.PUBLIC / "freeze.json"
WRITER = registry.PUBLIC.parent / "export.json"
PIN = "1e38b66a8865c6df9dbc3a20ea6f0859895764a2d207a8f9e5abc311dd83e3d3"


def binding(pin):
    if sha(WRITER) != PIN or sha(registry.MANIFEST) != pin or not __debug__:
        raise ValueError("Need independent roster and print export")
    chosen = read(older.DECISION)["selected"]
    assert chosen == "ordinary"
    return dict(
        selection=pin,
        decision=sha(older.DECISION),
        print_writer=PIN,
        model=redraw.WEIGHTS,
        projector=redraw.PAPER,
        code={
            str(p.relative_to(Path.cwd())): sha(p)
            for p in (
                Path(__file__).resolve(),
                Path(registry.__file__).resolve(),
                Path(redraw.__file__).resolve(),
                Path(record.__file__).resolve(),
                Path(original.__file__).resolve(),
                Path(older.__file__).resolve(),
                Path(text.__file__).resolve(),
            )
        },
        options=original.OPTIONS,
    )


def page(r):
    q = tokens.lexicon().alphabet.spelling.render(r["prompt"].encode()).strip_labels()
    p = redraw.native.Page.query(q)
    return original.plan.Question(r["id"], registry.CAP, p, len(p.positions))


def raw(name):
    return registry.LOCAL / (name + ".jsonl.gz")


def release(name):
    return registry.PUBLIC / (name + ".json")


def pictures(prompts, model):
    opts = original.OPTIONS
    cache = original.CameraCache(
        model.writer.camera, capacity=opts["cache_bytes"], maximum=opts["max_items"]
    )
    for i in range(0, len(prompts), opts["lookahead"]):
        questions = list(map(page, prompts[i : i + opts["lookahead"]]))
        answers = original.evaluate(questions, model.writer, cache)
        for q, a in zip(questions, answers, strict=True):
            item = record.write(q.page, a)
            assert record.read(q.page, item) == a
            yield dict(id=q.uid, reply=item)


def sentences(prompts, model):
    engine = Evaluation(model)
    replies = engine.free([r["tokens"] for r in prompts], registry.CAP)
    for p, a in zip(prompts, replies, strict=True):
        text.replay("ordinary", model.codec, p, a, registry.CAP)
        yield dict(id=p["id"], reply=a)


def verify(name, records, b):
    item = read(release(name))
    assert item["bindings"] == b and item["arm"] == name
    assert sha(raw(name)) == item["file"] and item["cost"]["allocated"] < 18 * 2**30
    assert (
        not item["cost"]["swap"]
        and item["cost"]["cgroup_peak"] < 12 * 2**30
        and item["cost"]["wall_seconds"] < 5400
    )
    assert [r["id"] for r in records] == [r["id"] for r in load_rows(raw(name), item["file"])]
    return sha(release(name))


def check(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Joint seal required")
    j = read(OUT)
    b = j["bindings"]
    assert binding(b["selection"]) == b
    prompts = registry.inputs(b["selection"])
    assert {name: verify(name, prompts, b) for name in ARMS} == j["receipts"]
    return b, prompts


def main(pin, name, *pins):
    started = perf_counter()
    b = binding(pin)
    data = registry.inputs(pin)
    if OUT.exists():
        raise FileExistsError(OUT)
    if name == "seal":
        received = {k: verify(k, data, b) for k in ARMS}
        assert tuple(received.values()) == tuple(pins)
        write(OUT, dict(bindings=b, receipts=received))
        print(sha(OUT))
        return
    if name not in ARMS or pins:
        raise ValueError("Use only registered requests")
    if release(name).exists() or raw(name).exists():
        raise FileExistsError(release(name))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with original.job(0.70) as gpu, torch.inference_mode():
        assert gpu.world == 1
        start = original.energy(gpu.gpus)
        if name == "assistant":
            model = restore("ordinary", b["decision"], gpu.device)
            desc = model.census()
            saved = read(older.path("ordinary", "translate")[2])["system"]
            assert desc == saved
            rows = sentences(data, model)
        else:
            model = redraw.FeedbackPen(device=gpu.device, mode=name)
            desc = dict(
                writer=sum(v.numel() for v in model.writer.model.parameters()),
                eye=sum(v.numel() for v in model.writer.camera.parameters()),
                reading=sum(v.numel() for v in model.readout.net.parameters()),
                addresses=len(model.labels),
            )
            rows = pictures(data, model)
        torch.cuda.synchronize()
        init = perf_counter() - started
        digest = save_rows(raw(name), rows)
        torch.cuda.synchronize()
        end = original.energy(gpu.gpus)
        cost = original.resources(started)
        assert binding(pin) == b
        write(
            release(name),
            dict(
                arm=name,
                bindings=b,
                file=digest,
                requests=len(data),
                system=desc,
                prepare=init,
                cost=cost,
                energy_mJ=[start, end],
            ),
        )
        print(verify(name, data, b), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
