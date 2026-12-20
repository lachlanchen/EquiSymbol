"""Generate from sealed glyph packets. Keep all model inputs free of reference labels."""

from collections import Counter
import sys
from zipfile import ZipFile
import torch
import cv2
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_dialogue import device, responses
from equisymbol.visual_dialogue import flow, mixed, runtime, surface
from . import sources as s
from .sources import c, E, W, R

LIMIT = 48
CODE = [
    R / "collect.py",
    c.M / "surface.py",
    c.M / "runtime.py",
    c.M / "network.py",
    c.M / "flow.py",
    c.M / "layout.py",
    c.R / "device.py",
    c.R / "responses.py",
]


def reading_mode(condition):
    if condition not in s.METHODS:
        raise ValueError("No such experiment")
    return "auto" if condition in ("inline", "donor") else condition


def witness(target):
    """Hash only after generation. Includes actual patch tensor and spatial grid."""
    return dict(
        ids=c.digest(c.orjson.dumps(target.ids)),
        writing=c.digest(
            c.orjson.dumps([x for x in target.ids if x < mixed.prompt.PAD])
        ),
        planes=[
            dict(
                grid=p.grid,
                n=p.length,
                values=c.digest(p.values.detach().contiguous().numpy().tobytes()),
            )
            for p in target.planes
        ],
    )


def emit(owner, z, seen, item, data, condition):
    spec = item["donor" if condition == "donor" else "original"]
    now = device.tick()
    row = dict(id=item["id"], request=spec.get("sha"), condition=condition, limit=LIMIT)
    if data is None:
        return dict(**row, status="no_packet")
    first = []
    views = []

    def keep(target):
        views.append((target, device.tick()))

    def mark(i, _):
        if not i:
            first.append(device.tick())

    q = mixed.reading.restore({"glyphs.eqg": data})
    start = device.tick()
    with owner.stream() as dialog:
        try:
            result, receipt = mixed.write(
                dialog,
                q,
                mode=reading_mode(condition),
                limit=LIMIT,
                before_feedback=mark,
                observe_prompt=keep,
            )
        except ValueError as exc:
            if first or views:
                raise
            return dict(
                **row,
                status="unprojectable",
                detail=str(exc),
                wall_s=device.tick() - now,
            )
        end = device.tick()
    reply = responses.archive(z, seen, result.answer)
    assert len(first) == len(views) == 1
    target, ready = views[0]
    proof = witness(target)
    assert len(target.ids) == receipt["positions"]
    assert receipt["pictures"] == [v["n"] for v in proof["planes"]]
    return dict(
        **row,
        status="emitted",
        view=receipt,
        proof=proof,
        projection_s=ready - start,
        generation_s=end - ready,
        **reply,
        read_s=start - now,
        first_s=first[0] - now,
        model_s=end - start,
        wall_s=end - now,
    )


def pack(arm, condition):
    if arm not in s.READERS or condition not in s.METHODS:
        raise ValueError("Malformed release")
    return "replies/" + arm + "-" + condition


def report(rows):
    live = [r for r in rows if r["status"] == "emitted"]
    return dict(
        count=len(rows),
        status=Counter(r["status"] for r in rows),
        routes=Counter(r["view"]["route"] for r in live),
        fallback=sum(r["view"]["fallback"] is not None for r in live),
        positions=sum(r["view"]["positions"] for r in live),
        visual=sum(sum(r["view"]["pictures"]) for r in live),
        decisions=sum(len(r["record"]["feedback"]) for r in live),
        stops=Counter(r["record"]["stop"] for r in live),
    )


def collect(arm, condition, panel, model):
    clock = c.start()
    cv2.setNumThreads(1)
    section = pack(arm, condition)
    output = s.fresh(section)
    meta = s.verified("sources", panel)
    adapter = c.read(c.E / "predict.json", model)
    assert adapter["arm"] == "predict"
    bindings = {
        **meta["bindings"],
        str(E / "sources.json"): panel,
        str(c.E / "predict.json"): model,
        **c.pins(CODE),
    }
    root = W / section
    root.mkdir(exist_ok=False, parents=True)
    requests = s.inputs(panel, condition == "donor")
    seen = set()
    rows = []
    with job(0.78) as run:
        assert tuple(run.gpus) == (0,)
        before = energy(run.gpus)
        start = device.tick()
        owner = runtime.load(
            arm,
            device=run.device,
            expected=adapter["weights"] if arm == "predict" else None,
        )
        assert owner.about["base"] == adapter["gpu"]["base"]["sha256"]
        surface.partner()
        built = device.tick()
        fast = flow.Reader(owner)
        after = device.tick()
        with ZipFile(root / "pixels.zip", "x") as archive:
            for i, (item, packet) in enumerate(requests):
                row = emit(fast, archive, seen, item, packet, condition)
                rows.append(row)
                if (i + 1) % 32 == 0 or not i:
                    print(
                        arm,
                        condition,
                        i + 1,
                        round(device.tick() - after, 3),
                        row["status"],
                        flush=True,
                    )
        done = device.tick()
        shutdown = energy(run.gpus)
        gpu = dict(
            device=torch.cuda.get_device_name(),
            base=owner.about["base"],
            update=adapter["weights"] if arm == "predict" else None,
            peak=torch.cuda.max_memory_allocated(),
            load_s=built - start,
            replay_s=after - built,
            collect_s=done - after,
            initial=before,
            final=shutdown,
            joules=device.difference(before, shutdown),
        )
        if gpu["peak"] > 19 << 30:
            raise RuntimeError("Allocation over budget")
    summary = report(rows)
    assert summary["count"] == meta["total"]["enrolled"]
    files = {
        "pixels.zip": c.sha(root / "pixels.zip"),
        "answers.jsonl.gz": c.rows(root / "answers.jsonl.gz", rows),
    }
    c.verify(bindings)
    print(section, summary)
    print(
        c.save(
            output,
            dict(
                arm=arm,
                condition=condition,
                panel=panel,
                adapter=model,
                gpu=gpu,
                bindings=bindings,
                summary=summary,
                files=files,
                cost=c.cost(clock),
            ),
        )
    )


if __name__ == "__main__":
    collect(*sys.argv[1:])
