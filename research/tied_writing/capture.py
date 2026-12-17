"""Close the three news writers and the original tasks before scoring."""

from collections import Counter
from time import perf_counter
from pathlib import Path
import sys

import torch
from research.context_writing import decision as earlier, replies as past, free
from research.glyph_law.student.emit import external, old, base, raw, src, limits
from research.glyph_law import emit as writer
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.folded_writing import decision as first
from equisymbol import tied_language as interface
from . import train, news
from .train import e

NEW = "tied"
NEWS = "wmt20"
REPEAT = "wmt19"
CROPS = "printed"
ARMS = ("shared", "folded", NEW)
PUBLIC = e.PUBLIC / "outputs"
FREEZE = PUBLIC / "freeze.json"
CODES = (
    __file__,
    interface.__file__,
    first.c.__file__,
    past.__file__,
    free.__file__,
    external.__file__,
    old.__file__,
    writer.__file__,
)


VIEWS = PUBLIC / "perception.json"
ASSET = e.LOCAL / "optics.safetensors"


def extract():
    if ASSET.exists() or VIEWS.exists():
        raise FileExistsError("Retain the original projection")
    from research.glyph_context import train as learned

    raw = interface.extract(learned.paths("shared")[1] / "weights.safetensors")
    from hashlib import sha256

    if sha256(raw).hexdigest() != interface.OPTICS:
        raise ValueError("Incompatible projection")
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_bytes(raw)
    write(
        VIEWS,
        dict(
            teacher=interface.PARENT,
            bytes=len(raw),
            asset=sha(ASSET),
            implementation=sha(interface.__file__),
        ),
    )
    print("terminal", sha(VIEWS), flush=True)


def bindings(fit, pin, view):
    result = train.validated(fit)
    trial = train.approved(result["trial"])
    previous = earlier.report(first.PUBLIC, pin, first.__file__)
    old_bind, prior = first.c.closed(previous["freeze"])
    assert old_bind["weights"] == prior["folded"]["model"]
    eye = read(VIEWS)
    assert sha(VIEWS) == view and eye["asset"] == sha(ASSET)
    assert eye["teacher"] == old_bind["reader"] == result["camera_parent"] == interface.PARENT
    assert eye["implementation"] == sha(interface.__file__)
    assert old_bind["camera"] == interface.LINE
    paper = trial["meta"]["panel"]
    assert news.verify(paper)["binding"]["previous"] == old_bind["news"]
    return dict(
        tied=fit,
        decision=pin,
        before=previous["freeze"],
        earlier=old_bind["earlier"],
        reader=old_bind["reader"],
        weights=result["weights"],
        trial=result["trial"],
        news=paper,
        free=old_bind["free"],
        tasks=old_bind["tasks"],
        camera=old_bind["camera"],
        view=view,
        optics=eye["asset"],
        scripts={str(Path(k).resolve().relative_to(Path.cwd())): sha(k) for k in CODES},
    )


def route(arm, b):
    if arm == NEW:
        return b["tied"], b["weights"]
    if arm not in ARMS:
        raise ValueError("Unknown comparison")
    return first.c.route(arm, read(first.c.FREEZE)["binding"])


def restore(arm, b, device):
    if arm != NEW:
        return first.c.restore(arm, read(first.c.FREEZE)["binding"], device)
    system = interface.TiedWriting.load(
        e.ROOT / "writer.safetensors",
        b["weights"],
        ASSET,
        b["optics"],
        free.original.fit.paths("joint")[1],
        device=device,
    )
    system.writer.writer.spec = dict(replay=read(src.PUBLIC.parent / "fit.json")["replay"])
    return system, system.inventory()


def tasks(arm):
    if arm not in ARMS:
        raise ValueError("Unsupported release")
    return (NEWS, REPEAT, past.FRESH, *past.OLDER, CROPS) if arm == NEW else (NEWS,)


def groups(task, b):
    if task == NEWS:
        return {task: news.inputs(b["news"])}
    return first.c.groups(task, read(first.c.FREEZE)["binding"])


def destination(arm):
    if arm not in ARMS:
        raise ValueError("Unknown release")
    return PUBLIC / (arm + ".json")


def record(task, arm, model, b):
    if task == CROPS:
        _, docs, images = free.original.enrollment(free.STUDY)
        timing = dict(image_seconds=0.0, batch_seconds=0.0, scans=0)
        rows = free.cases(model, docs, images, timing)
        mark = save_rows(raw(task, arm, task), free.produce(model.writer.writer, rows, timing))
        assert timing["scans"] == 1024
        return {task: dict(file=mark, n=free.COUNT, timing=timing)}
    ink = model if arm == "shared" else model.writer
    requests = groups(task, b)
    if task == past.KEEP:
        source = old.plan.Sources()
        cache = old.CameraCache(
            ink.writer.camera, capacity=old.OPTIONS["cache_bytes"], maximum=old.OPTIONS["max_items"]
        )
    outputs = {}
    for key, items in requests.items():
        note = {k: Counter() for k in ("initial", "visits", "follow")}
        if task == past.KEEP:
            cache.clear()
            runs = old.calls(key, ink.writer, source, cache, requests, note)
        else:
            runs = external.pictures(items, ink)
        stamp = save_rows(raw(task, arm, key), runs)
        outputs[key] = dict(file=stamp, n=len(items), events={k: dict(v) for k, v in note.items()})
    return outputs


def emit(arm, fit, pin, view):
    start = perf_counter()
    src.bounds(16, True)
    b = bindings(fit, pin, view)
    dest = destination(arm)
    if dest.exists() or FREEZE.exists():
        raise FileExistsError("Preserve first response")
    for t in tasks(arm):
        for k in [t] if t in (CROPS, NEWS, REPEAT) else past.suites(t):
            if raw(t, arm, k).exists():
                raise FileExistsError("Interrupted answer file needs review")
    release, model_sha = route(arm, b)
    free.original.numerical()
    with old.job(0.72) as owner, torch.inference_mode():
        assert owner.world == 1
        a = old.energy(owner.gpus)
        model, params = restore(arm, b, owner.device)
        torch.cuda.synchronize()
        ready = perf_counter() - start
        body = {}
        for t in tasks(arm):
            before = old.energy(owner.gpus)
            clock = perf_counter()
            outputs = record(t, arm, model, b)
            torch.cuda.synchronize()
            seconds = perf_counter() - clock
            after = old.energy(owner.gpus)
            body[t] = dict(
                outputs=outputs,
                seconds=seconds,
                energy=[before, after],
                joules=base.joules(before, after),
            )
            print("closed", arm, t, sum(v["n"] for v in outputs.values()), round(seconds, 2), flush=True)
            limits(old.resources(start))
        z = old.energy(owner.gpus)
        cost = old.resources(start)
        limits(cost)
        assert b == bindings(fit, pin, view)
        write(
            dest,
            dict(
                arm=arm,
                binding=b,
                model=model_sha,
                release=release,
                tasks=body,
                inventory=params,
                load=ready,
                energy=[a, z],
                joules=base.joules(a, z),
                cost=cost,
            ),
        )
        print("terminal", sha(dest), flush=True)


def authenticated(b, signatures):
    if tuple(signatures) != ARMS:
        raise ValueError("Three signed conditions required")
    results = {}
    for arm, pin in signatures.items():
        f = destination(arm)
        if not pin or not __debug__ or sha(f) != pin:
            raise ValueError("Missing signature for " + arm)
        card = read(f)
        assert card["binding"] == b and card["arm"] == arm
        assert (card["release"], card["model"]) == route(arm, b)
        assert tuple(card["tasks"]) == tasks(arm)
        if arm == NEW:
            assert card["inventory"]["total"] == interface.TOTAL and card["inventory"]["locked"]
            assert card["inventory"]["camera_file"] == b["camera"]
        limits(card["cost"])
        for task, item in card["tasks"].items():
            expected = [task] if task in (NEWS, CROPS, REPEAT) else past.suites(task)
            assert set(expected) == set(item["outputs"])
            for group, meta in item["outputs"].items():
                assert sha(raw(task, arm, group)) == meta["file"] and meta["n"] > 0
        results[arm] = card
    return results


def answers(card, task, k=None):
    k = k or task
    arm = card["arm"]
    return load_rows(raw(task, arm, k), card["tasks"][task]["outputs"][k]["file"])


def same(a, b):
    return {k: v for k, v in a.items() if k != "reply"} == {k: v for k, v in b.items() if k != "reply"}


def coverage(releases, b):
    previous = free.verify(read(free.FREEZE))
    total = 0
    for arm, card in releases.items():
        for task, entry in card["tasks"].items():
            if task == CROPS:
                pairs = zip(free.calls(previous), answers(card, task), strict=True)
                n = 0
                for n, (matches, current) in enumerate(pairs, 1):
                    assert same(matches["context"], current)
                assert n == free.COUNT == entry["outputs"][task]["n"]
                total += n
            else:
                key = "uid" if task == past.KEEP else "id"
                prompts = groups(task, b)
                assert set(prompts) == set(entry["outputs"])
                for name, group in prompts.items():
                    observed = answers(card, task, name)
                    ids = [p[key] for p in group]
                    assert ids == [r[key] for r in observed]
                    assert len(ids) == len(set(ids)) == entry["outputs"][name]["n"]
                    total += len(ids)
    return total


def seal(fit, pin, view, *signatures):
    t = perf_counter()
    root = src.bounds(8, False)
    if FREEZE.exists():
        raise FileExistsError("Earlier sealed outputs")
    b = bindings(fit, pin, view)
    s = dict(zip(ARMS, signatures, strict=True))
    releases = authenticated(b, s)
    count = coverage(releases, b)
    cost = src.receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(FREEZE, dict(binding=b, pins=s, count=count, cost=cost))
    print("terminal", sha(FREEZE), count, flush=True)


def closed(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Authenticate all emitted responses")
    doc = read(FREEZE)
    b = doc["binding"]
    assert b == bindings(b["tied"], b["decision"], b["view"])
    return b, authenticated(b, doc["pins"])


if __name__ == "__main__":
    task, *args = sys.argv[1:]
    if task == "perception":
        extract()
    elif task == "seal":
        seal(*args)
    else:
        emit(task, *args)
