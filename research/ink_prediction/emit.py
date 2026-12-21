"""Write both presentations and the earlier panel without loading either answer file."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

from safetensors.torch import load_file
from equisymbol.visual_dialogue import ink_writer, network as n, surface
from research.reading_field import study as d
from research.visual_dialogue import common as c, responses, learn, prepare
from . import study as s, learner, fit, sources

SCENES = "textvqa"
RETENTION = "breadth"
STUDIES = (SCENES, RETENTION)
PART = 128
HORIZON = 32
ROOT = sources.edition.ROOT / "responses"
ITEMS = "decisions.jsonl.gz"
PACKETS = "packets.zip"


def plan(turns):
    todo = []
    for i, r in enumerate(turns):
        for key in s.MODES:
            size = len(r["variants"][key]["ids"])
            if not 1 <= size <= responses.MAX_POSITIONS:
                raise ValueError("Prompt length")
            todo.append(responses.Call(i, key, HORIZON, size))
    todo.sort(key=lambda x: x.n)
    current = []
    result = []
    for item in todo:
        if current and (
            len(current) == responses.SLOTS
            or (len(current) + 1) * item.n > responses.MAX_POSITIONS
        ):
            result.append(tuple(current))
            current = []
        current.append(item)
    if current:
        result.append(tuple(current))
    return result


def schedule(cache, study):
    if study == SCENES:
        groups = plan(cache.turns)
        assert sum(map(len, groups)) == s.N * 2
    elif study == RETENTION:
        groups = responses.plan(cache.turns)
        assert sum(map(len, groups)) == s.PREVIOUS
    else:
        raise ValueError("Unknown panel")
    return groups


def stages(pin, stack):
    return {
        SCENES: stack.enter_context(sources.Transfer(pin)),
        RETENTION: stack.enter_context(prepare.Planes("panel", s.REPLAY)),
    }


def address(t, call, index):
    shape = t["variants"][call.key]
    assert t["row"] == call.i and len(shape["ids"]) == call.n
    return dict(
        row=call.i,
        id=t["id"],
        task=t["task"],
        group=index,
        n=call.n,
        view=call.key,
        limit=call.limit,
        images=[v["rgb"] for v in shape["planes"]],
        input=c.digest(c.orjson.dumps(shape, option=c.orjson.OPT_SORT_KEYS)),
    )


def directory(arm, study, first):
    if arm not in s.ARMS or study not in STUDIES or first < 0 or first % PART:
        raise ValueError("Unsupported partition")
    return ROOT / arm / study / f"{first:05d}"


def activate(net, arm, seal):
    if arm == "original":
        if seal.get("weights") is not None:
            raise ValueError("Expected the original model")
        return None
    weights = load_file(c.check(fit.trained(arm), seal["weights"]))
    assert learn.digest(weights) == seal["terminal"] and seal["arm"] == arm
    delta = n.Update(net.model)
    delta.load_state_dict(weights, strict=True)
    return delta.requires_grad_(False).eval().to(net.device)


def write(folder, net, delta, cache, batch, at, stamp):
    start = d.NOW()
    seen = set()
    cases = []
    spans = []
    with ZipFile(folder / PACKETS, "x") as stream:
        for index, calls in enumerate(batch, at):
            tick = d.NOW()
            items = [cache.turns[r.i] for r in calls]
            requests = [
                cache.prompt(t["variants"][r.key])
                for r, t in zip(calls, items, strict=True)
            ]
            assert len({r.limit for r in calls}) == 1
            output = ink_writer.write(net, requests, delta, limit=calls[0].limit)
            elapsed = d.NOW() - tick
            spans.append(elapsed)
            for r, t, ans in zip(calls, items, output, strict=True):
                info = address(t, r, index)
                cases.append(info | responses.archive(stream, seen, ans))
    trace = c.rows(folder / ITEMS, cases)
    return dict(
        first=at,
        groups=len(batch),
        schedule=responses.order(batch),
        batch_s=spans,
        cases=len(cases),
        assets=len(seen),
        wall_s=d.NOW() - start,
        stamp=stamp,
        files={ITEMS: trace, PACKETS: c.sha(folder / PACKETS)},
    )


def validate(meta, batch, at, stamp):
    if not (
        meta["stamp"] == stamp
        and meta["schedule"] == responses.order(batch)
        and meta["first"] == at
        and meta["groups"] == len(batch) == len(meta["batch_s"])
        and meta["cases"] == sum(map(len, batch))
        and set(meta["files"]) == {ITEMS, PACKETS}
    ):
        raise ValueError("Incompatible shard")


def issue(net, delta, arm, study, cache, stamp):
    seq = schedule(cache, study)
    rows = []
    resumed = 0
    tick = d.NOW()
    total = 0
    for i in range(0, len(seq), PART):
        dest = directory(arm, study, i)
        dest.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        batch = seq[i : i + PART]
        if dest.is_dir():
            chunk = c.read(dest / "part.json")
            for name, pin in chunk["files"].items():
                c.check(dest / name, pin)
            resumed += 1
        else:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                folder = Path(tmp) / "batch"
                folder.mkdir(mode=0o700)
                chunk = write(folder, net, delta, cache, batch, i, stamp)
                c.save(folder / "part.json", chunk)
                folder.rename(dest)
        validate(chunk, batch, i, stamp)
        rows.append(chunk)
        total += chunk["cases"]
        print(
            "written",
            arm,
            study,
            total,
            "groups",
            i + len(batch),
            len(seq),
            "wall",
            round(d.NOW() - tick, 3),
            flush=True,
        )
    return dict(
        schedule=responses.order(seq),
        chunks=rows,
        reused=resumed,
        model_s=sum(sum(r["batch_s"]) for r in rows),
        groups=len(seq),
        cases=total,
    )


def main(arm, trial, answer, shuffle, ink):
    if arm not in s.ARMS:
        raise ValueError("Invalid model")
    name = "emit-" + arm
    start = s.begin(name, cuda=True)
    test = s.read("preflight", trial)
    method = test["bindings"] | c.pins([s.R / "emit.py", s.path("preflight")])
    info = {"original": {}}
    for k, pin in zip(s.TRAINED, (answer, shuffle, ink), strict=True):
        stage = "fit-" + k
        rec = s.read(stage, pin)
        assert (rec["arm"], rec["initial"], rec["order"]) == (
            k,
            test["initial"],
            test["order"],
        )
        assert rec["bindings"][str(s.path("preflight"))] == trial
        method[str(s.path(stage))] = pin
        info[k] = rec
    assert len({info[k]["prefix"] for k in s.TRAINED}) == 1
    assert len({info[k]["weights"] for k in s.TRAINED}) == 3
    stamp = c.digest(c.orjson.dumps([arm, method], option=c.orjson.OPT_SORT_KEYS))
    gpu = {}
    with ExitStack() as stack:
        data = stages(test["sources"], stack)
        with d.restore(s.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            learner.classifier(net)
            delta = activate(net, arm, info[arm])
            surface.partner()
            reports = {
                task: issue(net, delta, arm, task, data[task], stamp)
                for task in STUDIES
            }
    s.publish(
        name,
        start,
        method,
        reports=reports,
        arm=arm,
        stamp=stamp,
        gpu=gpu,
        sources=test["sources"],
        weight_sha256=info[arm].get("weights"),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
