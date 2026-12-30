"""Replay the selected mixed-script camera on CPU with both original questions."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile
import torch

from equisymbol import paired_page as app
from research.stream_camera.delivery import same
from . import study as s, emit as e
from .study import c

SERVING = "04da75987a205d76022e73f4ea4dddba5489c0163bb8799df8bdd5e226ff17d1"


def verified(pin):
    chk = s.read("check", pin)
    assert chk["verified"] is True
    report = s.read("result", chk["result"])
    chosen = chk["accept"]["selected"]
    assert chosen == report["decision"]["selected"]
    seal = s.read("seal", report["seal"])
    assert seal["verified"] and seal["counts"]["sessions"] == 256 * 13
    record = s.read("read", seal["read"])
    assert (
        app.paper_reader.ROOT == record["model"]
        and app.WEIGHTS.resolve() == s.W.resolve()
    )
    return chosen, record


def spec(name, record):
    doc = s.read("restore", record["training"])
    fit = s.read(name, doc["training"][name])
    assert fit["arm"] == name
    return dict(arm=name, network=fit["files"][name + ".safetensors"], grid=fit["grid"])


def compare(actual, historical, local, saved):
    # The sealed JSON uses arrays for both tuple and list coordinates.
    actual = c.orjson.loads(c.orjson.dumps(actual))
    fields = same(actual, historical)
    if actual["stop"] != historical["stop"]:
        return ["stop"], ["stop"], None
    if actual["stop"] != "complete":
        changes = [] if actual["message"] == historical["message"] else ["reason"]
        return changes, changes, None
    for label in ("answer", "original", "question", "page"):
        if actual[label]["sha"] == historical[label]["sha"]:
            key = actual[label]["sha"]
            assert local[key] == saved.read(key)
    for label in ("answer", "original"):
        if actual[label]["image"] == historical[label]["image"]:
            key = actual[label]["image"]
            assert local[key] == saved.read(key)
    if actual["cuts"] and actual["cuts"] == historical["cuts"]:
        key = actual["cuts"]
        assert local[key] == saved.read(key)
    returned = sorted(
        set(fields)
        & {
            "answer",
            "original",
            "boxes",
            "start",
            "end",
            "word",
            "previous",
            "turn",
            "question",
        }
    )
    return returned, fields, abs(actual["probability"] - historical["probability"])


def main(pin):
    chosen, record = verified(pin)
    t, b = s.begin(
        "delivery",
        *e.bindings(record["training"], record["roster"]),
        s.R / "delivery.py",
        c.check(s.A / "serving.md", SERVING),
        c.check(s.path("check"), pin),
        s.path("read"),
        s.path("result"),
        s.path("seal"),
        "research/stream_camera/delivery.py",
        "equisymbol/paired_page.py",
    )
    if not chosen:
        s.finish(
            "delivery", t, b, check=pin, optics=None, interchangeable=False, sessions=0
        )
        return
    assert chosen in s.ARMS
    weights = spec(chosen, record)
    torch.set_num_threads(1)
    t0 = perf_counter()
    engine = app.stream_camera.Reader.load(sensor=app.camera(weights))
    loaded = perf_counter() - t0
    changes = Counter()
    wall = []
    ledger = []
    seen = []
    cnt = Counter()

    def inputs():
        for triple, body in e.requests(e.records(record["roster"])):
            tag, displaced, idx = triple
            if not displaced and tag == chosen:
                yield body

    def previous():
        for row in s.rows(record, e.LOG):
            if row["method"] == chosen and not row["displaced"]:
                yield row

    with ZipFile(s.file(record, e.ZIP)) as z:
        for request, prior in zip(inputs(), previous(), strict=True):
            local = {}

            def save(raw, compact=False):
                key = c.digest(raw)
                local[key] = raw
                return key

            actual = e.source.run_case(engine, *request, save, lambda: None)
            assert all(
                actual[k] == prior[k]
                for k in ("id", "position", "view", "arm", "source", "questions")
            )
            key = request[0]["key"]
            summary = dict(
                ordinal=prior["position"],
                view=prior["view"],
                key=key,
                source=prior["source"],
                open_seconds=actual["open_seconds"],
                seconds=actual["seconds"],
                turns=[],
            )
            for trial, target in zip(actual["events"], prior["events"], strict=True):
                answer, diffs, err = compare(trial, target, local, z)
                changes.update(diffs)
                status = trial["stop"]
                cnt[status] += 1
                cnt["returned"] += not answer
                cnt["full"] += not diffs
                if err is not None:
                    seen.append(err)
                summary["turns"].append(
                    dict(
                        answer=answer,
                        differences=diffs,
                        drift=err,
                        stop=status,
                        question_s=trial["seconds"],
                        complete=[
                            trial[k]["sha"] for k in ("original", "answer", "page")
                        ]
                        if status == "complete"
                        else None,
                    )
                )
            assert len(summary["turns"]) == 2
            ledger.append(summary)
            wall.append(actual["seconds"])
            if len(ledger) % 64 == 0:
                print(len(ledger), dict(cnt), flush=True)
    assert (
        len(ledger) == 512 and len({(r["ordinal"], r["view"]) for r in ledger}) == 512
    )
    assert cnt["complete"] + cnt["unavailable"] == 1024
    files = {"cpu.jsonl.gz": c.rows(s.W / "cpu.jsonl.gz", ledger)}
    assert sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file()) < 13 << 30
    s.finish(
        "delivery",
        t,
        b,
        check=pin,
        base=record["model"],
        optics=weights,
        files=files,
        sessions=len(ledger),
        counts=cnt,
        same=cnt["returned"],
        interchangeable=cnt["returned"] == 1024,
        same_inputs=cnt["full"] == 1024,
        full_differences=dict(changes),
        max_probability_difference=max(seen, default=None),
        restore=loaded,
        seconds=sum(wall),
    )


if __name__ == "__main__":
    main(sys.argv[1])
