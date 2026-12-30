"""Check the actual reader on every intact and displaced two-turn application."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile
import torch
from equisymbol import handwriting_page as app
from research.paired_type.delivery import compare

from . import study as s, emit as e
from .study import c

SERVING = "a2343b1e9002e71aa7a0345dbd16d4361cb18612742a30cb7bcaf27c1b50d98c"


def main(pin):
    assert pin == app.CHECK
    chk = s.read("check", pin)
    report = s.read("result", chk["result"])
    assert chk["verified"] and chk["decision"] == report["decision"]
    chosen = chk["decision"]["candidate"]
    assert chosen == "hands" and chk["decision"]["eligible"][chosen]
    seal = s.read("seal", report["seal"])
    assert seal["verified"] and seal["counts"]["sessions"] == e.TOTAL
    record = s.read("read", seal["read"])
    assert (
        app.paper_reader.ROOT == record["model"]
        and app.WEIGHTS.resolve() == s.W.resolve()
    )
    src = s.read("restore", record["training"])
    fit = s.read(chosen, src["training"][chosen])
    assert fit["arm"] == chosen and fit["steps"] == 32768
    weights = dict(
        arm=chosen, network=fit["files"][chosen + ".safetensors"], grid=fit["grid"]
    )
    t, b = s.begin(
        "delivery",
        *e.bindings(record["training"], record["sheets"]),
        s.R / "delivery.py",
        c.check(s.A / "application.md", SERVING),
        c.check(s.path("check"), pin),
        *[s.path(x) for x in ("read", "result", "seal", chosen)],
        "research/stream_camera/delivery.py",
        "research/paired_type/delivery.py",
        "equisymbol/handwriting_page.py",
    )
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
        docs = e.e.records(s.ROSTER)
        table = e.sheets.read(s.read("sheets", record["sheets"]), docs)
        for triple, body in e.schedule(docs, table):
            if triple[0] == chosen:
                yield triple, body

    def previous():
        for row in s.rows(record, e.LOG):
            if row["method"] == chosen:
                yield row

    with ZipFile(s.file(record, e.ZIP)) as z:
        for (triple, request), prior in zip(inputs(), previous(), strict=True):
            assert triple == (prior["method"], prior["displaced"], prior["read"])
            local = {}

            def save(raw, compact=False):
                key = c.digest(raw)
                local[key] = raw
                return key

            actual = e.e.source.run_case(engine, *request, save, lambda: None)
            assert all(
                actual[k] == prior[k]
                for k in ("id", "position", "view", "arm", "source", "questions")
            )
            key = request[0]["key"]
            summary = dict(
                displaced=prior["displaced"],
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
        len(ledger) == 1024
        and len({(r["ordinal"], r["view"], r["displaced"]) for r in ledger}) == 1024
    )
    assert sum(r["displaced"] for r in ledger) == 256
    assert cnt["complete"] + cnt["unavailable"] == 2048
    files = {"cpu.jsonl.gz": c.rows(s.W / "cpu.jsonl.gz", ledger)}
    assert sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file()) < 12 << 30
    s.finish(
        "delivery",
        t,
        b,
        check=pin,
        base=record["model"],
        optics=weights,
        files=files,
        sessions=len(ledger),
        displaced=256,
        counts=cnt,
        same=cnt["returned"],
        interchangeable=cnt["returned"] == 2048,
        same_inputs=cnt["full"] == 2048,
        full_differences=dict(changes),
        max_probability_difference=max(seen, default=None),
        restore=loaded,
        seconds=sum(wall),
    )


if __name__ == "__main__":
    main(sys.argv[1])
