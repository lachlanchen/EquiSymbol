"""Ask all 9,664 questions in independent calls. No answers are available to this code."""

from contextlib import contextmanager
from collections import Counter
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

import torch
from equisymbol import sightline_model as app
from equisymbol.visual_dialogue import ink, lesson_training as train, exchange
from research.visual_dialogue import common as c, responses
from . import prepare, study as s

N = 64
ITEMS = "items.jsonl.gz"
PACKETS = "packets.zip"
STAGE = "emit"


def setup(source, training):
    model = s.read("fit", training)
    if model["source"] != source or model["run"]["status"] != "complete":
        raise ValueError("Weights and evaluation sources differ")
    expected = {
        "original": None,
        "ink": model["run"]["initial"],
        "continued": model["weights"],
    }
    assert expected["ink"] == app.ADAPTATIONS["ink"][0]
    assert (
        expected["ink"] != expected["continued"] == model["files"]["reader.safetensors"]
    )
    c.verify({s.PUBLISH / k: v for k, v in model["files"].items()})
    return expected


def plan(items):
    # Switch updates twice in all. Never reuse an answer on another call.
    for arm in s.ARMS:
        for task, kind, view in s.jobs():
            if kind == arm:
                for j in range(0, len(items[task]), N):
                    yield arm, task, view, j


def part(key):
    arm, task, view, j = key
    return s.W / f"output/{arm}-{task}-{view}-{j:04d}"


def address(key, row, panel):
    arm, task, view, j = key
    assert row["task"] == task and j <= row["index"] < j + N
    source = panel[row["donor"]] if view == "exchanged" else row
    assert (source["rgb"] != row["rgb"]) == (view == "exchanged")
    return dict(
        arm=arm,
        task=task,
        view=view,
        index=row["index"],
        page=source["rgb"],
        source=source["file"],
        typed=view == "typed",
        printed=row["printed"],
        question=c.digest(row["question"]),
        limit=32,
    )


def read_one(app, data, q, typed):
    seen = []
    t = perf_counter()
    reply = app.photograph(
        q,
        page=data,
        phrase=True,
        sight=not typed,
        limit=32,
        before_feedback=lambda i, mark: seen.append((i, mark)),
    )
    elapsed = perf_counter() - t
    assert seen == list(enumerate(reply.answer.decisions))
    assert reply.turn.lexical == typed and reply.limit == 32
    return reply, elapsed


def write(reader, key, table, stamp):
    arm, task, view, start = key
    panel = table[task]
    folder = part(key)
    output = []
    seen = set()
    with TemporaryDirectory(dir=folder.parent) as tmp:
        path = c.Path(tmp)
        with ZipFile(path / PACKETS, "x") as z:
            for row in panel[start : start + N]:
                point = address(key, row, panel)
                bank = panel[row["donor"]] if view == "exchanged" else row
                raw = prepare.picture(bank)
                reply, elapsed = read_one(reader, raw, row["question"], point["typed"])
                assert ink.visual_hash(reply.turn.page.picture()) == point["page"]
                assert (
                    ink.visual_hash(reply.turn.question.picture()) == point["printed"]
                )
                record = responses.archive(z, seen, reply.answer)
                output.append(
                    dict(
                        **point,
                        **record,
                        elapsed=elapsed,
                        answer_png=c.digest(
                            exchange.preview(reply.answer.displayed.ink)
                        ),
                        marks_png=c.digest(exchange.preview(reply.answer.raw)),
                        prompt=reply.turn.result.prompt_positions,
                        glyphs=len(reply.turn.page.glyphs),
                    )
                )
        receipt = dict(
            job=list(key),
            state=stamp,
            controls=reader.about,
            count=len(output),
            files={ITEMS: c.rows(path / ITEMS, output), PACKETS: c.sha(path / PACKETS)},
            packets=len(seen),
            actions=sum(len(x["record"]["feedback"]) for x in output),
            read_s=sum(x["elapsed"] for x in output),
            median_s=median(x["elapsed"] for x in output),
        )
        c.save(path / "chunk.json", receipt)
        path.rename(folder)
    return receipt


def verify(receipt, key, table, stamp):
    arm, task, view, j = key
    if receipt["state"] != stamp or receipt["job"] != list(key):
        raise ValueError("Unexpected evaluation source or condition")
    info = receipt["controls"]
    assert info["arm"] == ("personal" if arm == "continued" else arm)
    assert info["adapter_sha256"] == stamp["weights"][arm]
    assert receipt["count"] == len(table[task][j : j + N])
    assert set(receipt["files"]) == {ITEMS, PACKETS}
    c.verify({part(key) / k: v for k, v in receipt["files"].items()})


@contextmanager
def mounted(base, arm):
    with (
        train.personalized(base, s.PUBLISH)
        if arm == "continued"
        else app.armed(base, arm)
    ) as reader:
        yield reader


def execute(base, table, stamp):
    reports = []
    counts = Counter()
    resumed = 0
    wrote = 0
    for arm in s.ARMS:
        with mounted(base, arm) as reader:
            assert reader.about["adapter_sha256"] == stamp["weights"][arm]
            for key in plan(table):
                if key[0] != arm:
                    continue
                folder = part(key)
                if folder.is_dir():
                    rec = c.read(folder / "chunk.json")
                    resumed += rec["count"]
                else:
                    rec = write(reader, key, table, stamp)
                    wrote += rec["count"]
                verify(rec, key, table, stamp)
                counts[arm] += rec["count"]
                reports.append(rec)
                print(key, wrote, resumed, round(rec["read_s"], 2), flush=True)
    assert wrote + resumed == s.ALL == sum(counts.values())
    return dict(
        chunks=reports, issued=wrote, reused=resumed, cases=s.ALL, by_model=counts
    )


def main(source, training):
    tic = s.enter(STAGE, gpu=True)
    keys = setup(source, training)
    _, table = prepare.read(source)
    bound = s.bind(
        s.R / "prepare.py",
        s.R / "emit.py",
        s.path("sources"),
        s.path("fit"),
        c.R / "responses.py",
        *s.checkout(),
        *sorted(s.PUBLISH.glob("*")),
    )
    stamp = dict(
        source=source,
        fit=training,
        weights=keys,
        software=c.digest(c.orjson.dumps(bound, option=c.orjson.OPT_SORT_KEYS)),
        torch=str(torch.__version__),
        size=N,
    )
    (s.W / "output").mkdir(mode=0o700, exist_ok=True)
    gpu = {}
    with s.loaded(gpu) as base:
        summary = execute(base, table, stamp)
    s.publish(STAGE, tic, bound, state=stamp, gpu=gpu, **summary)


if __name__ == "__main__":
    main(*sys.argv[1:])
