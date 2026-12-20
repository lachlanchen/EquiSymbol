"""Public session evaluation. All questions come from pictures, including follow-ups."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

import cv2
import torch

from equisymbol.visual_dialogue import runtime
from research.visual_dialogue import common as c, device, responses as r, fit
from research.positioned import source as detector
from . import data

CODE = (
    data.CODE,
    data.R / "emit.py",
    c.R / "responses.py",
    fit.CODE,
    c.M / "session.py",
    c.M / "runtime.py",
    c.M / "exchange.py",
    "equisymbol/visual_trace.py",
)
LIMIT = 64
ARMS = ("predict", "untouched")
FILES = ("responses.jsonl.gz", "pictures.zip")


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered arm")
    return data.E / f"{arm}.json", data.W / arm


def route(case):
    # Balance which of the two cache settings runs first within each domain.
    if case["index"] >= 5:
        return (True,)
    return (True, False) if case["ordinal"] % 2 == 0 else (False, True)


def open_data(z, item):
    return z.read(item["page"] + ".png"), [
        z.read(q["question"] + ".png") for q in item["questions"]
    ]


def plan(case):
    for reuse in route(case):
        for i in range(4):
            yield reuse, False, i
        if reuse or case["index"] == 0:
            for i in range(1, 4):
                yield reuse, True, i


def _row(response, i, history, source, elapsed):
    if response is None:
        return dict(
            turn=i, history=history, source=source, elapsed=elapsed, unavailable=True
        )
    question = response.request
    return dict(
        turn=i,
        history=history,
        source=source,
        elapsed=elapsed,
        unavailable=False,
        question=question.hash,
        crops=len(question.positions.places),
        reused=response.reused,
        n=response.prompt_positions,
        limit=LIMIT,
        edited=response.edited,
        output=response.answer,
    )


def run_case(model, page, questions, story, reuse, clock=device.tick):
    times = []
    values = []
    start = clock()
    with model.stream(page, reuse=reuse) as stream:
        opened = clock()
        assert stream.source.hash == story["page"]
        base = len(stream.source.positions.places)
        prep = clock() - opened
        saved = None
        for i, q in enumerate(questions):
            a = clock()
            answer = stream.write(q, limit=LIMIT)
            t = clock() - a
            assert not answer.edited and not answer.follow
            times.append(t)
            values.append(_row(answer, i, False, story["page"], t))
            if i == 0:
                saved = stream.history
        full = opened - start + sum(times)
        if reuse or story["index"] == 0:
            stream.history = saved
            for i, q in enumerate(questions[1:], 1):
                last = stream.history
                a = clock()
                if last is not None:
                    answer = stream.write(q, follow=True, limit=LIMIT)
                    assert answer.follow and not answer.edited
                    assert answer.reused == (last.n if reuse else 0)
                    # Check the generated addresses themselves in the cache.
                    if stream.history is not None:
                        current = stream.history.content.ids
                        assert current[: last.n] == last.content.ids
                        values_present = answer.answer.feedback[:-1]
                        assert (
                            not values_present
                            or current[-len(values_present) :] == values_present
                        )
                        assert len(current) == answer.prompt_positions + len(
                            values_present
                        )
                else:
                    answer = None
                values.append(_row(answer, i, True, story["page"], clock() - a))
        return dict(
            reuse=reuse,
            open_s=opened - start,
            turn_s=times,
            full_s=full,
            boxes=base,
            check_s=prep,
            rows=values,
        )


def call(model, source, stories, folder):
    records = []
    seen = set()
    with ZipFile(source) as questions, ZipFile(folder / FILES[1], "w") as z:
        for story in stories:
            page, asks = open_data(questions, story)
            runs = []
            for reuse in route(story):
                run = run_case(model, page, asks, story, reuse)
                for row in run["rows"]:
                    if not row["unavailable"]:
                        answer = row.pop("output")
                        assert (
                            row["question"]
                            == story["questions"][row["turn"]]["question"]
                        )
                        row.update(r.archive(z, seen, answer))
                runs.append(run)
            records.append(dict(id=story["id"], runs=runs))
            print(
                "conversation",
                story["ordinal"] + 1,
                story["domain"],
                [round(b["full_s"], 3) for b in runs],
                len(seen),
                flush=True,
            )
    c.rows(folder / FILES[0], records)
    return c.pins(folder / k for k in FILES), len(seen)


def run(arm, panel, trained):
    clock = c.start()
    cv2.setNumThreads(1)
    dest, folder = path(arm)
    if dest.exists() or folder.exists():
        raise FileExistsError(folder)
    cases, images = data.panel(panel)
    spec = fit.check_arm("predict", trained)
    bindings = {
        **spec["bindings"],
        str(c.E / "predict.json"): trained,
        str(data.PUBLIC): panel,
        **c.pins([*CODE, *detector.CODE]),
    }
    c.verify(bindings)
    with TemporaryDirectory(dir=data.W) as tmp:
        pending = Path(tmp) / arm
        pending.mkdir()
        with runtime.machine("0") as gpu:
            energy = device.energy([0])
            before = device.tick()
            expected = spec["weights"] if arm == "predict" else None
            model = runtime.load(arm, device=gpu, expected=expected)
            ready = device.tick()
            files, packets = call(model, images, cases, pending)
            end = device.tick()
            final = device.energy([0])
            peak = torch.cuda.max_memory_allocated()
            assert peak <= 19 * device.GIB
            result = dict(
                arm=arm,
                model=model.about,
                load_s=ready - before,
                run_s=end - ready,
                allocated=peak,
                reserved=torch.cuda.max_memory_reserved(),
                before=energy,
                after=final,
                whole_board_j=device.difference(energy, final),
                packets=packets,
                panel=panel,
                trained=trained,
                bindings=bindings,
                files={Path(k).name: v for k, v in files.items()},
            )
        c.verify(bindings)
        pending.rename(folder)
    result["cost"] = c.cost(clock)
    print("answers", arm, c.save(dest, result), flush=True)


def get(arm, pin):
    dest, folder = path(arm)
    meta = c.read(dest, pin)
    assert meta["arm"] == arm and set(meta["files"]) == set(FILES)
    c.verify(meta["bindings"])
    for k, h in meta["files"].items():
        c.check(folder / k, h)
    rows = list(c.consume(folder / FILES[0], meta["files"][FILES[0]]))
    return meta, rows, folder / FILES[1]


def restore(source, cases, rows, meta):
    seen = set()
    stops = Counter()
    count = 0
    with ZipFile(source) as z:
        for story, result in zip(cases, rows, strict=True):
            assert result["id"] == story["id"]
            calls = result["runs"]
            assert [q["reuse"] for q in calls] == list(route(story))
            prior = None
            indices = []
            for turn in calls:
                reuse = turn["reuse"]
                assert abs(turn["full_s"] - turn["open_s"] - sum(turn["turn_s"])) < 1e-7
                assert len(turn["turn_s"]) == 4 and min(turn["turn_s"]) > 0
                for row in turn["rows"]:
                    i, carry = row["turn"], row["history"]
                    indices.append((reuse, carry, i))
                    assert row["source"] == story["page"]
                    if row["unavailable"]:
                        assert carry and prior is None
                        stops["unavailable"] += 1
                        continue
                    assert not row["edited"] and row["limit"] == LIMIT
                    assert row["question"] == story["questions"][i]["question"]
                    if carry:
                        assert prior is not None and row["n"] > prior
                        assert row["reused"] == (prior if reuse else 0)
                    else:
                        assert bool(row["reused"]) == reuse
                        assert row["elapsed"] == turn["turn_s"][i]
                    answer = r.replay(z, row, seen)
                    stops[answer.stop] += 1
                    if carry or i == 0:
                        prior = (
                            row["n"] + len(answer.feedback) - 1
                            if answer.complete
                            else None
                        )
                    count += 1
            assert list(plan(story)) == indices
        assert len(seen) == meta["packets"] == len(z.infolist())
        assert count + stops["unavailable"] == 815
    return dict(stops=stops, restored=count)


def seal(panel, *pins):
    t = c.start()
    arms = dict(zip(ARMS, pins, strict=True))
    records = {}
    cases, _ = data.panel(panel)
    bindings = {str(data.PUBLIC): panel}
    for arm, pin in arms.items():
        meta, rows, source = get(arm, pin)
        assert meta["panel"] == panel
        records[arm] = restore(source, cases, rows, meta)
        bindings[str(path(arm)[0])] = pin
        if arm == "predict":
            common = meta["bindings"]
        else:
            assert common == meta["bindings"]
    bindings.update(common)
    print(
        "joint",
        c.save(
            data.E / "freeze.json",
            dict(
                bindings=bindings,
                arms=arms,
                comparisons=records,
                panel=panel,
                cost=c.cost(t),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
