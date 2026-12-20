"""Repeat any jointly qualifying reader on every primary prompt, without padding."""

from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

import cv2
import torch
import numpy as np

from equisymbol import reading as api
from equisymbol.visual_dialogue import mixed, two_pictures
from research.follow_ink import machine as m
from research.follow_ink.serve import check_prompt
from research.visual_dialogue import responses
from . import messages, project, fit, closure, generate as g
from .study import c, E, R, M, W, FITS, LIMIT, pages, begin, close, read, plan

OUTPUT = W / "serving"
LANGS = ("en", "zh")


def select(pin, rule):
    c.check(E / "service.md", rule)
    result = read("result", pin)
    c.check(E / "grades.jsonl.gz", result["rows"])
    bank, _ = closure.authenticated(result["freeze"])
    manifest = read("freeze", result["freeze"])
    picked = result["decision"]["selected"]
    weights = {
        a: meta["weights"]
        for a, meta in zip(FITS, g.matched(*manifest["weights"]), strict=True)
    }
    return bank, result, picked, weights


def reader(public, arm, weights):
    if arm == "public":
        return public
    updated = two_pictures.attach(
        public.model, fit.weights(arm), label=arm, expected=weights[arm]
    )
    return api.Reader(updated, camera=public.camera)


def issue(bank, instance, arm, out):
    c0 = m.now()
    board = m.sample(0)
    out.mkdir()
    printed = set()
    records = []
    a0 = m.now()
    with ZipFile(out / "marks.zip", "x") as archive:
        for i, pair, questions, images in project.originals(
            bank.src, False, instance.model.proc
        ):
            if pair["lang"] not in LANGS:
                continue
            for v in messages.VIEWS:
                j = len(records)
                row = bank.rows[i * 8 + v.ordinal]
                if (
                    row["key"] != pair["key"]
                    or row["lang"] != pair["lang"]
                    or row["view"] != v.ordinal
                ):
                    raise ValueError("Missing or changed input")
                target = bank.prompt(row["student"])
                checks = []

                def inspect(actual):
                    check_prompt(actual, target)
                    checks.append(True)

                t = m.now()
                req = instance.compose(
                    *messages.request(pair, questions, images, v, False)
                )
                with instance.model.stream(reuse=False) as stream:
                    turn, report = mixed.write(
                        stream, req, limit=LIMIT, observe_prompt=inspect
                    )
                    seconds = m.now() - t
                    if (
                        checks != [True]
                        or bool(getattr(stream, "paired", False)) != (arm != "public")
                        or report["route"] != "inline"
                    ):
                        raise ValueError("Missing check or unexpected path")
                    answer = turn.answer
                    records.append(
                        dict(
                            **g.identity(row, j),
                            **responses.archive(archive, printed, answer),
                            seconds=seconds,
                        )
                    )
            if len(records) % 128 == 0:
                print(
                    "individual", arm, len(records), round(m.now() - a0, 2), flush=True
                )
    done = m.now()
    last = m.sample(0)
    if len(records) != 3704:
        raise ValueError("Wrong panel count")
    c.rows(out / "answers.jsonl.gz", records)
    times = [r["seconds"] for r in records]
    return dict(
        files={k.name: c.sha(k) for k in out.iterdir()},
        requests=len(records),
        seconds=sum(times),
        median_s=float(np.median(times)),
        p95_s=float(np.quantile(times, 0.95)),
        initial_s=times[0],
        whole_s=done - c0,
        board=[board, last],
        joules=m.consumed(board, last),
        stops=sum(x["record"]["valid"] for x in records),
        decisions=sum(len(r["record"]["feedback"]) for r in records),
    )


def files(path, meta):
    if set(meta["files"]) != {"marks.zip", "answers.jsonl.gz"}:
        raise ValueError("Incomplete individual results")
    for k, h in meta["files"].items():
        c.check(path / k, h)
    return c.consume(path / "answers.jsonl.gz", meta["files"]["answers.jsonl.gz"])


def replay(bank, path, meta):
    seen = set()
    turns = []
    with ZipFile(path / "marks.zip") as archive:
        rows = (r for r in bank.rows if r["lang"] in LANGS)
        for j, (row, x) in enumerate(zip_longest(rows, files(path, meta))):
            if (
                x is None
                or row is None
                or any(x[k] != v for k, v in g.identity(row, j).items())
            ):
                raise ValueError("Unexpected individual reply")
            responses.replay(archive, x, seen)
            turns.append(x)
        if (
            sorted(archive.namelist()) != sorted(k + ".eqg" for k in seen)
            or len(turns) != meta["requests"]
        ):
            raise ValueError("Wrong output inventory")
    return turns


def run(pin, rule):
    tick = begin("individual", 20)
    bank, result, picked, weights = select(pin, rule)
    code = plan(
        E / "service.md",
        R / "individual.py",
        R / "closure.py",
        R / "generate.py",
        R / "messages.py",
        R / "project.py",
        M / "two_pictures.py",
        M / "session.py",
        M / "mixed.py",
        M / "sheet.py",
        M / "public.py",
        "equisymbol/reading.py",
        c.R / "responses.py",
        pages.R / "serve.py",
        pages.R / "machine.py",
    )
    data = dict(
        bindings=code,
        result=pin,
        freeze=result["freeze"],
        protocol=rule,
        selected=picked,
        weights=weights,
        runs={},
    )
    if picked != "public":
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        cv2.setNumThreads(1)
        with TemporaryDirectory(dir=W) as tmp, bank:
            directory = Path(tmp) / "output"
            directory.mkdir()
            start = perf_counter()
            with api.open_reader(device="0", model="public") as public:
                data["restore_s"] = m.now() - start
                for arm in ("public", picked):
                    a0 = m.now()
                    model = reader(public, arm, weights)
                    a1 = m.now()
                    stats = issue(bank, model, arm, directory / arm)
                    stats.update(install_s=a1 - a0, about=model.model.about)
                    data["runs"][arm] = stats
                data["peak"] = torch.cuda.max_memory_allocated()
                if data["peak"] > 19 << 30:
                    raise MemoryError("Memory budget")
            for arm, meta in data["runs"].items():
                replay(bank, directory / arm, meta)
            directory.rename(OUTPUT)
    close("individual", tick, **data)


if __name__ == "__main__":
    run(*sys.argv[1:])
