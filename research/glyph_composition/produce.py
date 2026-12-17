"""Generate complete book replies, before any reading or scoring."""

from __future__ import annotations
from collections import Counter
from dataclasses import astuple
from hashlib import sha256
from itertools import islice
import os
import sys
from time import perf_counter

import torch

from radial.stream_unlabelled_reader import camera
from radial.ilm.refinement import Refinement
from radial.stream_folio import Folio

from equisymbol.strip_writer import Writer, Response, Choice, palette, replay
from research import emit_ilm_refinement as prior
from research.one_field import common as c
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import source as d, articles as art, learn

RUNS = ("combined", "first", "individual")
FULL = "e639be633562f9fcf570309a6b3828bce8286e0dddbe1a78374bc4d41ce13352"
SEAL = d.OUT / "writing.json"
FILES = [
    d.CODE / "produce.py",
    "research/emit_ilm_refinement.py",
    "research/issue_ilm_singles.py",
    "radial/ilm/refinement.py",
    "research/extract_ilm_refinement.py",
    "research/stream_written_cases.py",
    "research/stream_exam_kit.py",
    "radial/stream_written_log.py",
]


def paths(name):
    if name not in ("primary", "earlier"):
        raise ValueError("Use the two predetermined output groups")
    return d.OUT / (name + "-generation.json"), d.HOME / (name + "-generation.jsonl.gz")


def bindings(inputs, trial, combined, first):
    info = art.verify(inputs)
    course = learn.admissible(trial)
    assert course["bindings"]["inputs"] == art.new.TRAINING
    expected = prior.extract.file("full")
    if sha(expected) != FULL:
        raise ValueError("Wrong two-pass visual writer")
    for name, pin in zip(learn.ARMS, (combined, first), strict=True):
        path, place = learn.paths(name)
        b = read(path)
        assert sha(path) == pin and b["job"] == learn.config(name, course, trial)
        assert b["step"] == b["updates"] == 3372 * course["policy"]["passes"]
        assert sha(place / "weights.safetensors") == b["weights"] and b["final"] != b["job"]["initial"]
    return dict(
        inputs=inputs,
        order=info["order"],
        trial=trial,
        combined=combined,
        first=first,
        earlier=FULL,
        export=prior.HEAD_PIN,
        writer=prior.earlier.fit.WRITER,
        options=prior.raw.OPTIONS,
        code={str(k): sha(k) for k in FILES},
    )


def before(inputs, trial, combined, first):
    b = bindings(inputs, trial, combined, first)
    prior.extract.verify(b["export"])
    training = d.verify(learn.TRAIN)
    assert training["files"]["pixels.npy"] == sha(d.DATA / "pixels.npy")
    return b


def capture(x):
    return dict(
        actions=[astuple(a) for a in x.actions], answer=x.ink.fingerprint, stop=x.stop, length=len(x.ink)
    )


def recover(req, lits, record):
    actions = tuple(Choice(*a) for a in record["actions"])
    if req.source is None:
        if actions:
            raise ValueError("An empty visit cannot issue a reply")
        restored = Response(Folio(()), "no_page", ())
    else:
        restored = Response(*replay(req.source, lits, actions), actions)
    if (record["answer"], record["stop"], record["length"]) != (
        restored.ink.fingerprint,
        restored.stop,
        len(restored.ink),
    ):
        raise ValueError("Response differs from the returned pixels")
    return restored


def primary(src, writers, stats, profile, h):
    suite = iter(art.cases(src))
    n = 0
    while group := list(islice(suite, 32)):
        inputs = [v.source for v in group if v.source is not None]
        res = []
        for name in RUNS:
            torch.cuda.synchronize()
            t = perf_counter()
            actual = writers[name] if name != "individual" else writers["combined"]
            answers = list(actual.replies(inputs, combine=name != "individual"))
            torch.cuda.synchronize()
            profile[name] += perf_counter() - t
            assert len(answers) == len(inputs)
            res.append(iter(answers))
        for req in group:
            n += 1
            art.describe(h, req)
            row = {}
            for name, seq in zip(RUNS, res, strict=True):
                item = next(seq) if req.source is not None else Response(Folio(()), "no_page", ())
                dst = capture(item)
                row[name] = dst
                assert recover(req, actual.literals, dst) == item
                stats[name].update(
                    {item.stop: 1, "output_marks": len(item.ink), "decisions": len(item.actions)}
                )
            yield dict(query=req.key(), results=row)
        if n % 256 == 0:
            print("drafts", n, {k: round(v, 1) for k, v in profile.items()}, flush=True)
    assert n == 5120


def prompt_for_previous(src, req, i):
    assert req.kind == "new"
    key = str(i)
    n = len(req.source) + 4
    page = prior.raw.plan.app.illustrated(req.question, req.article, src.joint) if n <= 4096 else None
    if page is not None:
        assert page.cells == req.source
    return prior.raw.plan.Question(key, 128, page, n)


def earlier(src, net, ptr, stats, profile, h):
    seq = iter(art.fresh(src))
    done = 0
    while group := list(islice(seq, 96)):
        qs = [prompt_for_previous(src, req, i) for i, req in enumerate(group, done)]
        produced = prior.draw(qs, net, {"full": ptr}, profile)
        for req, q, draft in zip(group, qs, produced, strict=True):
            art.describe(h, req)
            item = draft["full"]
            if q.page is None:
                assert item is None
                stats["capacity"] += 1
            else:
                assert item is not None
                stats[item["stop"]] += 1
            yield dict(query=req.key(), results={"full": item})
        done += len(group)
        print("previous", done, flush=True)
    assert done == 1024


def generate(name, *pins):
    out, rowfile = paths(name)
    _, t = c.setup([out, rowfile], cpu=False)
    bound = before(*pins)
    source = art.plan.Sources()
    with job(0.77) as run, torch.inference_mode():
        assert run.world == 1
        first = energy(run.gpus)
        trace = sha256()
        profile = Counter()
        if name == "primary":
            cam = camera(device=run.device)
            lits = palette((d.DATA / "pixels.npy").read_bytes())
            writers = {
                key: Writer(learn.restore(key, bound[key], bound["trial"], run.device), cam, lits)
                for key in learn.ARMS
            }
            stats = {a: Counter() for a in RUNS}
            stream = primary(source, writers, stats, profile, trace)
        else:
            net = prior.earlier.network(None, run.device)
            ptr = Refinement.load(prior.extract.file("full"), FULL, run.device)
            stats = Counter()
            stream = earlier(source, net, ptr, stats, profile, trace)
        torch.cuda.synchronize()
        ready = perf_counter() - t
        digest = save_rows(rowfile, stream)
        after = energy(run.gpus)
        if name == "primary":
            assert trace.hexdigest() == bound["order"]
        size = sum(1 for _ in load_rows(rowfile, digest))
        assert size == (5120 if name == "primary" else 1024)
        assert bindings(*pins) == bound
        cost = c.device_cost(t, 5400)
        write(
            out,
            dict(
                bindings=bound,
                part=name,
                ready=ready,
                steps=dict(profile),
                answers=digest,
                requests=size,
                inputs=trace.hexdigest(),
                counts=stats,
                before=first,
                after=after,
                unit=os.environ["INVOCATION_ID"],
                cost=cost,
            ),
        )
        print("terminal", name, size, stats, cost, sha(out), flush=True)


def sealed(part, pin):
    out, rows = paths(part)
    if not pin or sha(out) != pin:
        raise ValueError("Authenticate the writing run")
    doc = read(out)
    if doc["part"] != part or sha(rows) != doc["answers"]:
        raise ValueError("Changed archived answers")
    return doc


def pair(pins):
    a, b = [sealed(k, p) for k, p in zip(("primary", "earlier"), pins, strict=True)]
    h = a["bindings"]
    assert h == b["bindings"] == bindings(*(h[k] for k in ("inputs", "trial", "combined", "first")))
    return a, b


def freeze(*pins):
    root = art.cpu()
    t = perf_counter()
    if SEAL.exists():
        raise FileExistsError(SEAL)
    a, b = pair(pins)
    all_rows = load_rows(paths("primary")[1], a["answers"])
    old = load_rows(paths("earlier")[1], b["answers"])
    own, original = sha256(), sha256()
    for i, item in enumerate(all_rows):
        q = item["query"]
        src = repr(tuple(q.items())).encode() + b"\n"
        own.update(src)
        assert tuple(item["results"]) == RUNS
        if i < 1024:
            other = next(old)
            assert other["query"] == q and q["kind"] == "new" and tuple(other["results"]) == ("full",)
            original.update(src)
    assert i + 1 == 5120 and next(old, None) is None
    assert (
        own.hexdigest() == a["bindings"]["order"] == a["inputs"] and original.hexdigest() == b["inputs"]
    )
    cost = receipt_for_seal(root, t)
    write(
        SEAL,
        dict(
            parts=pins,
            bindings=a["bindings"],
            answers=5120 * 3 + 1024,
            hash=[a["answers"], b["answers"]],
            cost=cost,
        ),
    )
    print("sealed", sha(SEAL), flush=True)


def receipt_for_seal(cg, t):
    record = art.receipt(cg, t)
    assert not record["swap_bytes"] and record["seconds"] < 5400
    return record


def certified(pin):
    if not __debug__ or not pin or sha(SEAL) != pin:
        raise ValueError("Supply the joint external digest")
    q = read(SEAL)
    a, b = pair(q["parts"])
    assert q["hash"] == [a["answers"], b["answers"]] and q["bindings"] == a["bindings"]
    return q


if __name__ == "__main__":
    os.umask(0o077)
    name, *args = sys.argv[1:]
    if name == "seal":
        freeze(*args)
    else:
        generate(name, *args)
