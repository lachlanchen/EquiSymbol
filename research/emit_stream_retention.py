"""Read every reserved subject through ink. Generate illustrations only for the new requests.

A successful title is never supplied to generation. Replaying an older prompt
only measures the title range and its unmodified visual cells.
"""

from __future__ import annotations

from collections import Counter
import os
import sys
from time import perf_counter
import torch

from radial.stream_indication import locate, Reader
from research import emit_stream_deictic as prior
from research import emit_stream_insertion as before
from research import reserve_stream_retention as panel
from research import train_stream_retention as fit
from research.stream_exam_kit import load_rows, save_rows
from research.stream_writing_draws import gpu, resources
from research.stream_legend import read, sha, write

FIRST = "c8b4fce1f423999d7526cbd942170c03a14cd5e5680e3e7a05ade5fd7d6cce3f"
ROSTER = fit.SEL
OLD = 6258
TOTAL = OLD + 1024
METHODS = ("spell", "paired", "intact", "average", "retained")
RANGES = METHODS[1:]
OUTPUT = panel.ROOT / "emissions"
FREEZE = panel.PUB / "freeze.json"
FILES = (
    "research/emit_stream_retention.py",
    "research/train_stream_retention.py",
    "research/reserve_stream_retention.py",
    *before.FILES,
)


def identity(pin):
    f = fit.fitted(pin)
    if not __debug__ or sha(before.FREEZE) != FIRST:
        raise ValueError("Need original frozen visual questions")
    z = read(before.FREEZE)
    assert before.identity(z["meta"]["release"]["shuffled"]["pin"], fit.INTACT) == z["meta"]
    assert z["identity"] == prior.bind(z["meta"]) and len(z["files"]) == OLD
    return dict(
        earlier=FIRST,
        earlier_id=z["identity"],
        parent=fit.base.PARENT,
        selection=ROSTER,
        release=pin,
        retained=f["weights"],
        average=f["average"],
        writer=z["meta"]["writer"],
        code={f: sha(f) for f in FILES},
    )


def task(i):
    if not 0 <= i < TOTAL:
        raise ValueError("Unknown trial")
    path = OUTPUT / f"{i:04d}.jsonl.gz"
    return path, path.with_suffix(".seal")


def checkpoint(i, binding, produce):
    path, mark = task(i)
    if not mark.exists():
        obj = produce()
        digest = save_rows(path, [obj])
        write(mark, dict(identity=binding, id=i, sha=digest, owner=os.environ["INVOCATION_ID"]))
    return sha(mark)


def restore(i, binding, expected):
    path, mark = task(i)
    if not expected or sha(mark) != expected:
        raise ValueError("Need intact case commitment")
    m = read(mark)
    assert m["identity"] == binding and m["id"] == i and m["owner"]
    (obs,) = load_rows(path, m["sha"])
    assert len(obs["streams"]) in (1, 2) and obs["source"]["folio"]
    new = i >= OLD
    assert tuple(obs["results"]) == (METHODS if new else RANGES)
    for name, v in obs["results"].items():
        assert v["call"] and v["title"]
        if name != "spell":
            u = v["call"]["selected"]
            assert 0 <= u["begin"] < u["end"] <= 256 and u["field"] in ("question", "subject")
        if new:
            assert ("reply" in v) != ("reuse" in v)
            p = obs["results"][v["reuse"]] if "reuse" in v else v
            assert (p["entry"], p["found"]) == (v["entry"], v["found"]) and METHODS.index(
                name
            ) >= METHODS.index(v.get("reuse", name))
            assert p["reply"]["answer"] and p["reply"]["visual"] and p["reply"]["page"]
        else:
            assert not ({"reply", "reuse", "found", "entry"} & set(v))
    return obs, m["owner"]


intake = before.intake


def repeat(agent, readers, q):
    t = perf_counter()
    out = intake(agent, q)
    for arm in RANGES:
        point = locate(readers[arm].locator, agent, q)
        out["results"][arm] = dict(
            call=point.trace(True), title=prior.first.wire(agent.joint, point.result.visual)
        )
    out["seconds"] = perf_counter() - t
    return out


def generate(agent, readers, author, words):
    t = perf_counter()
    q = agent.see(words)
    out = intake(agent, q)
    assert q.query.view.text == words
    bank = {}
    for arm in METHODS:
        start = perf_counter()
        visit = (author if arm == "spell" else readers[arm]).consult(q)
        key = prior.h(visit.page.text()) if visit.page else None
        found = visit.page.head if visit.page else None
        r = dict(
            call=visit.title.trace(True),
            title=prior.first.wire(agent.joint, visit.title.result.visual),
            literal=visit.literal,
            found=found,
            entry=key,
            reader_seconds=perf_counter() - start,
        )
        # The writer consumes the question and the returned page, never the search term.
        # Reuse only inside this request if both the printed entry and all picture addresses agree.
        from radial.stream_edition import portfolio

        same = (found, key, tuple(p["sha"] for p in portfolio(visit.page)) if visit.page else ())
        if same in bank:
            r["reuse"] = bank[same]
        else:
            now = perf_counter()
            answer = author.write(q, visit)
            elapsed = perf_counter() - now
            raw = prior.first.store(agent, answer)
            trace = raw.pop("trace")
            assert trace["call"] == r["call"] and raw.pop("title") == r["title"]
            r.update(
                seconds=elapsed, reply={**raw, **{k: trace[k] for k in ("answer", "illustrations")}}
            )
            bank[same] = arm
        out["results"][arm] = r
    out["seconds"] = perf_counter() - t
    return out


def run(pin):
    start = perf_counter()
    if FREEZE.exists():
        raise ValueError("Archive closed")
    meta = identity(pin)
    settings = meta["writer"]
    link = prior.bind(meta)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _, questions = panel.verified(ROSTER)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    marks = []
    owners = Counter()
    answers = Counter()
    elapsed = Counter()

    def record(i, produce):
        assert len(marks) == i
        digest = checkpoint(i, link, produce)
        row, owner = restore(i, link, digest)
        marks.append(digest)
        owners[owner] += 1
        elapsed["old" if i < OLD else "new"] += row["seconds"]
        for k, v in row["results"].items():
            if "reply" in v:
                answers[k] += 1
        if i % (200 if i < OLD else 32) == 0 or i in (5233, 5234, OLD - 1, OLD, TOTAL - 1):
            print(i + 1, sum(answers.values()), round(perf_counter() - start, 2), flush=True)

    with gpu() as (job, cg):
        device = job.device
        agent, card = prior.first.Model.load(
            prior.first.DEPLOY, device=device, expected=settings["writer"]["parent"]["card"]
        )
        try:
            assert agent.model.shelf.identity == settings["indices"]["fit"]
            writer = prior.first.Illustrator.attach(agent, card, prior.first.AUTH)
            readers = {"paired": Reader(writer, prior.load(fit.base.PARENT, "paired", device))}
            readers["intact"] = Reader(writer, fit.base.restore("intact", fit.INTACT, device))
            for name in ("average", "retained"):
                readers[name] = Reader(writer, fit.model(name, pin, device))
            for i, (info, item, old) in enumerate(prior.cases()):
                record(
                    i, lambda key=info, data=item: repeat(agent, readers, prior.intake(agent, key, data))
                )
            assert len(marks) == 5234
            for j, text in enumerate(before.panel.verified(before.ROSTER)[1]):
                record(5234 + j, lambda s=text: repeat(agent, readers, agent.see(s)))
            assert len(marks) == OLD
            for j, text in enumerate(questions):
                record(OLD + j, lambda text=text: generate(agent, readers, writer, text))
        finally:
            agent.close()

        assert len(marks) == TOTAL and identity(pin) == meta and answers["spell"] == 1024
        usage = resources(job, cg, start)
        assert usage["swap"] == 0
        write(
            FREEZE,
            dict(
                meta=meta,
                identity=link,
                files=marks,
                owners=owners,
                written=answers,
                elapsed=elapsed,
                cost=usage,
            ),
        )
        print(sha(FREEZE), answers, usage, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
