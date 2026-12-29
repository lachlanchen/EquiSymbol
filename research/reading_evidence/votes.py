"""Ask only about evidence. No answer writer or gold addresses enter any call."""

from collections import defaultdict
import json
import sys
from time import perf_counter
import numpy as np
import torch

from equisymbol.document_eye import evidence, session, library, pages
from research.document_eye import package
from research.document_eye.study import s
from . import source, study as u
from .study import c

STAGE = "votes"
VIEWS = ("normal", "rotated")
FILES = (
    *source.SHARED,
    u.R / "votes.py",
    "equisymbol/visual_dialogue/reference_action.py",
    "equisymbol/visual_dialogue/prompt.py",
)


def name(i):
    return f"votes/{i:03}.json"


def collect(app, vol, cases, entry):
    i = entry["i"]
    probes = {}
    for label, k in zip(VIEWS, (entry["i"], entry["other"]), strict=True):
        row = cases[k]
        q = app.eye.question(row["text"])
        assert q.key == row["ink"] == pages.identity(q.picture)
        probes[label] = q.picture
    scores = []
    start = perf_counter()
    for j in entry["top"]:
        page = library.reopen(vol.data, j - 1)
        image = pages.identity(page)
        assert image == vol.identities[j - 1]
        pair = {k: evidence.vote(app, page, q) for k, q in probes.items()}
        scores.append(dict(page=j, rgb=image, by=pair))
        # Additional unshared forwards test caching independently of grading.
        if i in (0, 72):
            scores[-1]["repeat"] = evidence.vote(
                app, page, probes["normal"], share=False
            )
    return dict(rows=scores, seconds=perf_counter() - start)


def predictions(rows):
    def logit(key):
        return [r["by"][key]["logits"] for r in rows]

    def pick(k, prior=True):
        return rows[evidence.best(logit(k), prior)]["page"]

    return dict(
        first=rows[0]["page"],
        read=pick("normal"),
        rotated=pick("rotated"),
        flat=pick("normal", False),
    )


def pack(votes, cases, i):
    packet = c.read(u.file(votes, name(i)))
    assert packet["i"] == i and packet["bindings"] == votes["bindings"]
    rows = packet["rows"]
    assert [r["page"] for r in rows] == cases[i]["top"]
    for r in rows:
        for label, k in zip(VIEWS, (i, cases[i]["other"]), strict=True):
            v = r["by"][label]
            assert v["margin"] == evidence.contrast(v["logits"])
            assert v["page"] == r["rgb"] and v["question"] == cases[k]["ink"]
            assert 0 < v["planes"][0] <= 2560 and 0 < v["planes"][1] <= 384
            assert sum(v["planes"]) < v["shared"] < min(v["lengths"])
    assert predictions(rows) == packet["choice"]
    return packet


def timing(v):
    return dict(
        n=len(v),
        total=float(sum(v)),
        median=float(np.median(v)),
        p95=float(np.quantile(v, 0.95)),
    )


def report(files, bind, cases):
    meta = dict(files=files, bindings=bind)
    calls = defaultdict(list)
    repeats = []
    times = []
    owners = set()
    result = {}
    for i, x in enumerate(cases):
        card = pack(meta, cases, i)
        owners.add(card["invocation"])
        result[i] = card["choice"]
        times.append(sum(r["by"]["normal"]["seconds"] for r in card["rows"]))
        for r in card["rows"]:
            for k, v in r["by"].items():
                calls[k].append(v["seconds"])
            if i in (0, 72):
                assert (
                    r["repeat"]["question"] == x["ink"]
                    and r["repeat"]["page"] == r["rgb"]
                )
                repeats.append((r["by"]["normal"], r["repeat"]))
    delta = [abs(a["margin"] - b["margin"]) for a, b in repeats]
    return dict(
        actual={k: timing(v) for k, v in calls.items()},
        question_s=timing(times),
        invocations=sorted(owners),
        selection=c.digest(json.dumps(result, sort_keys=True)),
        parity=dict(
            n=len(repeats),
            max_abs_margin=max(delta),
            equal_margin=sum(x == 0 for x in delta),
            same_sign=sum((a["margin"] > 0) == (b["margin"] > 0) for a, b in repeats),
            shared_s=timing([a["seconds"] for a, b in repeats]),
            separate_s=timing([b["seconds"] for a, b in repeats]),
        ),
    )


def main(book_pin, document_pin):
    t, b = u.begin(STAGE, *FILES, *package.contract(), gpu=True)
    requests = source.intake(book_pin, document_pin)
    cases, base, *_ = requests
    pieces = {}
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    energy = s.energy()
    start = perf_counter()
    invocation = c.cost(t)["invocation"]
    with session.open_reader(writer=True, pin=base["reader"]) as app:
        model = app.about
        loaded = perf_counter()
        for v, group in source.volumes(app.eye, requests):
            for entry in group:
                i = entry["i"]
                where = name(i)
                path = u.W / where
                if not path.exists():
                    data = collect(app, v, cases, entry)
                    pieces[where] = c.save(
                        path,
                        dict(
                            **data,
                            i=i,
                            bindings=b,
                            invocation=invocation,
                            choice=predictions(data["rows"]),
                        ),
                    )
                else:
                    pieces[where] = c.sha(path)
                packet = pack(dict(files=pieces, bindings=b), cases, i)
                assert all(
                    v.identities[r["page"] - 1] == r["rgb"] for r in packet["rows"]
                )
                if i % 8 == 0:
                    print(i, len(pieces), torch.cuda.max_memory_allocated(), flush=True)
        info = s.measure(energy)
    assert len(pieces) == len(cases)
    u.publish(
        STAGE,
        t,
        b,
        book=book_pin,
        document=document_pin,
        model=model,
        load_s=loaded - start,
        measured=info,
        files=pieces,
        **report(pieces, b, cases),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
