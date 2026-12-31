"""Recover the two decisions from publisher IDs and the original output ink."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
import re
import string
import sys
from unicodedata import normalize
from zipfile import ZipFile

import numpy as np

from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from research.parallel_stories import study as film
from . import study as s
from .study import c

SIDES = ("first", "second")
ARMS = ("page", "paired")


def canon(text):
    return " ".join(normalize("NFC", text).split())


def words(phrase):
    phrase = "".join(ch for ch in phrase.lower() if ch not in string.punctuation)
    return re.sub(r"\b(?:an|the|a)\b", "", phrase).split()


def publisher(paths, selected):
    movies = []
    for path in paths:
        movie = {}
        for raw in json.loads(path.read_bytes()):
            key = c.digest(raw["id"])
            if key in selected:
                assert key not in movie
                movie[key] = raw
        assert movie.keys() == selected
        movies.append(movie)
    return movies


def labels(source, films, entry):
    key = source["movie"]
    q = source["prompt"]
    assert (entry["movie"], entry["id"]) == (key, source["id"])
    for i, side in enumerate(SIDES):
        d = films[i][key]
        assert c.digest("withhold/1/" + d["id"] + "\n" + q) == entry["id"]
        assert canon(d["plot"]) == source["plots"][i]
        (match,) = [item for item in d["qa"] if canon(item["question"]) == q]
        options = [canon(a) for a in match["answers"] if canon(a)]
        assert entry[side] == dict(
            no=match["no_answer"], raw_id=match["id"], answers=options
        )
        assert match["no_answer"] == (not options)
        if options:
            yield side, options


def read(item, archive, counts):
    if "error" in item:
        return None, None
    values = []
    for arm in ARMS:
        d = item["parts"][arm]
        gate = d["gate"]
        answer = d["response"]
        if gate["log_odds"] < gate["cutoff"]:
            assert answer is None and gate["declined"]
            values.append(("decline", None))
        else:
            assert answer["stop"] == "complete" and not gate["declined"]
            entry = answer["output"]
            wire, picture = (archive.read(entry[k]) for k in ("packet", "png"))
            assert (
                c.digest(wire) == entry["packet"] and c.digest(picture) == entry["png"]
            )
            answer = Carrier.receive(lexicon(), wire)
            assert (
                not answer.corrections
                and Folio.read(picture).strip_labels() == answer.ink
            )
            text = None if answer.unidentified else "".join(answer.characters)
            assert text == entry["text"]
            counts[arm] += 1
            values.append(("answer", text))
    if values[1][0] == "answer":
        assert values[0] == values[1]
    return tuple(values)


def ballot(matched, unanswerable, answers):
    a = matched and matched[0]
    b = unanswerable and unanswerable[0]
    right = bool(
        a == "answer"
        and matched[1]
        and matched[1].strip()
        and words(matched[1]) in [words(opt) for opt in answers]
    )
    no = b == "decline"
    return dict(
        answer=int(right),
        refusal=int(no),
        both=int(right and no),
        any_answer=int("answer" in (a, b)),
        failure=int(None in (a, b)),
        failed_views=(a is None) + (b is None),
        wrong_answer=int(b == "answer"),
        wrong_decline=int(a == "decline"),
        declined_both=int((a, b) == ("decline", "decline")),
    )


def audit_rows(paths, panel, output, score):
    inputs = list(s.rows(panel, "survey/sources.gz"))
    docs = publisher(paths, {x["movie"] for x in inputs})
    keys = list(s.rows(panel, "survey/labels.jsonl.gz"))
    assert len(inputs) == len(keys) == panel["questions"]
    attempts = list(s.rows(output, "responses.gz"))
    calls = {(r["id"], r["mode"], r["side"]): r for r in attempts}
    assert len(calls) == len(attempts) == 4 * len(keys)
    counted = {}
    ink = Counter()
    surfaces = Counter()
    with ZipFile(s.file(output, "packets.zip")) as packets:
        for source, key in zip(inputs, keys, strict=True):
            ((side, answers),) = labels(source, docs, key)
            i = SIDES.index(side)
            literal = tuple(
                any(a in source["plots"][j] for a in answers) for j in (i, 1 - i)
            )
            surfaces[
                ("yes" if literal[0] else "no") + "_" + ("yes" if literal[1] else "no")
            ] += 1
            for mode in ("typed", "pictured"):
                arr = []
                for name in (side, SIDES[1 - i]):
                    call = calls[key["id"], mode, name]
                    assert call["movie"] == key["movie"]
                    arr.append(read(call, packets, ink))
                separate = {
                    k: ballot(arr[0][z], arr[1][z], answers) for z, k in enumerate(ARMS)
                }
                counted[key["id"], mode] = dict(
                    id=key["id"],
                    mode=mode,
                    movie=key["movie"],
                    supported=side,
                    **separate,
                )
    found = list(s.rows(score, "tally.gz"))
    assert len(counted) == len(found)
    for v in found:
        assert counted.pop((v["id"], v["mode"])) == v
    assert not counted
    return found, dict(ink), dict(surfaces)


def verify(rows, report, seed, n):
    rng = np.random.Generator(np.random.PCG64(seed))
    error = [0.0]
    fields = ("answer", "refusal", "both")
    comparisons = 0
    for mode in ("typed", "pictured"):
        for side in ("all", *SIDES):
            ref = report[mode + "_" + side]
            groups = defaultdict(list)
            for v in rows:
                if v["mode"] == mode and (side == "all" or side == v["supported"]):
                    groups[v["movie"]].append(v)
            assert ref["films"] == len(groups) and ref["questions"] == sum(
                len(g) for g in groups.values()
            )
            if not groups:
                assert ref["totals"] == {} and ref["estimates"] is None
                continue
            jumps = Counter()
            for g in groups.values():
                for v in g:
                    jumps[f'{v["page"]["both"]}{v["paired"]["both"]}'] += 1
            assert ref["transitions"] == jumps
            for arm in ARMS:
                assert ref["totals"][arm] == {
                    tag: sum(v[arm][tag] for g in groups.values() for v in g)
                    for tag in next(iter(groups.values()))[0][arm]
                }
            if len(groups) < 24:
                assert ref["estimates"] is None
                continue
            # Bootstrap with multiplicities, keeping both pages, methods and all
            # questions on the same film in every draw.
            m = len(groups)
            design = np.array(
                [
                    [len(g)] + [sum(v[a][f] for v in g) for a in ARMS for f in fields]
                    for g in groups.values()
                ],
                np.int64,
            )
            draws = [design.sum(0, keepdims=True)]
            for j in range(0, n, 500):
                sample = rng.integers(m, size=(min(n - j, 500), m))
                freq = np.array([np.bincount(x, minlength=m) for x in sample])
                draws.append(freq @ design)
            mat = np.concatenate(draws)
            for idx, label in enumerate(fields, 1):
                values = {
                    "page": mat[:, idx],
                    "paired": mat[:, idx + 3],
                    "change": mat[:, idx + 3] - mat[:, idx],
                }
                for arm, v in values.items():
                    rate = v / mat[:, 0]
                    expected = np.array(
                        [rate[0], *np.percentile(rate[1:], [2.5, 97.5])]
                    )
                    error.append(
                        float(abs(expected - ref["estimates"][label][arm]).max())
                    )
                    comparisons += 1
    assert max(error) < 1e-12
    return comparisons, max(error)


def main(pin):
    paths = [
        c.check(film.W / "source" / (name + "_dev.json"), film.DATA[name])
        for name in ("SelfRC", "ParaphraseRC")
    ]
    t, b = s.begin(
        "recount", s.R / "recount.py", s.R / "stories.py", s.R / "movies.py", *paths
    )
    score = s.read("stories", pin)
    output = s.read("responses", score["responses"])
    panel = s.read("survey", score["survey"])
    assert (
        score["survey"] == output["survey"]
        and score["trials"] == 10000
        and score["seed"] == 30270310
    )
    rows, ink, literal = audit_rows(paths, panel, output, score)
    checked, drift = verify(rows, score["results"], 30270310, 10000)
    s.finish(
        "recount",
        t,
        b,
        verified=True,
        stories=pin,
        rows=len(rows),
        counts=ink,
        substrings=literal,
        intervals=checked,
        drift=drift,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
