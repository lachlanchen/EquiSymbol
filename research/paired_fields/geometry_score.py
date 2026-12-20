"""Quantify the representation change separately from the answers."""

import math
import sys
import numpy as np
from safetensors.torch import load_file
import torch
from radial.ilm.tokens import partner_bytes
from . import grade, learning, geometry as g, messages, metrics
from .study import R, E, c, ARMS, SEED, begin, read, close, plan


def analyze(hidden):
    h = hidden.to(torch.float64)
    if h.ndim != 2 or len(h) != 8 or not torch.isfinite(h).all():
        raise ValueError("Need the eight first states")
    a, b = learning.standard(h[:4]), learning.standard(h[4:])
    scores = (a @ b[[1, 0, 3, 2]].T) / 0.10
    similarity = torch.cat([scores, scores.T])
    winner = similarity == similarity.max(1, keepdim=True).values
    unique = winner.sum(1) == 1
    correct = int((unique & winner[torch.arange(8), torch.arange(4).repeat(2)]).sum())
    individual = -torch.log_softmax(similarity, 1)[
        torch.arange(8), torch.arange(4).repeat(2)
    ]
    mean = float(individual.mean())
    original, _ = learning.paired(h)
    energy = float(((a - b) ** 2).sum())
    bound = (8.0 / 5.0) * (math.log(2) - mean)
    if abs(mean - float(original)) > 1e-11 or energy < bound - 1e-10:
        raise ArithmeticError("Score mismatch or invalid theoretical floor")
    return dict(
        moving=energy,
        lower=bound,
        slack=energy - bound,
        clears=mean < math.log(2) - 1e-10,
        loss=mean,
        ties=int((~unique).sum()),
        unique=correct,
        smallest_query=float(individual.min()),
    )


def aggregate(x):
    return dict(
        pairs=len(x),
        loss=np.mean([v["loss"] for v in x]).item(),
        movement=np.mean([v["moving"] for v in x]).item(),
        min_slack=min(v["slack"] for v in x),
        **{
            k: sum(v[k] for v in x)
            for k in (
                "clears",
                "ties",
                "unique",
                "first",
                "tied_first",
                "same",
                "all_eight",
            )
        },
    )


def contrast(rows):
    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape != (358,) or not np.isfinite(rows).all():
        raise ValueError("Wrong comparison panel")
    pairs = rows.reshape(179, 2).mean(1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    gap = pairs[rng.integers(len(pairs), size=(10000, len(pairs)))].mean(1)
    return dict(diff=float(pairs.mean()), ci=np.quantile(gap, [0.025, 0.975]).tolist())


def label_sets(group, forms, codec):
    sets = []
    for v in messages.VIEWS:
        candidates = forms[group["images"][v.first]["key"]][v.field]
        sets.append({codec.encode(s)[0] for s in candidates if s and s.strip()})
    return sets


def run(pin, result):
    tick = begin("geometry-result")
    torch.set_num_threads(1)
    code = plan(
        R / "geometry.py",
        R / "geometry_score.py",
        R / "grade.py",
        R / "messages.py",
        R / "metrics.py",
    )
    native = read("geometry", pin)
    first = read("result", result)
    if (
        first["freeze"] != native["freeze"]
        or native["arms"] != list(ARMS)
        or native["shape"] != list(g.SOURCES)
    ):
        raise ValueError("Wrong paired comparison")
    bank, arms, refs = grade.gold(first["freeze"], first["prior"])
    answers = grade.all_answers(bank, arms)
    cards = [r for r in bank.rows if r["topic"] == "form"]
    if g.grid(cards) != native["order"]:
        raise ValueError("Changed receipt order")
    values = load_file(c.check(g.PATH, native["states"]))
    if {k: list(v.shape) for k, v in values.items()} != native["tensors"]:
        raise ValueError("Wrong dimensions")
    scans = [x for x in bank.src["panel"] if x["topic"] == "form"]
    forms = grade.receipts(bank)
    codec = partner_bytes()
    rows = []
    for index, sample in enumerate(scans):
        indices = slice(8 * index, 8 * index + 8)
        labels = label_sets(sample, forms, codec)
        who = sample["key"], sample["lang"]
        scores = {}
        for i, a in enumerate(ARMS):
            original = [answers[a][r["row"]] for r in cards[indices]]
            actual = metrics.eight(original, refs[who])["correct"]
            both = {}
            for j, k in enumerate(g.SOURCES):
                report = analyze(values["hidden"][j, i, indices])
                ids = values["first"][j, i, indices].tolist()
                report.update(
                    first=sum(v in y for v, y in zip(ids, labels, strict=True)),
                    tied_first=int((values["ties"][j, i, indices] > 1).sum()),
                    same=sum(
                        v == y["feedback"][0]
                        for v, y in zip(ids, original, strict=True)
                    ),
                    all_eight=actual if j == 0 else 0,
                )
                both[k] = report
            scores[a] = both
        rows.append(
            dict(
                key=who[0],
                lang=who[1],
                missing=sum(not s for s in labels),
                scores=scores,
            )
        )
    if any(r["key"] != s["key"] for r, s in zip(rows[::2], rows[1::2], strict=True)):
        raise ValueError("Split the two languages")
    summary = {}
    for a in ARMS:

        def all_for(view):
            return [r["scores"][a][view] for r in rows]

        x, y = map(all_for, g.SOURCES)
        clean, empty = aggregate(x), aggregate(y)
        if clean["all_eight"] != sum(
            first["table"]["detail"]["form/" + k][a]["correct"] for k in ("en", "zh")
        ):
            raise ValueError("Wrong article score")
        del empty["all_eight"]
        summary[a] = dict(
            intact=clean,
            white=empty,
            white_minus_intact=contrast(
                [p["loss"] - q["loss"] for q, p in zip(x, y, strict=True)]
            ),
            all_eight_and_clears=sum(p["all_eight"] and p["clears"] for p in x),
        )
    close(
        "geometry-result",
        tick,
        bindings=code,
        protocol=native["protocol"],
        geometry=pin,
        result=result,
        rows=c.rows(E / "geometry.jsonl.gz", rows),
        summary=summary,
        missing=sum(x["missing"] for x in rows),
        n=len(cards),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
