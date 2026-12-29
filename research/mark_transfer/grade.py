"""Only the closed seven-answer archive can meet the original development text."""

from collections import Counter
import sys
import numpy as np

from research.document_eye import grade as old
from . import study as h, write as w, seal
from .study import c

SCORES = "grades.gz"
ARMS = (*h.ARMS, "ink96")
QUALITY = ("lcs", "normalized", "literal")
TIME = ("through_output", "front", "total", "writer")
TESTS = (
    ("field", "image"),
    ("field", "off"),
    ("field", "moved"),
    ("field", "other_q"),
    ("field", "other_p"),
    ("field", "ink"),
    ("image", "ink"),
    ("off", "image"),
    ("ink", "ink96"),
)


def originals(pin):
    freeze = h.read("seal", pin)
    released = h.read("write", freeze["write"])
    assert (
        freeze["verified"]
        and freeze["replies"] == released["files"]
        and freeze["reservation"] == released["reservation"]
    )
    assert (
        freeze["fit"] == released["fit"]
        and freeze["counts"]["calls"] == released["calls"]
    )
    roster, items = h.sources(freeze["reservation"])
    ledger = list(h.rows(released, w.LOG))
    records = []
    shorter = list(h.rows(freeze, seal.SHORT))
    for i, (item, entry, tail) in enumerate(zip(items, ledger, shorter, strict=True)):
        key = w.name(i)
        row = w.record(h.W / key, released["files"][key], released["stamp"])
        assert (
            released["files"][key] == entry["digest"]
            and row["source"] == item["sha"]
            and row["index"] == entry["index"] == tail["index"] == i
        )
        assert set(row["arms"]) == set(h.ARMS)
        assert (
            tail["answer"]["feedback"] == row["arms"]["ink"]["answer"]["feedback"][:96]
        )
        records.append(row)
    return roster, items, records, shorter


def grade(answer, reference):
    text = answer["text"]
    result = old.evaluate(text if answer["valid"] else "", reference, 0, 0, 0)
    return {k: result[k] for k in QUALITY} | dict(
        chars=len(text or ""),
        decision_count=len(answer["feedback"]),
        cap=int(answer["stop"] == "cap"),
        valid=int(answer["valid"]),
        stop=answer["stop"],
        readable=int(text is not None),
    )


def evaluate(row, short, answer):
    target = "".join(answer["answer"])
    scores = {}
    for name in h.ARMS:
        view = w.scenario(name)[0]
        a = row["arms"][name]
        t = a["seconds"]
        front = row["views"][view]["seconds"]["front"]
        whole = a["through_output_s"]
        assert 0 < t["respond"] <= t["total"] <= whole and front >= 0
        scores[name] = grade(a["answer"], target) | dict(
            through_output=whole, writer=t["respond"], front=front, total=whole + front
        )
    scores["ink96"] = grade(short["answer"], target)
    return dict(
        index=row["index"],
        source=row["source"],
        answer=c.digest(target),
        length=len(old.normalize(target)),
        characters=len(target),
        parts=len(answer["answer"]),
        arms=scores,
    )


def difference(a, b, matrix):
    contrasts = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    samples = contrasts[matrix].mean(axis=1)
    return dict(
        mean=float(contrasts.mean()),
        interval=np.quantile(samples, [0.025, 0.975]).tolist(),
        better=int((contrasts > 0).sum()),
        worse=int((contrasts < 0).sum()),
    )


def summarize(rows):
    columns = {k: [r["arms"][k] for r in rows] for k in ARMS}
    out = {}
    for k, v in columns.items():
        sums = {
            m: sum(x[m] for x in v)
            for m in (
                "normalized",
                "literal",
                "valid",
                "cap",
                "decision_count",
                "readable",
                "chars",
            )
        }
        aggregate = ("lcs",) + (() if k == "ink96" else TIME)
        stats = {m: float(np.mean([x[m] for x in v])) for m in aggregate}
        out[k] = sums | stats | dict(stops=dict(Counter(x["stop"] for x in v)))
        if k != "ink96":
            out[k]["p50_p95"] = np.percentile(
                [x["total"] for x in v], [50, 95]
            ).tolist()
    n = len(rows)
    indices = np.random.Generator(np.random.PCG64(h.SEED)).integers(n, size=(10000, n))
    pairs = {}
    for name, other in TESTS:
        metrics = QUALITY + ("cap",) + (() if other == "ink96" else ("total",))
        pairs[f"{name}-{other}"] = {
            metric: difference(
                [x[metric] for x in columns[name]],
                [x[metric] for x in columns[other]],
                indices,
            )
            for metric in metrics
        }
    return out, pairs


def decision(summary, pairs):
    def wins(a, b):
        return pairs[a + "-" + b]["lcs"]["interval"][0] > 0

    def ready(a):
        return (
            wins(a, "ink") and summary[a]["normalized"] >= summary["ink"]["normalized"]
        )

    spatial = all(wins("field", control) for control in ("image", "off", "moved"))
    held = all(wins("field", control) for control in ("other_q", "other_p"))
    field = ready("field") and held
    image = ready("image")
    release = "field" if spatial and field else ("image" if image else None)
    return dict(
        spatial=spatial, exchanges=held, field=field, image=image, available=release
    )


def main(pin):
    t, b = h.start(
        "result",
        h.R / "grade.py",
        h.R / "seal.py",
        h.R / "write.py",
        h.path("seal"),
        h.path("write"),
        h.path("fit"),
        h.z.R / "grade.py",
    )
    roster, items, records, shorter = originals(pin)
    answers = old.truth(roster, items)
    rows = [evaluate(row, shorter[i], answers[i]) for i, row in enumerate(records)]
    files = {SCORES: c.rows(h.W / SCORES, rows)}
    assert rows == list(h.rows(dict(files=files), SCORES))
    out, pairs = summarize(rows)
    result = decision(out, pairs)
    print(result, len(rows), flush=True)
    h.publish(
        "result",
        t,
        b,
        seal=pin,
        files=files,
        summary=out,
        intervals=pairs,
        decision=result,
        n=len(rows),
        parts=sum(r["parts"] for r in rows),
        multiple=sum(r["parts"] > 1 for r in rows),
        lengths=np.percentile(
            [r["length"] for r in rows], [0, 25, 50, 75, 90, 95, 100]
        ).tolist(),
        seed=h.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
