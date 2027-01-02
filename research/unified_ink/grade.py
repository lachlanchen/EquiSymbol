"""Only after complete pixel replay, join the two original targets of each passage."""

from collections import defaultdict
from statistics import fmean
import sys
import numpy as np

from research.ink_pressure import reserve, study as prior, grade as ink
from research.paired_type import grade as word
from . import study as s, write, capture
from .study import c

SUMMARY = "summary.gz"
DRAWS = 10000
OLD = "previous"
PRIMARY = "strokes"
ARMS = (OLD, *write.TERMS)
KEYS = ("exact", "placed", "f1", "delivered")
COMP = (
    ("strokes", "previous"),
    ("strokes", "rows"),
    ("strokes", "other"),
    ("strokes", "typed"),
    ("rows", "typed"),
    ("typed", "previous_text"),
)


def measure(answer, body, truth, frame, boxes):
    delivered = bool(answer and answer["status"] == "answer")
    guess = answer["text"] if delivered else None
    expected = [body[a:b] for a, b in truth]
    yes, value = word.evaluate(guess, expected, "zh")
    hit = False
    if frame is not None and boxes is not None and yes:
        a, b = answer["interval"]
        fake = dict(
            stop="complete", word=None, answer=dict(text=guess), boxes=boxes[a:b]
        )
        hit = ink.marks(fake, body, truth, frame)[0]
    assert not hit or yes
    return dict(delivered=int(delivered), exact=int(yes), placed=int(hit), f1=value)


def count(captured, replies):
    base = prior.read("population", captured["population"])
    texts = reserve.inputs(base)
    labels = {r["id"]: r["targets"] for r in prior.rows(base, reserve.GOLD)}
    assert len(labels) == len(texts) == 128
    sites = {
        (r["mode"], r["i"], r["face"]): r["fields"]
        for r in s.rows(captured, capture.SOURCES)
    }
    valid = prior.read("check", captured["old"])
    record = prior.read("result", valid["result"])
    for r in prior.rows(record, ink.LOG):
        if (r["mode"], r["group"]) not in (("pressure", "intact"), ("typed", "typed")):
            continue
        plain = r["mode"] == "typed"
        for j, e in enumerate(r["events"]):
            yield dict(
                i=r["i"],
                ask=j,
                mode="previous_text" if plain else OLD,
                face="" if plain else r["view"].removesuffix("_original"),
                status="answer" if e["delivered"] else "failed",
                exact=int(e["exact"]),
                placed=0 if plain else int(r["placed"][j]),
                f1=e["f1"],
                delivered=int(e["delivered"]),
            )
    for r in s.rows(replies, write.ANSWERS):
        mode, face, i, q = r["mode"], r["face"], r["i"], r["ask"]
        doc = texts[i]
        body = doc["passage"]
        spans = labels[doc["id"]][q]
        frame = reserve.paper.centres(body, face) if mode in capture.CAMERAS else None
        field = sites[("strokes" if mode == "other" else mode), r["src"], face]["p"]
        assert field["packet"] == r["p"]
        v = measure(r["answer"], body, spans, frame, field["cuts"])
        yield dict(
            i=i,
            ask=q,
            mode=mode,
            face=face,
            status=r["missing"] or r["answer"]["status"],
            **v,
        )


def summary(rows, physical):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["i"], r["face"]].append(r)
    assert all(sorted(x["ask"] for x in v) == [0, 1] for v in pairs.values())

    def total(k):
        return sum(r[k] for r in rows)

    def both(k):
        return sum(all(x[k] for x in m) for m in pairs.values())

    return dict(
        n=len(rows),
        views=len(pairs),
        answered=total("delivered"),
        declined=sum(r["status"] == "declined" for r in rows),
        first=sum(r["exact"] for r in rows if r["ask"] == 0),
        second=sum(r["exact"] for r in rows if r["ask"] == 1),
        exact=total("exact"),
        located=total("placed") if physical else None,
        both=both("exact"),
        both_located=both("placed") if physical else None,
        f1=fmean(v["f1"] for v in rows),
    )


def delta(left, right, physical):
    ref = {(v["i"], v["ask"], v["face"]): v for v in right}
    assert len(right) == len(ref)
    data = defaultdict(list)
    for a in left:
        i = a["i"]
        b = ref[i, a["ask"], a["face"] if len(left) == len(right) else ""]
        data[i].append([a[k] - b[k] for k in KEYS])
    assert len(data) == 128
    change = np.asarray([data[i] for i in range(128)], float)
    assert change.shape in ((128, 2, 4), (128, 4, 4))
    unit = change.mean(1)
    at = np.random.Generator(np.random.PCG64(s.SEED)).integers(128, size=(DRAWS, 128))
    lo, hi = np.quantile(unit[at].mean(1), [0.025, 0.975], axis=0)
    return {
        k: dict(
            gain=int((change[:, :, i] > 0).sum()),
            loss=int((change[:, :, i] < 0).sum()),
            point=float(unit[:, i].mean()),
            low=float(lo[i]),
            high=float(hi[i]),
        )
        for i, k in enumerate(KEYS)
        if physical or k != "placed"
    }


def table(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"]].append(row)
    assert set(groups) == set(ARMS) | {"previous_text"}
    scores = {}
    for mode, vs in groups.items():
        geometry = mode in ("rows", "previous", "strokes")
        assert len(vs) == (256 if mode in ("typed", "previous_text") else 512)
        faces = sorted({v["face"] for v in vs})
        scores[mode] = dict(
            all=summary(vs, geometry),
            views={
                f: summary([v for v in vs if v["face"] == f], geometry)
                for f in faces
                if f
            },
        )
    assert (
        scores["previous"]["all"]["located"] == 104
        and scores["previous_text"]["all"]["exact"] == 109
    )
    comp = {
        a + "_vs_" + b: delta(
            groups[a], groups[b], scores[b]["all"]["located"] is not None
        )
        for a, b in COMP
    }

    def better(b):
        return all(comp["strokes_vs_" + b][k]["low"] > 0 for k in ("exact", "placed"))

    displaced = comp["strokes_vs_other"]["exact"]["low"] > 0
    return (
        scores,
        comp,
        dict(
            answers=better("previous"),
            images=better("rows"),
            source=displaced,
            qualified=displaced and better("previous"),
        ),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "reopen.py",
        prior.R / "grade.py",
        "research/paired_type/grade.py",
        "research/stream_camera/grade.py",
        "tests/test_unified_metrics.py",
        c.check(s.path("reopen"), pin),
    )
    release = s.read("reopen", pin)
    captured = s.read("capture", release["capture"])
    replies = s.read("answers", release["answers"])
    assert (
        replies["capture"] == release["capture"]
        and captured["old"] == capture.optics.CHECK
    )
    rows = list(count(captured, replies))
    scores, diffs, decision = table(rows)
    print({k: v["all"] for k, v in scores.items()}, decision, flush=True)
    files = {SUMMARY: c.rows(s.W / SUMMARY, rows)}
    s.finish(
        "result",
        t,
        b,
        reopen=pin,
        files=files,
        method=scores,
        paired=diffs,
        decision=decision,
        seed=s.SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
