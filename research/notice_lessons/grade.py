"""Held policy comparison. Gold offsets enter only after both media are closed."""

from collections import Counter
from functools import lru_cache
import re
import string
import sys
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import study as s, freeze
from .study import c

METRICS = (
    "exact",
    "f1",
    "located",
    "word_elsewhere",
    "over96",
    "known",
    "answered",
    "marks",
)
SLICES = ("all", "short", "long", "seen", "unseen", "unseen_long")
CONTROLS = ("original", "initial", "limited", "full")


def normalize(text):
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(?:an|the|a)\b", " ", clean).split()


def quality(pred, ref):
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    return 2 * common / (len(pred) + len(ref))


def located(chars, boxes, centres):
    keep = np.array(
        [b for b, t in zip(boxes, chars, strict=True) if t is None or not t.isspace()]
    )
    points = np.asarray([p for p in centres if p is not None])
    n, m = len(keep), len(points)
    need = (4 * max(n, m) + 4) // 5
    if not n or not m or min(n, m) < need:
        return False
    a, b, r, d = keep.T
    x, y = points.T
    hits = (a[:, None] <= x) & (x < r[:, None]) & (b[:, None] <= y) & (y < d[:, None])
    assignment = maximum_bipartite_matching(csr_matrix(hits), perm_type="column")
    return np.count_nonzero(assignment >= 0) >= need


def compare(answer, read, refs, centres, media):
    if not answer or "answer" not in answer:
        return dict.fromkeys(METRICS, 0)
    packet = read(answer["answer"])
    chars = packet.characters
    words = normalize("".join(v if v is not None else "�" for v in chars))
    exact = address = 0
    f1 = 0.0
    for (i, j), r in refs:
        f1 = max(f1, quality(words, r))
        if words == r:
            exact = 1
            if answer["action"] != "quote":
                continue
            if media == "typed":
                valid = (answer["start"], answer["stop"]) == (i, j)
            else:
                valid = located(chars, answer["boxes"], centres[i:j])
            address = max(address, int(valid))
    return dict(
        exact=exact,
        f1=f1,
        located=address,
        word_elsewhere=exact - address,
        over96=int(len(chars) > 96),
        known=int(not packet.unidentified),
        answered=1,
        marks=len(chars),
    )


def open_cases(pin):
    doc, panel = freeze.confirm(pin)
    sources = list(s.rows(panel, "inputs.gz"))
    keys = list(s.rows(panel, "keys.gz"))
    assert len(sources) == len(keys) == 3809
    preds = iter(s.rows(doc, "predictions.gz"))
    for media in s.VIEWS:
        for j, (u, k) in enumerate(zip(sources, keys, strict=True)):
            p = next(preds)
            assert (
                p["view"] == media
                and u["id"] == k["id"] == p["id"]
                and u["i"] == k["i"] == p["i"] == j
            )
            yield u, k, p
    assert next(preds, None) is None


def ledger(pin, z):
    joint = lexicon()

    @lru_cache(256)
    def read(k):
        payload = z.read(k + ".eqg")
        assert c.digest(payload) == k
        return Carrier.receive(joint, payload)

    for u, k, p in open_cases(pin):
        refs = [((i, j), normalize(u["page"][i:j])) for i, j in k["spans"]]
        long = all(j - i > 96 for (i, j), _ in refs)
        items = {
            a: compare(p.get("arms", {}).get(a), read, refs, k["centres"], p["view"])
            for a in s.ARMS
        }
        yield dict(
            id=u["id"],
            i=u["i"],
            view=p["view"],
            group=k["group"],
            seen=k["seen"],
            long=long,
            ready=p["status"] == "ok",
            arms=items,
        )


def summarize(items):
    n = len(items)
    if not n:
        return dict(n=0, policies=0)
    values = np.asarray(
        [[[r["arms"][a][m] for m in METRICS] for a in s.ARMS] for r in items]
    )
    titles = np.array([r["group"] for r in items])
    names = sorted(set(titles))
    avg = np.array([values[titles == k].mean(0) for k in names])
    by_policy = avg.mean(0)
    totals = values.sum(0)
    table = {}
    for i, k in enumerate(s.ARMS):
        table[k] = dict(
            total=dict(zip(METRICS, totals[i].tolist(), strict=True)),
            policy=dict(zip(METRICS, by_policy[i].tolist(), strict=True)),
            questions=dict(zip(METRICS, (totals[i] / n).tolist(), strict=True)),
        )
    draw = np.random.Generator(np.random.PCG64(s.SEED)).integers(
        len(names), size=(s.DRAWS, len(names))
    )
    effects = {}
    for k in CONTROLS:
        change = avg[:, s.ARMS.index("small"), :3] - avg[:, s.ARMS.index(k), :3]
        diff = change.mean(0)
        q = np.quantile(change[draw].mean(1), [0.025, 0.975], axis=0)
        effects[k] = {
            m: [float(x), float(a), float(b)]
            for m, x, (a, b) in zip(METRICS, diff, q.T)
        }
    return dict(
        n=n,
        policies=len(names),
        available=sum(r["ready"] for r in items),
        table=table,
        small_minus=effects,
    )


def summary(events):
    report = {}
    for media in s.VIEWS:
        rows = [r for r in events if r["view"] == media]
        assert len(rows) == 3809
        report[media] = dict(
            all=summarize(rows),
            long=summarize([r for r in rows if r["long"]]),
            short=summarize([r for r in rows if not r["long"]]),
            seen=summarize([r for r in rows if r["seen"]]),
            unseen=summarize([r for r in rows if not r["seen"]]),
            unseen_long=summarize([r for r in rows if not r["seen"] and r["long"]]),
        )
    return report


def gates(rep):
    d = rep["pictured"]
    m = d["all"]
    diff = m["small_minus"]
    short = dict(
        f1=m["table"]["small"]["policy"]["f1"] >= 0.45,
        original=diff["original"]["f1"][1] > 0,
        initial=diff["initial"]["f1"][1] > 0,
        location=diff["initial"]["located"][1] > 0,
        full=diff["full"]["f1"][1] > -0.03,
        unseen=d["unseen"]["table"]["small"]["policy"]["f1"] >= 0.35,
    )
    long = d["long"]
    tail = dict(
        generated=long["table"]["small"]["total"]["over96"] >= 10,
        limited=long["small_minus"]["limited"]["f1"][1] > 0,
    )
    return short, tail


def main(pin):
    t, b = s.begin("result", s.path("freeze"), s.R / "grade.py", s.R / "freeze.py")
    doc, panel = freeze.confirm(pin)
    with ZipFile(s.file(doc, "replies.zip")) as z:
        events = list(ledger(pin, z))
    key = "grades.gz"
    files = {key: c.rows(s.W / key, events)}
    res = summary(events)
    a, h = gates(res)
    s.finish(
        "result",
        t,
        b,
        freeze=pin,
        files=files,
        summary=res,
        seed=s.SEED,
        keys=panel["files"]["keys.gz"],
        draws=s.DRAWS,
        gates=a,
        range_gates=h,
        available=all(a.values()),
        range_improved=all(h.values()),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
