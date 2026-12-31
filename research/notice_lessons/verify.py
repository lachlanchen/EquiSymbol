"""Independent EQG read, answer scoring and policy-weighted bootstrap recount."""

from collections import Counter, defaultdict
from functools import lru_cache
import string
import math
import re
import sys
from zipfile import ZipFile

import numpy as np
from radial.ilm.tokens import lexicon
from radial import stream_exchange as wire
from . import study as s, freeze
from .study import c


def normalize(v):
    kept = "".join(x for x in v.lower() if x not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", kept).split()


def matched(chars, boxes, truth):
    # Match actual crop candidates in order, with augmenting paths.
    points = [p for p in truth if p]
    pending = [
        q for q, c in zip(boxes, chars, strict=True) if c is None or not c.isspace()
    ]
    if not pending or not points:
        return 0
    edges = [
        [i for i, (x, y) in enumerate(points) if a <= x < b and d <= y < e]
        for a, d, b, e in pending
    ]
    owner = {}

    def add(k, visited):
        for i in edges[k]:
            if i in visited:
                continue
            visited.add(i)
            if i not in owner or add(owner[i], visited):
                owner[i] = k
                return True
        return False

    for k in range(len(edges)):
        add(k, set())
    return int(5 * len(owner) >= 4 * max(len(pending), len(points)))


def statistics(chars, item, photo, refs, u):
    ok = item and "answer" in item
    exact = located = 0
    f1 = 0.0
    if ok:
        ws = normalize("".join(v if v is not None else "�" for v in chars))
        have = Counter(ws)
        for i, j in refs["spans"]:
            ts = normalize(u["page"][i:j])
            gold = Counter(ts)
            hit = sum(min(v, have[t]) for t, v in gold.items())
            denom = len(ws) + len(ts)
            f1 = max(f1, (2 * hit / denom if denom else 1.0))
            if ws != ts:
                continue
            exact = 1
            if item["action"] == "quote":
                if photo:
                    located |= matched(chars, item["boxes"], refs["centres"][i:j])
                else:
                    located |= int(item["start"] == i and item["stop"] == j)
    return dict(
        answered=int(bool(ok)),
        marks=len(chars),
        over96=int(len(chars) > 96),
        known=int(bool(ok) and None not in chars),
        exact=exact,
        f1=f1,
        located=located,
        word_elsewhere=exact - located,
    )


def verify_records(ledger, panel, replies, answers):
    joint = lexicon()

    @lru_cache(192)
    def chars(key):
        raw = answers.read(key + ".eqg")
        assert c.digest(raw) == key
        packet = wire.loads(raw, joint, pixels=32_000_000)
        cells = joint.read(packet).cells.cells
        result = tuple(joint.known(g) for g in cells)
        return result

    checked = []
    cursor = iter(ledger)
    for mode in ("pictured", "typed"):
        n = 0
        for k, u in zip(
            s.rows(panel, "keys.gz"), s.rows(panel, "inputs.gz"), strict=True
        ):
            p = next(replies)
            r = next(cursor)
            assert (
                p["view"] == r["view"] == mode
                and k["id"] == u["id"] == p["id"] == r["id"]
            )
            assert r["seen"] == k["seen"] and r["group"] == k["group"]
            assert r["long"] == (min(y - x for x, y in k["spans"]) > 96)
            assert r["ready"] == (p["status"] == "ok")
            arms = {}
            for a in ("original", "initial", "limited", "small", "full"):
                d = p.get("arms", {}).get(a, {})
                symbols = chars(d["answer"]) if "answer" in d else ()
                arms[a] = statistics(symbols, d, mode == "pictured", k, u)
            assert arms == r["arms"]
            checked.append(dict(r, arms=arms))
            n += 1
        assert n == 3809
    assert next(cursor, None) is next(replies, None) is None
    return checked


def verify_slices(checked, result):
    largest = 0.0
    bounds = 0

    def equal(x, y):
        nonlocal largest
        largest = max(largest, abs(x - y))
        assert math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-12)

    for mode, groups in result.items():
        for name, table in groups.items():
            by_title = defaultdict(list)
            for r in checked:
                long = r["long"]
                seen = r["seen"]
                uses = [
                    "all",
                    "long" if long else "short",
                    "seen" if seen else "unseen",
                ]
                if long and not seen:
                    uses.append("unseen_long")
                if r["view"] == mode and name in uses:
                    by_title[r["group"]].append(r)
            keys = sorted(by_title)
            assert len(keys) == table["policies"]
            n = sum(len(by_title[key]) for key in keys)
            assert n == table["n"]
            if not keys:
                continue
            assert (
                sum(r["ready"] for k in keys for r in by_title[k]) == table["available"]
            )
            mean = {}
            for arm, summary in table["table"].items():
                for what, value in summary["total"].items():
                    full = [
                        math.fsum(r["arms"][arm][what] for r in by_title[k])
                        for k in keys
                    ]
                    total = math.fsum(full)
                    means = np.array(
                        [v / len(by_title[k]) for v, k in zip(full, keys, strict=True)]
                    )
                    mean[arm, what] = means
                    equal(total, value)
                    equal(total / n, summary["questions"][what])
                    equal(math.fsum(means) / len(keys), summary["policy"][what])
            draw = np.random.default_rng(30270426).choice(
                len(keys), size=(10000, len(keys))
            )
            freq = np.array([np.bincount(x, minlength=len(keys)) for x in draw])
            for arm in ("original", "initial", "full", "limited"):
                for what in ("exact", "f1", "located"):
                    diff = mean["small", what] - mean[arm, what]
                    scores = np.sort(freq @ diff / len(keys))

                    def percentile(p):
                        k = 9999 * p
                        i = int(k)
                        return scores[i] + (k - i) * (scores[i + 1] - scores[i])

                    observed = [
                        math.fsum(diff) / len(keys),
                        percentile(0.025),
                        percentile(0.975),
                    ]
                    for x, y in zip(
                        observed, table["small_minus"][arm][what], strict=True
                    ):
                        equal(x, y)
                    bounds += 1
    return float(largest), bounds


def decision(summary):
    d = summary["pictured"]
    m = d["all"]["table"]["small"]["policy"]["f1"]
    u = d["unseen"]["table"]["small"]["policy"]["f1"]
    x = d["all"]["small_minus"]
    available = (
        m >= 0.45
        and u >= 0.35
        and x["original"]["f1"][1] > 0
        and x["initial"]["f1"][1] > 0
        and x["initial"]["located"][1] > 0
        and x["full"]["f1"][1] > -0.03
    )
    extend = (
        d["long"]["table"]["small"]["total"]["over96"] > 9
        and d["long"]["small_minus"]["limited"]["f1"][1] > 0
    )
    return available, extend


def main(pin):
    t, b = s.begin("check", s.R / "verify.py", s.path("result"), s.R / "freeze.py")
    result = s.read("result", pin)
    doc, panel = freeze.confirm(result["freeze"])
    assert result["verified"] and result["keys"] == panel["files"]["keys.gz"]
    with ZipFile(s.file(doc, "replies.zip")) as archive:
        rows = verify_records(
            s.rows(result, "grades.gz"),
            panel,
            iter(s.rows(doc, "predictions.gz")),
            archive,
        )
    maximum, count = verify_slices(rows, result["summary"])
    a, h = decision(result["summary"])
    assert a == result["available"] and h == result["range_improved"]
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        records=len(rows),
        replies=len(rows) * 5,
        intervals=count,
        available=a,
        range_improved=h,
        max_error=maximum,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
