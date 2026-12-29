"""Independently recover page edit distances, decisions and paired intervals."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from io import BytesIO
import math
import re
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph
from research.answer_transfer.verify import crop_coverage

from . import study as s, pictures as p, write as w, grade as g, seal
from .study import c


def distance(pattern, x):
    """Myers' bit-parallel recurrence, one arbitrary precision word."""
    if len(pattern) == 0:
        return len(x)
    where = defaultdict(int)
    for i, char in enumerate(pattern):
        where[char] |= 1 << i
    plus, minus, cost = -1, 0, len(pattern)
    last = 1 << (cost - 1)
    for char in x:
        hit = where[char]
        trial = hit | minus
        spread = (((hit & plus) + plus) ^ plus) | hit
        up = minus | ~(spread | plus)
        down = plus & spread
        cost += int(bool(up & last)) - int(bool(down & last))
        up = 1 | (up << 1)
        plus = (down << 1) | ~(trial | up)
        minus = up & trial
    return cost


def collapse(x):
    return re.sub(r"\s+", "", x or "")


def proof(e, entry, paper, markers, chars, tape):
    truth = e["passage"]
    if not tape:
        matrix = np.empty((0, 6), np.int32)
    else:
        assert c.digest(tape) == entry["optical"]
        matrix = np.frombuffer(tape, "<i4").reshape(-1, 6)
    values = []
    decoded = None
    for x, y, r, b, label, ins in matrix.tolist():
        if label < 0:
            if decoded is None:
                decoded = Image.open(BytesIO(paper)).convert("RGBA")
            answer = lexicon().known(Glyph.from_image(decoded.crop((x, y, r, b))))
        else:
            answer = chars[label]
        values.append(answer or chr(0))
    transcript = "".join(values)
    clean = collapse(truth)
    known = collapse(transcript)
    edges = {}
    for idx in range(len(truth) - 1):
        first, last = markers[idx].center[1], markers[idx + 1].center[1]
        if first != last and (not truth[idx].strip() or not truth[idx + 1].strip()):
            edges[first + last] = False
    count = 0
    for z in np.flatnonzero(matrix[:, 5]):
        prev, nxt = matrix[z - 1], matrix[z + 1]
        for y in edges:
            if not edges[y] and prev[1] + prev[3] < y <= nxt[1] + nxt[3]:
                edges[y] = True
                break
        count += 1
    return dict(
        read=len(values),
        holes=values.count(chr(0)),
        marks=len(truth),
        visible=len(clean),
        edits=distance(truth, transcript),
        ink_edits=distance(clean, known),
        inserted=count,
        good_gaps=sum(edges.values()),
        bad_gaps=count - sum(edges.values()),
        missed_gaps=len(edges) - sum(edges.values()),
    )


def verify(book, released, truth, src):
    earlier = seal.reference("joint")
    large = seal.reference("general")
    files = {k: s.rows(v, w.files(k)[0]) for k, v in released.items()}
    fonts = {k: (p.printing.Print(k), p.Other(k)) for k in s.LANG}
    chars = [lexicon().known(x) for x in seal.basis()]
    evaluated = {}
    count = Counter()
    with ExitStack() as stack:
        archive = {
            k: stack.enter_context(ZipFile(s.file(v, w.files(k)[1])))
            for k, v in released.items()
            if k in s.ARMS
        }
        for qi, (r, target) in enumerate(
            zip(s.rows(book, p.INDEX), s.rows(truth, "targets.gz"), strict=True)
        ):
            assert r["id"] == target["id"]
            text = r["passage"]
            acceptable = {collapse(text[a:b]) for a, b in target["sites"]} - {""}
            for view, (raw, size, letters, _) in p.sheets(
                *fonts[r["language"]], text
            ).items():
                given = next(src)
                assert (
                    given["id"],
                    given["group"],
                    given["language"],
                    given["panel"],
                    given["absent"],
                    given["view"],
                ) == (
                    r["id"],
                    r["group"],
                    r["language"],
                    r["panel"],
                    not target["sites"],
                    view,
                )
                vis = {i for i, k in enumerate(letters) if k.ink.size}
                assert set(given["laws"]) == set(
                    w.METHODS if view == "clean" else s.ARMS
                )
                for k, v in given["laws"].items():
                    if k in s.ARMS or given["panel"] == "further":
                        row = next(files[k])
                        count["calls"] += 1
                    else:
                        row = (
                            large[r["id"], "clean"]
                            if k == "general"
                            else earlier[r["id"], "typed"]
                        )
                        count["reused"] += 1
                    assert row["id"] == r["id"] and row["question"] == c.digest(
                        r["question"]
                    )
                    assert row["image"] == c.digest(text if k == "typed" else raw)
                    big = k == "general"
                    rec = row.get("record", {})
                    cap = rec.get("stop") == "cap"
                    dropped = bool(row["failure"])
                    ok = not dropped and (not big or bool(rec["valid"] and not cap))
                    answer = rec.get("text") if big else row.get("spelling")
                    no = ok and (answer.strip() == "?" if big else not row["released"])
                    exact = ok and collapse(answer) in acceptable and not (big and no)
                    place = False
                    if not big and ok and target["sites"]:
                        if k == "typed":
                            place = [row["left"], row["right"]] in target["sites"]
                        else:
                            actual = (
                                set(crop_coverage(size, letters, row["boxes"])) & vis
                            )
                            place = bool(actual) and any(
                                actual == (vis & set(range(a, b)))
                                for a, b in target["sites"]
                            )
                            count["coverage"] += 1
                    check = dict(
                        ok=ok,
                        failure=dropped,
                        cap=cap,
                        offered=ok and not no,
                        declined=no,
                        exact=exact,
                        location=place,
                        seconds=row["elapsed"],
                        windows=len(row.get("rows", [])),
                    )
                    if k in s.ARMS:
                        key = k, r["group"], view
                        token = row.get("optical")
                        if key not in evaluated:
                            value = proof(
                                r,
                                row,
                                raw,
                                letters,
                                chars,
                                archive[k].read(token) if token else None,
                            )
                            evaluated[key] = (token, value)
                            count["marks"] += value["marks"]
                        h, check["visual"] = evaluated[key]
                        assert h == token
                    assert check == v, (k, qi, view)
                    count["votes"] += 1
            if qi % 64 == 63:
                print(qi + 1, len(evaluated), flush=True)
    assert next(src, None) is None and all(
        next(v, None) is None for v in files.values()
    )
    assert count["calls"] == sum(v["calls"] for v in released.values())
    count["page_comparisons"] = len(evaluated)
    return dict(count)


def pair(a, b):
    return dict(
        positive=a["exact"] * a["offered"],
        negative=int(b["declined"]),
        balanced=(a["exact"] * a["offered"] + b["declined"]) * 0.5,
        location=a["location"] * a["offered"],
        together=a["exact"] * a["offered"] * b["declined"],
        both_location=a["location"] * a["offered"] * b["declined"],
        failures=a["failure"] + b["failure"],
        caps=a["cap"] + b["cap"],
        seconds=a["seconds"] + b["seconds"],
        windows=a["windows"] + b["windows"],
        released=a["offered"] + b["offered"],
        multi=int(a["windows"] > 1) + int(b["windows"] > 1),
        cut=int(a["exact"] and not a["offered"]),
        proposed=int(a["exact"]),
        proposals=int(a["exact"]),
        **a.get("visual", {}),
    )


def recalc(data, summary, errors):
    rng = np.random.default_rng(30270101)
    n = len(data)
    assert summary["n"] == n
    groups = sorted(data)
    plan = np.vstack([np.arange(n), rng.choice(n, (10000, n), replace=True)])
    complete = {}

    def check(y, r):
        if not np.isfinite(y[0]):
            assert r is None
            return
        errors.append(abs(float(r["value"]) - y[0]))
        if np.all(np.isfinite(y)):
            lo, hi = np.percentile(y[1:], [2.5, 97.5])
            errors.extend(abs(np.asarray(r["interval"]) - [lo, hi]).tolist())
        else:
            assert r["interval"] is None

    for arm, method in summary["methods"].items():
        joined = [pair(data[k][False][arm], data[k][True][arm]) for k in groups]
        samples = {}
        for name, x in method["totals"].items():
            y = np.array([row[name] for row in joined], np.float64)[plan].sum(axis=1)
            assert math.isclose(y[0], x, rel_tol=1.0e-12, abs_tol=1.0e-11)
            samples[name] = y
        actual = {}
        for key, z in method["estimates"].items():
            with np.errstate(divide="ignore", invalid="ignore"):
                if key == "edit":
                    v = samples["edits"] / samples["marks"]
                elif key == "ink":
                    v = samples["ink_edits"] / samples["visible"]
                elif key == "retention":
                    v = samples["positive"] / samples["proposals"]
                elif key == "seconds":
                    v = samples[key]
                else:
                    v = samples[key] / n
            actual[key] = v
            check(v, z)
        complete[arm] = actual
    for key, cases in summary["paired"].items():
        a, b = key.split("-")
        for k, r in cases.items():
            if k == "speed":
                y = complete[b]["seconds"] / complete[a]["seconds"]
            else:
                y = complete[a][k] - complete[b][k]
            check(y, r)
            if "wins" in r:
                diff = [
                    pair(v[False][a], v[True][a])[k] - pair(v[False][b], v[True][b])[k]
                    for v in data.values()
                ]
                assert (
                    sum(t > 0 for t in diff) == r["wins"]
                    and sum(t < 0 for t in diff) == r["losses"]
                )


def decision(result):
    tests = result["stats"]["further"]

    def low(p, k):
        return p[k]["interval"][0]

    def high(p, k):
        return p[k]["interval"][1]

    h = tests["en"]["clean"]
    a = h["methods"]["region"]["totals"]
    ref = h["methods"]["original"]["totals"]
    prior = h["paired"]["region-original"]
    whole = h["n"]
    en = result["panels"]["en"]
    primary = bool(
        en
        and min(low(prior, k) for k in ("positive", "balanced")) > 0
        and low(prior, "negative") > -0.05
        and a["positive"] + a["negative"] > whole
        and min(a["positive"], a["negative"]) * 4 >= whole
        and a["positive"] * 4 >= a["proposals"] * 3
        and a["edits"] < ref["edits"]
        and a["ink_edits"] < ref["ink_edits"]
    )
    optional = bool(
        primary
        and result["panels"]["zh"]
        and all(
            low(t["paired"]["region-original"], "positive") > 0
            for v, t in tests["en"].items()
            if v != "clean"
        )
        and all(
            low(t["paired"]["region-original"], k) > -0.05
            for t in tests["zh"].values()
            for k in ("positive", "negative")
        )
    )
    q = h["paired"]["region-point"]
    region = bool(en and low(q, "positive") > 0 and high(q, "ink") < 0)
    f = h["paired"]["flow-original"]
    spaces = bool(
        en
        and low(f, "balanced") > 0
        and h["methods"]["flow"]["totals"]["edits"] < ref["edits"]
    )
    speed = {}
    for language, panels in tests.items():
        key = panels["clean"]["paired"]["region-general"]
        speed[language] = (
            result["panels"][language]
            and low(key, "speed") > 100
            and min(low(key, k) for k in ("positive", "negative", "balanced")) > -0.05
        )
    return dict(
        primary=primary,
        optional=optional,
        spaces=spaces,
        region=region,
        speed=speed,
        hundred=all(speed.values()),
    )


def main(pin):
    t, b = s.begin(
        "check",
        s.path("result"),
        s.R / "check.py",
        s.R / "grade.py",
        s.R / "estimates.py",
        "research/answer_transfer/verify.py",
        s.R / "write.py",
        s.R / "seal.py",
    )
    r = s.read("result", pin)
    check, book, runs, labels = g.inputs(r["seal"])
    rows = list(s.rows(r, g.GRADES))
    audit = verify(book, runs, labels, iter(rows))
    buckets = defaultdict(lambda: defaultdict(dict))
    for item in rows:
        dest = buckets[item["panel"], item["language"], item["view"]][item["group"]]
        assert item["absent"] not in dest
        dest[item["absent"]] = item["laws"]
    errors = []
    for (panel, language, v), bucket in buckets.items():
        recalc(bucket, r["stats"][panel][language][v], errors)
    assert max(errors) < 1.0e-9
    answer = decision(r)
    assert check["verified"] and all(r["decision"][k] == v for k, v in answer.items())
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        decision=answer,
        audit=audit,
        max_drift=float(max(errors)),
        values=len(errors),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
