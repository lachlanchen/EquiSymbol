"""Verify routing, saved posterior trajectories and pixel-exact source cuts."""

from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from research.shared_turns import seal as compare
from research.turn_memory import seal as earlier
from . import emit as e, study as s, project
from .study import c

PARENT = "c79c5855358d3c69623228cf379a000eb6658e659794b9c7b093f00b505e7ae4"
PREVIOUS = {
    "joint": "6f853510dc0c1fc1ce0ade2023456b85b2798f3e78b68e96c17e610611514aa3",
    "motion": "e7d9db406f2a5c76c2fa0aa24890820449b8c7d8758b294f7c01f69758d6b12e",
}
BODY = (
    "kind",
    "word",
    "start",
    "stop",
    "boxes",
    "original",
    "display",
    "text",
    "failure",
    "n",
    "question",
    "context",
    "history",
)
WINDOW = ("start", "stop", "word", "reject")
PHYSICAL = ("media", "query", "n", "optical", "input", "failure", "logit")
EXPECTED = {
    "clean": 2396,
    "coqa": 7983,
    "archive": 400,
    "substitute": 2396,
    "jpeg": 2396,
}


def sources(pins):
    docs = {}
    for arm in e.ARMS:
        doc = s.read("read-" + arm, pins[arm])
        assert (
            doc["arm"] == arm
            and doc["roster"] == e.ROSTER
            and doc["cuts"] == list(e.previous.cuts())
        )
        params, bind = e.contents(doc["pack"], arm)
        assert params == doc["parameters"] and bind.items() <= doc["bindings"].items()
        for k in doc["files"]:
            s.file(doc, k)
        docs[arm] = doc
    assert len({r["pack"] for r in docs.values()}) == 1
    return docs


def scan(doc, policy, view):
    return s.rows(doc, doc["stage"] + "/" + policy + "-" + view + ".gz")


def stars(courses):
    marks = defaultdict(int)
    roster = defaultdict(list)
    for name, i in courses:
        ordinal = marks[name]
        marks[name] += 1
        h = c.digest("conditional/signal/%s/%d" % (name, ordinal))
        roster[name == "zh"].append((h, (name, i)))
    result = {}
    for entries in roster.values():
        ordered = [x for _, x in sorted(entries)]
        result.update(zip(ordered, ordered[1:] + ordered[:1], strict=True))
    assert marks["coqa"] == 500 and len(result) == len(courses)
    return result


def material():
    kinds, paths = project.alphabet()
    alphabet = {x: i + 1 for i, x in enumerate(c.read(paths[0])["hashes"])}
    known = (
        earlier.BookInput("trained").stream(" ").blind().cells + earlier.press().cells
    )
    vocabulary = np.asarray(
        [
            alphabet.get(c.digest(g.rgba), 0) if g.width == g.height == 32 else 0
            for g in known
        ]
        + [0],
        np.uint16,
    )
    return kinds, known, vocabulary


def baseline(policy, view):
    if view == "coqa" and policy in PREVIOUS:
        d = earlier.s.read("read-" + policy, PREVIOUS[policy])
        return earlier.rows(d, "clean")
    if view == "clean" and policy == "joint":
        d = compare.s.read("read-joint", PARENT)
        return compare.rows(d, view)


@torch.inference_mode()
def inspect(doc, assets):
    kinds, register, vocabulary = assets
    selector = e.u.cw.Condition().eval()
    selector.load_state_dict(
        e.u.t.load(
            e.u.t.checked(s.W / e.pack.fit.WEIGHTS, doc["parameters"]["condition"])
        )
    )
    result = {}
    reference = {}
    observed = {}
    inventory = set()
    scores = {}
    blank = object()
    with ZipFile(s.file(doc, doc["stage"] + "/packets.zip")) as z:

        def read(key):
            data = z.read(key)
            assert c.digest(data) == key
            inventory.add(key)
            return data

        @lru_cache(maxsize=96)
        def get(key):
            return earlier.Carrier.receive(earlier.lexicon(), read(key))

        for policy, view in e.plans(doc["arm"]):
            name = policy + "-" + view
            old = baseline(policy, view)
            rows = iter(scan(doc, policy, view))
            report = Counter()
            swaps = stars(reference) if policy == "displaced" else {}
            total = 0.0
            for i, j, scope, linked, photo, questions in e.previous.cases(
                e.ROSTER, view
            ):
                key = e.panel(view, scope), i
                pair = swaps.get(key)
                page_hash = c.digest(photo) if photo is not None else None
                mark = signal = data = image = None
                past = last = route = None
                cumulative = 0.0
                seen = 0
                report["pages"] += 1
                if policy == "input" and view in e.ORIGINAL:
                    assert key not in reference
                    reference[key] = []
                for turn, q in enumerate(questions):
                    r = next(rows)
                    assert tuple(
                        r[x]
                        for x in (
                            "i",
                            "turn",
                            "mode",
                            "policy",
                            "media",
                            "query",
                            "source",
                            "scope",
                            "donor",
                        )
                    ) == (
                        i,
                        turn,
                        view,
                        policy,
                        page_hash,
                        c.digest(q),
                        j,
                        scope,
                        list(pair) if pair else None,
                    )
                    assert (
                        r["capture"] >= 0
                        and r["elapsed"] >= 0
                        and (not turn or r["capture"] == 0)
                    )
                    report["questions"] += 1
                    total += r["elapsed"] + r["capture"]
                    if turn == 0:
                        n = r["n"]
                    assert n == r["n"]
                    if old is not None:
                        a = next(old)
                        assert a.get("index", a.get("i")) == i and a["turn"] == turn
                        assert a["media"] == r["media"] and a["query"] == r["query"]
                        assert earlier.match(a, BODY) == earlier.match(r, BODY)
                        report["prior_exact"] += 1
                    signature = earlier.match(r, PHYSICAL)
                    if policy == "input":
                        observed[view, i, turn] = signature
                    else:
                        assert observed[view, i, turn] == signature
                    if policy == "input" and view in e.ORIGINAL:
                        reference[key].append(r.get("logit", 0.0))
                    if r["failure"] is not None:
                        assert not set(earlier.FINAL + ("input", "route")).intersection(
                            r
                        )
                        assert r["failure"] == "printer" or r["failure"].startswith(
                            ("source/", "query/")
                        )
                        report["failure"] += 1
                    if not linked or r["failure"] is not None:
                        seen = 0
                        cumulative = 0.0
                        past = last = route = None
                    if r["failure"] is not None:
                        continue
                    if not turn or mark is None:
                        with Image.open(BytesIO(photo)) as handle:
                            image = handle.convert("RGBA")
                        mark = r["optical"]
                        data = earlier.matrix(read(mark), n, image, register)
                        signal = vocabulary[data[:, 4]]
                        report["page_marks"] += n
                    assert mark == r["optical"] and r["elapsed"] > 0
                    body = np.frombuffer(read(r["input"]), "<u2")
                    m = r["question"]
                    assert 1 <= m <= 256 and body.size == m + n and 0 < n <= 4096
                    assert np.array_equal(body[m:], signal)
                    if isinstance(q, str):
                        assert len(q) == m and np.array_equal(
                            body[:m], [kinds[ord(x)] for x in q]
                        )
                    k = r["input"], m
                    if k not in scores:
                        scores[k] = e.u.score(selector, body, m)
                    assert scores[k] == r["logit"]
                    if pair:
                        seq = reference[pair]
                        y = seq[min(len(seq) - 1, turn)] if seq else 0.0
                    else:
                        y = scores[k]
                    cumulative += y
                    seen += 1
                    assert (r["applied"], r["cumulative"], r["ordinal"]) == (
                        y,
                        cumulative,
                        seen,
                    )
                    label = (
                        policy
                        if policy in PREVIOUS
                        else ("motion" if cumulative > 0 else "joint")
                    )
                    assert label == r["route"] and r["memory"] == (
                        past is not None and label == "motion"
                    )
                    prior = label == "motion" and last is not None and last + m < 256
                    assert r["history"] == prior and r["context"] == m + (
                        last + 1 if prior else 0
                    )
                    report["marks"] += earlier.pixels(
                        r, get, doc["parameters"]["bank"], register, None, image, data
                    )
                    past = earlier.replay(label, r, read, past)
                    if label == "joint":
                        plan = e.u.t.ws.m.windows(n, m)
                        action = e.u.t.ws.m.combine(plan, m, r["views"])
                        reject = action.log_odds < doc["cuts"][action.language]
                    else:
                        reject = r["word"] == s.UNKNOWN
                    assert r["reject"] == reject
                    if route is not None and label != route:
                        report["to_" + label] += 1
                    report[label] += 1
                    report[r["kind"]] += 1
                    for what in ("reject", "memory", "history"):
                        report[what] += int(r[what])
                    last = m
                    route = label
            assert next(rows, blank) is blank and (
                old is None or next(old, blank) is blank
            )
            info = doc["profile"][name]
            assert abs(info["total"] - total) < 1e-6
            assert (
                report["questions"] == info["questions"] == EXPECTED[view]
                and report["pages"] == info["pages"]
            )
            for flag in (
                "joint",
                "motion",
                "reject",
                "memory",
                "history",
                "bank",
                "quote",
                "failure",
            ):
                assert report[flag] == info["counts"].get(flag, 0)
            result[name] = dict(report)
            print(
                "checked", doc["arm"], name, len(inventory), report["marks"], flush=True
            )
        assert (
            set(z.namelist()) == inventory
            and len(z.namelist()) == len(inventory) == doc["unique"]
        )
        assert sum(x.file_size for x in z.infolist()) == doc["raw"]
    return result, observed


def differences(docs):
    out = {}
    for policy, view in e.plans("packed"):
        info = Counter()
        for a, b in zip(*(scan(docs[k], policy, view) for k in e.ARMS), strict=True):
            assert earlier.match(
                a, PHYSICAL + ("applied", "cumulative", "route")
            ) == earlier.match(b, PHYSICAL + ("applied", "cumulative", "route"))
            info["n"] += 1
            if a["failure"] is not None:
                continue
            info["valid"] += 1
            for k in (
                "original",
                "display",
                "reject",
                "word",
                "boxes",
                "start",
                "stop",
            ):
                info[k] += int(a[k] != b[k])
            info["decision"] += int(
                earlier.match(a, WINDOW) != earlier.match(b, WINDOW)
            )
        out[policy + "-" + view] = dict(info)
    return out


def main(*pins):
    t, b = s.begin(
        "seal",
        *e.dependencies(),
        s.R / "seal.py",
        earlier.s.R / "seal.py",
        compare.s.R / "seal.py",
        earlier.s.path("read-joint"),
        earlier.s.path("read-motion"),
        compare.s.path("read-joint"),
        "equisymbol/optics.py",
        *[s.path("read-" + arm) for arm in e.ARMS],
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    by = dict(zip(e.ARMS, pins, strict=True))
    docs = sources(by)
    audited = {}
    record = None
    data = material()
    for arm, doc in docs.items():
        audit, obs = inspect(doc, data)
        if record is not None:
            assert record == obs
        record = obs
        audited[arm] = audit
    s.finish(
        "seal",
        t,
        b,
        runs=by,
        profiles=audited,
        differences=differences(docs),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
