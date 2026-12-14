"""Exhaustive omitted-competitor bounds, character path receipts and paired decisions."""

from __future__ import annotations
from collections import Counter
from base64 import b64decode
from math import log, log1p, exp, fsum, isclose
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np

from radial.stream_actions import Alphabet
from radial.stream_edges import Edges
from radial.stream_pointer_attention import frame
from radial.stream_partner import LIMIT
from research import grade_stream_stopped_choice as scores
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write

run = scores.run
OUT = run.OUT / "verification.json"


def close(a, b, tol=2.0e-12):
    assert isclose(a, b, rel_tol=0.0, abs_tol=tol), (a, b)


def full(meta, a, loglikes):
    data = meta["plan"]
    candidates = data["candidates"]
    indices = np.asarray([q[0] for q in candidates], dtype=int)
    rows = np.asarray([q[1] for q in candidates], dtype=int)
    assert np.array_equal(a[indices], [q[2] for q in candidates])
    # Reconstruct the mask independently using the legal end of each interval.
    starts, width = np.divmod(np.arange(len(a)), 96)
    ok = starts + width < len(a) // 96
    assert np.array_equal(ok, np.isfinite(a)) and np.isneginf(a[~ok]).all()
    assert int(ok.sum()) == data["legal"] and a.argmax() == data["best"]
    old = a.astype(np.float64)
    assert old.max() == data["maximum"]
    band = old >= old.max() - log(32) - 1e-8
    assert np.array_equal(np.flatnonzero(band), indices)
    outside = ok & ~band
    bound = float(old[outside].max() + log(32)) if outside.any() else None
    assert data["upper"] == bound
    if bound is not None:
        assert bound < data["maximum"]
    factors = np.array(
        [(1.0, 1.0) if t is None else (1.0 + 31 * exp(t[0]), 1.0 + 31 * exp(fsum(t))) for t in loglikes]
    )
    assert np.all((1 <= factors) & (factors <= 32))
    out = {}
    for j, k in enumerate(("first", "stopped")):
        # Envelope, including all discarded rivals at their strongest legal score.
        envelope = old + log(32)
        exact = old.copy()
        exact[indices] += np.log(factors[rows, j])
        envelope[indices] = exact[indices]
        # Restore scalar libm's evaluation for exact ties, independently of NumPy.
        for slot, record, base in candidates:
            v = loglikes[record]
            correct = base + (log1p(31.0 * exp(fsum(v) if j else v[0])) if v is not None else 0.0)
            close(exact[slot], correct)
            envelope[slot] = exact[slot] = correct
        win = int(exact.argmax())
        assert np.array_equal(
            np.flatnonzero(exact == exact.max()), np.flatnonzero(envelope == envelope.max())
        )
        z = np.exp(exact - exact[win])
        upper = z.sum()
        lower = np.exp(envelope - exact[win]).sum()
        z[win] = 0.0
        envelope[win] = -np.inf
        out[k] = dict(
            address=win,
            ties=int((exact == exact.max()).sum()),
            score=float(exact[win]),
            rival_upper=float(envelope.max()) if ok.sum() > 1 else None,
            sparse=float(1.0 / upper),
            runner=float(z.max() / upper),
            full_lower=float(1.0 / lower),
        )
    return out


def validate(a, b):
    assert set(a) == set(b)
    for k, d in a.items():
        assert set(d) == set(b[k])
        for field, v in d.items():
            if v is None or isinstance(v, int):
                assert b[k][field] == v
            else:
                close(b[k][field], v)


def check_paths(arm, rows, replies, model, joint, ledger):
    abc = joint.alphabet if arm == "native" else Alphabet.qwen(joint.alphabet.spelling)
    totals = Counter()
    outside = 0
    root, folder = run.paths(arm)
    report = read(root)
    tests = iter(report["numerics"])
    largest = 0.0
    complete_error = 0.0
    path_error = 0.0
    with ZipFile(folder / run.FILES[0]) as z:
        for i, ((q, p, a), ref, x, old, score) in enumerate(
            zip(run.initial(replies, arm), rows, model, replies, ledger, strict=True)
        ):
            plan = x["plan"]
            assert len(plan["paths"]) == len(x["steps"])
            prompt, _ = frame(arm, abc, q, p)
            maximum = 1024 if arm == "native" else LIMIT
            assert list(prompt) == plan["ids"] and plan["capacity"] == maximum
            words = []
            index = {}
            for n, j, _ in plan["candidates"]:
                y, r = divmod(n, 96)
                spelling = p[y : y + r + 1]
                if spelling not in index:
                    index[spelling] = len(words)
                    words.append(spelling)
                assert j == index[spelling]
            assert len(words) == len(plan["paths"])
            first = {}
            for text, token, trace in zip(words, plan["paths"], x["steps"], strict=True):
                assert list(abc.encode(text)) == token and len(text) > 0
                assert b"".join(abc.words[t] for t in token) == text.encode()
                if len(prompt) + len(token) > maximum:
                    assert trace is None
                    outside += 1
                else:
                    assert len(trace) == len(token) + 1 and np.isfinite(trace).all() and max(trace) <= 0
                    assert first.setdefault(token[0], trace[0]) == trace[0]
            actual = full(x, a, x["steps"])
            validate(actual, x["winners"])
            totals.update(legal=plan["legal"], kept=len(plan["candidates"]), strings=len(words))
            if i % 128 == 0:
                run0 = x["single"]
                stats = next(tests)
                assert stats["index"] == i
                g = full(x, a, run0["steps"])
                validate(g, run0["winners"])
                e = [(r, s) for r, s in zip(x["steps"], run0["steps"], strict=True) if r is not None]
                absdiff = max((abs(t - v) for r, s in e for t, v in zip(r, s, strict=True)), default=0.0)
                whole = max((abs(fsum(s) - fsum(r)) for r, s in e), default=0.0)
                close(absdiff, stats["absolute"])
                close(whole, stats["total"])
                largest = max(largest, absdiff)
                complete_error = max(complete_error, whole)
                totals["paired"] += 1
                totals["paths_checked"] += len(e)
                for k, v in g.items():
                    agrees = v["address"] == actual[k]["address"]
                    assert stats["same"][k] == agrees
                    totals["agreement_" + k] += int(agrees)
                    bound = max(
                        (
                            abs(s[0] - r[0])
                            if k == "first"
                            else sum(abs(w - u) for w, u in zip(s, r, strict=True))
                            for r, s in e
                        ),
                        default=0.0,
                    )
                    best = actual[k]
                    if (
                        best["rival_upper"] is None
                        or best["score"] - best["rival_upper"] > 2 * bound + 1e-10
                    ):
                        totals["stable_" + k] += 1
                        assert agrees
                    path_error = max(path_error, bound)
            else:
                assert "single" not in x
            _, page = run.base.cases.case(joint, ref)
            assert old["index"] == x["index"] == score["index"] == i
            for k, s in actual.items():
                name = arm + "-" + k
                r = x["arms"][name]
                edge, errors = Edges.receive(b64decode(r["code"], validate=True))
                assert not any(errors) and edge.left * 96 + edge.length - 1 == s["address"]
                selection = page.take(range(edge.left, edge.left + edge.length))
                raw = scores.old.pictures.checked(joint, z.read(r["surface"] + ".eqg"))
                assert all(
                    (v.width, v.height, v.rgba) == (w.width, w.height, w.rgba)
                    for v, w in zip(raw.cells, selection.cells, strict=True)
                )
                assert raw.fingerprint == r["sha256"] == score["arms"][name]["sha256"]
                totals["replies"] += 1
                totals["pixels"] += sum(g.width * g.height for g in raw.cells)
            if i % 1024 == 0:
                print(arm, i, totals["legal"], flush=True)
    assert next(tests, None) is None and outside == report["statistics"]["outside"]
    for k in ("legal", "kept", "strings"):
        assert totals[k] == report["statistics"][k]
    return dict(
        counts=dict(totals),
        outside=outside,
        token_error=largest,
        complete_error=complete_error,
        absolute_path_error=path_error,
    )


def data_check(ledger, original, stored, joint):
    old = scores.old
    references = read(old.sources.KEY)
    assert sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    roster = old.sources.inputs(old.pictures.data.SOURCES)
    font = old.marks.Face("eval")
    groups = {}
    n = 0
    for doc, (page, key) in enumerate(zip(roster, references, strict=True)):
        assert doc == page["index"] == key["index"]
        for view in old.marks.KINDS:
            sets = [
                {old.marks.paint(joint, font, page["key"], view, v).fingerprint for v in values}
                for values in key["labels"]
            ]
            for j in range(2):
                row = ledger[n]
                assert (
                    row["index"],
                    row["view"],
                    row["lang"],
                    row["slot"],
                    row["task"],
                    row["doc"],
                ) == (n, view, page["language"], j, page["track"], doc)
                assert set(row["arms"]) == set(scores.ARMS)
                group = (row["task"], row["lang"], view)
                for k in (group, ("all", *group[1:])):
                    groups.setdefault(k, []).append(row)
                for arm, item in row["arms"].items():
                    m = arm.split("-")[0]
                    answer = (original if arm == m else stored[m])[n]["arms"][arm]
                    lo, hi = answer["left"], answer["right"]
                    assert (
                        item["stop"] == "edge"
                        and item["valid"]
                        and item["answer_length"] == hi - lo
                        and item["left"] == lo
                    )
                    assert item["exact"] == (answer["sha256"] in sets[j]) and item["other"] == (
                        answer["sha256"] in sets[1 - j]
                    )
                    assert item["literal"] == (page["context"][lo:hi] in key["labels"][j])
                    assert item["spelling"] == (original[n]["words"][1][lo:hi] in key["labels"][j])
                    assert item["unencoded"] == bool(answer["anonymous"]) and item["anonymous"] == len(
                        answer["anonymous"]
                    )
                    assert item["sha256"] == answer["sha256"]
                n += 1
    assert n == len(ledger)
    return groups


def recount(groups, card):
    count = 0
    for (task, lang, view), rows in groups.items():
        s = card["results"][task][lang][view]
        n = len(rows) // 2
        assert s["articles"] == n and s["requests"] == 2 * n
        indexes = np.random.Generator(np.random.PCG64(125414)).integers(n, size=(10000, n))
        arrays = {}
        for key, measure in s["measures"].items():
            values = [r["arms"][key] for r in rows]
            v = arrays[key] = np.asarray([int(z["exact"]) for z in values], dtype=int).reshape(n, 2)
            assert measure["both"] == int((v.sum(axis=1) == 2).sum())
            assert measure["exact"] == int(v.sum())
            assert measure["exact_unencoded"] == sum(z["exact"] and z["unencoded"] for z in values)
            assert measure["exact_spelling"] == sum(z["exact"] and z["spelling"] for z in values)
        for name, change in s["contrasts"].items():
            left, right = name.split("/")
            for kind in ("individual", "paired"):
                a, b = arrays[left], arrays[right]
                if kind == "paired":
                    a, b = a.min(axis=1, keepdims=True), b.min(axis=1, keepdims=True)
                delta = a - b
                d = change[kind]
                assert d["gain"] == int((delta == 1).sum()) and d["loss"] == int((delta == -1).sum())
                close(d["mean"], delta.sum() / delta.size)
                sums = delta.sum(axis=1)[indexes].sum(axis=1)
                low, high = np.quantile(sums / delta.size, [0.025, 0.975])
                close(d["lower"], low)
                close(d["upper"], high)
                count += 1
    verdict = {}
    for m in run.METHODS:
        rows = [v["mixed"] for v in card["results"]["all"].values()]
        wins = all(
            s["contrasts"][m + "-stopped/" + m + c]["paired"]["lower"] > 0
            for s in rows
            for c in ("", "-first")
        )
        delta = [
            [s["measures"][m + "-stopped"][k] - s["measures"][m][k] for s in rows]
            for k in ("exact", "both")
        ]
        enough = sum(delta[0]) >= 10 and all(min(x) >= 0 for x in delta)
        assert wins == card["decision"][m]["test"] and enough == card["decision"][m]["eligible"]
        verdict[m] = dict(positive=wins, option=enough)
    return dict(contrasts=count, groups=len(groups), decision=verdict)


def main(native, partner, result):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or not result or sha(scores.OUT) != result:
        raise ValueError("Authenticate both releases and original grade")
    card = read(scores.OUT)
    assert card["closures"] == dict(native=native, partner=partner)
    assert card["bindings"] == scores.earlier()
    rows, original, stored = run.verify((native, partner))
    _, joint = run.lexicon()
    ledger = list(load_rows(scores.LEDGER, card["ledger"]))
    reviewed = {k: check_paths(k, rows, original, v, joint, ledger) for k, v in stored.items()}
    groups = data_check(ledger, original, stored, joint)
    comparison = recount(groups, card)
    write(
        OUT,
        dict(
            closures=card["closures"],
            result=result,
            ledger=card["ledger"],
            audit=sha("research/check_stream_stopped_choice.py"),
            choices=reviewed,
            pairs=comparison,
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUT), comparison, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
