"""Re-read original artwork, interval probability tables and whole-article draws."""

from __future__ import annotations
from contextlib import ExitStack
from collections import Counter
from statistics import mean
from math import isclose
from time import perf_counter
from zipfile import ZipFile
import hashlib
import re
import sqlite3
import sys

import numpy as np

from research import check_stream_image_pointer as audit
from base64 import b64decode
from radial.stream_pointer_vision import pairs as matches
from research import grade_stream_attention_transfer as grade
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

trial = grade.trial
old = grade.old
OUT = trial.PUBLIC / "verification.json"


def coverage(data, text, answers):
    found = {
        (m.start(), m.start() + len(item))
        for item in answers
        for m in re.finditer("(?=" + re.escape(item) + ")", text)
    }
    assert found
    valid = data["valid"]
    begin = data["left"] if valid else 0
    candidate = range(begin, begin + data["answer_length"])
    overlap = []
    inside = contains = False
    for x, y in found:
        common = len(range(max(candidate.start, x), min(candidate.stop, y)))
        inside |= valid and common == len(candidate)
        contains |= valid and common == y - x
        overlap.append(common / (len(candidate) + y - x - common))
    assert max(overlap) == data["overlap"]
    assert (max(overlap) > 0, inside, contains) == (data["touches"], data["inside"], data["contains"])


def cases(public, rows, answers):
    _, joint = old.lexicon()
    originals = old.sources.inputs(old.pictures.data.SOURCES)
    assert sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    bank = read(old.sources.KEY)
    face = old.marks.Face("eval")
    prior = load_rows(grade.parent.LEDGER, grade.earlier()["ledger"])
    totals = Counter()
    max_difference = 0.0
    with ExitStack() as stack:

        def take(path):
            return stack.enter_context(path.open("rb"))

        binary = {arm: take(trial.ROOT / (arm + ".logits")) for arm in trial.ARMS}
        state = take(trial.ROOT / "positions.u8")
        archive = stack.enter_context(ZipFile(trial.ROOT / "answers.zip"))
        for i, (entry, src, answers_by_arm, prev) in enumerate(
            zip(public, rows, answers, prior, strict=True)
        ):
            doc, j = divmod(i, 6)
            side = j % 2
            article = originals[doc]
            refs = bank[doc]["labels"]
            mode = old.marks.KINDS[j // 2]
            assert (
                entry["index"],
                entry["doc"],
                entry["slot"],
                entry["task"],
                entry["lang"],
                entry["view"],
            ) == (i, doc, side, article["track"], article["language"], mode)
            assert all(prev[k] == v for k, v in entry.items() if k != "arms")
            q, page = old.pictures.case(joint, src)
            text = article["context"]
            assert [len(q), len(page)] == answers_by_arm["sizes"] == [entry["query"], entry["length"]]
            depth = len(q) + len(page)
            cur = audit.checked(state, depth * 18, answers_by_arm["layout"])
            all_values = audit.content(q) + audit.content(page)
            first = {}
            index = np.array([first.setdefault(k, len(first) + 1) for k in all_values], np.int64)
            words = np.frombuffer(cur, "u1").reshape(depth, 18)
            assert np.array_equal(words[:, 8:], 255 * matches(index, len(q)))
            for k, field in enumerate((words[: len(q)], words[len(q) :])):
                for pos, unit in enumerate(field):
                    n = len(field)
                    assert unit[:8].tolist() == [
                        255 * (1 - k),
                        255 * (pos == 0),
                        255 * (pos == n - 1),
                        round(255 * pos / max(n - 1, 1)),
                        round(255 / (1 + pos) ** 0.5),
                        round(255 / (n - pos) ** 0.5),
                        round(255 * n / 1024),
                        255 * (pos % 192 == 0),
                    ]
            totals["feature_bytes"] += len(cur)
            pixels = [
                {audit.content(old.marks.paint(joint, face, article["key"], mode, k)) for k in refs[s]}
                for s in (side, 1 - side)
            ]
            for arm, actual in entry["arms"].items():
                coverage(actual, text, refs[side])
                if arm not in grade.TEST:
                    assert all(
                        prev["arms"][arm][k] == v for k, v in actual.items() if k in prev["arms"][arm]
                    )
                    continue
                arm = arm.removeprefix("student-")
                y = answers_by_arm["arms"][arm]
                scores = audit.checked(binary[arm], len(page) * 96 * 4, answers_by_arm["scores"][arm])
                span, p, r, terms, ties = audit.replay(scores, len(page))
                totals["legal_intervals"] += terms
                totals["ties"] += int(ties > 1)
                totals["laws"] += 1
                assert (
                    span
                    == audit.coordinate(b64decode(y["code"], validate=True))
                    == (y["left"], y["right"])
                )
                max_difference = max(max_difference, abs(y["probability"] - p), abs(y["runner_up"] - r))
                a, b = span
                assert actual["valid"] and y["stop"] == actual["stop"] == "edge"
                assert a == actual["left"] and b - a == actual["answer_length"]
                original = page.take(range(a, b))
                encoded = archive.read(y["surface"] + ".eqg")
                assert hashlib.sha256(encoded).hexdigest() == y["surface"]
                again = old.pictures.checked(joint, encoded)
                assert audit.content(again) == audit.content(original)
                assert again.fingerprint == actual["sha256"] == y["sha256"]
                assert actual["unencoded"] == any(g.text is None for g in again.cells)
                assert actual["exact"] == (audit.content(again) in pixels[0])
                assert actual["other"] == (audit.content(again) in pixels[1])
                assert actual["literal"] == (text[a:b] in refs[side])
                assert (actual["edits"], actual["characters"]) == audit.best_errors(
                    text[a:b], refs[side]
                )
                totals["replies"] += 1
                totals["reply_cells"] += b - a
            if i % 600 == 599:
                print("replay", i + 1, totals["legal_intervals"], max_difference, flush=True)
        assert not state.read(1) and all(not f.read(1) for f in binary.values())
    frozen = read(trial.CLOSURE)
    assert totals["laws"] == 12312 == totals["replies"] + totals["missing"] and max_difference < 5e-5
    assert totals["feature_bytes"] == frozen["bytes"]["positions.u8"]
    return dict(totals, max_error=max_difference)


def close(a, b):
    if not isclose(a, b, rel_tol=0, abs_tol=1e-12):
        raise ValueError((a, b))


def recount(rows, results):
    connection = sqlite3.connect(":memory:")
    stat = Counter()
    numeric = [
        "exact",
        "literal",
        "normalized",
        "collision",
        "other",
        "valid",
        "unencoded",
        "touches",
        "contains",
        "inside",
        "edits",
        "characters",
    ]
    headers = numeric + ["overlap"]
    connection.execute(
        "CREATE TABLE outcomes (article,slot,lang,fold,view,method,pic,needs," + ",".join(headers) + ")"
    )
    query = "INSERT INTO outcomes VALUES(" + ",".join("?" for _ in range(8 + len(headers))) + ")"
    connection.executemany(
        query,
        (
            (
                item["doc"],
                item["slot"],
                item["lang"],
                item["task"],
                item["view"],
                k,
                x["sha256"],
                item["needs_ink"],
                *(x[h] for h in headers),
            )
            for item in rows
            for k, x in item["arms"].items()
        ),
    )
    connection.execute("create index shelf on outcomes(lang,view,method,article,slot)")
    clause = " FROM outcomes WHERE lang=? and view=? and method=? and (fold=? or 'all'=?)"
    columns = [f"sum({k})" for k in numeric] + [
        "sum(exact and unencoded)",
        "sum(exact and needs)",
        "avg(overlap)",
    ]
    names = numeric + ["exact_unnamed", "exact_requires_ink", "mean_iou"]
    for part, block in results.items():
        for lang, styles in block.items():
            for view, b in styles.items():
                n = b["articles"]
                assert b["questions"] == 2 * n
                data = {}
                for arm in grade.ARMS:
                    args = (lang, view, arm, part, part)
                    result = connection.execute("SELECT " + ",".join(columns) + clause, args).fetchone()
                    meta = b["measures"][arm]
                    for k, v in zip(names, result, strict=True):
                        close(meta[k], v)
                        stat["totals"] += 1
                    grouped = connection.execute(
                        "SELECT article, min(exact),max(exact),count(pic)=2 and count(distinct pic)=1, count(*),min(other)"
                        + clause
                        + " group by article order by article",
                        args,
                    ).fetchall()
                    assert all(x[4] == 2 for x in grouped) and len(grouped) == n
                    assert sum(x[1] for x in grouped) == meta["both"]
                    assert n - sum(x[2] for x in grouped) == meta["neither"]
                    assert sum(x[3] for x in grouped) == meta["repeated"]
                    assert sum(x[5] for x in grouped) == meta["swapped_both"]
                    data[arm] = connection.execute(
                        "SELECT exact,pic" + clause + " order by article,slot", args
                    ).fetchall()
                draws = np.random.Generator(np.random.PCG64(125413)).integers(n, size=(10000, n))

                def check(values, score):
                    close(mean(values), score["delta"])
                    samples = sorted((np.array(values)[draws].sum(axis=1) / n).tolist())
                    for p, k in ((0.025, "lower"), (0.975, "upper")):
                        a = int(p * 9999)
                        close(samples[a] + (p * 9999 - a) * (samples[a + 1] - samples[a]), score[k])
                    stat["intervals"] += 1

                def rate(k, both):
                    y = data[k]
                    return [
                        a[0] * c[0] if both else (a[0] + c[0]) / 2
                        for a, c in zip(y[::2], y[1::2], strict=True)
                    ]

                for name, report in b["differences"].items():
                    a, c = name.split("/")
                    s = [u[0] - v[0] for u, v in zip(data[a], data[c], strict=True)]
                    assert report["changes"] == sum(
                        u[1] != v[1] for u, v in zip(data[a], data[c], strict=True)
                    )
                    assert (s.count(1), s.count(-1)) == (report["up"], report["down"])
                    for key in ("paired", "single"):
                        pair = key == "paired"
                        z = [x - y for x, y in zip(rate(a, pair), rate(c, pair), strict=True)]
                        if pair:
                            assert (z.count(1), z.count(-1)) == (report["gains"], report["losses"])
                        check(z, report[key])
    connection.close()
    return dict(stat)


def main(pin, outcome):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or sha(grade.OUT) != outcome:
        raise ValueError("Expected the original result")
    card = read(grade.OUT)
    assert card["freeze"] == pin and card["bindings"] == grade.earlier()
    rows, raw = trial.verify(pin)
    public = list(load_rows(grade.LEDGER, card["ledger"]))
    review = cases(public, rows, raw)
    totals = recount(public, card["results"])
    mixed = [s["mixed"] for s in card["results"]["new"].values()]
    eligible = {}
    for k in grade.TEST:
        valid = all(
            s["measures"]["image"][n] - s["measures"][k][n] <= 0.03 * s[b]
            for s in mixed
            for n, b in (("exact", "questions"), ("both", "articles"))
        )
        if valid:
            eligible[k] = sum(s["measures"][k]["exact"] for s in mixed)
    optional = max(eligible, key=eligible.get) if eligible else None
    assert optional == card["decision"]["option"] and eligible == card["decision"]["eligible"]
    assert card["decision"]["scalar_count"] == dict(control=7719974, student=1828194)
    both = all(
        s["differences"]["student-partner/student-" + k]["paired"]["lower"] > 0
        for s in mixed
        for k in ("alone", "shifted")
    )
    assert both == card["decision"]["transfer"]
    write(
        OUT,
        dict(
            freeze=pin,
            outcome=outcome,
            bindings=card["bindings"],
            verification=review,
            aggregates=totals,
            optional=optional,
            positive=both,
            code={
                p: sha(p)
                for p in (
                    "research/check_stream_attention_transfer.py",
                    "research/check_stream_image_pointer.py",
                )
            },
            cost=receipt(cg, start),
        ),
    )
    print("recount", sha(OUT), review, totals, optional, both, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
