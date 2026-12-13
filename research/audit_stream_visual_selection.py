"""Recount the two-coordinate answers from the Walsh signs and the original streams."""

from __future__ import annotations
from base64 import b64decode
from collections import Counter, defaultdict
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np

from radial.stream_codec import END, LIMIT
from radial.stream_selection_base import lexicon
from research import grade_stream_visual_selection as origin
from research import cases_stream_visual_selection as page
from research import emit_stream_visual_selection as capture
from research import reserve_stream_visual_selection as panel
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, write, read
from research.stream_held import norm
from research.emit_stream_inline import cpu, receipt

REPORT = panel.OUT / "verification.json"
SCRIPT = "research/audit_stream_visual_selection.py"


def coordinate(data):
    """Obtain the two factors directly from single-bit rows and verify all coordinates."""
    signs = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    if len(signs) != 2304 or not np.all(signs[::2] + signs[1::2] == 1):
        raise ValueError("Bad paired bits")
    code = signs[::2]
    indices = []
    for series, size in ((code[:1024], 10), (code[1024:], 7)):
        x = sum(int(series[2**j]) << j for j in range(size))
        y = np.zeros(1 << size, dtype="u1")
        for d in range(size):
            if x >> d & 1:
                y ^= (np.arange(1 << size) >> d & 1).astype("u1")
        if not np.array_equal(series, y):
            raise ValueError("Invalid edge certificate")
        indices.append(x)
    return indices[0], indices[0] + indices[1] + 1


def content(image):
    return tuple((c.width, c.height, c.rgba) for c in image.cells)


def decoded(joint, archive, x, records, cnt):
    member = x["surface"] + ".eqg"
    a, b = coordinate(b64decode(x["code"]))
    assert (a, b) == (x["left"], x["right"]) and 0 <= a < b <= len(records) and 1 <= b - a <= 96
    observed = page.checked(joint, archive.read(member))
    assert content(observed) == records[a:b]
    cnt["answers"] += 1
    cnt["cells"] += b - a
    return a, b, observed


def interval(a, b, draws):
    assert len(a) == len(b) == len(draws[0])
    diff = np.array(a, dtype=float) - np.array(b, dtype=float)
    lo, hi = np.percentile(np.take(diff, draws).sum(axis=1) / len(diff), [2.5, 97.5])
    return dict(
        delta=float(np.mean(diff)),
        lower=float(lo),
        upper=float(hi),
        gains=int(np.count_nonzero(diff > 0)),
        losses=int(np.count_nonzero(diff < 0)),
    )


def compare(rows, published, tally):
    order = sorted(rows)
    a = np.array([rows[k]["joint"] for k in order], dtype=int)
    draws = np.random.Generator(np.random.PCG64(849102)).integers(len(order), size=(10000, len(order)))
    for k, pair in published.items():
        b = np.array([rows[j][k] for j in order], dtype=int)
        for field, fn in [("all", np.min), ("accuracy", np.mean)]:
            values = interval(fn(a, axis=1), fn(b, axis=1), draws)
            for key, v in values.items():
                assert abs(pair[field][key] - v) < 1e-13
            tally["intervals"] += 1
        assert pair["up"] == int((a > b).sum()) and pair["down"] == int((b > a).sum())


def reconstruct(scores, tally):
    """Independently check reported paired outcomes and the decision, including both negative controls."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    counters = defaultdict(Counter)
    for z in scores:
        address = (z["task"], z["lang"], z["view"])
        groups[address][z["doc"]][z["arm"]].append(int(z["exact"]))
        cnt = counters[address, z["arm"]]
        for v in (
            "exact",
            "literal",
            "normalized",
            "unencoded",
            "needs_ink",
            "can_use_ink",
            "collision",
            "other",
            "valid",
            "same_possible",
        ):
            cnt[v] += z[v]
        cnt["exact_needs_ink"] += z["exact"] and z["needs_ink"]
        cnt["exact_unencoded"] += z["exact"] and z["unencoded"]
    assert len(groups) == 12
    return groups, counters


def article_metrics(scores, report, tally):
    groups, counters = reconstruct(scores, tally)
    meets = []
    for address, by_doc in groups.items():
        stage, lang, v = address
        t = report[stage][lang][v]
        assert len(by_doc) == t["articles"]
        for method, counts in t["measures"].items():
            assert all(counts[k] == n for k, n in counters[address, method].items())
            assert counts["both"] == sum(r[method] == [1, 1] for r in by_doc.values())
            assert counts["neither"] == sum(r[method] == [0, 0] for r in by_doc.values())
            tally["aggregates"] += 1
        compare(by_doc, t["joint_minus"], tally)
        if stage == "new" and v == "mixed":
            meets.append(len(by_doc) >= 32 and t["joint_minus"]["lexical"]["all"]["lower"] > 0)
    assert len(meets) == 2
    return all(meets)


def title_metrics(results, report, tally):
    for group, r in report.items():
        for lang, n in r.items():
            by_doc = defaultdict(lambda: defaultdict(list))
            count = present = 0
            for row in results:
                if row["group"] == group and (lang == "all" or row["lang"] == lang):
                    for k, v in row["hits"].items():
                        by_doc[row["doc"]][k].append(int(v))
                    count += 1
                    present += row["present"]
            assert (count, present, len(by_doc)) == (n["n"], n["present"], n["records"])
            for k in n["exact"]:
                assert sum(sum(r[k]) for r in by_doc.values()) == n["exact"][k]
                assert sum(min(r[k]) for r in by_doc.values()) == n["all"][k]
                tally["aggregates"] += 1
            compare(by_doc, n["joint_minus"], tally)


def verify_rows(report, requests, obs):
    check = Counter()
    codec, joint = lexicon()
    font = page.marks.Face("eval")
    answers = {r["index"]: r["labels"] for r in read(panel.KEY)}
    assert sha(panel.KEY) == read(panel.REPORT)["references"]
    q = panel.inputs(page.data.SOURCES)
    articles = list(load_rows(origin.ARTICLES, report["files"][origin.ARTICLES.name]))
    titles = list(load_rows(origin.TITLES, report["files"][origin.TITLES.name]))
    grades = {(e["index"], e["arm"]): e for e in articles}
    assert len(grades) == len(articles) == 13338 and len(titles) == 2688
    old = origin.excerpts
    targets = [
        k["head"]
        for src in (old.panel.ANSWER, old.controls.KEY, old.earlier.panel.KEY)
        for k in read(src)
    ]
    assert len(targets) == 768
    earlier = read(old.RESULT)
    for item in load_rows(old.PRIVATE / "ledger.jsonl.gz", earlier["grades"]):
        if item["selection"] == "consult":
            assert titles[item["question"]]["hits"][item["arm"]] == item["grade"]["title"]
            check["old"] += 1
    assert check["old"] == 5376
    with ZipFile(capture.ROOT / "answers.zip") as archive:
        for i, (r, y) in enumerate(zip(requests, obs, strict=True)):
            ask, doc = page.case(joint, r)
            physical = content(ask if doc is None else doc)
            if doc is None:
                early = titles[i - 3078]
                assert early["index"] == i - 3078 == r["pair"] and early["doc"] == r["document"]
                target = targets[r["document"]]
                assert early["present"] == (target in ask.project())
            else:
                question = q[r["document"]]
                ids = r["pair"]
                correct = answers[r["document"]][ids]
                other = answers[r["document"]][1 - ids]

                def expected(label):
                    return content(page.marks.paint(joint, font, question["key"], r["view"], label))

                assert physical == expected(question["context"]) and content(ask) == expected(
                    question["questions"][ids]
                )
                accept = {expected(s) for s in correct}
                companion = {expected(s) for s in other}
                needs = all(any(g[0] != 32 or g[1] != 32 for g in t) for t in accept)
            for method, x in y["arms"].items():
                if method == "free":
                    raw = b"".join(codec.vocabulary[c] for c in x["ids"] if c < LIMIT)
                    valid = x["ids"][-1] == END
                    try:
                        text = raw.decode()
                    except UnicodeDecodeError:
                        text = raw.decode(errors="replace")
                        valid = False
                    assert text == x["text"]
                    hit = valid and text in correct
                    wrong = valid and text in other
                    check["free"] += 1
                else:
                    a, b, view = decoded(joint, archive, x, physical, check)
                    if doc is None:
                        assert early["hits"][method] == (target == ask.project()[a:b])
                        continue
                    text = question["context"][a:b]
                    hit = physical[a:b] in accept
                    wrong = physical[a:b] in companion
                    valid = True
                row = grades[i, method]
                assert (row["exact"], row["literal"], row["other"], row["needs_ink"]) == (
                    hit,
                    valid and text in correct,
                    wrong,
                    needs,
                )
                assert row["normalized"] == bool(
                    valid and norm(text) and any(norm(text) == norm(s) for s in correct)
                )
            if i % 1024 == 1023:
                print("read back", i + 1, dict(check), flush=True)
    assert check["free"] == 1026 and check["answers"] == 23064
    assert article_metrics(articles, report["results"], check) == report["primary_met"]
    title_metrics(titles, report["title"], check)
    return dict(check)


def main(freeze, result):
    t = perf_counter()
    cg = cpu()
    assert sha(origin.OUT) == result and not REPORT.exists()
    x = read(origin.OUT)
    assert x["freeze"] == freeze and x["scorer"] == sha(origin.SCRIPT)
    requests, obs = capture.verify(freeze)
    counts = verify_rows(x, requests, obs)
    report = dict(
        freeze=freeze,
        scores=result,
        checks=counts,
        primary_met=x["primary_met"],
        runtime=receipt(cg, t),
        script=sha(SCRIPT),
    )
    write(REPORT, report)
    print("verified", sha(REPORT), report)


if __name__ == "__main__":
    main(*sys.argv[1:])
