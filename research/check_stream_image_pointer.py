"""Recount every endpoint score, decoded packet, exact flag and interval."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import hashlib
from time import perf_counter
import sys
from zipfile import ZipFile
from base64 import b64decode
import numpy as np
import torch

from research import grade_stream_image_pointer as grade
from research.audit_stream_visual_selection import content, coordinate
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

trial = grade.trial
old = grade.old
REPORT = trial.OUT / "verification.json"


def distance(a, b):
    """Independent unit edit cost, including deletion of an entire answer."""
    col = list(range(len(b) + 1))
    for i, c in enumerate(a):
        nxt = [i + 1]
        for j, d in enumerate(b):
            nxt.append(min(nxt[-1] + 1, col[j + 1] + 1, col[j] + int(c != d)))
        col = nxt
    return col[-1]


def best_errors(x, options):
    e, n = min((distance(x, k), -len(k)) for k in options)
    return e, -n


def replay(scores, n):
    matrix = np.frombuffer(scores, "<f4").reshape(n, 96)
    locations = np.arange(n)[:, None] + np.arange(96)[None, :]
    legal = locations < n
    assert np.all(np.isneginf(matrix[~legal])) and np.all(np.isfinite(matrix[legal]))
    idx = int(matrix.argmax())
    terms = matrix.flatten().astype(float)
    ratio = np.exp(terms - terms[idx])
    norm = ratio.sum()
    prob = 1 / norm
    ties = int(np.count_nonzero(terms == terms[idx]))
    ratio[idx] = 0.0
    return (
        (idx // 96, idx // 96 + 1 + idx % 96),
        float(prob),
        float(ratio.max() / norm),
        int(legal.sum()),
        ties,
    )


def checked(f, n, digest):
    raw = f.read(n)
    assert len(raw) == n and hashlib.sha256(raw).hexdigest() == digest
    return raw


def geometry(out, page, row, actual, archive, refs, pixels, which, counts):
    assert (out is not None) == actual["valid"]
    raw = ""
    seen = ""
    if out is None:
        assert not actual["exact"] and actual["sha256"] is None
        counts["missing"] += 1
    else:
        a, b = coordinate(b64decode(out["code"], validate=True))
        assert (
            (a, b)
            == (out["left"], out["right"])
            == (actual["left"], actual["left"] + actual["answer_length"])
        )
        assert 0 <= a < b <= len(page) and b - a <= 96
        packet = archive.read(out["surface"] + ".eqg")
        assert hashlib.sha256(packet).hexdigest() == out["surface"]
        selected = old.pictures.checked(which, packet)
        assert selected.fingerprint == actual["sha256"] == out["sha256"]
        assert content(selected) == content(page.take(range(a, b)))
        marks = content(selected)
        assert (marks in pixels[0]) == actual["exact"] and (marks in pixels[1]) == actual["other"]
        assert actual["unencoded"] == any(g.text is None for g in selected.cells)
        raw = refs["context"][a:b]
        seen = row["words"][1][a:b]
        counts["replies"] += 1
        counts["reply_cells"] += b - a
    targets = refs["answers"]
    assert (raw in targets) == actual["literal"] and (seen in targets) == actual["spelling"]
    assert (
        len(raw) == len(seen)
        and sum(a != b for a, b in zip(raw, seen, strict=True)) == actual["changed"]
    )
    assert (actual["edits"], actual["characters"]) == best_errors(raw, targets)
    assert (actual["reading_edits"], actual["reading_characters"]) == best_errors(seen, targets)


def check_all(public, rows, answers):
    _, joint = old.lexicon()
    counts = Counter()
    face = old.marks.Face("eval")
    old_data = grade.earlier()
    human = old.sources.inputs(old.pictures.data.SOURCES)
    assert sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    labels = read(old.sources.KEY)
    err = 0.0
    with ExitStack() as stack:
        raw = {
            k: stack.enter_context((trial.ROOT / k).open("rb"))
            for k in trial.FILES
            if k.endswith((".u8", ".logits"))
        }
        prev = stack.enter_context(ZipFile(old.trial.ROOT / "answers.zip"))
        current = stack.enter_context(ZipFile(trial.ROOT / "answers.zip"))
        for i, (source, record, j) in enumerate(zip(rows, answers, public, strict=True)):
            doc, rem = divmod(i, 6)
            side = rem % 2
            original = human[doc]
            both = labels[doc]["labels"]
            mode = old.marks.KINDS[rem // 2]
            assert (j["index"], j["doc"], j["lang"], j["task"], j["view"], j["slot"]) == (
                i,
                doc,
                original["language"],
                original["track"],
                mode,
                side,
            )
            q, page = old.pictures.case(joint, source)
            refs = dict(answers=both[side], context=original["context"])
            pixels = [
                {content(old.marks.paint(joint, face, original["key"], mode, key)) for key in both[k]}
                for k in (side, 1 - side)
            ]
            assert len(page) == j["length"] and len(q) == j["query"]
            assert distance_simple(record["words"][1], refs["context"]) == j["page_errors"]
            assert distance_simple(record["words"][0], original["questions"][side]) == j["query_errors"]
            assert j["names_available"] == any(s in record["words"][1] for s in both[side])
            for name, width in [("native", 160), ("partner", 448)]:
                ob = record["observations"][name]
                assert j["observations"][name] == ob["windows"]
                checked(raw[name + ".u8"], source["cells"] * width, ob["attention"])
                counts["head_bytes"] += source["cells"] * width
            for arm in grade.ARMS:
                y = (old_data[i][0] if arm == "joint" else record)["arms"][arm]
                if arm != "joint":
                    scores = checked(raw[arm + ".logits"], len(page) * 96 * 4, record["scores"][arm])
                    span, p, r, terms, ties = replay(scores, len(page))
                    counts["terms"] += terms
                    counts["laws"] += 1
                    counts["ties"] += int(ties > 1)
                    if y is not None:
                        assert span == (y["left"], y["right"])
                        err = max(err, abs(y["probability"] - p), abs(y["runner_up"] - r))
                    else:
                        assert record["observations"][arm.split("-")[0]]["missing"]
                geometry(
                    y,
                    page,
                    record,
                    j["arms"][arm],
                    prev if arm == "joint" else current,
                    refs,
                    pixels,
                    joint,
                    counts,
                )
            if not (i + 1) % 600:
                print("replay", i + 1, counts["terms"], err, flush=True)
        assert all(not f.read(1) for f in raw.values())
        assert err < 5e-5
        assert counts["laws"] == 5 * 3078 and counts["replies"] + counts["missing"] == 6 * 3078
    return dict(counts, max_probability_difference=err)


def distance_simple(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def paired(data, term):
    v = np.array(data, dtype=np.float64)
    n = len(v)
    draws = np.random.default_rng(125395).choice(n, size=(10000, n), replace=True)
    totals = np.einsum("ij->i", v[draws]) / n
    q = np.percentile(totals, [2.5, 97.5])
    np.testing.assert_allclose(
        [v.sum() / n, *q], [term[k] for k in ("delta", "lower", "upper")], rtol=0, atol=1e-14
    )


def summarize(examples, answer):
    c = Counter()
    for track in answer["results"]:
        for lang in ("en", "zh"):
            for mode in old.marks.KINDS:
                g = answer["results"][track][lang][mode]
                rows = [r for r in examples if (r["task"], r["lang"], r["view"]) == (track, lang, mode)]
                nodes = sorted(set(r["doc"] for r in rows))
                assert len(nodes) == g["articles"] and len(rows) == g["questions"] == len(nodes) * 2
                for f, k in g["source"].items():
                    assert sum(r[f] for r in rows) == k
                for f, k in g["divided"].items():
                    assert sum(r["observations"][f] > 1 for r in rows) == k
                values = {}
                for arm, scores in g["measures"].items():
                    out = {(x["doc"], x["slot"]): x["arms"][arm] for x in rows}
                    tally = Counter()
                    for r in rows:
                        y = r["arms"][arm]
                        for key in (
                            "exact",
                            "collision",
                            "normalized",
                            "other",
                            "literal",
                            "unencoded",
                            "valid",
                            "edits",
                            "characters",
                            "reading_edits",
                            "reading_characters",
                            "spelling",
                            "changed",
                            "answer_length",
                        ):
                            tally[key] += y[key]
                        if y["exact"]:
                            tally["exact_unencoded"] += int(y["unencoded"])
                            tally["exact_with_mistaken_letters"] += int(y["changed"] > 0)
                            tally["exact_with_unavailable_reading"] += int(not r["names_available"])
                            tally["exact_needs_ink"] += int(r["needs_ink"])
                    values[arm] = []
                    for d in nodes:
                        x, y = out[d, 0], out[d, 1]
                        successes = int(x["exact"]) + int(y["exact"])
                        values[arm].append((int(x["exact"]), int(y["exact"])))
                        tally["both"] += int(successes == 2)
                        tally["neither"] += int(successes == 0)
                        tally["same_reply"] += int(
                            x["sha256"] is not None and x["sha256"] == y["sha256"]
                        )
                        tally["swapped_pair"] += int(x["other"] and y["other"])
                    tally["target_cer"] = tally["edits"] / tally["characters"]
                    tally["reading_cer"] = tally["reading_edits"] / tally["reading_characters"]
                    assert all(v == tally[k] for k, v in scores.items())
                    c["aggregates"] += len(scores)
                for comparison, metrics in g["differences"].items():
                    a, b = comparison.split("/")
                    whole, single = [], []
                    for u, v in zip(values[a], values[b], strict=True):
                        whole.append(u[0] * u[1] - v[0] * v[1])
                        single.extend([u[0] - v[0], u[1] - v[1]])
                    assert [whole.count(1), whole.count(-1), single.count(1), single.count(-1)] == [
                        metrics[k] for k in ("gains", "losses", "up", "down")
                    ]
                    paired(whole, metrics["paired"])
                    paired(
                        [(a + b) / 2 for a, b in zip(single[::2], single[1::2], strict=True)],
                        metrics["single"],
                    )
                    c["intervals"] += 2
    assert c["intervals"] == 192
    primary = answer["results"]["new"]
    for a in ("image", "native", "partner"):
        comparisons = [primary[k]["mixed"]["differences"][a + "/joint"] for k in ("en", "zh")]
        available = all(v["paired"]["delta"] >= 0 and v["single"]["delta"] >= 0.05 for v in comparisons)
        assert available == answer["decision"]["quality"][a]
        if a != "image":
            all_cases = comparisons + [
                primary[k]["mixed"]["differences"][a + "/image"] for k in ("en", "zh")
            ]
            assert all(v["paired"]["lower"] > 0 for v in all_cases) == answer["decision"]["primary"][a]
    return dict(c)


def main(pin, outcome):
    t = perf_counter()
    cg = cpu()
    torch.set_num_threads(1)
    if not __debug__ or REPORT.exists() or not outcome or sha(grade.OUT) != outcome:
        raise ValueError("Need a signed grade file for a fresh verification")
    rows, answers = trial.verify(pin)
    answer = read(grade.OUT)
    assert answer["freeze"] == pin and answer["bindings"] == grade.contracts()
    public = list(grade.load_rows(grade.LEDGER, answer["ledger"]))
    check = check_all(public, rows, answers)
    counts = summarize(public, answer)
    score = dict(
        check=check,
        totals=counts,
        freeze=pin,
        outcome=outcome,
        grades=answer["ledger"],
        script=sha("research/check_stream_image_pointer.py"),
        cost=receipt(cg, t),
    )
    write(REPORT, score)
    print(sha(REPORT), check, counts, score["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
