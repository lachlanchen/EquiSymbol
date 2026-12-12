"""Re-evaluate ordered successes from original response indices and rectangles."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time
import argparse

from research.seal_stream_whole import refs, CHECK, REVIEW
from research.stream_whole_questions import requests
from research.stream_pointer_questions import questions
from research.stream_whole_sources import P, read, write, sha, D
from research.train_stream_column import expense

PREVIOUS = "7c9910cf33c663d23e999049f7bd2a43971fadba2688835f7fbc4e3d22a2522d"
RESULT = P / "result.json"
LOG = D / "replies.jsonl.gz"
RECOUNT = P / "replay.json"


def good(want, got, assigned, location, angle, dimensions):
    if not assigned or len(want) != len(got):
        return False
    pairs = {}
    seen = set()
    for idx, j in zip(want, got, strict=True):
        if idx in pairs and pairs[idx] != j:
            return False
        if idx not in pairs and j in seen:
            return False
        pairs[idx] = j
        seen.add(j)
        x, y, u, v = location[j]
        a, b, r, s = assigned[idx]
        w, h = dimensions
        for _ in range(angle):
            a, b, r, s = b, w - r, s, w - a
            w, h = h, w
        iw = min(r, u) - max(a, x)
        ih = min(s, v) - max(b, y)
        if iw <= 0 or ih <= 0 or 3 * iw * ih < (u - x) * (v - y) + (r - a) * (s - b):
            return False
    return True


def main(pin):
    if not pin or sha(RESULT) != pin or RECOUNT.exists() or not __debug__:
        raise ValueError("Bad replay")
    start, cpu = time.perf_counter(), time.process_time()
    summary = read(RESULT)
    assert sha(P / "freeze.json") == PREVIOUS and sha(LOG) == read(P / "freeze.json")["files"][LOG.name]
    assert sha(CHECK) == REVIEW
    out = {}
    for part, fn in (("fresh", requests), ("same_phrases", questions)):
        totals = Counter()
        diff = Counter()
        typed = defaultdict(Counter)
        unique = Counter()
        compared = {
            ("search", "group"),
            ("full", "v2greedy"),
            ("full", "full_reverse"),
            ("small", "small_reverse"),
            ("search", "type"),
        }
        active = [("search", "v1"), ("full", "search"), ("full", "v1")]
        transitions = {k: Counter() for k in active}
        changes = {}
        body = summary["panels"][part]["metrics"]
        with gzip.open(LOG, "rt", encoding="utf8") as f:
            for i, ((src, marks), responses) in enumerate(zip(refs(), map(json.loads, f), strict=True)):
                assert src["id"] == responses["id"] and src["png"] == responses["png"]
                names = [title for box, title in marks]
                boxes = [box for box, title in marks]
                grid = responses["page"]
                assert grid
                where = [r["box"] for r in grid["raw"]]
                for q, rec in zip(fn(i), responses["responses"][part], strict=True):
                    assert q["prompt"] == rec["prompt"]
                    wanted = (
                        [names.index(a) for a in q["labels"] if a in names]
                        if q["labels"] is not None
                        else list(range(len(names)))
                    )
                    whole = q["labels"] is None
                    res = rec["outputs"]
                    assert res.keys() == body.keys()
                    hits = {}
                    for k, g in res.items():
                        r = g["indices"]
                        success = g["status"] == "ok" and good(
                            wanted, r, boxes, where, grid["vote"]["turns"], src["size"]
                        )
                        hits[k] = int(success)
                        totals[k] += int(success)
                        unique[k] += 1
                        if whole:
                            typed[k]["column"] += int(success)
                        else:
                            typed[k]["named"] += int(success)
                        if k in ("v1", "search", "full") and whole:
                            typed[k]["empty_column"] += int(not r)
                            typed[k]["long_column"] += int(len(r) > len(wanted))
                            typed[k]["duplicate_column"] += int(
                                len(r) == len(grid["indices"]) * 2 and r == grid["indices"] * 2
                            )
                        if len(set(wanted)) < len(wanted):
                            typed[k]["repeat"] += int(success)
                    for k, control in compared:
                        diff[k + "/" + control] += int(res[k]["indices"] != res[control]["indices"])
                    for k, control in active:
                        code = hits[k] - hits[control]
                        transitions[k, control][code] += 1
                        tag = f"{k}/{control}/{code}"
                        if code and tag not in changes:
                            changes[tag] = dict(
                                index=i,
                                source=src["png"],
                                prompt=q["prompt"],
                                candidate=res[k].get("image"),
                                control=res[control].get("image"),
                            )
        for k, v in body.items():
            assert unique[k] == v["results"]["all"]["n"]
            assert totals[k] == v["results"]["all"]["exact"]
            for tag in ("named", "column", "repeat"):
                assert typed[k][tag] == v["results"].get(tag, {}).get("exact", 0)
        for (k, control), freq in transitions.items():
            s = summary["panels"][part]["comparisons"][k + "-" + control]["all"]
            assert freq[1] == s["win"] and freq[-1] == s["loss"]
        out[part] = dict(
            graded=sum(unique.values()),
            correct=totals,
            details=typed,
            disagreements=dict(sorted(diff.items())),
            movements={a + "/" + b: dict(x) for (a, b), x in transitions.items()},
            first=changes,
        )
        print(
            part, sum(unique.values()), dict(diff), {k: dict(typed[k]) for k in ("v1", "search", "full")}
        )
    write(
        RECOUNT,
        dict(
            scores=pin,
            answers=PREVIOUS,
            review=REVIEW,
            source=sha(Path("research/check_stream_whole.py")),
            panels=out,
            cost=expense(start, cpu),
        ),
    )
    print(sha(RECOUNT))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("score")
    main(p.parse_args().score)
