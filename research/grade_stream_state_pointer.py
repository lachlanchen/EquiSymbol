"""Paired quotation outcomes after closure of all state-based selectors."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np

from research import emit_stream_state_pointer as trial
from research import grade_stream_image_pointer as parent
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

old = parent.old
PRIOR = "01696b752d1f510f05d2209e9d4cf0b5eafeeb0152a128712a249ab21680e5c1"
REVIEW = "41fb2525cb8680a06b388f5154b4b80b530af94696dbef7668e4f92eb0a8f9e0"
OUT = trial.PUBLIC / "result.json"
LEDGER = trial.PUBLIC / "questions.jsonl.gz"
SCRIPT = "research/grade_stream_state_pointer.py"
ARMS = ("image", "native", "partner", *trial.ARMS)
CONTRASTS = (
    ("combined", "native"),
    ("combined", "image"),
    ("combined", "partner"),
    ("context", "native"),
    ("symbol", "native"),
    ("combined", "context"),
    ("combined", "symbol"),
    ("combined", "combined-no-context"),
    ("combined", "combined-no-symbol"),
)
SEED = 125411
N = 10000


def earlier():
    verified = trial.first.OUT / "verification.json"
    assert sha(verified) == REVIEW and sha(parent.OUT) == PRIOR
    old_card = read(parent.OUT)
    assert (
        read(verified)["outcome"] == PRIOR
        and read(verified)["freeze"] == old_card["freeze"] == trial.PARENT
    )
    assert old_card["bindings"] == parent.contracts()
    assert sha(parent.LEDGER) == old_card["ledger"] == read(verified)["grades"]
    return dict(control=PRIOR, proof=REVIEW, ledger=old_card["ledger"], script=sha(SCRIPT))


def authenticate(rows, replies, joint):
    stats = Counter()
    h = read(trial.first.CLOSURE)["files"]["answers.jsonl.gz"]
    past = load_rows(trial.first.ROOT / "answers.jsonl.gz", h)
    covered = set()
    with ZipFile(trial.ROOT / "answers.zip") as packets:
        for i, (src, a, b) in enumerate(zip(rows, replies, past, strict=True)):
            assert i == a["index"]
            assert all(a[k] == b[k] for k in ("index", "question", "source", "words", "layout"))
            assert all(
                a["evidence"][k] == b["observations"]["native"][k] for k in ("windows", "missing")
            )
            stats["attention_differences"] += (
                a["evidence"]["attention"] != b["observations"]["native"]["attention"]
            )
            q, p = trial.cases.case(joint, src)
            assert list(map(len, a["words"])) == [len(q), len(p)]
            for arm, result in a["arms"].items():
                assert (result is None) == a["evidence"]["missing"]
                if result is None:
                    stats["missing"] += 1
                    continue
                assert result["arm"] == arm
                key = result["surface"] + ".eqg"
                response = old.packet(joint, p, result, packets.read(key))
                covered.add(key)
                stats["valid"] += 1
                stats["returned"] += len(response)
                stats["anonymous"] += len(result["anonymous"])
            if i % 512 == 511:
                print("verified", i + 1, dict(stats), flush=True)
        assert covered == set(packets.namelist()) and len(covered) == len(packets.namelist())
    closure = read(trial.CLOSURE)
    assert stats["attention_differences"] == closure["counts"].get("attention_queries_changed", 0)
    assert len(covered) == closure["distinct"]
    return dict(stats, distinct=len(covered))


def occurrences(text, options):
    seen = set()
    for term in options:
        assert term
        j = text.find(term)
        assert j >= 0
        while j != -1:
            seen.add((j, j + len(term)))
            j = text.find(term, j + 1)
    return sorted(seen)


def overlap(item, spans):
    if not item["valid"]:
        return dict(overlap=0.0, touches=False, contains=False, inside=False)
    lo = item["left"]
    hi = lo + item["answer_length"]
    number = max(max(0, min(hi, y) - max(lo, x)) / (max(hi, y) - min(lo, x)) for x, y in spans)
    assert (number == 1) == item["literal"]
    return dict(
        overlap=number,
        touches=number > 0,
        contains=any(lo <= x and hi >= y for x, y in spans),
        inside=any(lo >= x and hi <= y for x, y in spans),
    )


def grade(replies, joint):
    assert sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    refs = read(old.sources.KEY)
    sources = old.sources.inputs(old.pictures.data.SOURCES)
    result = []
    previous = list(load_rows(parent.LEDGER, earlier()["ledger"]))
    face = old.marks.Face("eval")
    for sheet, ref in zip(sources, refs, strict=True):
        doc = sheet["index"]
        assert doc == ref["index"]
        raw = sheet["context"]
        options = ref["labels"]
        shared = [occurrences(raw, options[j]) for j in (0, 1)]
        for v, view in enumerate(old.marks.KINDS):
            bank = [
                {old.marks.paint(joint, face, sheet["key"], view, y).fingerprint for y in group}
                for group in options
            ]
            for side in (0, 1):
                i = doc * 6 + 2 * v + side
                src = previous[i]
                pred = replies[i]
                assert i == len(result) == src["index"] == pred["index"]
                assert (
                    src["doc"],
                    src["view"],
                    src["slot"],
                    src["length"],
                    src["task"],
                    src["lang"],
                ) == (doc, view, side, len(raw), sheet["track"], sheet["language"])
                row = {k: w for k, w in src.items() if k != "arms"}
                row["arms"] = {}
                for arm in ARMS:
                    item = (
                        src["arms"][arm]
                        if arm in src["arms"]
                        else parent.grade(
                            pred["arms"][arm],
                            raw,
                            pred["words"][1],
                            options[side],
                            options[1 - side],
                            bank[side],
                            bank[1 - side],
                        )
                    )
                    row["arms"][arm] = item | overlap(item, shared[side])
                result.append(row)
    assert len(result) == len(replies) == 3078
    return result


def summary(rows):
    n = len(rows) // 2
    assert n and len({v["doc"] for v in rows}) == n
    assert all(
        a["doc"] == b["doc"] and a["slot"] == 0 and b["slot"] == 1
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    )
    methods = {}
    arrays = {}
    for arm in ARMS:
        out = [r["arms"][arm] for r in rows]
        ok = arrays[arm] = np.array([v["exact"] for v in out], bool).reshape(n, 2)
        attributes = {
            k: sum(v[k] for v in out)
            for k in (
                "exact",
                "literal",
                "spelling",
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
                "reading_edits",
                "reading_characters",
            )
        }
        methods[arm] = dict(
            **attributes,
            both=int(ok.all(1).sum()),
            neither=int((~ok.any(1)).sum()),
            exact_unnamed=sum(v["exact"] and v["unencoded"] for v in out),
            exact_changed=sum(v["exact"] and v["changed"] > 0 for v in out),
            exact_requires_ink=sum(
                v["exact"] and r["needs_ink"] for v, r in zip(out, rows, strict=True)
            ),
            mean_iou=sum(v["overlap"] for v in out) / (2 * n),
            repeated=sum(
                a["valid"] and a["sha256"] == b["sha256"]
                for a, b in zip(out[::2], out[1::2], strict=True)
            ),
        )
    # Restart the same PCG64 stream at every contrast within the block.
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, n, (N, n))
    diff = {}
    for a, b in CONTRASTS:
        diff[a + "/" + b] = parent.compare(arrays[a], arrays[b], draws) | dict(
            changes=sum(r["arms"][a]["sha256"] != r["arms"][b]["sha256"] for r in rows)
        )

    def interaction(both):
        def value(k):
            return arrays[k].all(1).astype(int) if both else arrays[k].mean(-1)

        return parent.interval(
            value("combined") - value("context") - value("symbol") + value("native"), draws
        )

    return dict(
        articles=n,
        questions=2 * n,
        measures=methods,
        differences=diff,
        interaction=dict(paired=interaction(True), single=interaction(False)),
    )


def decide(results):
    broad = {}
    local = {}
    # Integer arithmetic retains equality at exactly three and two points.
    for lang in ("en", "zh"):
        for view, g in results["all"][lang].items():
            d = g["differences"]["combined/native"]
            if view == "mixed":
                broad[lang] = d["paired"]["lower"] > 0
                local[lang + "/single"] = 100 * (d["up"] - d["down"]) >= 3 * g["questions"]
                local[lang + "/both"] = d["gains"] >= d["losses"]
            else:
                local[lang + "/" + view] = 100 * (d["up"] - d["down"]) >= -2 * g["questions"]
    return dict(
        cross_language=broad,
        local=local,
        both_lower_positive=all(broad.values()),
        qualifies_for_intervention=all(local.values()),
    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or LEDGER.exists():
        raise ValueError("Retain the first assessment")
    previous = earlier()
    rows, submissions = trial.verify(pin)
    _, joint = old.lexicon()
    evidence = authenticate(rows, submissions, joint)
    ledger = grade(submissions, joint)
    results = {
        part: {
            lang: {
                view: summary(
                    [
                        r
                        for r in ledger
                        if r["lang"] == lang and r["view"] == view and part in ("all", r["task"])
                    ]
                )
                for view in old.marks.KINDS
            }
            for lang in ("en", "zh")
        }
        for part in ("new", "repeat", "all")
    }
    decision = decide(results)
    assert previous == earlier()
    with TemporaryDirectory(dir=trial.HERE) as dest:
        path = Path(dest) / LEDGER.name
        pin2 = save_rows(path, ledger)
        path.rename(LEDGER)
    record = dict(
        freeze=pin,
        bindings=previous,
        ledger=pin2,
        check=evidence,
        results=results,
        decision=decision,
        bootstrap=dict(draws=N, seed=SEED, unit="article"),
        cost=receipt(cg, start),
    )
    write(OUT, record)
    print("result", sha(OUT), decision, record["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
