"""Compare fixed and updated eyes on the very same automatic rectangles."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import sys
import time
import numpy as np

from research import emit_stream_nom_adaptation as release
from research import grade_stream_nom_reader as scoring
from research.emit_stream_nom_adaptation import train, data, fixed, cpu, receipt, PUBLIC, PRIVATE
from research.stream_exam_kit import save_rows
from research.stream_legend import read, write, sha

RESULT = PUBLIC / "result.json"
LEDGER = PRIVATE / "evaluation.jsonl.gz"
KEYS = ("archive", "fixed", "fixed_selective", "previous_offset", "trained", "selective")


def support(labels, seed):
    with np.load(data.SAMPLES, allow_pickle=False) as z:
        real, ty = z["label"], z["addresses"]
        total = np.concatenate((real, ty))
        order = train.draws(seed, len(real), len(ty), train.STEPS).numpy()
        measured = read(train.FIT)["draws"]
        if measured["sha"] != sha256(order.astype("<i4").tobytes()).hexdigest():
            raise ValueError("training addresses")
        visits = np.bincount(order.flatten(), minlength=len(total))
        assert measured["seen_fonts"] == int((visits[len(real) :] > 0).sum())
        sets = []
        for idx in (total[visits > 0], real[visits[: len(real)] > 0], ty[visits[len(real) :] > 0], ty):
            sets.append({labels[j] for j in np.unique(idx)})
        assert len(sets[0]) == measured["used"] and sets[0] == sets[1] | sets[2]
    return sets


def sections(c, used):
    if len(c) != 1:
        return []
    all_seen, real, type_seen, rendered = used
    keys = ["optimized" if c in all_seen else "no_gradient"]
    name = "real" if c in real else "type_only" if c in type_seen else "not_drawn"
    keys.append(name)
    if c in rendered:
        keys.append("rendered")
    if ord(c) > 65535:
        keys += ["high_" + v for v in keys]
    return keys


def compare(before, after):
    if set(before) != set(after) or len(before) != 4:
        raise ValueError("book count")
    a = np.array(
        [(before[g]["edit"] - after[g]["edit"]) / before[g]["reference"] for g in sorted(before)]
    )
    assert all(before[g]["reference"] == after[g]["reference"] for g in before)
    draws = np.random.Generator(np.random.PCG64(train.SEED)).integers(0, 4, size=(10000, 4))
    return dict(
        saved=a.mean().item(),
        improved=int((a > 0).sum()),
        bounds=np.percentile(a[draws].mean(1), [2.5, 97.5]).tolist(),
    )


def summary(rows):
    totals = {k: Counter() for k in KEYS}
    per = {k: defaultdict(Counter) for k in KEYS}
    gains = Counter()
    for row in rows:
        gains.update(row["changes"])
        for name, z in row["arms"].items():
            totals[name].update(z)
            per[name][row["group"]].update(z)
    assert all(
        r["high"] == 4822 and r["high_ordered"] == 4808 and r["all"] == 22032 for r in totals.values()
    )
    means = {
        name: sum(g["edit"] / g["reference"] for g in cnt.values()) / 4 for name, cnt in per.items()
    }
    bands = {k: compare(per["fixed"], per[k]) for k in KEYS}
    ref = compare(per["archive"], per["trained"])
    z = totals["trained"]
    policy = scoring.admit(
        dict(
            verified=True,
            forced=z,
            masked=totals["selective"],
            change=ref["saved"],
            improved=ref["improved"],
        )
    )
    gain = bands["trained"]
    upgrade = bool(
        policy["offer"]
        and z["high_right"] > totals["fixed"]["high_right"]
        and gain["improved"] >= 3
        and gain["saved"] > 0
    )
    decision = dict(previous=policy, prefer=upgrade, automatic=upgrade and policy["name"])
    for k in ("all", "high", "high_novel", "high_no_gradient"):
        assert (
            gains[k + "_gained"] - gains[k + "_lost"] == z[k + "_right"] - totals["fixed"][k + "_right"]
        )
    # Group totals omit small support cells. They are available on the combined panel.
    books = {
        g: {
            k: {
                field: per[k][g][field]
                for field in (
                    "pages",
                    "all",
                    "reference",
                    "edit",
                    "assigned",
                    "all_right",
                    "high",
                    "high_named",
                    "high_right",
                )
            }
            for k in KEYS
        }
        for g in sorted(per["fixed"])
    }
    return dict(
        decision=decision,
        mean_error=means,
        paired=bands,
        vs_archive=ref,
        totals=totals,
        transition=gains,
        groups=books,
    )


def grade(pin, parent_grade):
    t = time.perf_counter()
    cg = cpu()
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError("existing ledger")
    doc, letters, rows, prev, ctrl = release.verify(pin)
    if sha(scoring.RESULT) != parent_grade or read(scoring.RESULT)["freeze"] != doc["control"]:
        raise ValueError("changed control")
    previous = read(scoring.RESULT)
    used = support(letters, train.SEED)
    digests = {q[2] for x in read(data.ORDER) for q in x["matches"]}
    earlier, test, seen, book = scoring.cohort(doc["control"])
    assert earlier == prev and book.startswith(letters)
    prior = set(book[: fixed.PRIOR])
    now = set(letters)
    result = []
    for r, c, (old, chars) in zip(rows, ctrl, test, strict=True):
        assert c == old and r["source"] == old["source"]
        gold = [m["text"] or "" for m in chars]
        links = scoring.overlap.measure(scoring.overlap.xyxy([g["bbox_px"] for g in chars]), r["rect"])[
            "chain"
        ]
        pos = dict(links)
        tag = []
        for i, (glyph, z) in enumerate(zip(gold, chars, strict=True)):
            a = list(scoring.memberships(glyph, seen, prior, now, z)) + sections(glyph, used)
            if i in pos and r["central"][pos[i]] in digests:
                a.append("crop_shared")
            if len(glyph) == 1 and glyph not in now and ord(glyph) > 65535:
                a.append("high_absent")
            tag.append(a)
        base = c["arms"][prev["arm"]]
        candidate = r["arms"]["trained"]
        answers = [c["arms"]["archived"], base, base, r["arms"]["previous_offset"], candidate, candidate]
        counts = {}
        for name, arm in zip(KEYS, answers, strict=True):
            show = arm["mask"] if "selective" in name else [True] * len(r["rect"])
            counts[name] = scoring.measure(gold, arm["text"], show, pos, tag)
        changes = Counter()
        for i, j in links:
            m = base["text"][j] == gold[i]
            n = candidate["text"][j] == gold[i]
            if n != m:
                changes.update(q + ("_gained" if n else "_lost") for q in tag[i])
        result.append(
            dict(
                id=r["id"],
                source=r["source"],
                group=r["group"],
                links=links,
                arms=counts,
                changes=changes,
            )
        )
    x = summary(result)
    for cur, old in (("archive", "archived"), ("fixed", prev["arm"]), ("fixed_selective", "selective")):
        closed = previous["totals"][old]
        for j in ("all", "all_right", "high", "high_named", "high_right", "assigned", "edit"):
            assert closed[j] == x["totals"][cur][j]
    write(
        RESULT,
        dict(
            seed=train.SEED,
            freeze=pin,
            previous=parent_grade,
            producer=sha(__file__),
            observations=len(result),
            ledger=save_rows(LEDGER, result),
            cost=receipt(cg, t),
            **x,
        ),
    )
    print(sha(RESULT), x["decision"], flush=True)
    for name, v in x["totals"].items():
        print(
            name,
            [
                v[h]
                for h in (
                    "assigned",
                    "all_right",
                    "high_right",
                    "high_novel_right",
                    "high_no_gradient_right",
                    "edit",
                )
            ],
            x["mean_error"][name],
        )


if __name__ == "__main__":
    grade(*sys.argv[1:])
