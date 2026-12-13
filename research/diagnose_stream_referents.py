"""Where do a sign preference, order failure and genuine all-span failure differ?"""

from __future__ import annotations
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path
import sys
import time
import numpy as np

from research import grade_stream_referents as grade
from research import emit_stream_deictic as flow
from research import score_stream_referents as prior
from research.stream_referents import PUB, HOME, sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

REPORT = PUB / "margins.json"
WITNESS = HOME / "margins.jsonl.gz"
LAWS = Path("evidence/stream-v1/theory/referent.json")
FILE = "research/formal/StreamReferent.lean"
PROOF = "e9a4890d217447822b968c7ce4e4562c7e8464dceac932b489fb0af9320700d5"
CUES = ((0, 0), (0, 1), (1, 0), (1, 1))


def limits(values):
    # Use integer ratios of the actual binary32 logits, even near ties.
    a, b, c, d = values
    low = min(a, c)
    high = max(b, d)
    t = -(low + high) / 2
    robust = (low - high) / 2
    base = min(a, -b, c, -d)
    assert min(a + t, -(b + t), c + t, -(d + t)) == robust >= base
    return dict(
        cue_effect_both=a > b and c > d,
        one_offset=robust > 0,
        uncentered=base > 0,
        can_correct=base <= 0 < robust,
        no_shared_offset=robust <= 0 and a > b and c > d,
        guaranteed_quarter=robust > F(1, 2),
        tie=base == 0,
        negative=base < 0,
        minimum=float(base),
        bias=float(t),
        radius=float(robust / 2),
    )


def inspect(scores, tag, obs, method, marks):
    segments = tag["pieces"]
    lo = len(segments[0])
    hi = lo + len(segments[2]) + 1
    left, right = [F(float(scores[i, i])) for i in (lo, hi)]
    j = tag["referent"]
    correct = (lo, hi)[j]
    p = obs["call"]["selected"]
    assert divmod(int(scores.argmax()), len(scores)) == (p["begin"], p["end"] - 1)
    actual = p["begin"] == correct and p["end"] == correct + 1
    assert actual == marks["rows"][method]["span"]
    selected = float(scores[correct, correct])
    x = scores.copy()
    x[correct, correct] = -np.inf
    margin = F(selected) - F(float(x.max()))
    assert margin <= 0 or actual
    return (left - right, margin, actual)


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    assert __debug__ and not REPORT.exists() and sha(grade.REPORT) == pin
    assert sha(LAWS) == PROOF and read(LAWS)["modules"][FILE]["source"] == sha(FILE)
    graded = read(grade.REPORT)
    assert sha(prior.REPORT) == graded["measurements"]
    cfg = prior.close(graded["freeze"])
    entries, questions = prior.projected_rows()
    observations = defaultdict(dict)
    rows = load_rows(prior.SCORES, read(prior.REPORT)["scores"])
    for (task, u, archive), marker, grade_row in zip(flow.cases(), cfg["files"], rows, strict=True):
        assert grade_row["item"] == task
        if task["phase"] != flow.NEXT or task["task"] not in ("name", "ink"):
            continue
        tag, num = questions[task["i"]]
        assert entries[num]["id"]
        x, _ = flow.recover(cfg["identity"], task, archive, marker)
        for k in flow.METHODS[1:]:
            record = x["results"][k]
            key = (tag["task"], tag["z"], tag["pair"], k)
            case = (tag["flip"], tag["referent"])
            readings = inspect(flow.plane(record["scores"]), tag, record, k, grade_row)
            assert case not in observations[key]
            observations[key][case] = readings
    records = []
    groups = defaultdict(list)
    for (condition, z, pair, key), v in sorted(observations.items()):
        assert set(v) == set(CUES)
        values = [v[i][0] for i in CUES]
        margins = [v[i][1] for i in CUES]
        hit = all(v[i][2] for i in CUES)
        result = limits(values)
        result.update(
            complete=hit,
            strict_full=min(margins) > 0,
            full_tie=min(margins) == 0,
            lost_elsewhere=result["uncentered"] and not hit,
        )
        assert not result["strict_full"] or result["uncentered"]
        assert not hit or min(margins) >= 0
        groups[condition, z, key].append(result)
        records.append(
            dict(
                task=condition,
                z=z,
                pair=pair,
                key=key,
                source=[[int(x.numerator), int(x.denominator)] for x in values],
                margins=[float(x) for x in margins],
                result=result,
            )
        )
    aggregate = defaultdict(dict)
    for (task, z, key), group in groups.items():
        n = task + "/" + ("zh" if z else "en")
        assert len(group) == len(entries) // 2
        stats = Counter()
        for row in group:
            stats.update({k: int(v) for k, v in row.items() if isinstance(v, bool)})
        assert stats["complete"] == graded["contrasts"][n]["four"]["span"]["total"][key]
        aggregate[n][key] = dict(
            n=len(group),
            **stats,
            median_minimum=float(np.median([r["minimum"] for r in group])),
            median_radius=float(np.median([r["radius"] for r in group])),
        )
    write(
        REPORT,
        dict(
            script=sha(__file__),
            theory=PROOF,
            result=pin,
            totals=aggregate,
            groups=len(observations),
            rows=save_rows(WITNESS, records),
            cost=receipt(cg, start),
        ),
    )
    print(sha(REPORT), len(records), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
