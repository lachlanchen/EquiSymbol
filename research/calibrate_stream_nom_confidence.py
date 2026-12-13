"""Fit a conditional mark criterion and preserve all returned images and codes."""

from collections import Counter
import math
import sys
import time
from research.prepare_stream_nom_confidence import PUBLIC, PRIVATE, DEV, DATA, prev, receipt, cpu
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha

PLAN = "4418b717417752cdcd64b7f840d04a61b3c7fe070fde6d5327f3c748976ba197"
CHOSEN = PUBLIC / "choice.json"
SEAL = PUBLIC / "freeze.json"
DISPLAY = PRIVATE / "masks.jsonl.gz"
MODES = ("primary", "aligned95", "aligned96", "aligned98", "aligned99")


def evaluate(scores, accepted):
    if len(scores) != len(accepted):
        raise ValueError("mask length")
    u = Counter()
    for (_, matched, correct, high), yes in zip(scores, accepted, strict=True):
        u["proposed"] += 1
        u["matched"] += int(matched)
        u["forced"] += int(correct)
        u["supplementary_matched"] += int(high)
        u["possible"] += int(correct and high)
        u["named"] += int(yes)
        u["unmatched_named"] += int(yes and not matched)
        u["right"] += int(yes and correct)
        u["supplementary_named"] += int(yes and high)
        u["supplementary_right"] += int(yes and high and correct)
    return u


def cutoff(scores, percent, conditional=False):
    if not scores or not 1 <= percent <= 100 or not all(math.isfinite(t[0]) for t in scores):
        raise ValueError("invalid development data")
    possible = sum(y and h for s, m, y, h in scores)
    right = asked = rare = exact = 0
    previous = None
    ranked = sorted(scores, key=lambda x: -x[0])
    for i, (s, matched, y, h) in enumerate(ranked):
        if not matched and (y or h):
            raise ValueError("outcome for an unpaired mark")
        right += y
        asked += matched
        rare += h
        exact += int(y and h)
        if i + 1 < len(ranked) and ranked[i + 1][0] == s:
            continue
        if (
            asked
            and 100 * right >= asked * percent
            and (not conditional or (rare and 100 * exact >= 91 * rare and 2 * exact >= possible))
        ):
            previous = s
    return previous


def mask(first, margin, threshold):
    result = []
    for v, d in zip(first, margin, strict=True):
        if not (-1.0001 <= v <= 1.0001 and 0 <= d <= 2.13):
            raise ValueError("invalid measured similarity")
        result.append(threshold is not None and v + 2 * d >= threshold)
    return result


def block(t, j):
    return j is not None, j == t, j is not None and len(j) == 1 and ord(j) > 65535


def derive(material):
    if not __debug__ or sha(DEV) != material or sha(PUBLIC / "calibration.md") != PLAN:
        raise ValueError("unverified development data")
    dev = read(DEV)
    assert sha(PUBLIC / "design.md") == dev["design"] and sha(prev.DEV) == dev["validation"]
    state = read(prev.DEV)
    _, alphabet, _ = prev.data.inventory(state["bindings"]["bank"])
    docs = list(load_rows(DATA, dev["source"]))
    records = []
    original = []
    for p in docs:
        records.extend(
            (m + 2 * d, *block(alphabet[j], g))
            for m, d, j, g in zip(p["first"], p["margin"], p["rows"], p["gold"], strict=True)
        )
        original.extend(p["mask"])
    assert len(docs) == 25 and len(records) == 5426
    choices = {"primary": cutoff(records, 97, True)}
    choices.update({f"aligned{i}": cutoff(records, i) for i in (95, 96, 98, 99)})
    assert tuple(choices) == MODES
    top = sorted(s[0] for s in records)[len(records) // 2]
    comparisons = dict(
        previous=evaluate(records, original),
        highest_half=evaluate(records, [v[0] >= top for v in records]),
    )
    for key, t in choices.items():
        comparisons[key] = evaluate(records, [t is not None and r[0] >= t for r in records])
    assert comparisons["previous"]["forced"] == dev["right"]
    assert comparisons["previous"]["named"] == dev["shown"]
    return dict(
        plan=PLAN,
        material=material,
        version=sha("research/calibrate_stream_nom_confidence.py"),
        validation=dev["validation"],
        binding=state["bindings"],
        choices=choices,
        dev=comparisons,
    )


def fit(material):
    start = time.perf_counter()
    g = cpu()
    if CHOSEN.exists():
        raise FileExistsError(CHOSEN)
    chosen = derive(material)
    write(CHOSEN, dict(**chosen, cost=receipt(g, start)))
    print(sha(CHOSEN), chosen["choices"], chosen["dev"]["primary"], flush=True)


def selection(pin):
    if not __debug__ or sha(CHOSEN) != pin:
        raise ValueError("unverified threshold")
    policy = read(CHOSEN)
    assert {k: v for k, v in policy.items() if k != "cost"} == derive(policy["material"])
    return policy


def records(rows, choices):
    for row in rows:
        arm = row["arms"]["trained"]
        shown = {key: mask(arm["first"], arm["margin"], q) for key, q in choices.items()}
        yield dict(
            source=row["source"],
            id=row["id"],
            group=row["group"],
            visual=row["visual"],
            address=arm["address"],
            shown=shown,
        )


def apply(choice, release):
    start = time.perf_counter()
    g = cpu()
    if SEAL.exists() or DISPLAY.exists():
        raise FileExistsError(SEAL)
    policy = selection(choice)
    base, _, rows, _, _ = prev.verify(release)
    assert policy["validation"] == base["validation"] and policy["binding"] == base["bindings"]
    saved = save_rows(DISPLAY, records(rows, policy["choices"]))
    write(
        SEAL,
        dict(
            choice=choice,
            source=release,
            decisions=saved,
            observations=base["emissions"],
            pages=base["pages"],
            crops=base["crops"],
            cost=receipt(g, start),
        ),
    )
    print(sha(SEAL), flush=True)


if __name__ == "__main__":
    {"fit": fit, "apply": apply}[sys.argv[1]](*sys.argv[2:])
