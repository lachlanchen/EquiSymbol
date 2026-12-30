"""Language, place and choice on the very same occurrence. No new predictions."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np

from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol import window_reader as ws

from . import (
    study as s,
    grade as g,
    verify as v,
    emit,
    origin,
    select,
    render,
    intervals,
)
from .study import c

PLAN = "5ca27d006fa08af5fcd48abd81d4644f9aad388b83bd729847575ecb426b6793"
DETAIL = "reach.jsonl.gz"
WIDTH = 96
ARMS = ("region", "stream")
LOSSES = ("unreturned", "unlocated", "no_interval", "no_wording", "selection", "hit")


def reference_bits(frame, text, rectangles):
    """Independent set representation and geometry pass, retaining space in offsets."""
    out = []
    for x, y, u, bottom in rectangles:
        bits = 0
        for i, (cx, cy, _, _) in enumerate(frame):
            if x <= cx < u and y <= cy < bottom and text[i].strip():
                bits |= 1 << i
        out.append(bits)
    return out


def scan(bits, gold, capacity):
    target = sum(1 << i for i in gold)
    cutoff = 4 * len(gold)
    found = set()
    if not target:
        return found
    for i in range(len(bits)):
        here = 0
        for j in range(i, min(i + capacity, len(bits))):
            here |= bits[j]
            matches = 5 * (here & target).bit_count()
            if matches >= cutoff and matches >= 4 * here.bit_count():
                found.add((i, j + 1))
    return found


def known(text, characters, i, j):
    selection = characters[i:j]
    return None not in selection and g.score("".join(selection), text)[0]


def union(matches, record):
    winning = set()
    for i, j in matches:
        query = record[i:j]
        if not all(query):
            continue
        answer = "".join(query)
        if answer.strip():
            winning.add((i, j, tuple(v.official(answer))))
    return winning


def legal(n, q):
    plan = ws.windows(n, q)
    assert ws.INTERVAL == WIDTH
    group = []
    for part in plan:
        for i in range(part.first, part.stop):
            assert i == len(group)
            # All intermediate ends belong to this same window by the address rule.
            assert (
                part.address(i, i + 1) >= 0 and part.address(i, min(i + WIDTH, n)) >= 0
            )
            group.append(part)
    assert len(group) == n
    return group


def measure(z, item, frame, turn, history, truth, match):
    if turn["stop"] != "complete":
        assert match["answered"] == 0
        return dict(outcome="unreturned", proposed=0)
    q = turn["question"]["marks"] + (1 + history if turn["previous"] else 0)
    n = turn["page"]["marks"]
    plan = legal(n, q)
    correct = match["physical"]
    occupied = match["placed"]
    if not any(a for _, a in truth):
        assert not correct and not occupied
        return dict(outcome="unlocated", proposed=1)
    locs = frame["boxes"]
    data = np.frombuffer(z.read(turn["cuts"]), dtype="<i4").reshape(n, 4).tolist()
    reading = Carrier.receive(lexicon(), z.read(turn["page"]["sha"])).characters
    assert len(reading) == n
    text = item["passage"]
    geometry = intervals.memberships(locs, text, data)
    bit = reference_bits(locs, text, data)
    assert [sum(1 << x for x in subset) for subset in geometry] == bit
    all_ = set()
    hits = set()
    elapsed_sweep = elapsed_enum = elapsed_text = 0.0
    references = 0
    for gold, addresses in dict.fromkeys(
        (gold, frozenset(addr)) for gold, addr in truth if addr
    ):
        references += 1
        t = perf_counter()
        options = intervals.intervals(geometry, addresses, WIDTH)
        t1 = perf_counter()
        exhaustive = scan(bit, addresses, WIDTH)
        t2 = perf_counter()
        assert exhaustive == options
        for i, j in options:
            plan[i].address(i, j)
        readable = {(i, j) for i, j in options if known(gold, reading, i, j)}
        t3 = perf_counter()
        lookup = union(exhaustive, reading)
        target = tuple(v.official(gold))
        assert readable == {
            (a, b) for a, b, word in lookup if word == target and gold.strip()
        }
        elapsed_sweep += t1 - t
        elapsed_enum += t2 - t1
        elapsed_text += t3 - t2
        all_ |= options
        hits |= readable
    assert hits <= all_
    chosen = (turn["start"], turn["end"])
    assert (chosen in all_) == bool(occupied)
    assert (chosen in hits) == bool(correct)
    outcome = (
        "hit"
        if correct
        else "selection"
        if hits
        else "no_wording"
        if all_
        else "no_interval"
    )
    return dict(
        outcome=outcome,
        proposed=1,
        location=int(bool(all_)),
        transcript=int(bool(hits)),
        selected=correct,
        places=len(all_),
        words=len(hits),
        probes=sum(min(WIDTH, n - i) for i in range(n)) * references,
        annotations=references,
        sweep=elapsed_sweep,
        enumeration=elapsed_enum,
        testing=elapsed_text,
        learned=int(turn["word"] is not None),
        available_ends=n,
    )


def cases(result):
    _, r, pics, src = g.join(result["seal"])
    originals = {k: origin.original(k) for k in g.NAMES}
    frames = {
        (v["id"], v["view"]): v["items"][0] for v in s.rows(pics, render.GEOMETRY)
    }
    samples = list(s.rows(src, select.SOURCES))
    ans = list(s.rows(result, g.LEDGER))
    assert [v["id"] for v in ans] == [p["id"] for p in samples]
    with ZipFile(s.file(r, emit.MEDIA)) as z:
        for record in s.rows(r, emit.LOG):
            a, face, i = record["arm"], record["view"], record["position"]
            if a not in ARMS:
                continue
            case = samples[i]
            assert record["id"] == case["id"]
            corpus = case["corpus"]
            study = originals[corpus][case["document"]]["paragraphs"][case["paragraph"]]
            history = None
            for j, event in enumerate(record["events"]):
                truth = g.targets(case["passage"], study["qas"][j]["answers"])
                check = ans[i]["modes"][face][a]["answers"][j]
                m = measure(
                    z, case, frames[case["id"], face], event, history, truth, check
                )
                history = event["question"]["marks"] if "question" in event else None
                yield dict(
                    id=case["id"], i=i, arm=a, view=face, turn=j, corpus=corpus, **m
                )


def profile(rows):
    def tally(items):
        p = Counter(item["outcome"] for item in items)
        assert set(p) <= set(LOSSES)
        counts = {
            k: sum(v.get(k, 0) for v in items)
            for k in (
                "proposed",
                "location",
                "transcript",
                "selected",
                "places",
                "words",
                "probes",
                "annotations",
                "sweep",
                "enumeration",
                "testing",
            )
        }
        assert counts["location"] == counts["transcript"] + p["no_wording"]
        assert counts["transcript"] == counts["selected"] + p["selection"]
        return dict(total=len(items), partition={k: p[k] for k in LOSSES}, **counts)

    def per_arm(items):
        return {arm: tally([v for v in items if v["arm"] == arm]) for arm in ARMS}

    return {
        corpus: {
            screen: {
                str(turn): per_arm(
                    [
                        row
                        for row in rows
                        if (corpus == "all" or corpus == row["corpus"])
                        and (screen == "all" or screen == row["view"])
                        and (turn == "all" or row["turn"] == turn)
                    ]
                )
                for turn in (0, 1, "all")
            }
            for screen in (*g.DEVICES, "all")
        }
        for corpus in (*g.NAMES, "all")
    }


def main(pin):
    t, b = s.begin(
        "reach",
        s.R / "attainable.py",
        s.R / "intervals.py",
        s.R / "grade.py",
        s.R / "verify.py",
        "equisymbol/window_reader.py",
        "radial/stream_selection_input.py",
        "research/formal/StreamProjection.lean",
        c.check(s.A / "attainable.md", PLAN),
        s.A / "kernel.json",
        c.check(s.path("check"), pin),
    )
    verified = s.read("check", pin)
    assert verified["verified"]
    result = s.read("result", verified["result"])
    code = c.rows(s.W / DETAIL, cases(result))
    rows = list(c.consume(s.W / DETAIL, code))
    assert len(rows) == 8 * sum(
        v["paragraphs"] for v in result["values"]["sample"].values()
    )
    assert len({(a["id"], a["turn"], a["arm"], a["view"]) for a in rows}) == len(rows)
    aggregates = profile(rows)
    for subset in (*g.NAMES, "all"):
        for view in g.DEVICES:
            for arm in ARMS:
                assert (
                    aggregates[subset][view]["all"][arm]["selected"]
                    == result["counts"][subset][view][arm]["physical"]
                )
    assert sum(f.stat().st_size for f in s.W.rglob("*") if f.is_file()) <= 8 << 30
    s.finish(
        "reach",
        t,
        b,
        check=pin,
        observations=len(rows),
        measured=aggregates,
        files={DETAIL: code},
        exact=True,
    )
    print(aggregates["all"]["all"]["all"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
