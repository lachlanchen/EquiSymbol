"""Read all wire addresses, independently compare handoff marks and recompute deliveries."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from research.glyph_law.inputs import bounds, receipt
from research.stream_legend import sha, write
from .. import emit as paired
from .. import score as old
from ..compile import require
from ..roster import EARLIER, PARITY, ANSWERS
from . import replay as native
from .inventory import PUBLIC, load, PRIMARY, ORIGINAL

RESULT = PUBLIC / "result.json"


def releases(pin):
    require(
        sha(native.FREEZE) == pin and sha(PRIMARY) == ORIGINAL and sha(EARLIER) == PARITY,
        "Changed predecessor",
    )
    record = json.loads(native.FREEZE.read_bytes())
    inventory, data = load(record["inventory"])
    earlier = json.loads(PRIMARY.read_bytes())
    pair, rows, panel = paired.load_earlier_freeze(earlier["freeze"])
    require(
        sha(native.RAW) == record["outputs"]
        and native.bindings() == record["bindings"]
        and sha(ANSWERS) == earlier["delivery"],
        "Answer binding",
    )
    require(
        earlier["earlier"] == PARITY
        and record["panel"] == pair["panel"]
        and pair["relation"] == inventory["first"],
        "Changed reservation",
    )
    return record, inventory, data, earlier, rows, panel


def main(pin):
    t = perf_counter()
    torch.set_num_threads(1)
    limit = bounds(8, False)
    require(not RESULT.exists(), "Keep scores")
    record, inventory, data, earlier, rows, panel = releases(pin)
    first = json.loads(old.FREEZE.read_bytes())
    from ..compile import RECEIPT

    require(sha(RECEIPT) == first["relation"], "Initial map")
    book = old.Book(data, json.loads(RECEIPT.read_bytes())["enumeration"]["table"])
    complete = defaultdict(set)
    for name, value in book.ink.items():
        complete[book.original(name)].add(value)

    @lru_cache(maxsize=None)
    def extend(ink):
        options = complete.get(ink, set())
        if len(options) != 1:
            return ("unlisted" if not options else "ambiguous"), ink
        glyph = next(iter(options))
        return ("identical" if ink == glyph else "converted"), glyph

    counters = Counter()
    names = Counter()
    marks = Counter()
    by = defaultdict(Counter)
    panels = {x for group in panel.values() for x in group}
    panel_counts = Counter()
    terms = ("position", "page", "slots", "stop", "wire", "returned", "cells")
    subjects = set()
    fallback = set()
    with gzip.open(ANSWERS) as ref, gzip.open(paired.RAW) as prior, gzip.open(native.RAW) as raw:
        for source, out, a, b in zip(
            rows, map(json.loads, ref), map(json.loads, prior), map(json.loads, raw), strict=True
        ):
            require(source["id"] == out["id"] == a["id"] == b["id"], "Changed case order")
            s = source["question"]
            previous, frames = book.group(s)
            raw_marks = frames["unchanged"]
            routes, after = zip(*map(extend, raw_marks), strict=True)
            substituted = False
            missing = False
            for c, left, right, target in zip(
                s, frames["converted"], after, frames["portable"], strict=True
            ):
                marks["total"] += 1
                if c not in book.plain:
                    marks["fallback"] += 1
                    fallback.add(c)
                    missing = True
                if c not in book.ink:
                    marks["outside_atlas"] += 1
                if left != target:
                    substituted = True
                    marks["previous_mismatch"] += 1
                    marks["previous_mismatch_fallback"] += int(c not in book.plain)
                marks["still_different"] += int(right != target)
            names.update(routes)
            require(
                list(routes) == b["routes"] and a["routes"] == previous, "Physical decision mismatch"
            )
            pred = b["answer"]
            ground = book.check(source, out, frames["portable"])
            prior_score = book.check(source, a["converted"], frames["converted"])
            score = book.check(source, pred, after)
            original = all(out[k] == pred[k] for k in terms)
            confidence = all(out[k] == pred[k] for k in ("pointer", "logits", "shortcut"))
            match = frames["portable"] == list(after)
            prior_entry = pred["page"] == a["converted"]["page"]
            tag = old.panel(source)
            subjects.add(tag)
            facts = dict(
                n=1,
                previous_different=int(substituted),
                fallback=int(missing),
                identical=int(match),
                same_delivery=int(original),
                same_scores=int(confidence),
                all_three=int(match and original and confidence),
                exact=int(score["whole"]),
                original_exact=int(ground["whole"]),
                primary_exact=int(prior_score["whole"]),
                recovered=int(score["whole"] and not prior_score["whole"]),
                lost=int(not score["whole"] and prior_score["whole"]),
                previous_page_changed=int(not prior_entry),
                rejected=int(score["rejected"]),
                stop=int(score["stop"]),
            )
            counters.update(facts)
            by[tag].update(facts)
            if source["id"] in panels:
                panel_counts.update(facts)

    require(
        record["examples"] == counters["n"] == 6882
        and record["letters"] == names
        and panel_counts["n"] == 32,
        "Roster mismatch",
    )
    require(
        counters["previous_different"] == 6882 - earlier["overall"]["pixels"],
        "Earlier physical evidence differs",
    )
    for k in subjects:
        group = earlier["groups"][k]
        require(
            by[k]["original_exact"] == group["portable"]["whole"]
            and by[k]["primary_exact"] == group["converted"]["whole"],
            "Changed outcome",
        )
    outcome = counters["all_three"] == 6882 and inventory["time_passed"]
    require(
        sha(native.FREEZE) == pin
        and sha(native.RAW) == record["outputs"]
        and sha(ANSWERS) == earlier["delivery"],
        "Changed during verification",
    )
    cost = receipt(limit, t)
    require(cost["seconds"] < 3600 and not cost["swap_bytes"], "Budget")
    write(
        RESULT,
        dict(
            schema="atlas.complete.check.v1",
            freeze=pin,
            primary=ORIGINAL,
            inventory=record["inventory"],
            verified_by={
                str(p): sha(p)
                for p in (Path(__file__), native.DIR.parent / "score.py", Path("radial/form_link.py"))
            },
            marks=marks,
            types=len(fallback),
            cases=counters,
            letters=names,
            groups=dict(by),
            panel=panel_counts,
            passed=outcome,
            cost=cost,
        ),
    )
    print("terminal", sha(RESULT), outcome)


if __name__ == "__main__":
    main(*sys.argv[1:])
