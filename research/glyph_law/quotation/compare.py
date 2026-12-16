"""Pairwise outcomes and invariant-prefix audit on the true free responses."""

from __future__ import annotations

from base64 import b64decode
from collections import Counter
import sys
from time import perf_counter

import numpy as np
from radial import stream_visible_reply as pen, stream_page_fill as physical
from research.glyph_law.quotation import data as d, emit, retention as run
from research.glyph_law.retention import old, novel, path
from research.glyph_law import retained, inputs as src
from research.stream_legend import write, sha, read
from research.stream_exam_kit import load_rows

ARMS = ("shared", "plain", "switch")
SEED = 8125941
DRAWS = 10000
RESULT = d.PUBLIC / "result.json"


def _stamp_prefix(record, end):
    n = sum(step["verb"] == pen.DRAW for step in record["trace"][:end])
    if not n:
        return b""
    table = physical.read_sheet(b64decode(record["png"], validate=True))
    assert len(table) >= n
    return table[:n].numpy().tobytes()


def invariant(base, other):
    """Same-initial-input test. Recurrent events need only match up to the first lift."""
    if not base or not other:
        return Counter(unavailable_both=1) if base == other else Counter(missing_call=1)
    if base["page"] != other["page"]:
        return Counter(page_changed=1)
    x, y = base["trace"], other["trace"]
    a = next((i for i, u in enumerate(x) if u["verb"] == pen.LIFT), len(x))
    b = next((i for i, u in enumerate(y) if u["verb"] == pen.LIFT), len(y))
    take = a < len(x)
    agree = (
        a == b
        and take == (b < len(y))
        and all(left["verb"] == right["verb"] for left, right in zip(x[:a], y[:b], strict=True))
    )
    if agree:
        agree = _stamp_prefix(base, a) == _stamp_prefix(other, b)
    out = Counter(
        comparable=1, prefix_equal=int(agree), prior_lifts=int(take), prior_no_lift=int(not take)
    )
    if not take:
        out["no_lift_identical_record"] = int(base == other)
        out["no_lift_identical_reply"] = int(
            agree and all(base[k] == other[k] for k in ("answer", "stop", "png"))
        )
    elif agree:
        out["same_first_address"] = int(all(x[a][k] == y[b][k] for k in ("begin", "end")))
    return out


def _inputs(reports):
    checks = {}
    transfer = {a: {} for a in ARMS}
    for suite in emit.suites(emit.TASK):
        stats = {a: Counter() for a in d.ARMS}
        aligned = [
            load_rows(emit.raw(emit.TASK, a, suite), reports[a]["outputs"][suite]["file"]) for a in ARMS
        ]
        for rows in zip(*aligned, strict=True):
            assert len({r["uid"] for r in rows}) == 1
            for name, record in zip(ARMS, rows, strict=True):
                if suite == "transfer":
                    assert record["uid"] not in transfer[name]
                    transfer[name][record["uid"]] = record["call"]
                if name == "shared":
                    continue
                for field in ("call", "continuation"):
                    x, y = rows[0][field], record[field]
                    if field == "call" or x or y:
                        stat = invariant(x, y)
                        if field == "call" and (stat["page_changed"] or stat["missing_call"]):
                            raise ValueError("Inconsistent input for independent call")
                        stats[name].update(stat)
        checks[suite] = stats
    return transfer, checks


def _marks():
    queries, book = novel.study.requests(old.sweep.TRANSFER)
    assert sha(novel.study.KEY) == read(novel.study.STUDY)["key"]
    keys = read(novel.study.KEY)
    found = {}
    for req, address, key in zip(queries, book["cases"], keys, strict=True):
        chunks, order = novel.study.spans(req, key)
        assert chunks == req["chunks"] and order == key["slot"] and address["rank"] == key["rank"]
        # The exchange changes the pictures, never the desired location.
        for side, index in enumerate(order):
            pos = len(req["questions"][side]) + 4 + len(chunks[0]) + index * (1 + len(chunks[1]))
            found[(key["rank"], side)] = pos
    return found


def first(record, position, exact):
    if record is None or not record["trace"]:
        category = "no_action"
    elif record["trace"][0]["verb"] != pen.LIFT:
        category = "first_not_lift"
    elif not all(record["trace"][0][k] == position for k in ("begin", "end")):
        category = "wrong_interval"
    elif exact:
        category = "correct_first_and_reply"
    else:
        category = "right_first_wrong_finish"
    # A lookup or field action before the first picture cannot count as a plain reply.
    if exact and category != "correct_first_and_reply":
        raise ValueError("Unexpected successful picture trajectory")
    return category


def _load(name, vector, receipt, locations):
    if name == "shared":
        folder = retained.score.PUBLIC
    else:
        folder = run.PUBLIC
    manifest = d.checked(folder / (name + "-reading.json"), receipt)
    assert manifest["arm"] == name
    stats = {}
    for rec in load_rows(path(name, "transfer-grades"), manifest["ledgers"]["transfer"]):
        key = rec["rank"]
        uid = f'{key}/{rec["side"]}/{rec["mode"]}/{int(rec["blank"])}'
        call = vector.pop(uid)
        outcome = rec["grades"]["writer"]
        mode = rec["mode"]
        trial = stats.setdefault((rec["track"], rec["language"]), {})
        family = trial.setdefault(key, {})
        position = rec["side"], mode, int(rec["blank"])
        assert position not in family
        detail = (
            first(call, locations[key, rec["side"]], outcome["exact"]) if mode != "original" else None
        )
        family[position] = (outcome, detail)
    assert not vector and sum(len(row) for row in stats.values()) == 180
    return stats


def interval(diff, sample):
    per_page = diff.mean(1)
    bands = np.quantile(per_page[sample].mean(1), [0.025, 0.975])
    return dict(
        delta=float(per_page.mean()),
        bounds=bands.tolist(),
        gains=int((diff == 1).sum()),
        losses=int((diff == -1).sum()),
        pages_gained=int((per_page > 0).sum()),
        pages_lost=int((per_page < 0).sum()),
    )


def group(cases, generator):
    ordered = list(cases["shared"])
    n = len(ordered)
    draws = generator.integers(0, n, (DRAWS, n))
    outcome = {}
    vectors = {}
    for name in ARMS:
        trial = cases[name]
        assert list(trial) == ordered
        table = outcome[name] = {}
        for blank, label in enumerate(("intact", "blank")):
            text = []
            image = []
            errors = Counter()
            totals = Counter()
            for uid in ordered:
                rows = trial[uid]
                assert len(rows) == 12
                text.append([rows[k, "original", blank][0]["exact"] for k in (0, 1)])
                item = []
                for mode in ("pictures", "exchange"):
                    for side in (0, 1):
                        grades, where = rows[side, mode, blank]
                        assert grades["exact"] in (0, 1)
                        item.append(grades["exact"])
                        errors[where] += 1
                        totals.update(grades)
                image.append(item)
            ok = np.asarray(image, dtype=np.int8)
            count = np.asarray(text, dtype=np.int8)
            vectors[name, label] = ok
            table[label] = dict(
                pictures=int(ok[:, :2].sum()),
                exchange=int(ok[:, 2:].sum()),
                all_four=int(ok.all(axis=1).sum()),
                natural=int(count.sum()),
                both_natural=int(count.all(axis=1).sum()),
                error=errors,
                whole=totals,
            )
            assert sum(errors.values()) == n * 4 and totals["exact"] == int(ok.sum())
    right = vectors["switch", "intact"]
    controls = dict(plain=("plain", "intact"), shared=("shared", "intact"), blank=("switch", "blank"))
    delta = {k: interval(right - vectors[key], draws) for k, key in controls.items()}
    s = outcome["switch"]["intact"]
    checks = dict(
        majority=min(s["pictures"], s["exchange"]) > n,
        all_four=s["all_four"] > 0,
        **{k: v["bounds"][0] > 0 for k, v in delta.items()},
    )
    return dict(pages=n, arms=outcome, contrasts=delta, checks=checks, passed=all(checks.values()))


def compare(freeze, old_pin, new_pin):
    timer = perf_counter()
    cg = src.bounds(8, False)
    if RESULT.exists():
        raise FileExistsError(RESULT)
    _, reports = emit.check(freeze)
    past = d.checked(retained.RESULT, old_pin)
    current = d.checked(run.PUBLIC / "result.json", new_pin)
    assert (
        current["prior"] == old_pin
        and current["freeze"] == freeze
        and current["code"] == sha(run.__file__)
    )
    assert past["freeze"] == read(emit.JOINT)["prior"] and past["code"] == sha(retained.__file__)
    raw, proof = _inputs(reports)
    receipts = {**past["readbacks"], **current["readbacks"]}
    locations = _marks()
    data = {a: _load(a, raw[a], receipts[a], locations) for a in ARMS}
    generator = np.random.Generator(np.random.PCG64(SEED))
    stats = {}
    for category, language, expected in (
        ("separate", "zh", 64),
        ("separate", "en", 64),
        ("original", "en", 52),
    ):
        label = f"{category}/{language}"
        entry = group({a: data[a][category, language] for a in ARMS}, generator)
        assert entry["pages"] == expected
        for name in ARMS:
            for state, v in entry["arms"][name].items():
                key = "transfer/" + label + "/" + state + "/"
                metric = current["statistics"][key + "both"]["sums"][name]
                assert v["whole"] == metric
                assert v["natural"] == current["statistics"][key + "original"]["sums"][name]["exact"]
        stats[label] = entry
    passed = stats["separate/zh"]["passed"] and stats["separate/en"]["passed"]
    preservation = current["decisions"]["switch"]["passed"]
    replay = all(
        row["prefix_equal"] == row["comparable"]
        and row["prior_no_lift"] == row["no_lift_identical_reply"]
        for suite in proof.values()
        for row in suite.values()
    )
    cost = src.receipt(cg, timer)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        RESULT,
        dict(
            registration=d.PLAN,
            freeze=freeze,
            previous=old_pin,
            retention=new_pin,
            code=sha(__file__),
            seed=SEED,
            draws=DRAWS,
            statistics=stats,
            paths=proof,
            main=passed,
            retained=preservation,
            invariant=replay,
            eligible=passed and preservation and replay,
            cost=cost,
        ),
    )
    print("terminal", sha(RESULT), passed, preservation, replay, flush=True)


if __name__ == "__main__":
    compare(*sys.argv[1:])
