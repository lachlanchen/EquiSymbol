"""Recompute the one-picture certificates using a full sort and scaled positive sums."""

from __future__ import annotations
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from math import exp, expm1, fsum, inf, log
from time import perf_counter
import sys

import numpy as np
from radial.stream_folio import Glyph
from radial import stream_whole_ink
from radial.stream_written_page import square
from research.glyph_law import inputs as src
from research.glyph_law.emit import old
from research.glyph_law.quotation import data as d, ceiling
from research.glyph_law.single import emit, score
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, write

DEST = emit.PUBLIC / "recount.json"


def shape(pic):
    return pic.width, pic.height, pic.rgba


class Inventory:
    def __init__(self, stamps):
        self.raw = sha256(b"".join(bytes(x) for x in stamps)).hexdigest()
        self.pics = [shape(square(row)) for row in stamps]
        self.index = {x: i for i, x in enumerate(self.pics)}
        assert len(stamps) == len(self.index)


def total(values):
    peak = max(values)
    return peak + log(fsum(exp(x - peak) for x in values))


def masses(f, raw, count):
    """Separate all first actions from the control events and parse every start."""
    k = raw["drawings"]
    n = raw["cells"]
    assert n == count and f.tell() == raw["offset"]
    row = np.fromfile(f, dtype="<f8", count=k + n + n + 3)
    assert len(row) == k + n + n + 3 and np.isfinite(row).all()
    draw, onset, short, control = np.split(row, [k, k + n, k + 2 * n])
    assert (short <= onset + 1e-12).all()
    error = abs(float(np.exp(row[: k + n]).sum() + np.exp(control).sum()) - 1)
    assert error < 1e-10
    return draw, onset, short, control, error


def independent(inventory, positions, item, f, mark):
    """No imports of decision helpers. All order, strict bound and hit checks start at route scores."""
    expected = item["decision"]
    events = item["raw"]
    groups = {}
    j = 0
    for address, picture in enumerate(positions):
        if isinstance(picture, Glyph):
            groups.setdefault(shape(picture), []).append((address, j))
            j += 1
    draw, start, short, control, err = masses(f, events, j)
    assert len(draw) == len(inventory.pics)
    labels = list(groups)
    k = len(labels)
    # Disjoint slots for copies and unmerged drawings. Use a common
    # group only for dimensions and RGBA bytes that agree exactly.
    values = np.tile(np.pad(draw, (k, 0), constant_values=-inf), (3, 1))
    best, single, first = values
    duplicate = overlap = 0
    routes = {}
    for place, tag in enumerate(labels):
        options = {}
        for addr, jj in groups[tag]:
            options["lift", addr] = [float(short[jj]), float(short[jj]), float(start[jj])]
        if tag in inventory.index:
            overlap += 1
            u = inventory.index[tag]
            options["draw", u] = [float(draw[u])] * 3
            values[:, k + u] = -inf
        duplicate += int(len(options) > 1)
        routes[place] = options
        terms = list(zip(*options.values(), strict=True))
        values[:, place] = [max(terms[0]), total(terms[1]), total(terms[2])]
    assert expected["aliases"] == duplicate and expected["cross_kind"] == overlap
    nn = k + len(draw) - overlap
    assert expected["outcomes"] == nn
    assert (single <= first + 2e-12).all()
    sorted_ids = np.argsort(-single, kind="stable")[:nn]
    assert np.isfinite(single[sorted_ids]).all()
    used = inspected = 0
    s = np.full_like(single, -inf)
    residual = first.copy()
    certified = False
    drift = 0.0

    def image(i):
        return labels[i] if i < k else inventory.pics[i - k]

    def options(i):
        if i < k:
            return routes[i]
        return {("draw", i - k): [float(draw[i - k])] * 3}

    def check(x, y):
        nonlocal drift
        assert x is not None or y == -inf
        if x is not None:
            delta = abs(x - float(y))
            assert delta < 2e-9, (x, y)
            drift = max(drift, delta)

    for group in events["stops"]:
        assert not certified and inspected < min(nn, 64)
        stop = iter(group)
        for slot in sorted_ids[inspected : min(inspected + 8, 64, nn)]:
            closure = {}
            terms = []
            for (route, idx), mass in options(slot).items():
                if route not in closure:
                    branch, loc, score = next(stop)
                    assert branch == route and loc == idx and np.isfinite(score) and score <= 1e-11
                    closure[route] = score
                    used += 1
                value = mass[1] + closure[route]
                terms.append(value)
                if slot < k:
                    mass.append(value)
            s[slot] = total(terms)
            x = float(first[slot])
            assert float(s[slot]) <= x + 2e-12
            residual[slot] = (
                float(s[slot]) + log(expm1(x - float(s[slot])))
                if 0 < x - float(s[slot]) < 30
                else (-inf if x <= float(s[slot]) else x + log(1 - exp(float(s[slot]) - x)))
            )
            inspected += 1
        assert next(stop, None) is None
        top = int(s.argmax())
        runner = float(np.partition(s, -2)[-2]) if len(s) > 1 else -inf
        absent = float(single[sorted_ids[inspected]]) if inspected < nn else -inf
        cutoff = max(runner, absent)
        certified = bool(float(s[top]) > cutoff + 1e-6)
    assert certified or inspected == min(nn, 64)
    assert expected["inspected"] == inspected and expected["tested_routes"] == used
    check(expected["singleton_rival"], cutoff)
    rival = max(runner, float(residual.max()), float(control.max()))
    check(expected["unrestricted_rival"], rival)
    full = bool(certified and s[top] > rival + 1e-6)
    assert expected["unrestricted"] == full

    def report(name, scores, column):
        # Recheck the winning physical cell, its preferred route and complete mass.
        ix = int(np.argmax(scores))
        packed = expected[name]
        key = (*packed["shape"], b64decode(packed["pixels"], validate=True))
        assert key == image(ix)
        check(packed["logp"], scores[ix])
        choices = options(ix)
        path = max(choices, key=lambda r: choices[r][column]) if ix < k else ("draw", ix - k)
        assert list(path) == packed["route"] and packed["routes"] == len(choices)
        return int(key == shape(mark))

    got = dict(
        individual=report("individual", best, 0),
        prefix=report("prefix", first, 2),
        single=report("single", single, 1),
    )
    leading = report("leading", s, 3)
    assert expected["completed"] == (expected["leading"] if certified else None)
    got["completed"] = int(certified and leading)
    multiplicity = len(groups.get(shape(mark), [])) + int(shape(mark) in inventory.index)
    audit = dict(
        stopped=int(certified),
        unrestricted=int(full),
        unrestricted_hit=int(full and leading),
        looked=inspected,
        conditional=used,
        aliases=duplicate,
        cross_kind=overlap,
        cap=int(inspected == 64),
        missing=0,
    )
    diag = Counter(
        first_alternatives=nn,
        source_starts=j,
        stops=used,
        target_in_drawings=int(shape(mark) in inventory.index),
        target_multiple=int(multiplicity > 1),
        aliases_present=int(duplicate > 0),
        coinciding_routes=int(overlap > 0),
        queries=1,
    )
    return got, audit, diag, drift, err


def verify_stats(ordered, claim):
    """A second count by article, using bootstrap frequency matrices."""
    expected = (("separate/en", 64), ("separate/zh", 64), ("original/en", 52))
    generator = np.random.Generator(np.random.PCG64(8126007))
    weight = {}
    for name, size in expected:
        draw = generator.integers(0, size, (10000, size))
        freq = np.zeros((10000, size), dtype=np.int16)
        np.add.at(freq, (np.arange(10000)[:, None], draw), 1)
        assert (freq.sum(1) == size).all()
        weight[name] = freq
    weight["all"] = np.hstack(list(weight.values()))
    by_request = {r["id"]: r for r in ordered}
    intervals = 0
    for arm in ("shared", "switch"):
        modes = ("free", "individual", "prefix", "single", "completed")
        for dataset, w in weight.items():
            group_data = claim["arms"][arm][dataset]
            series = {}
            for flag, part in enumerate(("intact", "blank")):
                costs = Counter()
                counts = {mode: Counter() for mode in modes}
                total = {mode: Counter() for mode in modes}
                keys = set()
                for r in ordered:
                    if r["blank"] != flag or dataset not in ("all", r["track"]):
                        continue
                    rr = r["arms"][arm]
                    costs.update(rr["cost"])
                    costs["target_once"] += int(r["instances"] == 1)
                    costs["target_repeated"] += int(r["instances"] > 1)
                    g = (list(weight).index(r["track"]), r["group"])
                    x = (g, r["mode"], r["side"])
                    assert x not in keys
                    keys.add(x)
                    for key in modes:
                        hit = int(rr["hits"][key])
                        total[key][g] += hit
                        counts[key][r["mode"]] += hit
                        counts[key]["hits"] += hit
                assert len(keys) == group_data[part]["queries"] == w.shape[1] * 4
                assert dict(costs) == group_data[part]["work"]
                for key in modes:
                    data = np.array([v for _, v in sorted(total[key].items())], dtype=np.int64)
                    assert len(data) == w.shape[1]
                    counts[key]["all_four"] = int(sum(data == 4))
                    assert dict(counts[key]) == group_data[part]["sums"][key]
                    series[key, flag] = data
            accepted = series["completed", 0]
            for name, diffs in group_data["contrasts"].items():
                other = series["completed", 1] if name == "blank" else series[name, 0]
                for metric, denom in (("question", 4), ("all_four", 1)):
                    x = accepted - other if denom == 4 else (accepted == 4) * 1 - (other == 4) * 1
                    absolute = diffs[metric]
                    assert np.mean(x) / denom == absolute["mean"]
                    boot = np.sort((w @ x) / (w.shape[1] * denom))
                    lower = boot[249] * 0.025 + boot[250] * 0.975
                    upper = boot[9749] * 0.975 + boot[9750] * 0.025
                    np.testing.assert_allclose(absolute["ci"], [lower, upper], rtol=0, atol=5e-13)
                    if denom == 1:
                        assert absolute["gains"] == sum(x == 1) and absolute["losses"] == sum(x == -1)
                    else:
                        wins = losses = 0
                        for r in ordered:
                            if r["blank"] or dataset not in ("all", r["track"]):
                                continue
                            s = r["arms"][arm]["hits"]["completed"]
                            if name == "blank":
                                other_value = by_request[r["id"].rsplit("/", 1)[0] + "/1"]["arms"][arm][
                                    "hits"
                                ]["completed"]
                            else:
                                other_value = r["arms"][arm]["hits"][name]
                            wins += int(s > other_value)
                            losses += int(s < other_value)
                        assert absolute["gains"] == wins and absolute["losses"] == losses
                    intervals += 1
    main = claim["arms"]["shared"]
    g = main["all"]
    gates = dict(
        single=g["contrasts"]["single"]["all_four"]["ci"][0] > 0,
        blank=g["contrasts"]["blank"]["all_four"]["ci"][0] > 0,
        strata=all(
            main[label]["intact"]["sums"]["completed"]["all_four"]
            >= main[label]["intact"]["sums"]["single"]["all_four"]
            for label, _ in expected
        ),
        resolved=g["intact"]["work"].get("stopped", 0) + g["blank"]["work"].get("stopped", 0) >= 1368,
    )
    assert gates == claim["gates"] and all(gates.values()) == claim["passed"] and intervals == 80
    return intervals


def recount(pin):
    timer = perf_counter()
    root = src.bounds(8, False)
    if DEST.exists():
        raise FileExistsError(DEST)
    result = d.checked(score.RESULT, pin)
    assert result["code"] == sha(score.__file__) and result["readings"] == 1440
    binding, records, roster, _ = score.authenticate(result["freeze"])
    source = old.plan.Sources()
    truth = ceiling.targets(source)
    inv = Inventory(stream_whole_ink.read_pictures(emit.BANK).numpy())
    previous = d.checked(ceiling.RESULT, binding["ceiling"])
    checked = {r["id"]: r for r in load_rows(ceiling.LEDGER, previous["ledger"])}
    rows = list(load_rows(score.LEDGER, result["ledger"]))
    assert len(truth) == len(checked) == len(rows) == 1440
    report = {}
    biggest = norm = 0.0
    for a, r in records.items():
        assert r["bank_bytes"] == inv.raw
        ledger, binary = emit.files(a)
        tally = Counter()
        with binary.open("rb") as f:
            for q, item, obs in zip(
                emit.pages(source, roster), load_rows(ledger, r["ledger"]), rows, strict=True
            ):
                key = q.uid
                assert item["id"] == obs["id"] == key
                target = truth[key]
                assert obs["group"] == target["page"] and obs["track"] == target["track"]
                assert (obs["mode"], obs["side"], obs["blank"]) == (
                    target["mode"],
                    target["side"],
                    target["blank"],
                )
                measurement = obs["arms"][a]
                if q.page is None:
                    assert checked[key]["missing"] and not any(measurement["hits"].values())
                    assert measurement["cost"] == {"missing": 1}
                    continue
                assert old.record.original(q.page) == checked[key]["visible"] == item["page"]
                mark = target["picture"]
                assert obs["instances"] == sum(
                    isinstance(p, Glyph) and shape(p) == shape(mark) for p in q.page.positions
                )
                got, work, diag, drift, err = independent(inv, q.page.positions, item, f, mark)
                got["free"] = checked[key]["records"][a]["success"]
                assert got == measurement["hits"] and work == measurement["cost"]
                biggest = max(biggest, drift)
                norm = max(norm, err)
                tally.update(diag)
            assert not f.read(1)
        assert (
            tally["stops"] == r["work"]["conditional_stops"] and tally["queries"] == r["work"]["pages"]
        )
        report[a] = dict(tally)
    intervals = verify_stats(rows, result)
    cost = src.receipt(root, timer)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        DEST,
        dict(
            code=sha(__file__),
            result=pin,
            registration=emit.PLAN,
            arms=report,
            intervals=intervals,
            highest_absolute_log_error=biggest,
            highest_normalization_error=norm,
            cost=cost,
        ),
    )
    print("terminal", sha(DEST), intervals, biggest, norm)


if __name__ == "__main__":
    recount(*sys.argv[1:])
