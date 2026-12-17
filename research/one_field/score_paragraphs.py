"""Grade the complete printed roster, including layout failures and anonymous signs."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np
from research.context_words.confirmation import grade as first
from research.stream_legend import sha, read
from research.stream_exam_kit import load_rows
from research.visual_reading import replay
from . import common as c, paragraphs as p, records, metrics as m

M = m.DRAWS
r = first.r
PRIOR = first.selection.NOMINEE
KEYS = ("exact", "spelling", "both_criteria")
ARMS = (*c.ORDER, "erased", "interaction", "forced", "question", "qwen")


def evaluate(page, layout, passage, truth):
    """Recover which complete printed symbols the returned rectangles select."""
    visible = {i for i, z in enumerate(layout) if z.visible}
    recount = replay.verify.ink_index(page.size, layout)
    choices = [{"".join(passage[a:b].split()) for a, b in spans} for spans in truth]

    @lru_cache(maxsize=256)
    def locate(boxes):
        boxes = [x for x in boxes if x != (0, 0, 0, 0)]
        coverage = replay.verify.crop_coverage(page.size, layout, boxes)
        assert coverage == recount(boxes)
        return coverage

    def score(reply, slot):
        failed = reply["status"] != "ok"
        sites = [] if failed else locate(tuple(tuple(v) for v in reply["locations"]))
        text = reply["text"]
        spelled = not failed and text is not None and "".join(text.split()) in choices[slot]
        position, strict = replay.original.score(
            dict(failed=failed, sites=sites, view="image"), truth[slot], visible
        )
        return dict(
            slot=slot,
            exact=position,
            strict=strict,
            spelling=spelled,
            both_criteria=position and spelled,
            sites=sites,
            failed=failed,
            camera=reply["camera"],
        )

    return score


def authenticate(sealed, comparison):
    x, calls, clock = p.saved(sealed["bindings"]["paragraphs"])
    if not comparison or sha(first.OUT) != comparison:
        raise ValueError("Require the complete prior paragraph comparison")
    summary = read(first.OUT)
    assert summary["inputs"][0] == x["bindings"]["earlier"]
    assert summary["model"] == x["bindings"]["nominee"]
    assert all(sha(k) == v for k, v in summary["code"].items())
    old = list(load_rows(first.LEDGER, summary["ledger"]))
    assert len(old) == summary["articles"] and len(calls) == 8 * len(old)
    control = read(first.generator.OUT)
    assert sha(first.generator.OUT) == summary["inputs"][1]
    return x, calls, clock, old, control


def grade(sealed, comparison):
    report, calls, clock, old, control = authenticate(sealed, comparison)
    _, docs, pages, _ = p.originals(report["bindings"])
    assert sha(r.Y) == read(r.OUT)["targets"]
    labels = {item["id"]: item for item in read(r.Y)}
    fonts = {(k, v): r.printer(k, v) for k in r.FONTS for v in r.VIEWS}
    timed = defaultdict(list)
    for t in clock:
        timed[t["index"]].append(t)
    rows = []
    for ordinal, (doc, peer) in enumerate(zip(docs, old, strict=True)):
        k = doc["key"]
        assert doc["id"] == peer["id"] and peer["key"] == k
        label = labels[doc["id"]]
        assert label["key"] == k and len(label["targets"]) == 2
        for view in r.VIEWS:
            page, layout = fonts[k[:2], view].print(doc["passage"])
            raw = first.judge.r.old.encode(page, "clean")
            scorer = evaluate(page, layout, doc["passage"], label["targets"])
            matches = []
            a = defaultdict(list)
            for i in range(ordinal * 8, (ordinal + 1) * 8):
                rec = calls[i]
                if rec["format"] != view:
                    continue
                j = rec["slot"]
                assert raw == pages[rec["page"]] and rec["ordinal"] == ordinal
                candidate = rec["outputs"]["aligned"]
                erasure = rec["condition"] == "erased"
                prior = records.programmed(rec["outputs"][report["bindings"]["nominee"]])
                original = peer["scores"][replay.native(PRIOR, view, rec["condition"])][j]
                check = scorer(prior, j)
                matches.append(all(check[y] == original[y] for y in (*KEYS, "strict", "sites")))
                if erasure:
                    a["erased"].append(scorer(candidate["auto"], j))
                    continue
                for arm, out in rec["outputs"].items():
                    hit = scorer(out["auto"], j)
                    if arm == "aligned":
                        hit.update(
                            timing=[
                                dict(
                                    ns=t["ns"],
                                    sweep=t["sweep"],
                                    identical=t["reply"] == out["auto"],
                                    **scorer(t["reply"], j),
                                )
                                for t in timed[i]
                            ]
                        )
                        assert len(hit["timing"]) == (3 if rec["clock"] else 0)
                    a[arm].append(hit)
                a["forced"].append(scorer(records.programmed(candidate), j))
            for dst, src in (
                ("question", "qwen-question"),
                ("qwen", "qwen-" + view),
                ("interaction", first.selection.REFERENCE + "-" + view),
            ):
                a[dst] = peer["scores"][src]
            assert set(a) == set(ARMS) and len(matches) == 4
            assert all([v["slot"] for v in t] == [0, 1] for t in a.values())
            rows.append(dict(id=doc["id"], key=k, format=view, scores=dict(a), matches=sum(matches)))
        if (ordinal + 1) % 64 == 0:
            print("matched print coordinates", ordinal + 1, flush=True)
    return rows, report, control


def flatten(r):
    values = {}
    for key, pair in r["scores"].items():
        for criterion in ("exact",) if key in ("qwen", "question") else KEYS:
            n = sum(int(x[criterion]) for x in pair)
            name = key + "." + criterion
            values[name] = n / 2
            values[name + "_pair"] = float(n == 2)
    return values


def population(rows, draws=M):
    assert len(rows) == len(set(x["id"] for x in rows))
    rng = np.random.Generator(np.random.PCG64(m.SEED))
    cohorts = {}
    data = []
    for k in r.NAMES:
        sample = [x for x in rows if x["key"] == k]
        assert len(sample) >= r.MIN[k]
        fields = [flatten(x) for x in sample]
        baseline = [
            (a + "-" + b + "." + y + q, a + "." + y + q, b + "." + y + q)
            for a, b in (
                ("aligned", name) for name in ("direct", "next", "erased", "interaction", "forced")
            )
            for y in KEYS
            for q in ("", "_pair")
        ]
        base = [
            ("aligned-qwen." + y + q, "aligned." + y + q, "qwen.exact" + q)
            for y in KEYS
            for q in ("", "_pair")
        ]
        external = [
            ("qwen-question.exact" + q, "qwen.exact" + q, "question.exact" + q) for q in ("", "_pair")
        ]
        values = m.estimates(
            [x["id"] for x in sample], fields, baseline + base + external, draws=draws, rng=rng
        )
        cohorts[k] = m.report(values, len(sample) * 2, len(sample))
        data.append(values)
    assert len(r.NAMES) == len(data) == 4
    macro = {k: sum(v[k] for v in data) / 4 for k in data[0]}
    overall = {
        k: sum(
            cohorts[name]["documents"] * samples[k] for name, samples in zip(r.NAMES, data, strict=True)
        )
        / len(rows)
        for k in data[0]
    }
    return dict(
        cohorts=cohorts,
        macro=m.report(macro, len(rows) * 2, len(rows)),
        pooled=m.report(overall, len(rows) * 2, len(rows)),
    )


def clock(rows, view, x, generator):
    costs = {}
    for name in ("aligned", "qwen"):
        chosen = [v for item in rows for v in item["scores"][name] if v["timing"]]
        assert len(chosen) == 128
        assert all([t["sweep"] for t in v["timing"]] == [0, 1, 2] for v in chosen)
        selected = [t for v in chosen for t in v["timing"]]
        sweeps = [[v["timing"][s]["ns"] for v in chosen] for s in range(3)]
        price = m.latency(sweeps)
        printed = "exact" if name == "qwen" else "spelling"
        stopped = sum(int(t[printed]) for t in selected)
        costs[name] = dict(
            layout=view,
            clock=price,
            calls=len(selected),
            stable=sum(int(t["identical"]) for t in selected),
            correct=stopped,
            seconds_per_spelling=sum(price["seconds"]) / stopped if stopped else None,
            exact_sites=sum(int(t["exact"]) for t in selected) if name == "aligned" else None,
        )
    board = [m.energy(*z["board"]) for z in x["serial"] if z["format"] == view]
    assert len(board) == 3
    ref = m.energy(*generator["energy"][1:])
    keys = {z["uuid"] for z in board + [ref]}
    stable = all(z["stable"] == z["calls"] for z in costs.values())
    speed = m.speed(
        costs["aligned"]["clock"], costs["qwen"]["clock"], len(keys) == 1 and None not in keys, stable
    )
    return dict(
        **speed,
        measures=costs,
        board=board,
        comparator_all_views=ref,
        peaks=[x["cost"]["allocated"], generator["cost"]["allocated"]],
        load=[x["models"]["aligned"]["restore"], generator["load"]],
    )


def summarize(rows, x, generator, *, draws=M):
    views = {}
    for view in r.VIEWS:
        sample = [v for v in rows if v["format"] == view]
        assert len(sample) * 2 == len(rows)
        result = population(sample, draws)
        routes = x["counts"]["routes"][view]
        assert routes["n"] == len(sample)
        usage = clock(sample, view, x, generator)
        overall = result["pooled"]["measures"]
        macro = result["macro"]["measures"]
        lost = {k: overall["aligned-forced." + k]["mean"] for k in KEYS}
        base = min(
            z["measures"]["aligned-qwen.spelling"]["interval"][0] for z in result["cohorts"].values()
        )

        def sensitive(k):
            return macro[k + ".exact"]["interval"][0] > 0

        gates = dict(
            router=routes["lines"] * 100 >= 99 * routes["n"],
            spelling=lost["spelling"] >= -0.01 - 1e-12,
            position=lost["exact"] >= -0.01 - 1e-12,
            sensitive=sensitive("aligned-erased"),
            comparator=sensitive("qwen-question"),
            equivalent=base >= -0.03 - 1e-12,
        )
        views[view] = dict(
            statistics=result,
            layout=routes,
            prior_checks=4 * len(sample),
            prior_matched=sum(v["matches"] for v in sample),
            cost=usage,
            forced_comparison=lost,
            weakest=base,
            decisions=gates,
        )

    def both(*keys):
        return all(v["decisions"][k] for v in views.values() for k in keys)

    return dict(
        views=views,
        decision=dict(
            sharing=both("router", "spelling", "position"),
            matched=both("sensitive", "comparator", "equivalent"),
            hundred=all(v["cost"]["hundred"] for v in views.values()),
            individual=all(v["cost"]["individual"] for v in views.values()),
        ),
    )
