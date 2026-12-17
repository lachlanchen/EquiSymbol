"""Original scan questions. Scores only from the authenticated prediction archives."""

from __future__ import annotations

from statistics import mean
from research.document_reading import assess as earlier
from research.stream_legend import sha, read
from research.stream_exam_kit import load_rows
from . import documents as d, records, warm, metrics as m


def row_score(row, references):
    text = row["text"] if row["status"] == "ok" else ""
    return earlier.measures(text or "", references)


def time_pair(native, other, rows, old):
    assert len(native) == len(other) == 3

    def qwen(r):
        return earlier.measures(r["text"], rows)

    def stopped(r):
        return earlier.measures(r["text"] if r["stop"] == "eos" else "", rows)

    calls = [row_score(r["reply"], rows) for r in native]
    seen = [qwen(r) for r in other]
    ended = [stopped(r) for r in other]
    methods = dict(system=calls, image=seen, stopped=ended)
    scores = {
        name: {key: mean(x[key] for x in v) for key in earlier.CODES} for name, v in methods.items()
    }
    scores.update(question=old["question"], first=old["image"], first_stopped=old["image_stopped"])
    return dict(values=scores, individual=methods)


def grade(sealed, specialist):
    b = sealed["bindings"]
    report, outputs, clocks = d.saved(b["documents"])
    control, all_passes = warm.saved(b["control"])
    assert report["bindings"]["model"] == sealed["model"]
    prior = report["bindings"]["prior"]
    if not specialist or sha(earlier.OUT) != specialist:
        raise ValueError("Require the complete independent scan results")
    result = read(earlier.OUT)
    assert result["binding"]["freeze"] == prior and result["complete"]
    assert result["binding"]["code"] == sha(earlier.__file__)
    old = list(load_rows(earlier.SCORES, result["cases"]))
    source = d.e.verify(report["bindings"]["pages"])
    refs = earlier.official(prior)
    n = d.e.PANELS
    large = all_passes[n:]
    scored = []
    for row, previous, x, gold in zip(outputs, old, source, refs, strict=True):
        i = row["index"]
        assert i == len(scored) and (row["page"], row["id"]) == (x["page"], x["id"])
        assert all(previous[k] == x[k] for k in ("index", "page", "id", "clean", "timing", "document"))
        assert previous["reference_lengths"] == [len(t) for t in gold]
        target = previous["scores"]
        values = {k: target[k] for k in ("spatial", "flat", "original")}
        routes = {}
        for arm, z in row["outputs"].items():
            values[arm] = row_score(z["auto"], gold)
            values["forced_" + arm] = row_score(records.programmed(z), gold)
            routes[arm] = z["auto"]["camera"]
        rec = dict(
            index=i, id=x["id"], document=x["document"], clean=x["clean"], routes=routes, scores=values
        )
        k = x["timing"]
        if k is not None:
            left, right = clocks[k::n], large[k::n]
            for a, h in enumerate((left, right)):
                assert all(r["index"] == i and r["timing"] == k for r in h)
                assert [v["pass"] if a else v["sweep"] for v in h] == [a, a + 1, a + 2]
            rec.update(timing=k, timed=time_pair(left, right, gold, previous["timed"]))
        scored.append(rec)
    assert len(scored) == d.e.N and sum("timed" in x for x in scored) == n
    return scored, report, control, clocks


def statistics(rows, timed=False, *, draws=m.DRAWS):
    if not rows:
        return None
    group = [x["document"] for x in rows]
    data = []
    for row in rows:
        scores = row["timed"]["values"] if timed else row["scores"]
        data.append({k + "." + v: score[v] for k, score in scores.items() for v in earlier.CODES})
    if timed:
        pairs = [("system", name) for name in ("image", "stopped", "first", "first_stopped")]
        pairs.extend([("image", "question"), ("first", "question")])
    else:
        pairs = [
            ("aligned", name)
            for name in (
                "direct",
                "next",
                "spatial",
                "flat",
                "original",
                "erased",
                "exchange",
                "forced_aligned",
            )
        ]
        pairs.extend(
            [
                ("forced_aligned", "forced_direct"),
                ("forced_aligned", "forced_next"),
                ("forced_aligned", "spatial"),
            ]
        )
    comparisons = [
        (a + "-" + b + "." + y, a + "." + y, b + "." + y) for a, b in pairs for y in earlier.CODES
    ]
    return m.summarize(group, data, comparisons, draws=draws)


def costs(subset, report, control, clocks):
    references = control["timing"]["timed"]
    assert all(len(r["timed"]["individual"]["image"]) == 3 for r in subset)
    rows = sorted(subset, key=lambda x: x["timing"])
    elapsed = m.latency([[r["ns"] for r in clocks if r["sweep"] == j] for j in range(3)])
    assert elapsed["n"] == references["n"] == len(rows) == d.e.PANELS
    runs = {}
    for key, table in [("image", references), ("system", elapsed)]:
        total = [sum(r["timed"]["individual"][key][j]["exact"] for r in rows) for j in range(3)]
        times = table["seconds"]
        runs[key] = dict(
            clock=table, exact=total, seconds_per_exact=sum(times) / sum(total) if sum(total) else None
        )
    draws = control["energy"]
    boards = dict(
        system=[m.energy(*s) for s in report["serial"]],
        image=[m.energy(draws[j], draws[j + 1]) for j in range(2, 5)],
    )
    uuids = {r["uuid"] for led in boards.values() for r in led}
    match = len(uuids) == 1 and None not in uuids
    stable = report["counts"]["agreement"]["answer"] == len(clocks) and control["timing"]["repeatable"]
    return dict(
        **m.speed(elapsed, references, match, stable),
        measurements=runs,
        energy=boards,
        originals=dict(system=report["counts"]["agreement"], image=control["timing"]["matches"]),
        device_peak=[report["cost"]["allocated"], control["cost"]["allocated"]],
        restore=[report["models"]["aligned"]["restore"], control["load"]],
    )


def summarize(rows, report, control, clocks, *, draws=m.DRAWS):
    selected = [r for r in rows if "timed" in r]
    full = statistics(rows, draws=draws)
    clean = statistics([r for r in rows if r["clean"]], draws=draws)
    timed = statistics(selected, True, draws=draws)
    panel = full["measures"]
    timed_panel = timed["measures"]

    def lower(ev, key):
        return ev[key]["interval"][0]

    signal = all(lower(panel, "aligned-" + k + ".anls") > 0 for k in ("next", "direct"))
    benefit = all(lower(panel, "aligned-" + k + ".anls") > 0 for k in ("erased", "exchange"))
    retain = all(lower(panel, "aligned-spatial." + v) > -0.03 for v in ("anls", "exact"))
    half = panel["aligned.exact"]["mean"] >= 0.5
    progress = bool(
        clean
        and all(
            lower(sub["measures"], "aligned-" + k + ".anls") > 0
            for sub in (full, clean)
            for k in ("erased", "exchange", "original")
        )
    )
    qualified = all(lower(timed_panel, k + "-question.anls") > 0 for k in ("image", "first"))
    comparable = all(
        lower(timed_panel, "system-" + key + "." + v) >= -0.03 - 1e-12
        for key in ("image", "stopped", "first", "first_stopped")
        for v in ("anls", "exact")
    )
    matched = qualified and comparable and progress and half
    layout = report["layout"]
    correct = layout["recognized"] * 100 >= 99 * layout["images"]
    return dict(
        full=full,
        clean=clean,
        timed=timed,
        layout=layout,
        cost=costs(selected, report, control, clocks),
        decision=dict(
            masked_advantage=signal,
            evidence=benefit,
            spatial=retain,
            chooses=correct,
            sharing=correct and benefit and retain,
            progress=progress,
            half=half,
            comparator=qualified,
            parity=comparable,
            matched=matched,
        ),
    )
