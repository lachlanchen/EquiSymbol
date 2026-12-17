"""Whole-document evaluation and resampling of paired scan predictions."""

from __future__ import annotations
import numpy as np
from research.stream_legend import read
from research.stream_exam_kit import load_rows
from research.one_field import grade as old, score_documents as s, metrics as m
from research.question_change import paths as checked
from . import documents as d

SEED = 617251
CODES = s.earlier.CODES


def grades(b):
    report, rows, clock = d.saved(b["documents"])
    before = checked.read(old.OUT, b["baseline"])
    joint = old.seal.verified(before["bindings"]["freeze"])
    larger, passes = s.warm.saved(joint["bindings"]["control"])
    fitted = checked.read(s.earlier.OUT, before["bindings"]["specialist"])
    prior = report["bindings"]["prior"]
    assert fitted["complete"] and fitted["binding"]["freeze"] == prior
    assert joint["model"] == b["camera"] and read(old.seal.d.OUT)["bindings"]["prior"] == prior
    source = d.e.verify(report["bindings"]["pages"])
    aligned = load_rows(old.PAGES, before["files"]["documents"])
    original = load_rows(s.earlier.SCORES, fitted["cases"])
    assert report["layout"] == before["documents"]["layout"]
    # First access to benchmark answers in this experiment happens after the
    # joint signature. Frozen comparator predictions already have a reference join.
    references = s.earlier.official(prior)
    n = d.e.PANELS
    warm = passes[n:]
    scored = []
    for x, reply, former, previous, gold in zip(
        source, rows, aligned, original, references, strict=True
    ):
        assert all(x[k] == former[k] == previous[k] for k in ("id", "document", "index", "clean"))
        assert all(x[k] == reply[k] == previous[k] for k in ("id", "index", "page"))
        assert len(scored) == x["index"]
        assert previous["timing"] == x["timing"] and previous["reference_lengths"] == [
            len(t) for t in gold
        ]
        values = {name: previous["scores"][name] for name in ("spatial", "original", "reachable")}
        assert all(values[k] == former["scores"][k] for k in ("spatial", "original"))
        values["aligned"] = former["scores"]["aligned"]
        cameras = {}
        for arm, result in reply["outputs"].items():
            choice = result["auto"]
            cameras[arm] = choice["camera"]
            values[arm] = s.row_score(choice, gold)
            values["forced_" + arm] = s.row_score(s.records.programmed(result), gold)
            if arm != "exchange":
                assert all(
                    values["forced_" + arm][key] <= values["reachable"][key] + 1e-12 for key in CODES
                )
        assert cameras == {
            k: former["routes"][k if k in ("erased", "exchange") else "aligned"] for k in cameras
        }
        row = dict(
            index=x["index"],
            id=x["id"],
            document=x["document"],
            clean=x["clean"],
            scores=values,
            cameras=cameras,
            windows=previous["windows"],
            timing=x["timing"],
        )
        k = x["timing"]
        if k is not None:
            left, right = clock[k::n], warm[k::n]
            for j, sweep in enumerate((left, right)):
                assert all(v["timing"] == k and v["index"] == x["index"] for v in sweep)
                assert [v["pass"] if j else v["sweep"] for v in sweep] == list(range(j, j + 3))
            row["timed"] = s.time_pair(left, right, gold, previous["timed"])
            for actor, record in row["timed"]["values"].items():
                if actor != "system":
                    assert former["timed"]["values"][actor] == record
        scored.append(row)
    assert len(scored) == d.e.N and sum("timed" in r for r in scored) == n
    return scored, report, larger, clock


def generator():
    return np.random.Generator(np.random.PCG64(SEED))


def table(rows, timed=False, *, draws=m.DRAWS):
    if not rows:
        return None
    shared = [x["document"] for x in rows]
    values = []
    for r in rows:
        fields = r["timed"]["values"] if timed else r["scores"]
        values.append({a + "." + k: v[k] for a, v in fields.items() for k in CODES})
    if timed:
        pairs = [("system", k) for k in ("first", "first_stopped", "image", "stopped")]
        pairs.extend([("image", "question"), ("first", "question")])
    else:
        pairs = [
            ("page", k)
            for k in ("aligned", "spatial", "local", "original", "erased", "exchange", "forced_page")
        ]
        pairs.extend([("forced_page", "forced_local"), ("forced_page", "spatial")])
    cols = [(u + "-" + v + "." + k, u + "." + k, v + "." + k) for u, v in pairs for k in CODES]
    return m.summarize(shared, values, cols, rng=generator(), draws=draws)


def decision(full, clean, timed, layout):
    items = full["measures"]

    def better(k):
        return items["page-" + k + ".anls"]["interval"][0] > 0

    controls = all(better(k) for k in ("erased", "exchange"))
    aligned = better("aligned")
    spatial = all(items["page-spatial." + k]["interval"][0] > -0.03 for k in ("anls", "exact"))
    multi = better("local")
    transfer = controls and aligned and spatial
    camera = layout["recognized"] * 100 >= 99 * layout["images"]
    progress = bool(clean) and all(
        collection["measures"]["page-" + k + ".anls"]["interval"][0] > 0
        for collection in (full, clean)
        for k in ("erased", "exchange", "original")
    )
    half = items["page.exact"]["mean"] >= 0.50
    on_clock = timed["measures"]
    qualified = all(on_clock[k + "-question.anls"]["interval"][0] > 0 for k in ("first", "image"))
    close = all(
        on_clock["system-" + k + "." + y]["interval"][0] >= -0.03 - 1e-12
        for k in ("first", "image", "first_stopped", "stopped")
        for y in ("anls", "exact")
    )
    return dict(
        page_communication=multi,
        controls=controls,
        aligned=aligned,
        spatial=spatial,
        transfer=transfer,
        camera=camera,
        progress=progress,
        half=half,
        comparator=qualified,
        parity=close,
        matched=qualified and close and progress and half and transfer and camera,
    )


def result(rows, info, control, clocks, *, draws=m.DRAWS):
    full = table(rows, draws=draws)
    clean = table([x for x in rows if x["clean"]], draws=draws)
    by_window = {}
    for name, code in [("missing", 0), ("single", 1), ("multiple", 2)]:
        sub = [r for r in rows if min(2, r["windows"]) == code]
        by_window[name] = table(sub, draws=draws)
    assert sum(k["n"] for k in by_window.values() if k) == len(rows)
    subset = [x for x in rows if "timed" in x]
    timed = table(subset, True, draws=draws)
    # The cost helper uses the earlier primary system's field name for restore time only.
    cost = s.costs(subset, dict(info, models={"aligned": info["models"]["page"]}), control, clocks)
    return dict(
        full=full,
        clean=clean,
        timed=timed,
        by_window=by_window,
        cost=cost,
        layout=info["layout"],
        decision=decision(full, clean, timed, info["layout"]),
    )
