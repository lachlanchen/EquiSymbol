"""Apply the adoption criteria to complete paired collections, without reading the test corpus."""

from __future__ import annotations
import json

from research.alphabet_attention import grade as g


def example(k, slot, success, ns):
    value = dict(
        slot=slot,
        strict=success,
        exact=success,
        timing=[
            dict(
                sweep=i,
                exact=success,
                spelling=success,
                both_criteria=success,
                ns=ns,
                physical=ns - 100,
                identical=True,
            )
            for i in range(3)
        ],
    )
    if k.startswith("qwen-"):
        value.update(unique=True, eos=True, empty=False, unsupported=False, on_page=True)
    else:
        value.update(
            failed=None, reachable=True, holes=0, sites=[slot], spelling=success, both_criteria=success
        )
    return value


def corpus(loss=False):
    rows = []
    for i, k in enumerate(g.r.NAMES):
        for _ in range(16):
            scores = {}
            for view in g.r.VIEWS:
                for name in ("local", "joint", "interaction", "runs", "dense", "streamed", "qwen"):
                    success = not (loss and i == 0 and name == "streamed" and view == "jpeg")
                    label = name + "-" + view
                    ns = 100000000 if name == "qwen" else (1500000 if name == "dense" else 1000000)
                    scores[label] = [example(label, j, success, ns) for j in range(2)]
                    if name != "qwen":
                        scores[label + "-erased"] = [example(label, j, False, ns) for j in range(2)]
            scores["qwen-question"] = [example("qwen-question", j, False, 15000) for j in range(2)]
            rows.append(dict(scores=scores, key=k))
    return rows


def comparison(loss=False, drift=False, missing=False):
    rows = corpus(loss)
    clock = g.clocks(rows)
    if drift:
        clock["streamed-clean"]["unchanged"] -= 1
    scores = g.summarize(rows, 100)
    energy = dict(boards=[dict(uuid="same")])
    native = dict(
        before=energy, models={"streamed": dict(inventory=dict(total=21156826), energy=[energy, energy])}
    )
    control = dict(energy=[energy, energy], parameters=dict(learned=2127532032))
    return g.decide(scores, clock, native, control, dict(same_cuts=128 - int(missing), views=128))


def test_decisions():
    trial = comparison()
    assert trial["deploy"] and trial["matched_100x_weights"] and trial["matched_100x_latency"]
    changed = comparison(loss=True)
    assert not changed["deploy"] and not changed["matched_100x_weights"]
    assert changed["views"]["jpeg"]["physical_floor"] == -1
    bad = comparison(drift=True)
    assert not bad["deploy"] and not bad["matched_100x_latency"]
    assert bad["matched_100x_weights"]
    assert not comparison(missing=True)["deploy"]


def test_visible_and_physical():
    sample = []
    for a, vis in zip(g.e.NAMES, ("a", "b"), strict=True):
        sample.append(
            dict(
                id="p",
                camera=a,
                slot=0,
                condition="aligned",
                format="clean",
                question="q",
                raster="r",
                reply=dict(
                    scan=a,
                    error=None,
                    visible=vis,
                    spelling="q",
                    holes=[],
                    observed="raw",
                    left=0,
                    right=1,
                ),
            )
        )

    def get(_, name):
        return json.dumps(dict(boxes=[[1, 2, 4, 6]], choices=[name]))

    t = g.paired(sample, get)
    assert t["same_cuts"] == t["spelling"] == t["observed"] == 1
    assert t["visible"] == t["same_reply"] == 0
