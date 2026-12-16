"""Blind evaluation invariants for running with uncertain observations."""

from itertools import product
import numpy as np

from research.visual_uncertainty import grade as g
from research.visual_uncertainty import emit as e


def records():
    arms = list(g.r.VIEWS)
    names = ["glyph", "glyph-erased"]
    names += ["qwen-" + v for v in ("question", *arms)]
    names += [
        k + "-" + v + b for k, v, b in product(("local", "joint", *e.MODES), arms, ("", "-erased"))
    ]
    rng = np.random.default_rng(12)
    data = []
    for i, key in enumerate(g.r.NAMES):
        for j in range(13 + i):
            scores = {}
            for name in names:
                scores[name] = []
                for q in range(2):
                    hit = bool(rng.random() < (0.8 if name.startswith("runs-") else 0.4))
                    value = dict(slot=q, exact=hit, strict=hit and q == 0)
                    if name.startswith("qwen-"):
                        value.update(unique=True, eos=True, empty=False, unsupported=False, on_page=True)
                    else:
                        value.update(
                            failed=None,
                            reachable=True,
                            holes=0,
                            sites=[j, q],
                            spelling=q == 0,
                            both_criteria=q == 0 and hit,
                        )
                    scores[name].append(value)
            data.append(dict(key=key, scores=scores, sensors={}))
    return data


def test_reproduces_all_original_estimates():
    data = records()
    stats = g.summarize(data, 250)
    prev = g.earlier.summarize(data, "new", draws=250)
    for kind in ("comparisons", "macro"):
        for name, old in prev[kind].items():
            assert set(old) == set(stats[kind][name])
            for key, v in old.items():
                np.testing.assert_allclose(stats[kind][name][key], v, atol=1e-14, rtol=0)
    for key, doc in stats["collections"].items():
        assert doc["n"] == sum(d["key"] == key for d in data)
        for name, arm in prev["collections"][key]["scores"].items():
            updated = doc["scores"][name]
            for f in (
                "strict",
                "hits",
                "both",
                "neither",
                "n",
                "changed_address",
                "failed",
                "has_unknown",
            ):
                assert updated.get(f) == arm.get(f)
        m = doc["comparisons"]["runs-jpeg/mean-jpeg"]
        assert m["delta"] == (m["gains"] - m["losses"]) / (2 * doc["n"])
    partial = g.summarize([d for d in data if d["key"] != g.r.NAMES[-1]], 250)
    assert partial["macro"] is None


def test_joint_increment_and_lack_of_evidence():
    data = records()
    for row in data:
        for name, calls in row["scores"].items():
            for call in calls:
                call["exact"] = name in ("runs-jpeg", "runs-clean")
    clock = {
        n: dict(
            calls=384,
            unchanged=384,
            physical={"median_seconds": 0.3},
            full={"median_seconds": 130 if n.startswith("qwen-") else 1},
        )
        for n in data[0]["scores"]
    }
    meter = {"boards": [{"uuid": "test"}]}
    models = {n: dict(energy=[meter, meter], inventory={"total": 21156826}) for n in e.MODES}
    system = {"models": models, "before": meter, "practice": {"equal": 32}}
    control = {"parameters": {"learned": 2127532032}, "energy": [meter, meter]}
    d = g.decide(g.summarize(data, 100), clock, system, control)
    assert d["primary"] and d["deploy"] and d["sensitive"]
    # Fast comparisons are inadmissible when the large control ignores its image.
    assert not d["comparisons"]["runs"]["confirmed_100x_latency"]
    for row in data:
        for view in g.r.VIEWS:
            row["scores"]["point-" + view] = row["scores"]["runs-" + view]
            row["scores"]["qwen-" + view][0]["exact"] = True
    d = g.decide(g.summarize(data, 100), clock, system, control)
    assert not d["primary"] and not d["deploy"]
    assert d["comparisons"]["runs"]["confirmed_100x_latency"]
    assert d["comparisons"]["runs"]["matched_100x_weights"]
    assert not d["comparisons"]["mean"]["quality"]
