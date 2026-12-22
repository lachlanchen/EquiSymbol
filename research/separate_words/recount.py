"""Recompute all half-hull comparisons and intervals from original returns."""

from itertools import pairwise
import sys
import numpy as np
from research.bilingual_evidence import recount as exact, study as est
from . import study as s, score
from .study import c


def hull(region):
    coords = list(map(int, region))
    return exact.hull(list(zip(coords[::2], coords[1::2], strict=True)))


def apart(a, b):
    # The separating-axis theorem, with touching, collinear and empty area cases.
    if min(exact.area(a), exact.area(b)) == 0:
        return True
    for shape in (a, b):
        for p, q in pairwise(shape + [shape[0]]):
            if max(exact.turn(p, q, r) for r in (b if shape is a else a)) <= 0:
                return True
    return False


def audit(p, rec, truth, g):
    regions = [truth[k]["evidence"] for k in p]
    one, two = map(hull, regions)
    assert (
        tuple(g["ordinals"]) == p
        and rec["language"] == g["language"]
        and rec["turns"][0]["rgb"] == g["rgb"]
    )
    assert g["separate"] == apart(one, two) and g["same_answer"] == (
        truth[p[0]]["answer"] == truth[p[1]]["answer"]
    )
    assert g["same_region"] == (one == two)
    result = {}
    used = {}
    for k, v in rec["arms"].items():
        for rule, ret in v.items():
            observed = g["arms"][k][rule]
            assert (ret is None) == (observed is None)
            if ret is None:
                result[k, rule] = [False] * 4
                continue
            adr = [(t, tuple(out["box"])) for out in ret for t in (0, 1)]
            for i, b in adr:
                if (i, b) not in used:
                    used[i, b] = exact.physical(regions[i], b)[0]
            row = []
            for address, x in zip(adr, observed, strict=True):
                h = used[address]
                assert abs(float(h) - x) < 1e-10 and (x >= 0.5) == (2 * h >= 1)
                row.append(2 * h >= 1)
            result[k, rule] = row
    return result


def recompute(entries, section, seed=None):
    n = len(entries)
    assert n == section["pairs"]
    photo = {}
    ids = np.array([photo.setdefault(g["rgb"], len(photo)) for g, _ in entries])
    assert len(photo) == section["photos"]
    assert section["same_region"] == sum(g["same_region"] for g, _ in entries)
    assert section["same_answer"] == sum(g["same_answer"] for g, _ in entries)
    if not n:
        return 0, 0.0
    delta = {}
    win = {}
    for mode in ("question", "blank", "answer", "corrected", "exchanged"):
        for rule in ("separated", "independent"):
            a, b, cross, d = np.asarray([e[mode, rule] for _, e in entries], int).T
            good = a + d
            other = b + cross
            win[rule] = dict(
                hits=good * 0.5, both=(good // 2), strict=(good == 2) * (other == 0) * 1
            )
            ct = section["counts"][mode][rule]
            for col, z in (("", good), ("cross_", other)):
                for name, num in zip(
                    ("neither", "one", "both" if not col else ""), range(3), strict=True
                ):
                    key = (col + name).rstrip("_")
                    assert int(np.count_nonzero(z == num)) == ct[key], key
                assert z.sum() == ct[col + "hits"]
            assert win[rule]["strict"].sum() == ct["strict"]
            assert np.count_nonzero(good + other == 4) == ct["both_orders"]
            assert ct["no_return"] == sum(
                g["arms"][mode][rule] is None for g, _ in entries
            )
            assert (
                ct["both"] / n == ct["both_rate"]
                and ct["hits"] / (2 * n) == ct["hit_rate"]
            )
            delta[f"{mode}_{rule}_binding"] = (good // 2) - (other // 2)
            arm = "reply_" + rule
            if mode == "corrected":
                delta[arm] = good // 2
            if mode == "exchanged":
                delta[arm] -= good // 2
        for metric in win["independent"]:
            delta[mode + "_separation_" + metric] = (
                win["separated"][metric] - win["independent"][metric]
            )
    assert set(section["contrasts"]) == set(delta)
    for arm, row in delta.items():
        ct = section["contrasts"][arm]
        assert (ct["gains"], ct["losses"], ct["ties"]) == tuple(
            np.count_nonzero(np.sign(row) == x) for x in (1, -1, 0)
        )
        assert ct["delta"] == row.mean()
    if seed is None:
        return 0, 0.0
    values = np.array(list(delta.values())).T
    by_photo = np.array([values[ids == i].sum(0) for i in range(len(photo))])
    lengths = np.bincount(ids)
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(100):
        draw = rng.integers(len(photo), size=(100, len(photo)))
        runs.append(by_photo[draw].sum(1) / lengths[draw].sum(1)[:, None])
    ranked = np.sort(np.concatenate(runs), axis=0)
    bounds = np.array(
        [
            0.025 * ranked[249] + 0.975 * ranked[250],
            0.975 * ranked[9749] + 0.025 * ranked[9750],
        ]
    )
    reported = np.array(
        [[section["contrasts"][k][u] for k in delta] for u in ("low", "high")]
    )
    drift = float(abs(bounds - reported).max())
    assert drift < 2e-12
    return len(delta), drift


def main(pin):
    t = s.begin("recount")
    doc, b = s.read("result", pin)
    ps, records, truth, h = score.open_all(doc["seal"], doc["previous"])
    assert h.items() <= b.items()
    rows = [
        (g, audit(p, r, truth, g))
        for p, r, g in zip(
            ps, records, c.consume(score.LEDGER, doc["ledger"]), strict=True
        )
    ]
    assert len(rows) == len(ps)
    gates = {"question": True, "corrected": True}
    n = 0
    worst = 0.0
    for lang, seed in zip(("all", "en", "zh"), range(1200471, 1200474), strict=True):
        subset = [pair for pair in rows if lang == "all" or pair[0]["language"] == lang]
        section = doc["tables"][lang]
        count, residual = recompute(subset, section, seed)
        n += count
        worst = max(worst, residual)
        for separate, key in ((True, "distinct"), (False, "overlapping")):
            recompute([p for p in subset if p[0]["separate"] == separate], section[key])
        if lang != "all":
            for mode in gates:
                tests = section["contrasts"]
                levels = section["counts"][mode]
                if (
                    section["photos"] < 30
                    or min(
                        tests[mode + k]["low"]
                        for k in ("_separated_binding", "_separation_both")
                    )
                    <= 0
                    or levels["separated"]["hits"] < levels["independent"]["hits"]
                ):
                    gates[mode] = False
    assert gates == doc["gates"]
    s.publish(
        "recount",
        t,
        b | s.bind(s.R / "recount.py", est.R / "recount.py"),
        result=pin,
        verified=True,
        intervals=n,
        max_drift=worst,
        pairs=len(rows),
        gates=gates,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
