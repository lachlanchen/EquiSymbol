"""Reconstruct all measurement blocks, original spellings, benchmark labels and paired rates."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.screen_energy import grade, study as gp, select
from . import measure as task
from .measure import ARMS, c, m

SEED = 30270219


def meter(item):
    a, b = item["boundary"]
    before = a["boards"][0]
    after = b["boards"][0]
    assert len(a["boards"]) == len(b["boards"]) == 1
    assert before["uuid"] == after["uuid"] and before["id"] == after["id"] == 0
    energy = (after["millijoules"] - before["millijoules"]) / 1000.0
    assert energy > 0 and abs(energy - item["joules"]) < 1e-8 and a["time"] < b["time"]
    return before["uuid"], energy


def labels(pin):
    render = gp.read("render", pin)
    corpus = gp.read("source", render["source"])
    papers = list(gp.rows(corpus, select.SOURCES))
    raw = {k: grade.origin.original(k) for k in grade.LENS}
    refs = {}
    for i, p in enumerate(papers):
        assert i == p["ordinal"]
        x = raw[p["corpus"]][p["document"]]["paragraphs"][p["paragraph"]]
        assert c.digest(grade.old.select.preserve(x["context"])) == p["id"]
        for j, r in enumerate(x["qas"][:2]):
            assert c.digest(r["id"]) == p["identifiers"][j]
            assert grade.old.select.preserve(r["question"]) == p["questions"][j]
            refs[i, j] = [
                ref for ref, _ in grade.old.targets(p["passage"], r["answers"])
            ]
    assert len(refs) == 384
    return refs


def scores(value, reference):
    text = value["text"] if value["stop"] in ("eos", "complete") else None
    results = [grade.old.score(text, ref) for ref in reference]
    return int(any(p[0] for p in results)), max([0.0] + [p[1] for p in results])


def aggregates(data):
    return {
        arm: dict(
            n=len(rr),
            exact=sum(x["exact"] for x in rr),
            f1=float(np.mean([x["f1"] for x in rr])),
            stops=Counter(x["stop"] for x in rr),
            per_call_s=sum(x["ns"] for x in rr) / 1e9 / len(rr),
            median_ms=float(np.median([x["ns"] for x in rr]) / 1e6),
            changed=sum(x["changed"] for x in rr),
        )
        for arm in ARMS
        if (rr := [x for x in data if x["arm"] == arm])
    }


def relative(totals):
    # Axes are ..., reader, statistic. Time and energy per attempt or per exact.
    small, large = totals[..., 0, :], totals[..., 1, :]
    assert np.all(small[..., :3] > 0) and np.all(large[..., :3] > 0)
    accuracy = small[..., 2] / large[..., 2]
    return np.stack(
        [
            large[..., k] / small[..., k] * scale
            for scale in (1.0, accuracy)
            for k in (0, 1)
        ],
        axis=-1,
    )


def calculate(grid):
    assert grid.shape == (2, 12, 2, 4)
    point = relative(grid.sum(axis=(0, 1)))
    each = relative(grid.sum(axis=1))
    draw = np.random.Generator(np.random.PCG64(SEED)).integers(12, size=(10000, 12))
    law = relative(grid.sum(axis=0)[draw].sum(axis=1))
    limits = np.quantile(law, [0.025, 0.975], axis=0)
    same = bool((grid.sum(axis=1)[:, 0, 2:] >= grid.sum(axis=1)[:, 1, 2:]).all())
    return {
        k: dict(
            estimate=float(point[j]),
            each=each[:, j].tolist(),
            limits=limits[:, j].tolist(),
            quality=same,
            above_100=bool(same and limits[0, j] > 100 and each[:, j].min() > 100),
        )
        for j, k in enumerate(
            ("speed", "energy", "exact_per_second", "exact_per_joule")
        )
    }


def main(pin):
    t, b = task.start(
        "result",
        c.check(task.A / "measure.json", pin),
        c.check(gp.path("result"), task.ORIGINAL),
        gp.R / "grade.py",
        "research/stream_camera/grade.py",
    )
    past = gp.read("result", task.ORIGINAL)
    measured = c.read(task.A / "measure.json", pin)
    c.verify(measured["bindings"])
    assert measured["stage"] == "measure" and measured["readers"] == task.PARENT
    uuid, _ = meter(measured["setup_meter"])
    queries, _ = m.original.queries(measured["render"])
    old = {k: gp.read(k, p) for k, p in task.PARENT.items()}
    release = {
        (a, z["part"], m.stamp(z["ref"])): z["reply"]
        for a, d in old.items()
        for z in gp.rows(d, a + ".jsonl.gz")
    }
    refs = labels(measured["render"])
    clocks = []
    readings = []
    grid = np.zeros((2, 12, 2, 4))
    warm = []
    by_source = defaultdict(list)
    before = measured["setup_meter"]["boundary"][-1]["time"]
    for k, v in enumerate(c.consume(task.D / task.FILE, measured["ledger"])):
        rep, block, pos, arm = v["rep"], v["block"], v["order"], v["arm"]
        assert (rep, block, pos, arm) == list(task.ordered())[k]
        device, energy = meter(v["board"])
        a, bound = v["board"]["boundary"]
        assert (
            device == uuid
            and a["time"] >= before
            and v["board"]["allocated"] < 23 << 30
        )
        before = bound["time"]
        assert sum(w["ns"] for w in v["records"]) <= v["wall"]
        if rep < 0:
            expected = queries["warm"]
        else:
            expected = [r for r in queries["intact"] if r["position"] // 16 == block]
        assert len(expected) == (4 if rep < 0 else 64)
        changed = 0
        gap = Counter()
        batch = []
        for r, item in zip(expected, v["records"], strict=True):
            assert r == item["ref"] and item["ns"] > 0
            ref = release[arm, "warm" if rep < 0 else "intact", m.stamp(r)]
            value = item["reply"]
            changed += int(value != ref)
            if value != ref:
                for key in value.keys() | ref.keys():
                    if value.get(key) != ref.get(key):
                        gap[key] += 1
            if rep < 0:
                continue
            exact, f1 = scores(value, refs[r["position"], r["slot"]])
            batch.append(
                dict(
                    rep=rep,
                    block=block,
                    order=pos,
                    arm=arm,
                    ns=item["ns"],
                    stop=value["stop"],
                    exact=exact,
                    f1=f1,
                    corpus=r["corpus"],
                    view=r["view"],
                    changed=value != ref,
                )
            )
        summary = dict(
            rep=rep,
            block=block,
            order=pos,
            arm=arm,
            seconds=v["wall"] / 1e9,
            joules=energy,
            seconds_meter=bound["time"] - a["time"],
            changed=changed,
            changes=gap,
        )
        if rep < 0:
            warm.append(summary)
            continue
        u = ARMS.index(arm)
        grid[rep, block, u] = [
            v["wall"] / 1e9,
            energy,
            sum(x["exact"] for x in batch),
            sum(x["f1"] for x in batch),
        ]
        summary.update(
            exact=int(grid[rep, block, u, 2]), f1=grid[rep, block, u, 3] / 64
        )
        names = sorted({x["corpus"] for x in batch})
        by_source["+".join(names)].append(summary)
        readings.extend(batch)
        clocks.append(summary)
    assert (
        len(warm) == 2
        and len(clocks) == 48
        and len(readings) == 3072
        and np.all(grid[:, :, :, :2] > 0)
    )
    rate = calculate(grid)
    split = {
        k: {
            str(v): aggregates([x for x in readings if x[k] == v])
            for v in sorted({x[k] for x in readings})
        }
        for k in ("corpus", "view", "rep", "order")
    }
    for part in split["rep"].values():
        for arm, r in part.items():
            if not r["changed"]:
                old_result = past["totals"][arm]["intact_all"]
                assert (
                    old_result["exact"] == r["exact"]
                    and abs(old_result["f1"] - r["f1"]) < 1e-10
                )

    def sums(group):
        return {
            arm: {
                field: sum(x[field] for x in group if x["arm"] == arm)
                for field in ("seconds", "joules", "exact", "seconds_meter")
            }
            for arm in ARMS
        }

    body = {str(k): sums([x for x in clocks if x["order"] == k]) for k in range(2)}
    by_pass = {str(k): sums([x for x in clocks if x["rep"] == k]) for k in range(2)}
    task.release(
        "result",
        t,
        b,
        board=uuid,
        measure=pin,
        requests=aggregates(readings),
        blocks=clocks,
        metrics=rate,
        summaries=split,
        warm=warm,
        cost_by_order=body,
        cost_by_source={k: sums(x) for k, x in by_source.items()},
        cost_by_pass=by_pass,
        total=sums(clocks),
        measured_passes=2,
        draws=10000,
        seed=SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
