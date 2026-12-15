"""Join protected answer rectangles only after all six directions and source scores close."""

from __future__ import annotations

from pathlib import Path
from collections import Counter, defaultdict
import sys
import numpy as np
from research import replay_ilm_role as verify, grade_ilm_pairs as original, recount_ilm_pairs as recount
from research.ilm_biography_data import sha, write, read, pack, unpack, check

emit = verify.emit
course = emit.book
FINAL = emit.data.PUBLIC / "result.json"
DRAWS = 10000
ARMS = ("unchanged",) + emit.ITEMS
GROUPS = {
    "new": tuple(range(10, 22)),
    "english": tuple(range(10, 16)),
    "chinese": tuple(range(16, 22)),
    "same_multiset": (15, 21),
    "ordinary": tuple(range(10, 15)) + tuple(range(16, 21)),
    "familiar": (0, 7),
    "older": (8, 9),
}
METRICS = (
    "joint",
    "strict",
    "refused",
    "part_refusal",
    "both_reversed",
    "other",
    "one_wrong_person",
    "primary",
)


def close(pin, proof, result, checkpin):
    info = verify.verified(pin, proof)
    check(sha(original.FINAL) == result and sha(recount.OUT) == checkpin, "previous comparison")
    for s in emit.SPLITS:
        for row in unpack(emit.path(s)):
            if row["unavailable"]:
                continue
            n = row["page"]
            check(
                sha(emit.score(n)) == row["scores"] and sha(emit.block(n)) == row["directions"],
                "address scores and vectors",
            )
            for c in row["cells"].values():
                for f in c["frames"]:
                    check(sha(emit.HERE / "pixels" / (f + ".png")) == f, "physical pixels")
    return dict(
        freeze=pin,
        proof=proof,
        previous=result,
        earlier_check=checkpin,
        prior_emissions=info["config"]["prior"],
        evaluator=sha(Path(__file__)),
        geometry=sha(original.__file__),
        recount=sha(recount.__file__),
    )


def hits(hit, q, entry, others, boxes, lines, grid):
    values = original.verdict(hit, q, entry, others, grid)
    if hit["stop"] == "complete":
        second = recount.physical(hit, q["role"], entry, others, boxes, lines)
        check(values == second, "independent physical test")
    return {k: bool(values[k]) for k in METRICS}


def row(people, src, q, past, new, boxes, lines, grid):
    address = q["query"]
    one = people[q["id"]]
    others = [v for k, v in people.items() if k != q["id"]]
    if new["unavailable"] or address is None:
        base = dict(positions=[-2, -2], stop="capacity")
        votes = {k: dict(positions=base["positions"], agreement=None) for k in emit.ITEMS}
    else:
        base = (
            new["fresh"][address] if address in new["fresh"] else past["answers"][address][emit.METHOD]
        )
        votes = new["ordered"][address]
    fixed = dict(positions=base["positions"], agreement=None)
    choices = {"unchanged": fixed, **votes}
    results = {}
    cache = {}
    for a, r in choices.items():
        loc = tuple(r["positions"])
        if loc not in cache:
            cache[loc] = hits(dict(base, positions=r["positions"]), q, one, others, boxes, lines, grid)
        results[a] = dict(**r, **cache[loc], changed=bool(r["positions"] != fixed["positions"]))
        check(
            sorted(loc) == sorted(fixed["positions"])
            and results[a]["refused"] == results["unchanged"]["refused"],
            "permutation",
        )
    return dict(**q, page=src["page"], group=src["group"], stop=base["stop"], arms=results)


def grades(s):
    old = read(original.FINAL)["splits"][s]
    f = original.filename(s, "rectangles")
    g = original.filename(s, "outcomes")
    check(sha(f) == old["references"] and sha(g) == old["grades"], "old records")
    earlier = {
        (q["id"], q["role"], q["form"], q["view"]): q for q in unpack(g) if q["arm"] == emit.METHOD
    }
    for (p, _, prior), new, ref in zip(emit.inputs(s), unpack(emit.path(s)), unpack(f), strict=True):
        n = p["page"]
        check(new["page"] == ref["page"] == n and ref["group"] == p["group"], "cohort")
        people = {e["id"]: e for e in ref["entries"]}
        check(list(people) == p["subjects"], "identity")
        box = lines = []
        grid = None
        if p["file"]:
            item, b = course.stored(n, p["file"], training=False)
            lines = item.lines.tolist()
            box = b.tolist()
            grid = original.regions.Grid(b, item.lines)
        for q in new["queries"]:
            z = row(people, p, q, prior, new, box, lines, grid)
            if q["form"] < 10:
                previous = earlier.pop((q["id"], q["role"], q["form"], q["view"]))
                check(
                    all(bool(previous[k]) == z["arms"]["unchanged"][k] for k in METRICS),
                    "same historical grades",
                )
            yield z
    check(not earlier, "all earlier answers")


def person(z):
    return z["group"], z["id"]


def summarize(rows):
    names = sorted(set(person(z) for z in rows))
    forms = GROUPS["familiar"] + GROUPS["older"] + GROUPS["new"]
    dims = (len(names), len(forms), 2, len(ARMS))
    metrics = {m: np.zeros(dims, np.int8) for m in (*METRICS, "changed")}
    filled = np.zeros(dims[:3], bool)
    lookup = {key: i for i, key in enumerate(names)}
    address = {}
    records = defaultdict(Counter)
    for z in rows:
        for arm, r in z["arms"].items():
            k = (arm, str(z["form"]), z["view"], z["role"])
            records[k]["n"] += 1
            for m in (*METRICS, "changed"):
                records[k][m] += int(r[m])
        if z["view"] != "present":
            continue
        ix = lookup[person(z)], forms.index(z["form"]), course.KEYS.index(z["role"])
        check(not filled[ix], "unique")
        address[ix] = z
        filled[ix] = True
        for name, array in metrics.items():
            array[ix] = [z["arms"][a][name] for a in ARMS]
    check(filled.all(), "all subjects and forms")
    check(len(rows) == len(names) * 56, "all controls")
    primary = metrics["joint"].min(axis=2)
    check((primary <= metrics["joint"].max(axis=2)).all(), "pairs")
    stats = {"/".join(k): dict(v) for k, v in records.items()}
    return names, forms, address, primary, metrics, stats


def compare(a, rows):
    # Estimate over fixed seeds after pairing the examples. Do not treat replicas as observations.
    columns = {
        "original": a[..., 0],
        "matched": a[..., 1::2].mean(-1),
        "permuted": a[..., 2::2].mean(-1),
    }
    columns.update({arm: a[..., i] for i, arm in enumerate(ARMS[1:], 1)})
    u = np.stack(list(columns.values()), -1).astype(np.float64)
    x = u.reshape(len(u), -1, u.shape[-1]).mean(1)
    props = x.mean(axis=0)
    estimate = (rows @ x) / rows.sum(1)[:, None]
    stats = {}
    for n, target, parent in [
        ("reader", 1, 0),
        ("association", 1, 2),
        *((f"{arm}_reader", i + 3, 0) for i, arm in enumerate(ARMS[1:])),
        *((str(seed) + "_association", 3 + 2 * i, 4 + 2 * i) for i, seed in enumerate(emit.data.SEEDS)),
    ]:
        direct = estimate[:, target] - estimate[:, parent]
        stats[n] = dict(
            delta=float(props[target] - props[parent]), ci=np.quantile(direct, [0.025, 0.975]).tolist()
        )
    return dict(rate=dict(zip(columns, props.tolist(), strict=True)), contrasts=stats)


def bootstrap(groups, seed):
    ids = {a: i for i, a in enumerate(sorted(set(groups)))}
    map_to_subjects = np.array([ids[g] for g in groups])
    rng = np.random.default_rng(seed)
    weights = np.zeros((DRAWS, len(ids)), np.int16)
    sampled = rng.integers(0, len(ids), size=(DRAWS, len(ids)))
    np.add.at(weights, (np.arange(DRAWS)[:, None], sampled), 1)
    return weights[:, map_to_subjects].astype(np.float64)


def wording_weights(seed):
    # Draw six English and six Chinese formulations, independently within language.
    rng = np.random.default_rng(seed)
    m = np.zeros((DRAWS, 12), np.int16)
    for j in (0, 6):
        a = j + rng.integers(6, size=(DRAWS, 6))
        np.add.at(m, (np.arange(DRAWS)[:, None], a), 1)
    return m.astype(np.float64)


def counts(primary, metrics, mask):
    z = primary[:, mask, :]
    answer = {}
    for i, a in enumerate(ARMS):
        r = z[..., i]
        s = z[..., 0]
        hist = dict(n=int(s.size), right=int(r.sum()), gain=int((r > s).sum()), loss=int((r < s).sum()))
        cells = {k: int(m[:, mask, :, i].sum()) for k, m in metrics.items()}
        answer[a] = dict(pairs=hist, questions=dict(n=2 * s.size, **cells))
    return answer


def classify(people, forms, source, primary, stats, seed):
    groups = [a for a, _ in people]
    weights = bootstrap(groups, seed)

    def keep(subset):
        return [forms.index(j) for j in subset]

    splits = {group: compare(primary[:, keep(cases)], weights) for group, cases in GROUPS.items()}
    hist = {
        g: counts(primary, stats, keep(ix))
        for g, ix in {**GROUPS, **{str(j): (j,) for j in forms}}.items()
    }
    words = compare(primary[:, keep(GROUPS["new"])].transpose(1, 0, 2), wording_weights(seed))
    sample = {}
    for i, arm in enumerate(ARMS[1:], 1):
        sample[arm] = {}
        for j, label in [(1, "gain"), (-1, "loss")]:
            x = np.argwhere((primary[..., i] - primary[..., 0]) == j)
            for family in ("new", "familiar", "older"):
                match = [(int(p), int(q)) for p, q in x if forms[q] in GROUPS[family]]
                if match:
                    u, v = match[0]
                    sample[arm][family + "/" + label] = [source[u, v, role] for role in (0, 1)]
    return dict(
        n=len(people),
        groups=len(set(groups)),
        seed=seed,
        draws=DRAWS,
        counts=hist,
        components=splits,
        wording=words,
    ), sample


def decision(outcomes):
    result = {}
    for split, outcome in outcomes.items():
        s = outcome["components"]
        f = s["familiar"]["contrasts"]
        g = s["new"]["contrasts"]

        def better(name):
            return g[name]["ci"][0] > 0

        def safe(name):
            return better(name) and f[name]["ci"][0] > -0.02

        result[split] = dict(
            utility=safe("reader"),
            association=better("reader") and better("association"),
            optional=safe(emit.ITEMS[0] + "_reader") and safe("reader"),
        )
    return dict(
        splits=result,
        **{k: all(q[k] for q in result.values()) for k in ("utility", "optional", "association")},
    )


def run(pin, proof, result, checkpin):
    start = course.optics.begin()
    check(__debug__ and not FINAL.exists(), "new evaluation")
    cfg = close(pin, proof, result, checkpin)
    outcomes = {}
    for j, s in enumerate(emit.SPLITS):
        rows = list(grades(s))
        fn = emit.data.LOCAL / (s + ".scores.jsonl.gz")
        pack(fn, rows)
        check(list(unpack(fn)) == rows, "per-picture decisions")
        names, forms, items, y, metrics, notes = summarize(rows)
        check(len(names) == (292, 315)[j], "all subjects")
        analyses, samples = classify(names, forms, items, y, metrics, 606314 + j)
        spec = emit.data.LOCAL / (s + ".examples.json")
        write(spec, samples)
        outcomes[s] = dict(**analyses, grades=sha(fn), examples=sha(spec), per_form=notes)
        print(s, analyses["components"]["new"]["rate"], flush=True)
    check(verify.verified(pin, proof)["config"]["prior"] == cfg["prior_emissions"], "signed release")
    final = dict(
        config=cfg, decision=decision(outcomes), splits=outcomes, cost=course.optics.cost(start, 7200)
    )
    write(FINAL, final)
    print(sha(FINAL), final["decision"], final["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
