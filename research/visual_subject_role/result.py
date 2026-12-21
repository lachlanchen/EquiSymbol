"""Subject identification with every original rendering and crossed condition."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
import math
import numpy as np
from . import seal, source, study as s
from .study import c, old
from .collect import HAN

RECHECK = "6c7826c650628999fbbfbec6c0620585d1bbef01cad884d84890712993073cd7"
SUMMARY = s.W / "joined.jsonl.gz"
M = set(s.READERS)
BASES = ("point", "previous")
DRAWS = 10000


def history():
    answers = c.read(old.path("answers"), RECHECK)
    assert answers["source"] == s.PINS[str(old.path("sources"))]
    file = "answers.jsonl.gz"
    archive = {
        r["png"]: r for r in c.consume(old.ARCHIVE / file, answers["files"][file])
    }
    assert len(archive) == 1024
    return archive


def occupied(z, size, centres, target):
    cols = (size[0] + 31) // 32 * 4
    x, y = (np.asarray(centres, dtype=np.float32).astype("int64") // 8).T
    sites = y * cols + x
    assert len(set(sites.tolist())) == len(centres) and all(
        np.isfinite(z[i]) for i in sites
    )
    z = z.astype(np.float64)
    right = sites[target]
    normal = float(z.max())
    nll = math.log(float(np.exp(z - normal).sum())) + (normal - float(z[right]))
    return dict(
        nll=nll,
        mode=bool(z[right] == normal and (z == normal).sum() == 1),
        d=float(z[sites[0]] - z[sites[1]]) if len(sites) == 2 else None,
    )


def collect(rec, panel):
    readings = {}
    with (seal.e.TRACES / seal.e.FILES[2]).open("rb") as fd:
        for j, (row, (q, raw, image)) in enumerate(
            zip(seal.observations(rec), seal.e.records(panel), strict=True)
        ):
            assert all(q[k] == row[k] for k in q)
            for name in seal.e.order(j):
                p = row["arms"][name]
                z, _ = seal.unpack(fd, p["log"], image.size)
                p["z"] = z.copy()
            readings[q["id"]] = (row, image.size)
        assert fd.read(1) == b""
    previous = history()
    field = "references.jsonl.gz"
    rows = []
    for r in c.consume(source.FRAMES / field, panel["files"][field]):
        obs, size = readings[r["id"]]
        assert all(obs[k] == r[k] for k in ("rgb", "png"))
        places = r["positions"]
        wanted = r["text"][places[r["target"]]]
        assert wanted == r["title"]
        other = None if len(places) == 1 else r["text"][places[1 - r["target"]]]
        assert other != wanted
        out = {}
        for k, p in obs["arms"].items():
            where = p["point"]["point"]
            dist = math.dist((where["x"], where["y"]), r["centres"][r["target"]])
            out[k] = dict(
                right=p["name"] == wanted,
                partner=other is not None and p["name"] == other,
                abstain=p["name"] is None,
                absent=p["stop"] == "absent",
                within=dist <= 8,
                distance=dist,
                **occupied(p["z"], size, r["centres"], r["target"]),
            )
        row = dict(r, results=out)
        if r["part"] == "retain":
            then = previous.pop(r["png"])
            assert then["rgb"] == r["rgb"]
            for name, origin in (("point", "joint"), ("previous", "previous")):
                new = obs["arms"][name]["point"]
                oldrec = then["points"][origin]
                # Compare optical-only readings, before any language fallback.
                out[name]["replay_point"] = new == oldrec
                out[name]["replay_name"] = obs["arms"][name]["name"] == (
                    oldrec["match"] or {}
                ).get("title")
            row.update(
                previous_full=then["arms"]["previous"]["name"] == wanted,
                joint_full=then["arms"]["joint"]["name"] == wanted,
            )
        if r["part"] == "natural":
            letters = HAN.findall(r["text"])
            row.update(first=letters[0] == wanted, last=letters[-1] == wanted)
            assert row["first"] != row["nonfirst"]
        rows.append(row)
    assert not previous and len(rows) == panel["rows"] == len(readings)
    assert Counter(r["part"] for r in rows) == panel["by_panel"]
    return rows


def decomposition(margins):
    # Order (front, back) x (original, swapped). Both responses at the
    # same arrangement share the same convention for the logit gap.
    f, g, h, i = margins
    a = (f + g + h + i) / 4
    b = (f + g - h - i) / 4
    c0 = (f - g + h - i) / 4
    e = (f - g - h + i) / 4
    penalty = max(abs(a + c0) - e, abs(a - c0) + e)
    margin = min(f, g, -h, -i)
    assert math.isclose(b - penalty, margin, rel_tol=1e-11, abs_tol=1e-11)
    assert penalty + 1e-11 >= abs(e)
    return dict(a=a, b=b, c=c0, e=e, penalty=penalty, margin=margin)


def four(probes):
    assert len(probes) == 4
    law = decomposition([r["d"] for r in probes])
    loss = np.array([r["nll"] for r in probes])
    mu = float(loss.max())
    group = mu + math.log(float(np.exp(loss - mu).mean()))
    below = int((loss >= math.log(2)).sum())
    assert group + 1e-10 >= math.log1p(below / 4)
    high = group < math.log(1.25) - 1.0e-10
    modal = all(x["mode"] for x in probes)
    if high:
        assert below == 0 and modal
    if modal:
        assert law["margin"] > 0
    return dict(
        **law,
        G=group,
        certified=high,
        all_modes=modal,
        positive_role=law["b"] > 0,
        all_pairwise=law["margin"] > 0,
        all_titles=all(x["right"] for x in probes),
    )


def groups(values, field):
    out = defaultdict(list)
    for r in values:
        out[r[field]].append(r)
    return out


def serial(values, part):
    return [v for v in values if v["part"] == part]


def units(rows, part):
    if part == "retain":
        return [
            dict(
                cluster=r["group"],
                **{k: int(r["results"][k]["right"]) for k in s.READERS},
                previous_full=int(r["previous_full"]),
                joint_full=int(r["joint_full"]),
            )
            for r in rows
        ]
    cells = []
    for batch in groups(rows, "group").values():
        r = batch[0]
        if part == "cross":
            batch = sorted(batch, key=lambda x: (x["target"], x["swap"]))
            assert [(v["target"], v["swap"]) for v in batch] == [
                (0, False),
                (0, True),
                (1, False),
                (1, True),
            ]
            assert len({v["lang"] for v in batch}) == 1
            item = dict(
                cluster=r["group"],
                reversed=int(all(x["results"]["group"]["partner"] for x in batch)),
            )
        else:
            assert len(batch) == 2 and {x["serif"] for x in batch} == {True, False}
            assert len({x["title"] for x in batch}) == 1
            item = dict(cluster=r["title"], first=int(r["first"]), last=int(r["last"]))
        for k in s.READERS:
            item[k] = int(all(x["results"][k]["right"] for x in batch))
        cells.append(item)
    return cells


def compare(cells):
    buckets = groups(cells, "cluster")
    keys = sorted(set(cells[0]) - {"cluster"})
    tests = [("group", k) for k in keys if k != "group"] + [("global", "local")]
    x = np.array([[q[k] for k in keys] for q in cells], dtype="int64")
    sizes = Counter(len(v) for v in buckets.values())
    arr = np.array(
        [
            [len(q)] + [sum(r[k] for r in q) for k in keys]
            for _, q in sorted(buckets.items())
        ],
        dtype="int64",
    )
    assert np.array_equal(arr.sum(0), [len(cells), *x.sum(0)])
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    samples = []
    for _ in range(DRAWS // 250):
        ids = rng.integers(len(arr), size=(250, len(arr)))
        z = arr[ids].sum(1)
        samples.append(z[:, 1:] / z[:, :1])
    res = np.vstack(samples)
    pairs = {}
    for first, second in tests:
        j, k = keys.index(first), keys.index(second)
        # Resample both endpoints with identical multiplicities.
        diff = x[:, j] - x[:, k]
        vals = res[:, j] - res[:, k]
        a, b = np.percentile(vals, [2.5, 97.5])
        pairs[first + "_minus_" + second] = dict(
            n=len(cells),
            gain=int((diff > 0).sum()),
            loss=int((diff < 0).sum()),
            delta=float(diff.mean()),
            lo=float(a),
            hi=float(b),
        )
    return dict(
        n=len(cells),
        groups=len(buckets),
        size_counts={str(i): k for i, k in sizes.items()},
        success={k: int(x[:, j].sum()) for j, k in enumerate(keys)},
        comparisons=pairs,
    )


def grade_title(rows):
    stats = {}
    for k in s.READERS:
        z = [r["results"][k] for r in rows]
        hits = {
            name: sum(bool(o[name]) for o in z)
            for name in ("right", "partner", "within", "mode", "absent", "abstain")
        }
        misses = Counter()
        for v in z:
            if not v["right"]:
                reason = (
                    "absent"
                    if v["absent"]
                    else "unread"
                    if v["abstain"]
                    else "partner"
                    if v["partner"]
                    else "other"
                )
                misses[reason] += 1
        assert sum(misses.values()) + hits["right"] == len(rows)
        stats[k] = dict(
            **hits,
            misses=dict(misses),
            median_distance=float(np.median([d["distance"] for d in z])),
        )
    return dict(images=len(rows), stats=stats)


def relationships(rows):
    out = {}
    for k in s.READERS:
        cases = []
        for batch in groups(rows, "group").values():
            b = sorted(batch, key=lambda x: (x["target"], x["swap"]))
            cases.append(four([x["results"][k] for x in b]))
        cuts = {}
        for key in ("positive_role", "all_pairwise", "all_modes", "certified"):
            group = [r for r in cases if r[key]]
            cuts[key] = dict(
                n=len(group),
                all_titles=sum(r["all_titles"] for r in group),
                strict_modes=sum(r["all_modes"] for r in group),
            )
        keys = ("a", "b", "c", "e", "G", "penalty", "margin")
        out[k] = dict(
            n=len(cases),
            conditional=cuts,
            all_titles=sum(r["all_titles"] for r in cases),
            medians={h: float(np.median([v[h] for v in cases])) for h in keys},
            positive_b_but_wrong_order=sum(
                v["positive_role"] and not v["all_pairwise"] for v in cases
            ),
        )
    return out


def decide(p):
    gates = {}
    components = {"global_minus_local": {}, "group_minus_global": {}}
    for part, t in p.items():
        scores = t["comparisons"]
        for k in BASES:
            gates[part + "_" + k] = scores["group_minus_" + k]["lo"] > (
                -0.02 if part == "retain" else 0.0
            )
        if part.startswith("cross"):
            gates[part + "_reversed"] = scores["group_minus_reversed"]["lo"] > 0
        for key, cases in components.items():
            cases[part] = (
                scores[key]["lo"] > 0
                if part.startswith("cross")
                else scores[key]["hi"] >= 0
            )
    return dict(
        gates=gates,
        promote=all(gates.values()),
        secondary=components,
        claims={k: all(v.values()) for k, v in components.items()},
    )


def assess(rows):
    main = {}
    descriptive = {}
    cross_law = {}
    for part in ("natural", "cross", "retain"):
        original = serial(rows, part)
        for tag, examples in (
            groups(original, "lang").items() if part == "cross" else [("", original)]
        ):
            name = part + ("_" + tag if tag else "")
            rec = compare(units(examples, part))
            rec.update(grade_title(examples))
            main[name] = rec
            if part == "cross":
                law = relationships(examples)
                assert all(law[k]["all_titles"] == rec["success"][k] for k in s.READERS)
                cross_law[tag] = law
        # Exact successes in each subgroup, with all denominators and no filtering by output.
        for field in dict(
            natural=("source", "kind", "nonfirst", "multi"),
            retain=("lang", "present"),
            cross=(),
        )[part]:
            for key, sub in groups(original, field).items():
                name = f"{part}_{field}_{key}"
                u = units(sub, part)
                descriptive[name] = dict(
                    n=len(u),
                    groups=len({r["cluster"] for r in u}),
                    success={
                        k: sum(x[k] for x in u) for k in sorted(set(u[0]) - {"cluster"})
                    },
                    **grade_title(sub),
                )
        if part == "natural":
            for key, sub in groups(original, "serif").items():
                descriptive["serif" if key else "sans"] = grade_title(sub)
        else:
            for lang, batch in groups(original, "lang").items():
                for flag, sub in groups(batch, "present").items():
                    descriptive[f"{part}_{lang}_present_{flag}"] = grade_title(sub)
    retained = serial(rows, "retain")
    replay = {
        name: {
            key: sum(v["results"][name][key] for v in retained)
            for key in ("replay_name", "replay_point")
        }
        for name in BASES
    }
    return dict(
        panels=main,
        descriptive=descriptive,
        relationships=cross_law,
        archived=replay,
        decision=decide(main),
    )


def main(pin):
    t = s.begin("result")
    rec, panel, b = seal.opened(pin)
    b.update(s.bind(Path(__file__).relative_to(Path.cwd()), old.path("answers")))
    rows = collect(rec, panel)
    stats = assess(rows)
    h = c.rows(SUMMARY, rows)
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        draws=DRAWS,
        seed=s.SEED,
        pictures=len(rows),
        private=h,
        **stats,
    )
    for k, V in stats["panels"].items():
        print(k, V["n"], V["success"])
    print(stats["decision"])


if __name__ == "__main__":
    main(*sys.argv[1:])
