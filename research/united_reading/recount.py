"""Recount the released decisions using exact ordered ink columns and source indices."""

from collections import defaultdict
from itertools import product
import sys
import numpy as np
from research.ink_span import sheets
from research.whole_intervals import grade as earlier
from . import study as u, seal
from .study import b, c, w, s


def columns(a, boxes):
    # Explicit physical columns, independent of rank and prefix-sum scoring.
    return tuple((y, k) for x, y, r, _ in boxes for k in range(x, r) if a[y // 32, k])


def exact_targets(raster, marks, values):
    p = [m for m in marks if m.role == 1]
    text = "".join(m.ch for m in p)
    actual = np.asarray(raster).reshape(-1, 32, raster.width).min(1) < 255
    wanted = set()
    for i in range(len(p)):
        for value in values:
            if text.startswith(value, i):
                wanted.add(columns(actual, [m.box for m in p[i : i + len(value)]]))
    assert wanted and () not in wanted
    return actual, wanted


def intervals(meta, out):
    old = w.read("result", u.ORIGINALS[0])
    pages, values, _, _, _ = earlier.join(old["closed"])
    v = iter(seal.ingest(meta, "interval.gz"))
    flags = iter(c.consume(u.W / "quote-results.gz", out["evaluations"]["interval"]))
    baseline = iter(c.consume(earlier.FLAGS, old["observations"]))
    batches = defaultdict(list)
    n = 0
    for page in pages:
        i, group = page["i"], page["corpus"]
        rows = defaultdict(list)
        for q, face in product((0, 1), s.STYLES):
            item, original = next(flags), next(baseline)
            assert (group, i, q, face) == (
                item["corpus"],
                item["i"],
                item["j"],
                item["face"],
            )
            assert original["source"] == item["source"]
            picture, marks = sheets.form(page["passage"], page["queries"][q], face)
            ink, accepted = exact_targets(picture, marks, values[group, i, q])
            correct = dict(
                plane=original["plane"],
                whole=original["outputs"]["whole_normal"]["exact"],
            )
            for mode in ("normal", "no_question", "no_passage"):
                record = next(v)
                assert record["source"] == page["hashes"][q][face][mode]
                for m, d in record["arms"].items():
                    a, h = d["span"] or (0, 0)
                    points = columns(ink, d["passage"][a:h])
                    correct[m + "_" + mode] = (
                        mode != "no_passage" and points in accepted
                    )
                    n += 1
            assert correct == item["exact"]
            for k, z in correct.items():
                rows[k].append(z)
        batches[group].append({k: bool(min(y)) for k, y in rows.items()})
    assert all(next(z, None) is None for z in (v, flags, baseline))
    assert n == 9900
    return batches


def selections(meta, out):
    record = b.read("roster", meta["option_source"])
    seen = c.consume(b.W / "private.gz", record["files"]["private.gz"])
    reference = c.consume(b.W / "grades.gz", b.read("result", u.ORIGINALS[1])["rows"])
    rows = c.consume(u.W / "choice-results.gz", out["evaluations"]["panel"])
    raw = iter(seal.ingest(meta, "panel.gz"))
    counts = 0
    output = []
    for row, gold, historic in zip(rows, seen, reference, strict=True):
        scores = defaultdict(list)
        assert row["id"] == gold["id"] == historic["id"]
        for j, res in enumerate(row["views"]):
            observation = next(raw)
            assert row["id"] == observation["id"] and j == observation["face"]
            for key, d in observation["arms"].items():
                seq = d["scores"]
                got = max(range(len(seq)), key=seq.__getitem__) if seq else None
                # The byte-level audit proved every completed panel intact.
                success = got is not None and got == gold["index"]
                assert success == res["selected"][key]
                assert success == res["correct"][key]
                scores[key].append(success)
                counts += 1
        hits = {k: all(y) for k, y in scores.items()}
        hits["full"] = historic["solved"]["full"]
        assert hits == row["hits"]
        output.append((row["doc"], hits))
    assert next(raw, None) is None and counts == 32742
    return output


def verify(section, rows, seed):
    grouped = defaultdict(list)
    for name, x in rows:
        grouped[name].append(x)
    names = list(grouped)
    n = len(names)
    counts = section["arms"]
    for k, j in counts.items():
        assert sum(r[k] for _, r in rows) == (
            j["solved"] if "solved" in j else j["documents"]
        )
    pairs = section["paired"]
    keys = [k.split("-") for k in pairs]
    den = np.array([len(grouped[g]) for g in names], dtype=np.int32)
    num = []
    for (pos, neg), summary in zip(keys, pairs.values(), strict=True):
        all_values = [int(x[pos]) - int(x[neg]) for _, x in rows]
        assert summary["gains"] == all_values.count(1) and summary[
            "losses"
        ] == all_values.count(-1)
        assert summary["delta"] == sum(all_values) / len(rows)
        num.append([sum(int(x[pos]) - int(x[neg]) for x in grouped[g]) for g in names])
    scores = np.array(num, dtype=np.int32)
    random = np.random.Generator(np.random.PCG64(seed))
    draws = []
    for size in [31] * 322 + [18]:
        sample = random.integers(n, size=(size, n))
        total = den[sample].sum(1)
        draws.append(scores[:, sample].sum(2) / total[None, :])
    a = np.concatenate(draws, axis=1)
    assert a.shape == (len(keys), 10000)
    # Recompute linear interpolation at fractional ranks explicitly.
    a.sort(axis=1)
    for z, t in enumerate((0.025, 0.975)):
        x = t * 9999
        j = int(x)
        empirical = a[:, j] + (x - j) * (a[:, j + 1] - a[:, j])
        assert np.allclose(
            empirical, [r["ci"][z] for r in pairs.values()], rtol=0, atol=1e-15
        )
    return len(keys)


def main(pin):
    t, bound = u.begin(
        "recount",
        u.R / "recount.py",
        u.R / "seal.py",
        u.path("result"),
        w.R / "grade.py",
        s.R / "sheets.py",
    )
    out = u.read("result", pin)
    _, meta = seal.closure(out["seal"])
    assert out["seed"] == 20270111 and out["draws"] == 10000
    collection = intervals(meta, out)
    joined = selections(meta, out)
    decisions = {}
    comparisons = 0
    for group, rows in collection.items():
        summary = out["passages"][group]
        comparisons += verify(summary, list(enumerate(rows)), 20270111)
        for a in u.ARMS:
            h = summary["arms"]
            name = a + "_normal"
            lo = summary["paired"]
            decisions[group, a] = (
                h[name]["documents"] / len(rows) >= 0.25
                and max(h[a + "_" + k]["photos"] for k in ("no_question", "no_passage"))
                / (4 * len(rows))
                <= 0.05
                and min(lo[name + "-" + k]["ci"][0] for k in ("whole", "plane")) > -0.05
            )
    v = out["options"]["all"]
    comparisons += verify(v, joined, 20270111)
    assert v["sequential"]["total"] == v["sequential"]["same"] == 3638
    for a in u.ARMS:
        tag = a + "_normal"
        p = v["paired"]
        positive = all(
            p[tag + "-" + a + "_" + k]["ci"][0] > 0
            for k in ("no_question", "no_passage")
        )
        enough = (
            v["arms"][tag]["solved"] >= 910
            and p[tag + "-full"]["ci"][0] > -0.03
            and positive
        )
        assert out["gates"][a] == (
            enough
            and all(decisions[k, a] for k in collection)
            and out["total"] <= 87671236
        )
    assert out["passed"] == out["gates"]["transfer"]
    better = all(
        z["paired"]["transfer_normal-mix_normal"]["ci"][0] > 0
        for z in [v, *out["passages"].values()]
    )
    assert better == out["improved"]
    u.emit(
        "recount",
        t,
        bound,
        result=pin,
        verified=True,
        intervals=comparisons,
        answers=meta["responses"],
        choices=len(joined),
        passages={k: len(x) for k, x in collection.items()},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
