"""Source-order recount of the mixed answers, including paired article statistics."""

from collections import defaultdict
import sys
from unicodedata import normalize
import numpy as np
from . import study as s, grade, write, read, print_pages
from .study import c

NAMES = write.ARMS


def hit(target, row, record, out):
    if not out["interval"] or out["stop"] not in {"single_selection", "eos"}:
        return False
    left, right = out["interval"]
    if target["printing"] == record["j"]:
        return (
            right - left == 1
            and out["packet"] == out["quote"]
            and left in row["positions"]
            and row["boxes"][row["positions"].index(left)] == target["ink"][0]
        )

    def symbols(txt):
        return [x for x in normalize("NFKC", txt) if not x.isspace()]

    return "\ufffc" not in out["text"] and symbols(target["answer"]) == symbols(
        out["text"]
    )


def recount(ids, values):
    """Resample by cluster multiplicity, counting a linked cluster as many times as drawn."""
    ordered = sorted(set(ids))
    index = {g: j for j, g in enumerate(ordered)}
    n = len(ordered)
    packet = np.asarray([index[g] for g in ids])
    random = np.random.default_rng(s.SEED)
    rates = []
    for _ in range(100):
        counts = np.stack(
            [np.bincount(v, minlength=n) for v in random.choice(n, size=(100, n))]
        )
        freq = counts[:, packet]
        rates.extend((freq @ values) / freq.sum(1, keepdims=True))
    assert len(rates) == 10000
    return np.quantile(rates, (0.025, 0.975), axis=0).T


def audit(groups, labels, reports):
    cells = intervals = 0
    for key, indices in groups.items():
        data = reports[key]
        assert data["cases"] == len(indices)
        subset = [labels[i] for i in indices]
        flags = np.array([r["hits"] for r in subset], int)
        complete = flags.prod(1)
        assert flags.shape == (len(indices), 4, len(NAMES))
        for n, arm in enumerate(NAMES):
            values = data["arms"][arm]
            assert values["all4"] == int(complete[:, n].sum())
            assert values["both"] == int(flags[:, :, n].reshape(-1, 2).prod(1).sum())
            for cols, tag in (
                ([0, 1, 2, 3], "all"),
                ([1, 2], "words"),
                ([0, 3], "drawing"),
                ([0, 2], "q0"),
                ([1, 3], "q1"),
            ):
                yes = flags[:, cols, n]
                sub = values[tag]
                assert sub["exact"] == int(yes.sum()) and sub["n"] == yes.size
                cells += 1
        differences = np.column_stack(
            [
                complete[:, NAMES.index("change")] - complete[:, NAMES.index(name)]
                for name in grade.COMPARISONS
            ]
        )
        bounds = recount([r["id"] for r in subset], differences)
        for i, mode in enumerate(grade.COMPARISONS):
            official = data["paired"][mode]
            assert np.max(np.abs(bounds[i] - official["interval"])) < 1e-12
            assert int((differences[:, i] == 1).sum()) == official["gains"]
            assert int((differences[:, i] == -1).sum()) == official["losses"]
            intervals += 1
    return dict(tables=cells, intervals=intervals)


def main(pin):
    t, b = s.begin(
        "check", *grade.CODE, s.R / "check.py", c.check(s.path("result"), pin)
    )
    result = s.read("result", pin)
    grades = list(s.rows(result, grade.DETAIL))
    release = s.read("write", result["write"])
    images = list(s.rows(s.read("read", release["read"]), read.DATA))
    records = list(s.rows(release, write.ROWS))
    labels = list(s.rows(s.read("print", release["source"]), print_pages.LABELS))
    assert (
        len(records) == 1352
        and len(grades) == 338
        and len(images) == len(labels) == 676
    )
    groups = defaultdict(list)
    raw = []
    for i, entry in enumerate(grades):
        lab = labels[2 * i]
        case = dict(id=lab["group"], hits=[])
        assert entry["ordinal"] == i and entry["family"] == case["id"]
        for k in (
            "all",
            "lang-" + lab["lang"],
            "script-" + ("zh" if lab["lang"] == "zh" else "latin"),
        ):
            groups[k].append(i)
        for j in range(4):
            p = 2 * i + j // 2
            trial = records[4 * i + j]
            assert trial["photo"] == images[p]["photo"] == labels[p]["photo"]
            assert trial["j"] == j % 2
            found = [
                bool(hit(labels[p], images[p], trial, trial["arms"][k])) for k in NAMES
            ]
            expected = entry["pages"][j // 2]["requests"][j % 2]["arms"]
            assert found == [expected[k]["exact"] for k in NAMES]
            case["hits"].append(found)
        raw.append(case)
    assert set(result["groups"]) == set(groups) and len(groups) == 7
    totals = audit(groups, raw, result["groups"])
    values = np.asarray([e["hits"] for e in raw], int)
    ac = values.prod(1).sum(0)
    main = NAMES.index("change")
    regular = NAMES.index("writer")
    prefix = NAMES.index("before")
    text = values[:, [1, 2], :].sum((0, 1))
    ink = values[:, [0, 3], :].sum((0, 1))
    recommended = bool(
        ac[main] > ac[regular]
        and ac[main] > ac[prefix]
        and min(text[main], ink[main]) >= 338
        and text[regular] - text[main] <= 33
        and all(
            result["groups"]["all"]["paired"][k]["interval"][0] > 0
            for k in ("before", "writer")
        )
    )
    assert result["decision"]["recommend"] == recommended
    print(totals, ac.tolist(), flush=True)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        decision=result["decision"],
        actions=list(NAMES),
        all4=ac.tolist(),
        writer=text.tolist(),
        pictures=ink.tolist(),
        grades=values.size,
        **totals,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
