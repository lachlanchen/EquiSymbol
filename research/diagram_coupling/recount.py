"""Second implementation. Reconstruct the decision indices with exact ratios.

Read the original letter scores in their printed order. Work with their
integer numerators over one common power of two. Each question contributes
its selected index, regardless of overlap among the options.
"""

from collections import Counter
import sys
import numpy as np
from research.visual_dialogue import common as c
from . import study as s, assess, emit, edition

# Rows give the visible letter at each original option. The final table
# lists the unprinted fourth coordinate in the orthogonal design.
LETTER = ((0, 1, 2, 3), (2, 3, 0, 1), (3, 2, 1, 0), (1, 0, 3, 2))
POSITION = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))
FOURTH = ((0, 1, 2, 3), (3, 2, 1, 0), (1, 0, 3, 2), (2, 3, 0, 1))
OPTIONS = range(4)


def decode(measurements):
    sides = {
        k: [float(x).as_integer_ratio() for x in rec["utilities"]]
        for k, rec in measurements.items()
    }
    unit = max(den for row in sides.values() for _, den in row)

    def read(k):
        return [n * (unit // d) for n, d in sides[k]]

    def winner(xs):
        return max(OPTIONS, key=xs.__getitem__)

    result = {}
    for k in ("printed", "typed"):
        result[k] = winner(read(k))
        token = measurements[k]["raw"]
        result["first_" + k] = token - 32 if 32 <= token <= 35 else -1
    if len(sides) == 2:
        return result, None

    def center(k, tag):
        values = read(k)
        return [4 * values[i] - sum(values) for i in tag]

    def effect(rows, addresses):
        return [
            sum(rows[r][a] for r in OPTIONS for a in OPTIONS if addresses[r][a] == i)
            for i in OPTIONS
        ]

    grid = [center(k, LETTER[r]) for r, k in enumerate(("printed", "p1", "p2", "p3"))]
    position = effect(grid, POSITION)
    letter = effect(grid, LETTER)
    remainder = effect(grid, FOURTH)
    content = list(map(sum, zip(*grid, strict=True)))
    for r in OPTIONS:
        for i in OPTIONS:
            assert (
                4 * grid[r][i]
                == content[i]
                + position[POSITION[r][i]]
                + letter[LETTER[r][i]]
                + remainder[FOURTH[r][i]]
            )
    powers = {
        k: sum(x * x for x in xs)
        for k, xs in zip(
            ("evidence", "position", "marker", "residual"),
            (content, position, letter, remainder),
            strict=True,
        )
    }
    assert sum(powers.values()) == 4 * sum(x * x for row in grid for x in row)
    energy = {k: v / (4 * (16 * unit) ** 2) for k, v in powers.items()}
    result["crossed"] = winner(content)
    for omit in OPTIONS:
        scores = [content[i] - remainder[FOURTH[omit][i]] for i in OPTIONS]
        result["omit" + str(omit)] = winner(scores)
    for name, tags, labels in (
        ("conventional", POSITION, ("printed", "t1", "t2", "t3")),
        ("exchanged", LETTER, ("d0", "d1", "d2", "d3")),
    ):
        xs = [center(k, tags[j]) for j, k in enumerate(labels)]
        result[name] = winner(list(map(sum, zip(*xs, strict=True))))
    return result, energy


def counts(cohort, summary):
    if not cohort:
        assert summary is None
        return
    targets = np.array([q["target"] for q in cohort])
    answers = {
        a: np.array([q["values"][a] for q in cohort]) for a in cohort[0]["values"]
    }
    assert set(answers) == set(summary["metrics"])
    for a, column in answers.items():
        m = summary["metrics"][a]
        hits = int(np.count_nonzero(column == targets))
        assert hits == m["correct"] and hits / len(targets) == m["accuracy"]
        assert np.count_nonzero(column == -1) == m["not_a_command"]
        assert [int(np.count_nonzero(column == j)) for j in OPTIONS] == m["frequency"]
    assert len(cohort) == summary["questions"]
    entries = list(summary["contrasts"].values())
    n = len(entries)
    columns = []
    for v in entries:
        a, b = answers[v["left"]], answers[v["right"]]
        delta = (a == targets).astype(np.int64) - (b == targets).astype(np.int64)
        assert (int(sum(delta == 1)), int(sum(delta == -1)), int(sum(a != b))) == (
            v["gain"],
            v["loss"],
            v["changed"],
        )
        assert abs(v["mean"] - float(sum(delta) / len(cohort))) < 1e-13
        columns.append(delta)
    photos = {}
    for j, obj in enumerate(cohort):
        photos.setdefault(obj["rgb"], []).append(j)
    assert len(photos) == summary["photos"]
    # Aggregate integral contributions within each sampled photo, draw it
    # directly and carry all of its questions into the random denominator.
    columns = np.column_stack((np.ones(len(cohort), np.int32), *columns))
    table = np.asarray([columns[ids].sum(0) for ids in photos.values()], np.int32)
    gen = np.random.default_rng(1200414)
    estimates = []
    for start in range(0, 10000, 101):
        sample = gen.integers(len(photos), size=(min(101, 10000 - start), len(photos)))
        val = table[sample].sum(1)
        estimates.append(val[:, 1:] / val[:, :1])
    q = np.quantile(np.concatenate(estimates), [0.025, 0.975], axis=0)
    dif = max(
        abs(float(q[k, j]) - v[name])
        for k, name in enumerate(("lower", "upper"))
        for j, v in enumerate(entries)
    )
    assert dif <= 1e-12
    return dict(
        questions=len(cohort),
        pictures=len(photos),
        metrics=len(answers),
        intervals=n,
        max_difference=dif,
    )


def official():
    import pyarrow.parquet as pq

    for path in edition.verified():
        columns = pq.read_table(path, columns=["answer", "question"], use_threads=False)
        for value in columns.to_pylist():
            yield int(value["answer"]), c.digest(value["question"])


def main(digest):
    tick = s.begin("recount")
    report = s.read("result", digest)
    rows, arms, _ = assess.verified(report["sealed"])
    ledgers = {}
    for a, state in arms.items():
        ledgers[a] = c.consume(emit.folder(a) / "decisions.jsonl.gz", state["ledger"])
    saved = c.consume(assess.FILE, report["ledger"])
    cases = []
    drift = 0.0
    for entry, ref, card, *choices in zip(
        rows, official(), saved, *ledgers.values(), strict=True
    ):
        assert (
            ref == (card["target"], entry["question"]) and entry["row"] == card["row"]
        )
        assert (
            entry["rgb"] == card["rgb"]
            and entry["duplicate_pixels"] == card["repeated"]
        )
        assert {k: card[k] for k in ("strict", "clean")} == {
            k: entry[k] for k in ("strict", "clean")
        }
        votes = {}
        for arm, individual in zip(ledgers, choices, strict=True):
            assert (
                entry["row"] == individual["row"] and entry["rgb"] == individual["rgb"]
            )
            if arm == "ink":
                assert individual["replacement"] == rows[entry["donor"]]["rgb"]
            result, powers = decode(individual["measure"])
            if arm == "ink":
                drift = max(
                    drift, max(abs(x - card["energy"][k]) for k, x in powers.items())
                )
            for key, value in result.items():
                votes[arm + "/" + key] = value
                if value < 0 or key.startswith("first_"):
                    continue
                assert entry["packets"][value]["png"] == individual["arms"][key]["png"]
        assert votes == card["values"]
        cases.append(card)
    assert len(cases) == 3088 and drift < 1e-11
    repeats = Counter(v["target"] for v in cases)
    assert [repeats[j] for j in OPTIONS] == report["target_histogram"]
    tables = dict(full=counts(cases, report["full"]))
    for name, attribute in (
        ("clean", "clean"),
        ("strict", "strict"),
        ("duplicate", "repeated"),
    ):
        chosen = [x for x in cases if x[attribute]]
        tables[name] = (
            tables["full"]
            if len(chosen) == len(cases)
            else counts(chosen, report[name])
        )
    table = report["full"]["contrasts"]
    selection = report["decision"]
    acceptable = all(
        table["crossed-" + k]["lower"] > 0
        for k in ("printed", "conventional", "exchanged")
    )
    transfer = all(
        table["ink-" + a + "/printed"]["lower"] > 0
        for a in ("original", "answer", "shuffle")
    )
    cmp = table["omit3-crossed"]
    shortcut = acceptable and cmp["lower"] > -0.01 and cmp["changed"] * 20 < len(cases)
    assert [selection[k] for k in ("crossed", "transfer", "shorter")] == [
        acceptable,
        transfer,
        shortcut,
    ]
    s.publish(
        "recount",
        tick,
        report["bindings"] | c.pins([s.CODE / "recount.py", s.path("result")]),
        result=digest,
        matched=sum(len(q["values"]) for q in cases),
        exact_integer_decomposition=True,
        max_energy_error=drift,
        tables=tables,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
