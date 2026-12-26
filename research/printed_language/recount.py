"""Rebuild the joins from received packets and check all prior-task thresholds."""

from collections import defaultdict
import sys
import numpy as np
from research.visual_dialogue import common as c
from . import study as s, grade


def tally(answers, pool, votes):
    data = defaultdict(lambda: defaultdict(dict))
    for r in answers:
        layout, case = r["case"].split("__")
        key, kind = case[:7], case[:2]
        condition = case[8:]
        assert key in pool and condition in (
            "normal",
            "question_blank",
            "passage_blank",
            "prefix_blank",
        )
        gold = pool[key]
        topic = layout if kind == "qa" else "book"
        target = data[r["arm"]][topic + "/" + condition]
        assert key not in target
        n = 640 if topic == "book" else 128
        text = "".join(ch for ch in (r["answer"] or "") if not ch.isspace())
        valid = bool(text and "\ufffd" not in text)
        assert valid == r["clear"]
        stopped = r["stop"] in {"close", "stop"}
        ok = stopped and r["steps"] <= n and r["size"] <= n and valid
        if topic == "book":
            correct = (
                ok and condition == "normal" and votes[r["card"]]["grade"] == "coherent"
            )
        else:
            reference = "".join(ch for ch in gold["answer"] if not ch.isspace())
            correct = ok and text == reference
        unit = c.digest(gold["group"]) if topic == "book" else int(key[3:5])
        target[key] = (valid, stopped, bool(correct), unit)
    return data


def verify(report, data):
    comparisons = 0
    for method in ("original", "ink", "plane", "detail"):
        measurements = report["groups"][method]
        flags = report["decision"][method]
        observed = data[method]
        assert len(measurements) == len(observed) == 8
        for label, rows in observed.items():
            tab = measurements[label]
            assert len(rows) == tab["n"]
            for index, metric in enumerate(["readable", "stopped", "complete"]):
                assert sum(r[index] for r in rows.values()) == tab[metric]
            units = sorted(set(x[3] for x in rows.values()))

            def keyed(source):
                return [
                    [int(source[k][2]) for k in sorted(rows) if rows[k][3] == u]
                    for u in units
                ]

            a = keyed(observed[label])
            if len(units) == 16:
                assert sum(map(all, a)) == tab["paired"]
            else:
                assert len(units) == 2
            if method == "original":
                continue
            b = keyed(data["original"][label])
            idx = np.random.Generator(np.random.PCG64(1200482)).integers(
                len(a), size=(10000, len(a))
            )
            for name in ("answers", "pairs") if len(a) == 16 else ("answers",):
                rec = report["compared"][method][label][name]
                vectors = []
                for x in (a, b):
                    if name == "pairs":
                        vectors.append(np.array([int(all(g)) for g in x]))
                    else:
                        vectors.append(np.asarray(x))
                new, old = vectors
                for on, off, field in [
                    (1, 0, "gains"),
                    (0, 1, "losses"),
                    (1, 1, "same_right"),
                    (0, 0, "same_wrong"),
                ]:
                    assert int(((new == on) & (old == off)).sum()) == rec[field]
                d = new - old
                assert abs(float(d.mean()) - rec["delta"]) < 1e-13
                samples = np.sort(d[idx].reshape(10000, -1).mean(axis=1))
                for metric, p in [("lower", 0.025), ("upper", 0.975)]:
                    address = p * 9999
                    j = int(address)
                    endpoint = samples[j] + (address - j) * (
                        samples[j + 1] - samples[j]
                    )
                    assert abs(endpoint - rec[metric]) < 1e-13
                comparisons += 1
        q = observed["proportional/normal"]
        f = observed["fixed_cells/normal"]
        peaks = {}
        for layout in ("proportional", "fixed_cells"):
            peaks[layout] = max(
                sum(r[2] for r in observed[layout + "/" + name + "_blank"].values())
                for name in ("question", "passage")
            )
            assert (
                flags["gaps"][layout]
                == sum(r[2] for r in observed[layout + "/normal"].values())
                - peaks[layout]
            )
        total = sum(x[2] for x in q.values())
        pairs = sum(q[f"qa_{i:02}_a"][2] and q[f"qa_{i:02}_b"][2] for i in range(1, 17))
        prior = {
            k
            for k in "qa_04_a qa_07_a qa_09_a qa_09_b qa_10_a qa_14_b qa_15_b qa_16_b".split()
        }
        checks = {
            "exact": total > 11,
            "readable": sum(x[0] for x in q.values()) > 23,
            "pairs": pairs > 3,
            "all_proportional": prior <= {k for k, o in q.items() if o[2]},
            "both_fixed": f["qa_09_a"][2] and f["qa_09_b"][2],
            "long": sum(x[2] for x in observed["book/normal"].values()) > 3,
            "erased": all(v < 3 for v in peaks.values()),
            "gap": total - peaks["proportional"] > 7,
        }
        if (
            checks != flags["criteria"]
            or (False not in checks.values()) != flags["passed"]
        ):
            raise ArithmeticError("Prior rule changed")
    assert comparisons == 42
    return comparisons


def main(pin):
    t = s.begin("recount")
    report = s.read("result", pin)
    _, answers, votes, pool = grade.load(report["review"], restore=True)
    data = tally(answers, pool, votes)
    n = verify(report, data)
    rows = list(c.consume(grade.PARSED, report["private"]))
    assert len(rows) == len(answers) == 864
    for row in rows:
        tkey = "book" if row["task"] == "book" else row["layout"]
        v = data[row["arm"]][tkey + "/" + row["view"]][row["key"]]
        assert v == (row["clear"], row["stopped"], row["complete"], row["unit"])
    bound = report["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    s.publish(
        "recount",
        t,
        bound,
        result=pin,
        responses=len(rows),
        intervals=n,
        passed=True,
        method="Full archive replay, second strict comparison, independent thresholds and scalar interval endpoints. Shared glyph decoder, votes and source index.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
