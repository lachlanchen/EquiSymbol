"""Recount interval hits, complete cells, changed addresses and all page contrasts."""

from pathlib import Path
import sys
from collections import Counter
import numpy as np
from research.ilm_book_addresses import PREPARE, CACHE
from research.recount_book_point import direct
from research import grade_ilm_palette as grade
from research.emit_ilm_palette import (
    book,
    enrolled,
    sha,
    check,
    unpack,
    write,
    read,
    HOME,
    FACES,
    MODES,
    PARENTS,
    EMISSIONS,
)

RECOUNT = HOME / "recount.json"


def transitions(old, new):
    counts = {}
    for pos, name in [(True, ""), (False, "absent_")]:
        diff = {i for i in range(2) if old[pos]["index"][i] != new[pos]["index"][i]}
        for k, v in (
            ("heading", 0 in diff),
            ("date", 1 in diff),
            ("either", bool(diff)),
            ("both", len(diff) == 2),
        ):
            counts[name + k] = int(v)
    return counts


def ledger(results, entry, rect, items, pages):
    candidates = entry["entries"]
    names = {v["id"]: v for v in candidates}
    n = len(names)
    check(n == len(candidates), "unique entry")
    matrix = {}
    for b in results["batches"]:
        for j, value in enumerate(b["replies"], b["start"]):
            key = b["parent"], b["face"], candidates[j % n]["id"], j < n, b["mode"]
            check(key not in matrix, "repeated arm")
            matrix[key] = value
    check(len(matrix) == 48 * n, "complete emitted cube")
    counters = Counter()
    for face in FACES:
        for parent in PARENTS:
            tally = {mode: Counter() for mode in MODES}
            transitions_by_mode = {mode: Counter() for mode in MODES[1:]}
            sides = {control: Counter() for control in MODES[:2]}
            reader = {
                (key, pos): {m: matrix[parent, face, key, pos, m] for m in MODES}
                for key in names
                for pos in (True, False)
            }
            for key, answer in names.items():
                record = next(items)
                check(
                    (record["split"], record["page"], record["id"], record["face"], record["reader"])
                    == (results["split"], results["page"], key, face, parent),
                    "grade index",
                )
                s = {m: direct(reader, answer, names, m, rect) for m in MODES}
                check(s == record["marks"], "independent geometry")
                for mode in MODES:
                    tally[mode].update(s[mode])
                counters["measures"] += sum(map(len, s.values()))
                for m in MODES[1:]:
                    old, new = (
                        {pos: reader[key, pos][tag] for pos in (True, False)} for tag in ("raw", m)
                    )
                    values = transitions(old, new)
                    check(values == record["changes"][m], "answer transitions")
                    transitions_by_mode[m].update(values)
                    counters["changes"] += len(values)
                for m in MODES[:2]:
                    d = s["align"]["joint"] - s[m]["joint"]
                    sides[m].update(gains=int(d == 1), losses=int(d == -1))
            public = pages.pop((results["split"], results["page"], parent, face))
            check(
                public
                == dict(
                    n=n,
                    reader=parent,
                    face=face,
                    page=results["page"],
                    split=results["split"],
                    counts=tally,
                    changes=transitions_by_mode,
                    transitions=sides,
                ),
                "public counts",
            )
    return counters


def verify_ci(v, frequencies, given):
    table = (frequencies @ v) / len(v)
    expected = [np.mean(v), *np.quantile(table, [0.025, 0.975])]
    empirical = [given[k] for k in ("mean", "lo", "hi")]
    drift = float(np.max(np.abs(np.subtract(expected, empirical))))
    check(drift < 1e-12, "paired draws")
    return drift


def uncertainty(report, sources):
    errors = []
    for split in book.COHORT:
        p = [r for r in sources if r["split"] == split]
        n = len(set(r["page"] for r in p))
        sampled = np.random.default_rng(20261230).integers(n, size=10000 * n).reshape(-1, n)
        frequencies = np.zeros((10000, n), dtype="f8")
        np.add.at(frequencies, (np.arange(10000)[:, None], sampled), 1.0)
        for reader in PARENTS:
            main = report["panels"][split][reader]
            diff = {k: np.zeros(n) for k in ("raw", "nearest")}
            sufficient = True
            for face in FACES:
                r = main[face]
                subsets = [a for a in p if a["reader"] == reader and a["face"] == face]
                denom = np.array([a["n"] for a in subsets])
                check(n == r["pages"] == len(denom) and denom.sum() == r["entries"], "sample size")
                means = {}
                for m in MODES:
                    means[m] = {}
                    for k, v in r["score"][m].items():
                        observed = np.array([a["counts"][m][k] for a in subsets])
                        check(
                            observed.sum() == v["hits"] and observed.sum() / denom.sum() == v["micro"],
                            "aggregate",
                        )
                        means[m][k] = observed / denom
                        errors.append(verify_ci(means[m][k], frequencies, v))
                for field in ("changes", "transitions"):
                    for mode, item in r[field].items():
                        check(
                            item
                            == {
                                k: sum(v[field][mode].get(k, 0) for v in subsets)
                                for k in subsets[0][field][mode]
                            },
                            "paired counts",
                        )
                        if field == "changes" and face == "ordinary":
                            sufficient &= sum(item.values()) == 0
                for k in diff:
                    for field, interval in r["gains"][k].items():
                        vector = means["align"][field] - means[k][field]
                        errors.append(verify_ci(vector, frequencies, interval))
                        if face != "ordinary" and field == "joint":
                            diff[k] += vector / 3
                if face != "ordinary":
                    for w in ("micro", "mean"):
                        v = r["score"]["align"]
                        sufficient &= v["joint"][w] > 0.5 and v["negative"][w] >= 0.9
            for k, contrast in diff.items():
                errors.append(verify_ci(contrast, frequencies, main["altered"][k]))
                sufficient &= main["altered"][k]["lo"] > 0
            check(report["conditions"][split][reader]["qualified"] == sufficient, "decision")
    ok = all(report["conditions"][q]["fixed"]["qualified"] for q in book.COHORT)
    check(report["decision"] == ("align" if ok else "raw"), "primary action")
    return len(errors), max(errors)


def index_pages(page_rows):
    # The public count ledger groups conditions, the request ledger groups leaves.
    index = {(r["split"], r["page"], r["reader"], r["face"]): r for r in page_rows}
    check(len(index) == len(page_rows), "nonunique public condition")
    return index


def main(pin):
    t = book.begin()
    check(not RECOUNT.exists(), "recorded replay")
    result = grade.graded(pin)
    page_rows = list(unpack(grade.BY_PAGE))
    pi, ii, si = index_pages(page_rows), iter(unpack(grade.ITEMS)), iter(unpack(EMISSIONS))
    tally = Counter()
    for split in book.COHORT:
        path = CACHE / (split + ".references.jsonl.gz")
        check(sha(path) == read(PREPARE)["private"][path.name], "private reference")
        for data, target in zip(enrolled.inputs(split), unpack(path), strict=True):
            reply = next(si)
            check(
                target["pdf_page"] == reply["page"] == data["page"]
                and target["source"] == data["source"],
                "assigned leaf",
            )
            with np.load(book.plan.data_path(data)) as disk:
                rect = disk["phase_boxes"].tolist()
            tally.update(ledger(reply, target, rect, ii, pi))
    check(not pi and all(next(it, None) is None for it in (si, ii)), "excess records")
    n, err = uncertainty(result, page_rows)
    write(
        RECOUNT,
        dict(
            grade=pin,
            first_recount=dict(
                sha256="2e4a7222191ee12079541b15db85528ded27c462a231d98d17cb5396196b1f40",
                exit=1,
                error="public counts",
                published=False,
                reason="Public counts are condition-major, item records are page-major.",
            ),
            kernel=sha(Path(__file__)),
            geometry=sha(Path(sys.modules[direct.__module__].__file__)),
            counts=tally,
            intervals=n,
            drift=err,
            decision=result["decision"],
            cost=book.cost(t),
        ),
    )
    print(sha(RECOUNT), tally, n, err)


if __name__ == "__main__":
    main(*sys.argv[1:])
