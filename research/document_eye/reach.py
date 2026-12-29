"""How much of a missed reply can be recovered by changing only the addresses?"""

import sys

import numpy as np
from rapidfuzz.distance import LCSseq

from . import atlas, correspond, evidence as e, grade, pathways, study as z
from .study import c
from .subsequence import evaluate

RULE = "baebb20d78c976a39145df034dc743b0149b18c256f472d9a9fd1ac0d7f05e32"
FILE = "reach-cases.gz"
TAPES = ("selected", "page", "options", "aligned", "annotated")


def tapes(record, doc, unit, select, labels, table):
    spell = grade.normalize
    initial = [labels[j] for j in record["readback"]]
    full = [(spell(ch),) for ch in initial]
    optical = [
        tuple(sorted({x[0]} | {spell(labels[int(k)]) for k in m[:5] if k >= 0}))
        for x, m in zip(full, record["mark"], strict=True)
    ]
    aligned = optical.copy()
    anchors = atlas.sites(table, doc)
    valid = np.flatnonzero(atlas.valid(anchors, *unit["size"]))
    matched = correspond.align(record["coords"], anchors[valid])
    for j in np.flatnonzero(matched >= 0):
        k = int(anchors[valid[matched[j]], 4])
        if k >= 0:
            aligned[j] = tuple(sorted(set(optical[j]) | {spell(labels[k])}))
    printed = [(spell(ch),) for piece in doc["document"] for ch in atlas.letters(piece)]
    assert len(printed) == len(anchors)
    selected = [full[j] for j in select]
    original = "".join(initial[j] for j in select)
    return dict(
        selected=selected,
        page=full,
        options=optical,
        aligned=aligned,
        annotated=printed,
    ), original


def measure(unit, record, doc, saved, item, labels, table):
    assert saved["source"] == unit["sha"]
    assert saved["index"] == unit["index"] == item["index"]
    e.check_shape(unit, record)
    key = pathways.id_of("predict", "normal", "grid")
    selected = item["emitted"][key]["sites"]
    given = saved["grades"][key]
    rows, raw = tapes(record, doc, unit, selected, labels, table)
    assert c.digest(raw) == given["parts"]
    original = "".join(doc["answer"])
    assert c.digest(original) == saved["expected"]
    target = grade.normalize(original)
    assert len(target) == saved["length"] and target
    fitted = grade.normalize(raw)
    frozen = "".join(x[0] for x in rows["selected"])
    assert given["normalized"] == int(fitted == target)
    assert given["literal"] == int(raw == original)
    assert (
        abs(
            2 * LCSseq.similarity(fitted, target) / (len(fitted) + len(target))
            - given["lcs"]
        )
        < 1e-12
    )
    details = {k: evaluate(cells, target) for k, cells in rows.items()}
    for k in ("selected", "page", "annotated"):
        observed = "".join(x[0] for x in rows[k])
        assert (
            grade.lcs(observed, target)
            == LCSseq.similarity(observed, target)
            == details[k]["common"]
        )
    for k in ("exact", "common"):
        prev = [details[n][k] for n in TAPES[:-1]]
        assert prev == sorted(prev)
    ratio = 2 * details["selected"]["common"] / (len(frozen) + len(target))
    assert ratio <= details["selected"]["relaxed"] + 1e-13
    assert int(frozen == target) <= details["selected"]["exact"]
    return dict(
        index=unit["index"],
        source=unit["sha"],
        parts=saved["parts"],
        length=len(target),
        actual=given["lcs"],
        cell_lcs=ratio,
        actual_exact=given["normalized"],
        literal=given["literal"],
        per_cell_exact=int(frozen == target),
        whole_string_change=int(frozen != fitted),
        expansions=sum(len(x[0]) > 1 for x in rows["page"]),
        blank=sum(not x[0] for x in rows["page"]),
        observed=len(rows["page"]),
        tapes=details,
    )


def summarize(rows):
    def report(parts):
        n = len(parts)
        if not n:
            return dict(n=0)

        def avg(v):
            return sum(v) / n

        return dict(
            n=n,
            exact=sum(r["actual_exact"] for r in parts),
            literal_missed=sum(1 - r["literal"] for r in parts),
            cell_exact=sum(r["per_cell_exact"] for r in parts),
            cell_disagrees=sum(r["whole_string_change"] for r in parts),
            actual=avg(r["actual"] for r in parts),
            cell=avg(r["cell_lcs"] for r in parts),
            observer={
                k: dict(
                    exact=sum(r["tapes"][k]["exact"] for r in parts),
                    split_exact=sum(r["tapes"][k]["split_exact"] for r in parts),
                    relaxed=avg(r["tapes"][k]["relaxed"] for r in parts),
                )
                for k in TAPES
            },
        )

    groups = dict(
        all=rows,
        short=[x for x in rows if x["length"] <= 8],
        medium=[x for x in rows if 8 < x["length"] <= 32],
        long=[x for x in rows if x["length"] > 32],
        single=[x for x in rows if x["parts"] == 1],
        several=[x for x in rows if x["parts"] > 1],
    )
    assert all(
        sum(len(groups[x]) for x in g) == len(rows)
        for g in [("short", "medium", "long"), ("single", "several")]
    )
    return {k: report(v) for k, v in groups.items()}


def main(pin):
    c.check(z.A / "reach.md", RULE)
    t, bound = pathways.start(
        "reach",
        z.A / "reach.md",
        z.R / "reach.py",
        z.R / "subsequence.py",
        z.R / "grade.py",
        z.path("recount"),
        z.path("result"),
        z.path("seal"),
        "tests/test_document_eye_subsequence.py",
        *e.files(),
    )
    recount = z.read("recount", pin)
    scores = z.read("result", recount["result"])
    release, source, units = grade.open_both(scores["seal"])
    refs = grade.truth(source, units)
    table, labels = atlas.names()
    observed = list(z.lines(scores, grade.CHECKS))
    actual = list(z.lines(release, e.RECORD))
    assert len(observed) == len(units) == len(refs) == len(actual) == 256
    rows = []
    with e.archive(release, e.BANK) as fh:
        for i, u in enumerate(units):
            rec, digest = e.load(fh, i)
            assert digest == actual[i]["bank"]
            rows.append(measure(u, rec, refs[i], observed[i], actual[i], labels, table))
            if (i + 1) % 32 == 0:
                print(i + 1, flush=True)
    totals = summarize(rows)
    counts = {
        k: sum(row[k] for row in rows) for k in ("expansions", "blank", "observed")
    }
    assert (
        abs(totals["all"]["actual"] - scores["averages"]["predict/normal/grid"]["lcs"])
        < 1e-12
    )
    print(totals["all"], flush=True)
    z.publish(
        "reach",
        t,
        bound,
        recount=pin,
        counts=counts,
        summary=totals,
        files={FILE: c.rows(z.W / FILE, rows)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
