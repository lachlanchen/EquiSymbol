"""Trace annotators' supporting pages only after the six-way output freeze."""

from collections import Counter, defaultdict
from itertools import chain
from dataclasses import asdict
from zipfile import ZipFile
import sys
import numpy as np
from research.scientific_reading import papers, study as sc
from research.paper_on_desk import mapping as geom, inputs, grade as old
from research.printed_lines import grade as lines, anchors
from . import study as s, emit
from .study import c

MAPPING = "positions.jsonl.gz"
CREDIT = "scores.jsonl.gz"
PRIMARY = ("match", "link")
ALL = emit.link.ARMS
COMP = (
    [("link", k) for k in ALL if k != "link"]
    + [(k, k + "/displaced") for k in PRIMARY]
    + [("erase", "match"), ("length", "match")]
)


def checked(pin):
    seal = s.read("seal", pin)
    assert (
        seal["verified"]
        and seal["counts"]["papers"] == 56
        and seal["counts"]["questions"] == 198
    )
    read = s.read("read", seal["read"])
    assert read["weights"] == seal["weights"] and read["blobs"] == seal["blobs"]
    return read


def corpus(read):
    for (case, path, qs), item in zip(
        emit.corpus(read["downloads"]), s.rows(read, emit.LOG), strict=True
    ):
        assert case["id"] == item["id"] and item["count"] == len(qs)
        yield case, path, qs, item


def locations(read):
    for case, path, qs, item in corpus(read):
        pages = item.get("meta", {}).get("sheets")
        planes = list(map(asdict, geom.index(path, pages))) if pages else []
        yield dict(id=case["id"], planes=planes)


def evaluate(j, doc, qs, question, index, mode):
    refs = [index.annotation(a, mode, doc["regions"]) for a in question["answers"]]
    scores = {arm: old.route(doc, old.ranked(doc, j, arm), refs) for arm in ALL}
    donor = inputs.partner(j, qs)
    if donor is not None:
        for k in PRIMARY:
            scores[k + "/displaced"] = old.route(
                doc, old.ranked(doc, donor, k), refs, True
            )
    return dict(
        donor=donor,
        mapped=any(v["pages"] for v in refs),
        methods=scores,
        answers=[{k: r[k] for k in ("kind", "pages", "sites", "audit")} for r in refs],
    )


def records(read, pin):
    original = papers.original("dev")[1]
    with ZipFile(s.file(read, emit.PIXELS)) as z:
        for (case, path, qs, doc), geometry in zip(
            corpus(read), c.consume(s.W / MAPPING, pin), strict=True
        ):
            assert case["id"] == geometry["id"]
            index = anchors.Mapper([geom.Plane(**row) for row in geometry["planes"]])
            for j, (q, a) in enumerate(
                zip(qs, original[case["arxiv"]]["qas"], strict=True)
            ):
                assert q["key"] == c.digest(a["question_id"])
                diagnostic = {}
                r = doc["requests"][j] if doc["requests"] else {}
                if r.get("arms"):
                    mask = z.read(r["direct"])
                    assert (
                        len(mask) == len(doc["regions"])
                        and c.digest(mask) == r["direct"]
                    )
                    for method, v in r["arms"].items():
                        k = v["order"][0]["location"]
                        diagnostic[method] = dict(
                            direct=bool(mask[k]),
                            marks=doc["regions"][k]["marks"],
                            index=k,
                        )
                yield dict(
                    id=case["id"],
                    question=q["key"],
                    number=j,
                    first=diagnostic,
                    grades={m: evaluate(j, doc, qs, a, index, m) for m in lines.MODES},
                )
            index.close()


def paired(rows, a, b):
    groups = defaultdict(list)
    for row in rows:
        methods = row["methods"]
        if a in methods and b in methods:
            groups[row["id"]].append((methods[a], methods[b]))
    n = len(groups)
    metrics = old.SCORES[:4] if b.endswith("/displaced") else old.SCORES
    if not n:
        return {
            k: dict(pairs=0, papers=0, delta=None, ci=[None, None]) for k in metrics
        }
    picks = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, n, size=(10000, n))
    result = {}
    for m in metrics:
        changes = [
            [float(a[m]) - float(b[m]) for a, b in group] for group in groups.values()
        ]
        table = np.array([np.mean(z) for z in changes], dtype=np.float64)
        flat = np.asarray(list(chain.from_iterable(changes)))
        result[m] = dict(
            pairs=len(flat),
            papers=n,
            delta=float(table.mean()),
            ci=np.quantile(table[picks].mean(axis=1), [0.025, 0.975]).tolist(),
            gains=int((flat > 0).sum()),
            losses=int((flat < 0).sum()),
        )
    return result


def report(grades, mode):
    cases = [dict(id=r["id"], **r["grades"][mode]) for r in grades]
    loc = [v for v in cases if v["mapped"]]
    return dict(
        questions=len(cases),
        located=len(loc),
        located_papers=len({v["id"] for v in loc}),
        anchored=sum(any(a["sites"] for a in v["answers"]) for v in cases),
        all=lines.metrics(cases),
        on_page=lines.metrics(loc),
        compare={a + "-" + b: paired(cases, a, b) for a, b in COMP},
    )


def diagnostic(records):
    out = {}
    for arm in ALL:
        hits = [r["first"][arm] for r in records if arm in r["first"]]
        out[arm] = dict(
            returned=len(hits),
            sizes=dict(Counter(str(x["marks"]) for x in hits if x["marks"] <= 4)),
            no_direct=sum(not x["direct"] for x in hits),
            short_and_detached=sum(not x["direct"] and x["marks"] <= 4 for x in hits),
        )
    return out


def decision(primary):
    table = primary["compare"]

    def exceeds(control, key, bound=0):
        v = table["link-" + control][key]["ci"][0]
        return v is not None and v > bound

    passed = dict(
        coverage=primary["located_papers"] >= 40,
        evidence=exceeds("match", "hit5"),
        intervention=exceeds("link/displaced", "hit5"),
        first=table["link-match"]["hit1"]["ci"][0] >= -0.02,
        joint=table["link-match"]["joint_exact"]["ci"][0] >= -0.02,
    )
    return dict(
        conditions=passed,
        qualified=all(passed.values()),
        training=exceeds("erase", "hit5"),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "emit.py",
        c.check(s.path("seal"), pin),
        c.check(sc.ARCHIVE, sc.SOURCE),
        sc.R / "grade.py",
        sc.R / "papers.py",
        lines.ps.R / "mapping.py",
        lines.ps.R / "grade.py",
        lines.s.R / "grade.py",
        lines.s.R / "anchors.py",
    )
    read = checked(pin)
    files = {MAPPING: c.rows(s.W / MAPPING, locations(read))}
    files[CREDIT] = c.rows(s.W / CREDIT, records(read, files[MAPPING]))
    grades = list(c.consume(s.W / CREDIT, files[CREDIT]))
    assert len(grades) == 198 and len({x["id"] for x in grades}) == 56
    summary = {mode: report(grades, mode) for mode in lines.MODES}
    s.finish(
        "result",
        t,
        b,
        files=files,
        seal=pin,
        weights=read["weights"],
        groups=summary,
        diagnostic=diagnostic(grades),
        decision=decision(summary["anchor"]),
    )


if __name__ == "__main__":
    main(sys.argv[1])
