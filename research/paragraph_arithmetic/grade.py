"""Use the pinned DROP evaluation functions only after a joint output freeze."""

from collections import Counter
from itertools import chain
import runpy
import sys
import numpy as np

from equisymbol.number_places import scan, spelling, reference, SCALE, LITERALS, MAXIMUM
from . import study as s, course, panel, occurrence
from .study import c


def score_api():
    spec = runpy.run_path(
        str(c.check(s.W / "evaluator.orig", s.METRIC)), run_name="_drop_measure"
    )
    return spec["get_metrics"], spec["answer_json_to_strings"]


def clean(x):
    return " ".join(x.lower().split())


def seen_material():
    pages = set()
    titles = set()
    questions = set()
    paired = set()
    for k, doc in course.corpus("train").items():
        h = c.digest(clean(doc["passage"]))
        pages.add(h)
        if doc.get("wiki_url"):
            titles.add(doc["wiki_url"])
        for x in doc["qa_pairs"]:
            q = c.digest(clean(x["question"]))
            questions.add(q)
            paired.add((h, q))
    return pages, titles, questions, paired


def classify(row, doc, valid):
    primary = row["answer"]
    val = reference(primary["number"]) if primary.get("number") else None
    if val is None:
        return False
    for answers in valid:
        if len(answers) != 1 or reference(answers[0]) != val:
            return False
    if val % SCALE == 0 and 0 <= val // SCALE < LITERALS:
        return False
    if any(
        z.value == val
        for line in [doc["passage"], row["question"]]
        for z in scan(spelling(line))
    ):
        return False
    places = list(scan(spelling(course.visible(doc["passage"])[:4096])))[:MAXIMUM]
    return bool(
        set(course.numerical(places, val)) & {"difference", "sum", "complement"}
    )


def reference_rows(data, decoder):
    pages, titles, questions, paired = seen_material()
    keys = set()
    answers = []
    overlap = Counter()
    for k, doc in occurrence.annotated().items():
        h = c.digest(clean(doc["passage"]))
        seen = h in pages
        same = bool(doc.get("wiki_url") and doc["wiki_url"] in titles)
        overlap["paragraphs"] += 1
        overlap["repeated_passage"] += int(seen)
        overlap["repeated_article"] += int(same)
        for t, x in enumerate(doc["qa_pairs"]):
            q = c.digest(clean(x["question"]))
            overlap["repeated_pair"] += int((h, q) in paired)
            overlap["repeated_question"] += int(q in questions)
            assert x["query_id"] not in keys
            keys.add(x["query_id"])
            cls = course.kinds(x["answer"])
            valid = [
                decoder(a)[0]
                for a in [x["answer"], *(x.get("validated_answers") or [])]
            ]
            valid = [x for x in valid if x[0].strip()]
            absent = classify(x, doc, valid)
            answers.append(
                dict(
                    i=len(answers),
                    id=x["query_id"],
                    key=k,
                    index=t,
                    type=cls,
                    sport=k.lower().startswith("nfl"),
                    absent=absent,
                    repeat=(h, q) in paired,
                    old_passage=seen,
                    old_article=same,
                    valid=valid,
                    page=course.visible(doc["passage"])[:4096],
                    q=course.visible(x["question"])[:256],
                )
            )
    for a, b in zip(answers, s.rows(data, "dev/inputs.gz"), strict=True):
        assert all(a[k] == b[k] for k in ("key", "index", "id"))
        assert a["q"] == b["question"] and a["page"] == b["passage"]
        del a["q"], a["page"]
    return answers, dict(overlap)


def evaluate(x, answers, metric):
    if x.get("error"):
        return {
            k: dict(em=0, f1=0, status=x["error"])
            for k in ("ordinary", "single", "masked")
        }
    values = {}
    for policy, reply in x["answers"].items():
        output = reply["output"]
        val = output["text"]
        if val not in values:
            scores = [(0, 0)]
            if val is not None:
                scores.extend(metric(val, group) for group in answers)
            values[val] = dict(
                em=int(max(a for a, b in scores)), f1=float(max(b for a, b in scores))
            )
    return {
        k: dict(
            **values[item["output"]["text"]],
            status=item["operation"],
            packet=item["output"]["packet"],
            png=item["output"]["png"],
        )
        for k, item in x["answers"].items()
    }


def ticks(ledger, keys):
    a = np.array(
        [[list((x[k]["em"], x[k]["f1"])) for k in keys] for x in ledger],
        dtype=np.float64,
    )
    return a.reshape(len(ledger), len(keys), 2)


def groups(ledger):
    return [x["key"] for x in ledger]


def paired(ledger, contrasts):
    if not ledger:
        return {}
    keys = sorted(set(chain(*contrasts)))
    a = ticks(ledger, keys)
    diff = np.stack(
        [a[:, keys.index(i)] - a[:, keys.index(j)] for i, j in contrasts], axis=1
    )
    ids = {}
    gid = [ids.setdefault(k, len(ids)) for k in groups(ledger)]
    count = np.bincount(gid)
    sums = np.zeros((len(ids), diff.shape[1], 2))
    np.add.at(sums, gid, diff)
    means = diff.mean(0)
    rng = np.random.default_rng(s.SEED)
    chunks = []
    for n in range(0, 10000, 200):
        sample = rng.integers(0, len(count), (200, len(count)))
        chunks.append(sums[sample].sum(1) / count[sample].sum(1)[:, None, None])
    low, high = np.percentile(np.concatenate(chunks), [2.5, 97.5], axis=0)
    out = {}
    for i, (x, y) in enumerate(contrasts):
        d = diff[:, i, 0]
        out[f"{x}-{y}"] = dict(
            n=len(ledger),
            groups=len(ids),
            gains=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            em=[float(means[i, 0]), float(low[i, 0]), float(high[i, 0])],
            f1=[float(means[i, 1]), float(low[i, 1]), float(high[i, 1])],
        )
    return out


def rates(ledger, keys):
    out = dict(n=len(ledger), groups=len(set(groups(ledger))))
    if ledger:
        for k in keys:
            results = [x[k] for x in ledger]
            n = sum(r["em"] for r in results)
            route = Counter(r["status"] for r in results)
            wins = Counter(r["status"] for r in results if r["em"])
            out[k] = dict(
                exact=n,
                em=n / len(ledger),
                f1=float(np.mean([r["f1"] for r in results])),
                operations=dict(route),
                correct=dict(wins),
            )
    return out


def summarize(rows, segment):
    turns = [rows[i] for i in segment]
    keys = list(s.ARMS) + [k + "_" + t for k in s.ARMS for t in ("single", "masked")]
    pictures = list(s.ARMS) + [
        k + "_" + t for k in s.ARMS for t in ("pictured", "displaced")
    ]
    subsets = {
        "all": rows,
        "absent": [x for x in rows if x["absent"]],
        "remainder": [x for x in rows if not x["absent"]],
        "sports": [x for x in rows if x["sport"]],
        "elsewhere": [x for x in rows if not x["sport"]],
        "distinct": [x for x in rows if not x["old_passage"] and not x["repeat"]],
    }
    for tag in ("number", "one_span", "multiple", "date"):
        subsets[tag] = [x for x in rows if x["type"] == tag]
    ab = [("order", "places")] + [
        (k, k + "_" + t) for k in s.ARMS for t in ("masked", "single")
    ]
    comparisons = {
        k: paired(subsets[k], ab) for k in ("all", "absent", "remainder", "number")
    }
    results = {name: rates(sub, keys) for name, sub in subsets.items()}
    views = (
        [("order_pictured", "places_pictured")]
        + [(k + "_pictured", k + "_displaced") for k in s.ARMS]
        + [(k + "_pictured", k) for k in s.ARMS]
    )
    comparisons["pictures"] = paired(turns, views)
    results["pictures"] = rates(turns, pictures)
    better = comparisons["all"]["order-places"]["em"][1] > 0
    choose = "order" if better else "places"
    gates = dict(
        full=results["all"][choose]["em"] > 0.4,
        pictures=results["pictures"][choose + "_pictured"]["em"] > 0.3,
        displacement=comparisons["pictures"][
            choose + "_pictured-" + choose + "_displaced"
        ]["em"][1]
        > 0,
        execution=comparisons["all"][choose + "-" + choose + "_masked"]["em"][1] > 0,
        absent=results["absent"]["n"] >= 100
        and results["absent"][choose]["em"] >= 0.25,
    )
    fixed = {}
    for name, items, k in (
        ("absent", subsets["absent"], choose),
        ("pictured", turns, choose + "_pictured"),
    ):
        for win in [True, False]:
            x = next((t for t in items if bool(t[k]["em"]) == win), None)
            fixed[name + ("_hit" if win else "_miss")] = (
                None
                if x is None
                else {"i": x["i"], "id_sha": c.digest(x["id"]), "view": k, **x[k]}
            )
    return (
        results,
        comparisons,
        dict(
            order_gain=better,
            selected=choose,
            checks=gates,
            calculator=all(gates.values()),
        ),
        fixed,
    )


def main(pin):
    clock, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "panel.py",
        s.R / "course.py",
        s.R / "occurrence.py",
        s.R / "seal.py",
        s.path("freeze"),
        s.path("panel"),
    )
    release = s.read("freeze", pin)
    assert release["verified"]
    data = s.read("panel", release["panel"])
    signed = {}
    for arm in s.ARMS:
        status = s.read("read-" + arm, release["outputs"][arm])
        assert status["verified"] and status["panel"] == release["panel"]
        for k in status["files"]:
            s.file(status, k)
        signed[arm] = status
    measure, decoder = score_api()
    rows, overlap = reference_rows(data, decoder)
    pictures = list(s.rows(data, "dev/pictures.gz"))
    segment = [x["i"] for x in pictures]
    assert segment == [i for i, _ in panel.selection(rows)]
    for arm, log in signed.items():
        prefix = "read-" + arm + "/"
        for row, record in zip(rows, s.rows(log, prefix + "typed.gz"), strict=True):
            assert row["id"] == record["id"]
            for name, r in evaluate(record, row["valid"], measure).items():
                row[arm if name == "ordinary" else arm + "_" + name] = r
        for record in s.rows(log, prefix + "photos.gz"):
            row = rows[record["i"]]
            key = arm + "_" + record["view"]
            assert key not in row and row["id"] == record["id"]
            row[key] = evaluate(record, row["valid"], measure)["ordinary"]
    for row in rows:
        del row["valid"]
    filename = "assessments.gz"
    assert len(rows) == 9536
    files = {filename: c.rows(s.W / filename, rows)}
    results, intervals, decision, fixed = summarize(rows, segment)
    s.finish(
        "result",
        clock,
        b,
        verified=True,
        freeze=pin,
        files=files,
        overlap=overlap,
        scores=results,
        contrasts=intervals,
        decision=decision,
        examples=fixed,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
