"""Score the bilingual session and image errors after both models have closed."""

from collections import Counter, defaultdict
from itertools import combinations
from zipfile import ZipFile
import sys

import numpy as np

from research.stream_camera.grade import errors
from research.two_questions import registered
from . import study as s, emit as e
from .study import c

REFERENCE = "0d355be4fb1de43132ba1b929b3d9ec0bc5ab9e5b74eb3f0d838669d6489c759"
GRADES = "grades.jsonl.gz"
NAMES = e.NAMES
LOCAL = (*NAMES, "en", "zh", "all")
TRIALS = (*e.SYSTEMS, "clean", *(name + "_other" for name in e.SYSTEMS))
HEADS = ("exact", "both", "f1", "delivery", "legible", "error")
DRAWS = 10000
TAGS = ("en", "zh")
SHEET = e.data.q.r


def files(pin):
    return [
        s.R / "grade.py",
        e.data.s.R / "registered.py",
        c.BASE / "two-questions/join.md",
        s.R / "seal.py",
        s.R / "emit.py",
        e.source.s.R / "grade.py",
        c.check(s.path("seal"), pin),
        c.check(SHEET.OUT, REFERENCE),
    ]


def references(pin):
    seal = s.read("seal", pin)
    assert seal["verified"] and seal["counts"]["sessions"] == 256 * 13
    original = s.read("read", seal["read"])
    docs = e.records(original["roster"])
    values = registered.targets(docs)
    answers = {r["id"]: r for r in values}
    assert len(values) == len(docs) == len(answers)
    for d in docs:
        row = answers[d["id"]]
        assert len(row["targets"]) == 2 and d["key"] == row["key"]
        for refs in row["targets"]:
            assert refs and all(0 <= a < b <= len(d["passage"]) for a, b in refs)
    return original, docs, answers


def squeeze(text):
    return "".join(text.split())


def keys(text, language):
    if language == "en":
        return Counter(text.split())
    if language != "zh":
        raise ValueError(language)
    return Counter(squeeze(text))


def evaluate(text, refs, language):
    assert refs and all(map(squeeze, refs))
    if not text or not text.strip():
        return False, 0.0
    query = keys(text, language)
    credit = 0.0
    for r in refs:
        target = keys(r, language)
        credit = max(
            credit,
            2
            * sum((target & query).values())
            / (sum(target.values()) + sum(query.values())),
        )
    return any(squeeze(text) == squeeze(r) for r in refs), credit


def once(entry, docs, targets, z):
    i = entry["position"]
    d = docs[i]
    events = entry["events"]
    assert entry["id"] == d["id"] and len(events) == 2
    source = docs[entry["read"]]
    changed = False
    statuses = [q["stop"] == "complete" for q in events]
    if all(statuses):
        changed = events[0]["page"]["sha"] != events[1]["page"]["sha"]
        assert not changed or entry["method"] == "region"
    photo = events[0]["page"] if statuses[0] else None
    edits, marks = errors(photo, source["passage"], z)
    assert marks > 0
    values = []
    for n, (event, ok) in enumerate(zip(events, statuses, strict=True)):
        refs = [d["passage"][a:b] for a, b in targets[d["id"]]["targets"][n]]
        text = event["answer"]["text"] if ok else None
        exact, f1 = evaluate(text, refs, d["key"][:2])
        values.append(
            dict(
                delivered=ok,
                readable=text is not None,
                exact=exact,
                f1=f1,
                learned=ok and event["word"] is not None,
                previous=bool(event.get("previous")),
            )
        )
    condition = entry["method"] + ("_other" if entry["displaced"] else "")
    return dict(
        i=i,
        key=d["key"],
        id=d["id"],
        trial=condition,
        view=entry["view"],
        edits=edits,
        marks=marks,
        changed=changed,
        events=values,
        seconds=entry["seconds"],
        opened=entry["open_seconds"],
        both=all(t["exact"] for t in values),
    )


def indicators(record):
    a, b = record["events"]

    def avg(k):
        return (int(a[k]) + int(b[k])) / 2

    return np.asarray(
        [
            avg("exact"),
            int(record["both"]),
            (a["f1"] + b["f1"]) / 2,
            avg("delivered"),
            avg("readable"),
            record["edits"] / record["marks"],
        ],
        np.float64,
    )


def summarize(values):
    n = len(values)
    answers = [e for r in values for e in r["events"]]
    assert 2 * n == len(answers) and n > 0
    mean = np.stack([indicators(row) for row in values]).mean(0)
    marks = sum(r["marks"] for r in values)
    edits = sum(r["edits"] for r in values)
    return dict(
        answers=2 * n,
        views=n,
        hits=sum(v["exact"] for v in answers),
        pairs=sum(r["both"] for r in values),
        completed=sum(v["delivered"] for v in answers),
        changed=sum(r["changed"] for r in values),
        learned=sum(v["learned"] for v in answers),
        quoted=sum(v["delivered"] and not v["learned"] for v in answers),
        first=sum(v["events"][0]["exact"] for v in values),
        second=sum(v["events"][1]["exact"] for v in values),
        edits=edits,
        marks=marks,
        edit_rate=edits / marks,
        means=dict(zip(HEADS, mean.tolist(), strict=True)),
        median=float(np.median([r["seconds"] for r in values])),
        opening=float(np.median([r["opened"] for r in values])),
        seconds=sum(r["seconds"] for r in values),
    )


def summarize_all(rows):
    summary = {}
    for key in LOCAL:
        here = {}
        part = [r for r in rows if key == "all" or r["key"].startswith(key)]
        for trial in TRIALS:
            v = [r for r in part if r["trial"] == trial]
            selected = ("digital",) if trial == "clean" else e.VIEW
            byface = {f: summarize([r for r in v if r["view"] == f]) for f in selected}
            here[trial] = dict(all=summarize(v), **byface)
        summary[key] = here
    return summary


def arrays(rows):
    data = defaultdict(dict)
    for row in rows:
        key = (row["i"], row["trial"])
        assert row["view"] not in data[key]
        data[key][row["view"]] = indicators(row)
    n = len(rows) // 13
    assert n * 13 == len(rows) and len(data) == n * len(TRIALS)
    pooled = np.zeros((n, len(TRIALS), len(HEADS)))
    for (i, trial), pack in data.items():
        assert set(pack) == ({"digital"} if trial == "clean" else set(e.VIEW))
        pooled[i, TRIALS.index(trial)] = np.mean(list(pack.values()), axis=0)
    return pooled


def contrasts(rows):
    values = arrays(rows)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    primary = {}
    draws = {}
    for name in NAMES:
        indices = sorted({r["i"] for r in rows if r["key"] == name})
        assert len(indices) == 64
        x = values[indices].reshape(64, -1)
        resample = rng.integers(64, size=(DRAWS, 64))
        weights = np.apply_along_axis(np.bincount, 1, resample, minlength=64)
        draws[name] = (weights @ x / 64).reshape(DRAWS, len(TRIALS), len(HEADS))
        primary[name] = values[indices].mean(axis=0)
    out = {}
    for key in LOCAL:
        keep = [n for n in NAMES if key == "all" or n.startswith(key)]
        d = np.mean([draws[n] for n in keep], axis=0)
        t = np.mean([primary[n] for n in keep], axis=0)
        summary = {}
        for i, j in combinations(range(len(TRIALS)), 2):
            u, v = TRIALS[i], TRIALS[j]
            y = t[i] - t[j]
            bounds = np.quantile(
                d[:, i] - d[:, j], [0.025, 0.975], axis=0, method="linear"
            )
            summary[u + "-" + v] = {
                k: list(map(float, a))
                for k, a in zip(HEADS, zip(y, *bounds, strict=True), strict=True)
            }
        out[key] = summary
    return out


def decide(contrasts, summary, parameters, times):
    reduction = 1 - parameters["pair"]["camera"] / parameters["table"]["camera"]
    smaller = {"parameters": reduction >= 0.3}
    for language in TAGS:
        smaller[language] = contrasts[language]["pair-table"]["exact"][1] > -0.03
    compact = all(smaller.values())
    criteria = {}
    for arm in s.ARMS:
        key = arm + "-region"
        zh = contrasts["zh"][key]
        rule = {
            "pooled": contrasts["all"][key]["exact"][1] > -0.02,
            "chinese": zh["exact"][1] > 0 or zh["error"][2] < 0,
        }
        for language in TAGS:
            counts = summary[language][arm]["all"]
            rule[language + "_delivery"] = (
                counts["completed"] / counts["answers"] >= 0.95
            )
            rule[language + "_drop"] = contrasts[language][key]["exact"][0] >= -0.03
            rule[language + "_picture"] = (
                contrasts[language][arm + "-" + arm + "_other"]["exact"][1] > 0
            )
        criteria[arm] = rule
    candidate = next(
        (
            arm
            for arm in s.ARMS
            if all(criteria[arm].values()) and (arm == "table" or compact)
        ),
        None,
    )
    cheaper = times["pair"]["median"] < times["table"]["median"] and not any(
        v["failed"] for v in times.values()
    )
    return dict(
        criteria=criteria,
        tests=smaller,
        reduction=reduction,
        compact=compact,
        camera_only_faster=cheaper,
        selected=candidate,
    )


def main(pin):
    t, b = s.begin("result", *files(pin))
    report, docs, refs = references(pin)
    restored = s.read("restore", report["training"])
    params = {k: x["parameters"] for k, x in restored["releases"].items()}
    with ZipFile(s.file(report, e.ZIP)) as archive:
        rows = [once(v, docs, refs, archive) for v in s.rows(report, e.LOG)]
    aggregate = summarize_all(rows)
    effects = contrasts(rows)
    decision = decide(effects, aggregate, params, report["projection"])
    ledger = {GRADES: c.rows(s.W / GRADES, rows)}
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        files=ledger,
        summary=aggregate,
        contrasts=effects,
        parameters=params,
        speed=report["projection"],
        decision=decision,
        traffic=report["traffic"],
        exposure=e.data.s.read("source", report["roster"])["exposure"],
        draws=DRAWS,
        seed=s.SEED,
    )
    print(decision, flush=True)
    for tag in TAGS:
        print(tag, [(k, aggregate[tag][k]["all"]["hits"]) for k in TRIALS], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
