"""Second reading from the source corpus, posterior proposals and issued answers."""

from base64 import b64decode
from collections import Counter
from types import SimpleNamespace
import sys

from rapidfuzz.distance import Indel
import numpy as np
from research.reading_navigation import recount
from research.reading_on import origin
from research.reading_scope import count
from . import assess, study as s
from .study import c, nav


def web(corpus):
    seek = {(r["member"], r["line"]): r for r in corpus.sources}
    assert len(seek) == len(corpus.sources)
    stored = {x["id"]: x for x in s.rows(corpus.receipt, "labels.gz")}
    labels = {}
    n = 0
    unique = set()
    for member, i, r in origin.raw_dev():
        v = seek.pop((member, i), None)
        if v is None:
            continue
        key = origin.identity(member, r)
        q = r["question"].strip()
        assert origin.paint(q) == corpus.ink(v["q"]) and key == v["id"]
        assert origin.normalized(q) == v["norm"] and v["norm"] not in unique
        unique.add(v["norm"])
        assert v["rank"] == c.digest("cross-page/1/" + key)
        photos = {}
        for docno, doc in enumerate(r["documents"]):
            for j, part in enumerate(doc["paragraphs"]):
                for a, word in count.cuts(part):
                    try:
                        ink = origin.paint(word)
                    except ValueError:
                        continue
                    photos.setdefault(ink, [docno, j, a])
        assert (
            list(photos) == list(map(corpus.ink, v["windows"]))
            and list(photos.values()) == v["offsets"]
        )
        n += len(photos)
        ref = stored.pop(key)
        options, y = origin.references(r)
        assert options == list(map(b64decode, ref["alternatives"])) and y == b64decode(
            ref["canonical"]
        )
        labels[key] = y, set(options)
    assert not seek and not stored
    print("recovered", n, "windows", flush=True)
    for section in ("fresh", "further"):
        manifest = [r for r in corpus.sources if r["panel"] == section]
        if section == "fresh":
            hashes = [r["rank"] for r in manifest]
            assert hashes == sorted(hashes)
        else:
            prior = {
                x["id"]: x
                for x in s.nav.records(nav.read("reserve", s.PREVIOUS), "answers.gz")
            }
            for v in manifest:
                ref = prior[v["id"]]
                assert labels[v["id"]] == (
                    b64decode(ref["canonical"]),
                    set(map(b64decode, ref["alternatives"])),
                )

    def apply(item, a):
        y, offered = labels[item.uid]
        raw = corpus.ink(item.source(a))
        x = list(origin.frames(raw))
        k = list(origin.frames(y))
        return (
            int(raw == y),
            int(raw in offered),
            int(contains(corpus.ink(item.pages[a["page"]]), y)),
            1 - Indel.distance(x, k) / (len(x) + len(k)),
        )

    return apply, n


def contains(line, target):
    return any(line.startswith(target, i) for i in range(0, len(line), 128))


def article_map(corpus):
    with s.cmrc.edition() as p:
        entries = {v["id"]: v for a in c.read(p.DEV)["data"] for v in a["paragraphs"]}
        outcome = {}
        for r in corpus.bundles:
            doc = entries[r["id"]]
            text = doc["context"]
            assert origin.paint(text) == corpus.ink(r["page"])
            for question, i in zip(r["q"], r["identities"], strict=True):
                meta = next(x for x in doc["qas"] if x["id"] == i)
                assert origin.paint(meta["question"]) == corpus.ink(question)
                answer = meta["answers"][0]
                lo = answer["answer_start"]
                hi = lo + len(answer["text"])
                truth = tuple(t for t in range(lo, hi) if not text[t].isspace())
                words = {p.normalize(a["text"]) for a in meta["answers"]} - {""}
                positions = []
                # Enumerate all normalized strings from complete ink cells.
                for j, ch in enumerate(text):
                    if ch.isspace():
                        continue
                    for t in range(j + 1, len(text) + 1):
                        if text[t - 1].isspace():
                            continue
                        word = p.normalize(text[j:t])
                        if word in words:
                            positions.append(
                                tuple(k for k in range(j, t) if not text[k].isspace())
                            )
                assert truth in positions and i not in outcome
                outcome[i] = text, truth, positions
        assert len(outcome) == 192

    def apply(item, a):
        text, first, refs = outcome[item.uid]
        if a["page"] != item.reference:
            return 0, 0, 0, 0.0
        chosen = tuple(k for k in range(a["start"], a["end"]) if not text[k].isspace())
        best = max(1 - Indel.distance(chosen, r) / (len(chosen) + len(r)) for r in refs)
        return int(chosen == first), int(chosen in refs), 1, best

    return apply


def intervals(report, rows):
    if not rows:
        return []
    n = report["n"]
    metric = []
    check = []
    for arm, fields in report["contrasts"].items():
        for field, summary in fields.items():

            def values(tag):
                key = field if field != "both" else "any"
                x = np.asarray([v["arms"][tag][key] for v in rows], float).reshape(
                    n, -1
                )
                return x.prod(1) if field == "both" else x.mean(1)

            diff = values("chosen") - values(arm)
            assert abs(diff.mean() - summary["mean"]) < 2e-14
            assert (
                int((diff > 0).sum()) == summary["gains"]
                and int((diff < 0).sum()) == summary["losses"]
            )
            metric.append(diff)
            check.append(summary["interval"])
    arr = np.stack(metric, axis=1)
    if report["precision"] is not None:
        denominator = np.array([d["accept"] for d in rows])
        numerator = denominator * np.array([d["arms"]["chosen"]["exact"] for d in rows])
        assert (
            abs(numerator.sum() / denominator.sum() - report["precision"]["mean"])
            < 1e-15
        )
        arr = np.column_stack((arr, numerator, denominator))
        check.append(report["precision"]["interval"])
    rng = np.random.Generator(np.random.PCG64(612311))
    draws = []
    for _ in range(50):
        sample = rng.integers(n, size=(200, n))
        base = np.arange(200)[:, None] * n
        freq = np.bincount((base + sample).reshape(-1), minlength=200 * n).reshape(
            200, n
        )
        temp = (freq @ arr) / n
        if report["precision"] is not None:
            temp[:, -2] /= temp[:, -1]
            temp = temp[:, :-1]
        draws.append(temp)
    actual = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0).T
    drift = np.abs(actual - np.array(check))
    assert drift.max() < 1e-12
    return drift.max(1).tolist()


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        s.path("result"),
        nav.R / "recount.py",
        nav.o.R / "origin.py",
        "research/reading_scope/count.py",
        *assess.SOURCE,
    )
    d = s.read("result", pin)
    corpus, records, forecasts, fitted, seal = assess.restore(d["seal"])
    grades = list(s.rows(d, "grades.gz"))
    qa, total = web(corpus)
    paper = article_map(corpus)
    shared = recount.audit_fit(
        SimpleNamespace(rows=corpus.sources, keys=corpus.marks),
        dict(
            preflight="d9a7c407d32246843c6bd3f94d159691de04610b1ff7819f385a03b4d4adf705"
        ),
    )
    checked = Counter()
    for q, raw, actual, pred in zip(
        corpus.items, records, grades, forecasts, strict=True
    ):
        library = q.reference is not None
        func = paper if library else qa
        assert actual["uid"] == q.uid == raw["uid"]
        for tag, item in raw["picks"].items():
            measured = func(q, item)
            for name, x in zip(
                ("exact", "any", "presence", "f1"), measured, strict=True
            ):
                assert abs(x - actual["arms"][tag][name]) < 1e-14
            checked["answers"] += 1
        correct = []
        for i, r in enumerate(pred["options"]):
            correct.append(func(q, dict(r, page=i))[int(library)])
        assert (
            sum(correct) == actual["matches"]
            and int(any(correct)) == actual["possible"]
        )
        assert actual["charge"] <= actual["squares"] + 1e-12
        checked["proposals"] += len(correct)
        tag = fitted["calibration"]["level"]
        assert actual["accept"] == int(
            tag is not None and raw["picks"]["chosen"]["score"] >= tag
        )
    errors = []
    for group, info in d["panels"].items():
        selection = [row for row in grades if row["panel"] == group]
        errors += intervals(info["paired"], selection)
    assert (
        checked["answers"] == seal["counts"]["issued"]
        and checked["proposals"] == total + 192 * 8
    )
    assert assess.outcomes(grades, seal)[1] == d["decision"]
    s.publish(
        "check",
        t,
        b,
        verified=True,
        result=pin,
        decisions=d["decision"],
        checks=checked,
        fit=shared,
        web_windows=total,
        intervals=len(errors),
        max_error=float(max(errors)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
