"""Independent score, address and resampling audit. No neural calls."""

from collections import Counter, defaultdict
import math
import sys
from zipfile import ZipFile
import numpy as np

from research.stream_camera.grade import errors
from research.paired_type import study as old
from . import grade as g, study as s
from .study import c

ORIGINAL = "fd6a68b3368cb1a41a99f173f4700b7e256389d1cba136101bcb963673d65411"
LABELS = ("exact", "both", "f1", "delivery", "legible", "edit_reduction")


def compare(event, language, answers):
    done = event["stop"] == "complete"
    text = event["answer"]["text"] if done else None
    got = (int(done), int(text is not None))
    if not text or not text.strip():
        return False, 0.0, *got

    def norm(raw):
        return "".join(raw.split())

    def tokens(raw):
        return norm(raw) if language == "zh" else raw.split()

    seq = tokens(text)
    score = 0.0
    exact = False
    for candidate in answers:
        target = tokens(candidate)
        yes = norm(candidate) == norm(text)
        exact |= yes
        total = sum(min(n, Counter(target)[u]) for u, n in Counter(seq).items())
        score = max(score, 2 * total / (len(seq) + len(target)))
    return exact, score, *got


def fingerprint(row):
    return [
        (
            "complete",
            a["page"]["sha"],
            a["answer"]["sha"],
            a["original"]["sha"],
            a["question"]["sha"],
            a["cuts"],
        )
        if a["stop"] == "complete"
        else ("unavailable",)
        for a in row["events"]
    ]


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "grade.py",
        s.R / "check.py",
        c.check(s.path("result"), pin),
        c.check(old.path("read"), ORIGINAL),
    )
    result = s.read("result", pin)
    output, docs, answers = g.references(result["seal"])
    previous = old.read("read", ORIGINAL)
    original = {
        (d["position"], d["view"]): fingerprint(d)
        for d in old.rows(previous, g.p.e.LOG)
        if d["method"] == "pair" and not d["displaced"]
    }
    assert len(original) == 512
    equivalent = 0
    counts = Counter()
    samples = defaultdict(dict)
    with ZipFile(s.file(output, g.p.ZIP)) as z:
        for r, grade in zip(
            s.rows(output, g.p.LOG), s.rows(result, g.LOG), strict=True
        ):
            i = r["position"]
            page = docs[i]
            assert (
                grade["id"] == r["id"] == page["id"]
                and grade["i"] == i
                and grade["view"] == r["view"]
            )
            name = r["method"] + ("_other" if r["displaced"] else "")
            assert name == grade["trial"]
            language = page["key"][:2]
            group = language if r["view"] in g.p.e.VIEW else "other"
            if group != "other" and name == "original":
                equivalent += int(original[(i, r["view"])] == fingerprint(r))
            target = answers[r["id"]]["targets"]
            vals = []
            for j, event in enumerate(r["events"]):
                gold = [page["passage"][x:y] for x, y in target[j]]
                hit, f1, ok, visible = compare(event, language, gold)
                row = grade["events"][j]
                assert (hit, ok, visible) == (
                    row["exact"],
                    row["delivered"],
                    row["readable"],
                ) and math.isclose(f1, row["f1"], abs_tol=1e-13)
                vals.append((hit, f1, ok, visible))
                counts["answers"] += 1
            head = r["events"][0]
            m, n = errors(head.get("page"), docs[r["read"]]["passage"], z)
            assert (m, n) == (grade["edits"], grade["marks"])
            hit, f1, ok, visible = np.mean(vals, axis=0)
            sample = (group, name, i)
            assert r["view"] not in samples[sample]
            samples[sample][r["view"]] = np.array(
                [hit, int(hit == 1), f1, ok, visible, -m / n]
            )
    assert counts["answers"] == 8192
    rng = np.random.default_rng(30270126)
    ix = [rng.integers(128, size=(10000, 128)) for _ in range(2)]
    distance = 0.0
    checks = 0

    def check_delta(v, w):
        nonlocal distance, checks
        distance = max(distance, float(np.max(np.abs(np.asarray(v) - np.asarray(w)))))
        checks += 1

    for key, table in result["summary"].items():
        ids = sorted({i for g0, _, i in samples if key == g0})
        assert len(ids) == 128
        scores = {}
        for arm, report in table.items():
            matrix = np.array([list(samples[key, arm, i].values()) for i in ids])
            assert matrix.shape == (128, 2, len(LABELS))
            scores[arm] = matrix.mean(1)
            check_delta(report["all"]["hits"], matrix[:, :, 0].sum() * 2)
            check_delta(report["all"]["completed"], matrix[:, :, 3].sum() * 2)
            check_delta(report["all"]["pairs"], matrix[:, :, 1].sum())
            check_delta(
                [report["all"]["means"][v] for v in g.prev.HEADS],
                scores[arm].mean(0) * [1, 1, 1, 1, 1, -1],
            )
        address = ix[int(key != "en")]
        for pair, delta in result["contrasts"][key].items():
            left, right = pair.split("-")
            effect = scores[left] - scores[right]
            # Independent direct sampling with each question and page retained.
            for j, label in enumerate(LABELS):
                v = effect[:, j]
                stats = v[address].mean(1)
                check_delta(
                    delta[label], [v.mean(), *np.percentile(stats, [2.5, 97.5])]
                )
    assert distance < 1e-10 and checks == 16 * 4 + 22 * 6
    assert g.decide(result["summary"], result["contrasts"]) == result["decision"]
    s.finish(
        "check",
        t,
        b,
        verified=True,
        result=pin,
        answers=counts["answers"],
        checks=checks,
        max_delta=distance,
        original_exact_sessions=equivalent,
        original_total=512,
        decision=result["decision"],
    )


if __name__ == "__main__":
    main(sys.argv[1])
