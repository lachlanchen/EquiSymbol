"""Recalculate text and position independently, reversing resampling order."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.letter_parts import check as original
from research.letter_parts.check import (
    squash,
    measure,
    distance,
    wordscore,
    LANG,
    FACES,
)
from . import study as s
from .study import c

CAMERAS = ("parts", "peak", "gaps")
MODES = (*CAMERAS, "typed", "displaced")


def check_rows(result):
    end = s.read("reopen", result["reopen"])
    population = s.read("population", end["population"])
    reply = s.read("replies", end["answers"])
    camera = s.read("capture", end["capture"])
    printings = s.read("print", camera["print"])
    for parent in (printings, reply, camera):
        for k in parent["files"]:
            s.file(parent, k)
    text = {r["rank"]: r for r in s.rows(population, "requests.gz")}
    refs = {r["rank"]: r["gold"] for r in s.rows(population, "keys.gz")}
    traces = {
        (r["rank"], r["mode"], r["face"], r["kind"]): r
        for r in s.rows(camera, "strips.gz")
    }
    coords = {
        (r["rank"], r["face"]): r["centres"]["p"]
        for r in s.rows(printings, "locations.gz")
    }
    by_lang = defaultdict(dict)
    totals = Counter()
    for d, out in zip(
        s.rows(reply, "decisions.gz"), s.rows(result, "outcomes.gz"), strict=True
    ):
        rank = d["rank"]
        key, mode, face = d["lang"], d["mode"], d["face"]
        original = text[rank]
        assert original["lang"] == key and key in LANG and mode in MODES
        assert all(d[k] == out[k] for k in ("rank", "mode", "face", "lang"))
        case = by_lang[key].setdefault(original["title"], {})
        assert (mode, face) not in case
        keep = out["qa"]
        answer = d["reply"]
        words = squash(answer["text"]) if answer else ""
        exact = int(
            bool(answer and answer["status"] == "answer" and words in refs[rank])
        )
        nf = max(wordscore(r, words) for r in refs[rank])
        assert exact == keep["exact"] and abs(nf - keep["f1"]) < 1e-12
        held = int(any(x in "óüàảếợ" for x in original["p"] + original["q"]))
        assert held == out["held"]
        record = dict(
            exact=exact,
            f1=nf,
            target=keep["target_held"],
            held=held,
            cover=keep["available"],
        )
        totals["questions"] += 1
        totals["responses"] += int(answer is not None)
        if mode in CAMERAS:
            record.update(chars=0, edits=0, located=0)
            for name in ("p", "q"):
                request = traces[rank, mode, face, name]
                actual = original[name]
                proposal = squash(request["labels"])
                diff = distance(actual, proposal)
                stamp = out["camera"][name]
                assert len(actual) == stamp["chars"] and diff == stamp["edits"]
                assert stamp["given"] == sum(actual.count(x) for x in "óüàảếợ")
                assert stamp["given"] == stamp["same"] + sum(
                    stamp["changed_" + x] + stamp["lost_" + x] for x in "óüàảếợ"
                )
                totals["edit_pairs"] += 1
                totals["chars"] += len(actual)
                record["chars"] += len(actual)
                record["edits"] += diff
            if exact:
                a, b = answer["interval"]
                source = traces[rank, mode, face, "p"]
                cuts = source["trail"]["cuts"][a:b]
                record["located"] = measure(
                    original["p"], words, cuts, coords[rank, face]
                )
                totals["locations"] += 1
            assert record["located"] == keep["located"]
        case[mode, face] = record
    return by_lang, totals


def calculate(by_lang, record):
    error = 0.0
    estimates = 0
    metrics = {}
    for lang in LANG:
        data = list(by_lang[lang].values())
        n = len(data)
        assert n > 0
        summary = record["report"][lang]
        rng = np.random.Generator(np.random.PCG64(30270512))
        histogram = np.asarray(
            [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(10000)]
        )
        base = np.vstack((np.ones(n), histogram))

        def totals(arm, key):
            cols = ("",) if arm == "typed" else FACES
            values = np.asarray([sum(d[arm, f][key] for f in cols) for d in data])
            return base @ values

        for arm in MODES:
            info = summary["table"][arm]
            assert totals(arm, "exact")[0] == info["qa"]["exact"]
            if arm in CAMERAS:
                assert totals(arm, "located")[0] == info["qa"]["located"]
                for k in ("chars", "edits"):
                    assert totals(arm, k)[0] == info["camera"][k]

        def match(delta, expected):
            nonlocal error, estimates
            vals = np.sort(delta[1:])
            limits = [
                vals[i] + p * (vals[i + 1] - vals[i])
                for i, p in ((249, 0.975), (9749, 0.025))
            ]
            error = max(
                error,
                abs(delta[0] - expected["point"]),
                abs(limits[0] - expected["low"]),
                abs(limits[1] - expected["high"]),
            )
            estimates += 1

        for a, b in [("gaps", "parts"), ("peak", "parts"), ("gaps", "peak")]:
            changes = summary["pairs"][a + "_vs_" + b]
            diff = 100 * (totals(b, "edits") - totals(a, "edits")) / totals(b, "chars")
            match(diff, changes["edit_reduction"])
            metrics[lang, a, b, "er"] = diff[0]
            metrics[lang, a, b, "better"] = np.quantile(diff[1:], 0.025) > 0
            for k in ("exact", "located", "f1"):
                match((totals(a, k) - totals(b, k)) / (2 * n), changes[k])
                if k != "f1":
                    moves = Counter(
                        case[a, f][k] - case[b, f][k] for case in data for f in FACES
                    )
                    assert len(data) * 2 == sum(moves.values())
                    assert all(
                        moves[p] == changes[k][name]
                        for p, name in [(-1, "loss"), (0, "tie"), (1, "gain")]
                    )
                    metrics[lang, a, b, k] = (moves[1] - moves[-1]) / (2 * n)
        diff = (totals("gaps", "exact") - totals("displaced", "exact")) / (2 * n)
        match(diff, summary["displaced"])
        metrics[lang, "displaced"] = np.quantile(diff[1:], 0.025) > 0
    assert error < 1e-12 and estimates == 39
    n = min(map(len, by_lang.values()))
    good = (
        n >= 96
        and metrics["vi", "gaps", "parts", "better"]
        and min(metrics[k, "gaps", "parts", "er"] for k in ("de", "es")) >= -0.1
    )
    geometry = n >= 96 and metrics["vi", "gaps", "peak", "better"]
    app = (
        good
        and all(metrics[k, "displaced"] for k in LANG)
        and all(
            min(metrics[k, "gaps", "parts", v] for k in ("de", "es")) >= -0.03
            and metrics["vi", "gaps", "parts", v] > 0
            for v in ("exact", "located")
        )
    )
    assert dict(spaces=good, geometry=geometry, application=app) == record["decision"]
    return float(error), estimates


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        original.s.R / "check.py",
        c.check(s.path("result"), pin),
    )
    data = s.read("result", pin)
    groups, counts = check_rows(data)
    assert data["rows"] == counts["questions"] == 9 * sum(map(len, groups.values()))
    error, n = calculate(groups, data)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        totals=counts,
        intervals=n,
        drift=error,
        decision=data["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
