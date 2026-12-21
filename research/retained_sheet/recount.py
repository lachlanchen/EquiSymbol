"""Recount scores and intervals from all byte-closed questions."""

import math
import sys
import numpy as np
from research.open_sheet import study as prior, assess as ancestor
from research.reading_field import recount as scalar
from equisymbol.visual_dialogue import site_estimator as policy
from . import study as s, assess, audit
from .study import c

ARMS = policy.MODES
KEY = "response"


def verify_measurements(saved, pages, timed):
    assert (len(pages), sum(g["n"] for g in pages)) == (
        saved["pages"],
        saved["questions"],
    )
    sample = scalar.draws(len(pages), 10000, s.SEED)
    length = np.asarray([g["n"] for g in pages])

    def check(entry, a, b):
        estimate = math.fsum(a) / math.fsum(b)
        if abs(entry["observed"] - estimate) > 1.0e-12:
            raise ArithmeticError("Different estimate")
        return scalar.check_interval(entry["interval"], (sample @ a) / (sample @ b))

    errors = []

    def vec(k):
        return np.array([x[k] for x in pages])

    if timed:
        scan = vec("scan")
        assert math.isclose(math.fsum(scan), saved["scan"])
        for m in ARMS:
            observed = saved["arms"][m]
            t = np.array([x["times"][m] for x in pages])
            main = np.array([x["times"][KEY] for x in pages])
            assert math.isclose(math.fsum(t), observed["total"])
            for metric, field in (("kv", "mean_kv"), ("retained", "mean_sites")):
                assert math.isclose(
                    np.mean([x[metric][m] for x in pages]), observed[field]
                )
            if m != KEY:
                errors.append(check(observed["speed"], t, main))
                errors.append(check(observed["end_to_end"], t + scan, main + scan))
    else:
        for m in assess.ALL:
            result = saved["scores"][m]
            for key in ("exact", "stop", "literal", "empty", "invalid", "anls"):
                a = [
                    sum(p["scores"][m][key] for p in row["questions"]) for row in pages
                ]
                expected = math.fsum(a) / (int(length.sum()) if key == "anls" else 1)
                assert abs(result[key] - expected) < 1.0e-12
                if m != KEY and key in ("exact", "anls"):
                    b = [
                        sum(p["scores"][KEY][key] for p in row["questions"])
                        for row in pages
                    ]
                    entry = saved["contrasts"][m][key]
                    raw = np.array(
                        [
                            p["scores"][KEY][key] - p["scores"][m][key]
                            for row in pages
                            for p in row["questions"]
                        ]
                    )
                    assert (int((raw > 0).sum()), int((raw < 0).sum())) == (
                        entry["gains"],
                        entry["losses"],
                    )
                    errors.append(check(entry, np.subtract(b, a), length))
            assert result["all_exact"] == sum(
                all(q["scores"][m]["exact"] for q in p["questions"]) for p in pages
            )
    return errors


def verify_rows(rows, release):
    prev, _ = prior.load("recount", release["prior"])
    earlier, _ = prior.load("result", prev["result"])
    _, _, opened, series, archive, refs, _ = ancestor.joined(earlier["verified"])
    count = 0
    seen = set()
    repeats = 0
    for _, part, _ in audit.archive(release):
        for p in part:
            j = p["page"]
            r = rows[j]
            assert r["scan"] == p["scan_s"]
            for k in ARMS:
                assert (
                    r["times"][k] == p["arms"][k]["regular_s"] + p["arms"][k]["close_s"]
                )
                assert r["kv"][k] == p["arms"][k]["memory"]["bytes"]
                assert r["retained"][k] == len(p["arms"][k]["details"]["keep"])
            for b, question in enumerate(series[j]):
                item = r["questions"][b]
                i = question["index"]
                assert item["i"] == i and question["id"] == item["id"] and i not in seen
                seen.add(i)
                outs = {k: p["arms"][k]["replies"][b]["output"] for k in ARMS}
                outs["shared2560"] = opened[j]["arms"]["open"]["replies"][b]["output"]
                for arm in ("1280", "2560"):
                    outs["prior" + arm] = archive[i]["arms"]["full" + arm]["output"]
                for mode, out in outs.items():
                    assert (
                        scalar.compare(out["record"], refs[i]) == item["scores"][mode]
                    )
                    if mode != KEY:
                        assert (out != outs[KEY]) == item["changes"][mode]["record"]
                    count += 1
            for rep, k in zip(
                p["isolation"], ([-1, 0] if j < s.REPEAT else []), strict=True
            ):
                repeats += int(rep["output"] != p["arms"][KEY]["replies"][k]["output"])
    assert len(seen) == 2801 and count == len(seen) * len(assess.ALL)
    return count, repeats


def decision(data):
    def low(k):
        return data["quality"]["contrasts"][k]["anls"]["interval"][0]

    def speed(k):
        return data["matched"]["arms"][k]["speed"]["interval"][0]

    assert data["response_effect"] == all(
        low(k) > 0 for k in ("mass", "contrast", "grid")
    )
    ok = (
        low("full") > -0.01
        and low("intermediate") > 0
        and low("small") > 0
        and min(speed("full"), speed("intermediate")) > 1
        and data["isolation_errors"] == 0
    )
    if data["recommend"] != ok:
        raise ValueError("Different efficiency conclusion")
    return ok


def main(result):
    tick = s.start("recount")
    data, files = s.load("result", result)
    files |= s.code("recount") | c.pins([s.d.R / "recount.py"])
    receipt, _ = s.load("verified", data["verified"])
    release, _ = s.load("answers", receipt["answers"])
    marks = list(c.consume(assess.LEDGER, data["ledger"]))
    comparisons, repeats = verify_rows(marks, release)
    assert repeats == receipt["isolation_errors"] == data["isolation_errors"]
    drift = verify_measurements(data["quality"], marks, False)
    drift.extend(verify_measurements(data["matched"], marks[: s.TIMED], True))
    drift.extend(verify_measurements(data["all_costs"], marks, True))
    assert len(drift) == 42 and max(drift) < 1.0e-12
    s.publish(
        "recount",
        tick,
        files,
        result=result,
        scores=comparisons,
        repeats=repeats,
        intervals=len(drift),
        max_error=max(drift),
        response_effect=data["response_effect"],
        recommend=decision(data),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
