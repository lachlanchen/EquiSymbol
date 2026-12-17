"""Fix one threshold per reader using only eligible training-side questions."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import sys
from time import perf_counter
import numpy as np
import torch

from equisymbol import evidence
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from . import calibrate, fit, course, project
from .sources import PUBLIC, PRIVATE


OUT = PUBLIC / "calibration.json"
DETAIL = PRIVATE / "scores.gz"


def check(projection, positive, trained):
    fitted = [fit.verify(pin, arm) for pin, arm in zip((positive, trained), course.ARMS, strict=True)]
    setup = fit.setup(fit.RULE, fit.ORIGINAL, projection)
    assert all(r["job"]["bindings"] == setup for r in fitted)
    a, b = [r["job"] for r in fitted]
    assert a["measure"] == b["measure"] and a["schedule"] == b["schedule"]
    assert len(set(r["weights"] for r in fitted) | {setup["weights"]}) == 3
    return dict(
        code=sha(__file__),
        setup=setup,
        pins=dict(zip(fit.SYSTEMS, (fit.ORIGINAL, positive, trained), strict=True)),
    )


def filtered(records):
    keep = {}
    tally = Counter()
    for i, row in enumerate(records):
        fields = row["overlap"]
        assert len(fields) == 6 and all(isinstance(v, bool) for v in fields.values())
        if any(fields.values()):
            continue
        keep[i] = row
        tally[(row["language"], row["absent"])] += 1
    if tally != {("en", False): 165, ("en", True): 217, ("zh", False): 123, ("zh", True): 153}:
        raise ValueError("Unexpected calibration coverage")
    return keep


def candidate(rows, arm):
    kind = "evidence" if arm == "evidence" else "concentration"
    chosen = calibrate.select(
        [(r["language"], r["scores"][kind], r["absent"], r["exact"]) for r in rows]
    )
    policy = evidence.Policy(kind, chosen["threshold"])
    return dict(
        kind=kind, accepted=sum(policy.accept(evidence.Scores(**r["scores"])) for r in rows), **chosen
    )


def policies(arm, receipt):
    rule = receipt["models"][arm]
    options = dict(
        unconditional=evidence.Policy("always", None),
        calibrated=evidence.Policy(rule["kind"], rule["threshold"]),
    )
    if arm == "evidence":
        options["theoretical"] = evidence.Policy("evidence", 0.0)
    return options


def measure(model, records, course_data, bank):
    answers = {}
    for i, batch in enumerate(course_data.plans[0]):
        rows = [r for r in batch.rows if r in records]
        if not rows:
            continue
        # Calibration questions are evaluated separately from excluded records.
        page, gold, _ = course_data[i]
        idx = [j for j, r in enumerate(batch.rows) if r in records]
        page = type(page)(page.source[idx], page.layout[idx], None, page.sizes[idx])
        with torch.autocast(bank.device.type, dtype=torch.bfloat16, enabled=bank.is_cuda):
            scores = model(page, bank).float()
        summary = evidence.summarize(scores, page.sizes).tolist()
        for j, r, x in zip(idx, rows, summary, strict=True):
            item = records[r]
            m, p = len(item["question"]), len(item["passage"])
            v = evidence.validate(x, m, m + p)
            assert r not in answers
            gold_sites = project.sites(item)
            assert gold[j, : len(gold_sites)].tolist() == gold_sites
            assert (gold[j, len(gold_sites) :] == -1).all()
            answers[r] = dict(
                id=item["id"],
                language=item["language"],
                absent=item["absent"],
                exact=[v.start, v.stop] in item["sites"],
                scores=asdict(v),
            )
    assert set(answers) == set(records)
    return [answers[r] for r in records]


def verify(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Require the terminal calibration receipt")
    record = read(OUT)
    b = record["bindings"]
    if b != check(b["setup"]["projection"], b["pins"]["positive"], b["pins"]["evidence"]):
        raise ValueError("Threshold inputs changed")
    by_arm = list(load_rows(DETAIL, record["detail"]))
    assert len(by_arm) == len(fit.SYSTEMS)
    for arm, entry in zip(fit.SYSTEMS, by_arm, strict=True):
        assert arm == entry["arm"] and candidate(entry["rows"], arm) == record["models"][arm]
    return record


@torch.no_grad()
def main(*pins):
    start = perf_counter()
    fit.parent.bounds(20, True)
    if OUT.exists() or DETAIL.exists():
        raise FileExistsError("Keep the fixed calibration")
    b = check(*pins)
    population = project.printset.eligibility(b["setup"]["population"])
    keep = filtered(project.rows("calibration", population))
    results = []
    with fit.parent.job(0.74) as owner:
        assert owner.world == 1
        begin = fit.parent.energy(owner.gpus)
        d = course.Course("calibration", owner.device)
        bank = torch.from_numpy(np.load(project.BASE / "bank.npy", allow_pickle=False)).to(owner.device)
        for arm in fit.SYSTEMS:
            model = fit.read_model(arm, b["pins"][arm], owner.device).layer
            assert not model.training and not any(p.requires_grad for p in model.parameters())
            values = measure(model, keep, d, bank)
            results.append(dict(arm=arm, rows=values))
            print("scored", arm, len(values), flush=True)
            del model
        after = fit.parent.energy(owner.gpus)
        models = {r["arm"]: candidate(r["rows"], r["arm"]) for r in results}
        assert check(*pins) == b
        digest = save_rows(DETAIL, results)
        assert list(load_rows(DETAIL, digest)) == results
        cost = fit.parent.guard(start)
        assert cost["wall_seconds"] < 3600
        write(OUT, dict(bindings=b, models=models, detail=digest, cost=cost, before=begin, after=after))
        assert verify(sha(OUT))["models"] == models
        print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
