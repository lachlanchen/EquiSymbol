"""Use the original development decisions, resampling code and independent scorer."""

import sys
from collections import Counter
import numpy as np
from research.paired_refusal import fit, project, grade, check
from research.answer_address import grade as old
from . import study as s
from .study import c, orig


def shared(stage, *extras):
    return s.begin(
        stage,
        s.R / "development.py",
        *(s.first.R / (k + ".py") for k in ("project", "grade", "fit", "check")),
        orig.R / "emit.py",
        orig.R / "seal.py",
        orig.R / "grade.py",
        s.first.path("result"),
        orig.calc.R / "seal.py",
        *extras,
    )


def projection(pin, base):
    assert base == s.BASE
    t, b = shared("projection")
    _, data = project.archived()
    _, prev = fit.cached()
    fixed = s.read("fit", pin)
    ready = fit.live.assets(
        s.file(fixed, "reader.json"), fixed["files"]["reader.json"]
    )[0]
    assert ready == dict(prev, cuts=fixed["cuts"])
    f = "decisions.gz"
    written = c.rows(s.W / f, project.project(data, prev["cuts"], ready["cuts"]))
    s.finish(
        "projection",
        t,
        b,
        verified=True,
        fit=pin,
        previous=base,
        files={f: written},
        **project.report,
    )


def result(pin, oldpin):
    assert oldpin == s.DEV
    t, b = shared("result", s.first.path("verification"))
    ver = s.first.read("verification", oldpin)
    previous = s.first.read("result", ver["result"])
    assert previous["fit"] == s.FIRST_FIT and ver["verified"]
    review, _ = project.archived()
    packet = s.read("projection", pin)
    assert packet["previous"] == s.BASE
    scores = []
    changes = Counter()
    for entry, obs in zip(
        s.rows(packet, "decisions.gz"), orig.rows(review, old.LEDGER), strict=True
    ):
        assert all(entry[k] == obs[k] for k in ("id", "i", "view", "group", "corpus"))
        base = obs["page"]
        if "error" in entry:
            assert base["status"] == "failed"
            answer = base
        elif entry["answer"]["response"] is None:
            right = int(obs["view"] == "pictured" and not obs["positive"])
            answer = dict(status="decline", em=right, f1=float(right))
        else:
            response = entry["answer"]["response"]
            assert (
                base["packet"] == response["output"]["packet"]
                and base["status"] == response["operation"]
            )
            answer = base
        changes[str(int(base["em"])) + str(int(answer["em"]))] += 1
        scores.append(dict(obs, paired=answer))
    assert len(scores) == 11310
    f = "outcomes.gz"
    sha = c.rows(s.W / f, scores)
    metrics, decision = grade.assess(scores)
    for k, item in metrics.items():
        assert item["page"]["hits"] == previous["scores"][k]["page"]["hits"]
        print(k, item["paired"]["hits"], item["paired"]["all_correct"], flush=True)
    print(decision, flush=True)
    s.finish(
        "result",
        t,
        b,
        verified=True,
        seed=s.SEED,
        trials=grade.TRIALS,
        projection=pin,
        fit=packet["fit"],
        earlier=oldpin,
        scores=metrics,
        decision=decision,
        previous=previous["scores"],
        changes=changes,
        files={f: sha},
    )


def verification(pin):
    t, b = shared("verification")
    receipt = s.read("result", pin)
    assert receipt["trials"] == check.TRIALS and receipt["seed"] == s.SEED
    raw = s.read("projection", receipt["projection"])
    fixed = s.read("fit", raw["fit"])
    baseline, d = project.archived()
    allrows = []
    for prev, o, projection, v in zip(
        orig.rows(d, "decisions.gz"),
        orig.rows(baseline, old.LEDGER),
        s.rows(raw, "decisions.gz"),
        s.rows(receipt, "outcomes.gz"),
        strict=True,
    ):
        assert dict(o, paired=check.redo(prev, o, projection, fixed["cuts"])) == v
        allrows.append(v)
    assert len(allrows) == 11310
    rng = np.random.default_rng(s.SEED)
    diff = []
    required = []
    for k in ("drop", "en", "zh", "typed"):
        group = [
            z
            for z in allrows
            if ("typed" if z["view"] == "typed" else z["corpus"]) == k
        ]
        val = receipt["scores"][k]
        diff.extend(check.recount(group, val, rng))
        n = val["n"]
        x = val["paired"]
        if k == "typed":
            required.append(x["hits"] >= 0.65 * n)
        else:
            required.extend(
                [
                    x["hits"] >= val["old"]["hits"] - 0.03 * n,
                    x["sensitivity"]["low"] > 0,
                ]
            )
            if k != "drop":
                required.extend(
                    [
                        x["negative"] >= n / 4,
                        x["positive"] >= 0.9 * val["page"]["positive"],
                        x["all_correct"] - val["page"]["all_correct"] >= int(k == "en"),
                    ]
                )
    assert max(diff) < 1e-12 and all(required) == receipt["decision"]["optional"]
    s.finish(
        "verification",
        t,
        b,
        verified=True,
        result=pin,
        rows=len(allrows),
        intervals=len(diff),
        drift=max(diff),
        optional=all(required),
    )


if __name__ == "__main__":
    {"projection": projection, "result": result, "verification": verification}[
        sys.argv[1]
    ](*sys.argv[2:])
