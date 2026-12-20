"""Check the complete switched policy on ordinary typed and pictured questions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from collections import Counter
import sys
import numpy as np
from research.visual_dialogue import common as c, device, responses as r
from research.visual_retention import selection as s, collect as old, report as prior
from equisymbol.visual_dialogue import network, surface
from . import collect, grade, inputs as b, roster as q

DEST = q.E / "ordinary.json"
HOME = q.W / "ordinary"
FILES = old.FILES + ("state.f32",)


def setup(result, first, general):
    record = c.read(q.E / "result.json", result)
    c.verify(record["bindings"])
    single = c.read(q.E / "single.json", first)
    c.verify(single["bindings"])
    assert single["freeze"] == record["bindings"][str(q.E / "visual-freeze.json")]
    release = c.read(q.E / "fit.json", record["fit"])
    checked = collect.checked_fit(record["fit"], release["planes"])
    reference = c.read(s.E / "result.json", general)
    c.verify(reference["bindings"])
    closed = c.read(s.E / "freeze.json", reference["freeze"])
    assert closed["bindings"][str(c.E / "freeze.json")] == b.EARLIER
    pins, models, panel, archive = old.setup(closed["src"], b.EARLIER)
    pins.update(
        {
            str(q.E / "result.json"): result,
            str(q.E / "single.json"): first,
            str(s.E / "result.json"): general,
            **c.pins([q.R / "retention.py", s.C / "report.py"]),
        }
    )
    c.verify(pins)
    return pins, models, panel, archive, checked, reference, closed, record


def run(*args):
    start = c.start()
    if HOME.exists() or DEST.exists():
        raise FileExistsError(DEST)
    pins, models, panel, archive, trained, reference, closed, record = setup(*args)
    gpu = {}
    rows = []
    seen = set()
    times = []
    with TemporaryDirectory(dir=q.W) as tmp:
        out = Path(tmp) / "replies"
        out.mkdir()
        with device.open_reader(gpu) as trunk, ZipFile(archive) as z, ZipFile(
            out / FILES[2], "w"
        ) as responses, (out / FILES[3]).open("xb") as f:
            proc = device.pp.processor()
            policy = collect.session(trunk, models, "adaptive", trained)
            surface.partner()
            first = device.tick()
            for j, (v, g) in enumerate(old.batches(panel)):
                t = g[0]["task"]
                begin = device.tick()
                queries = [old.get(proc, z, x, v) for x in g]
                ready = device.tick()
                answers = network.generate(trunk, queries, policy, limit=s.LIMIT[t])
                end = device.tick()
                f.write(
                    policy.state.float()
                    .cpu()
                    .numpy()
                    .astype("<f4", copy=False)
                    .tobytes()
                )
                for x, y, p in zip(
                    g, answers, policy.values.cpu().tolist(), strict=True
                ):
                    rows.append(
                        dict(
                            **old.key(x, v, j),
                            score=p,
                            active=p > collect.benefit.COST,
                            **r.archive(responses, seen, y),
                        )
                    )
                times.append(
                    dict(
                        task=t,
                        view=v,
                        batch=j,
                        n=len(g),
                        prefix=sum(len(u.ids) for u in queries),
                        padded=len(g) * max(len(u.ids) for u in queries),
                        decisions=sum(len(y.feedback) for y in answers),
                        glyphs=sum(len(y.displayed.ink) for y in answers),
                        prepare_s=ready - begin,
                        generate_s=end - ready,
                        store_s=device.tick() - end,
                    )
                )
                if not j % 12:
                    print(t, v, j, len(rows), round(end - first, 2), flush=True)
        assert gpu["base"] == models["predict"]["gpu"]["base"]
        c.rows(out / FILES[0], rows)
        c.rows(out / FILES[1], times)
        c.verify(pins)
        obj = dict(
            bindings=pins,
            summary=old.summary(times),
            n=len(rows),
            packets=len(seen),
            batches=len(times),
            files={k: c.sha(out / k) for k in FILES},
            gpu=gpu,
            cost=c.cost(start),
        )
        out.rename(HOME)
    print("ordinary", c.save(DEST, obj), obj["cost"])


def evaluate(result, first, general, latest):
    start = c.start()
    pins, models, panel, _, trained, reference, closed, record = setup(
        result, first, general
    )
    proof = c.read(DEST, latest)
    assert proof["bindings"] == pins and set(proof["files"]) == set(FILES)
    assert proof["gpu"]["base"] == models["predict"]["gpu"]["base"]
    for f, h in proof["files"].items():
        c.check(HOME / f, h)
    pins[str(DEST)] = latest
    rows = list(c.consume(HOME / FILES[0], proof["files"][FILES[0]]))
    times = list(c.consume(HOME / FILES[1], proof["files"][FILES[1]]))
    assert old.summary(times) == proof["summary"]
    states = np.fromfile(HOME / FILES[3], dtype="<f4").reshape(len(rows), -1)
    scores = collect.plan_flags(states, np.fromfile(b.WEIGHT, dtype="<f8"))
    originals = [list(old.stream(a, closed["arms"][a])) for a in b.CAL]
    group = [old.key(x, v, j) for j, (v, g) in enumerate(old.batches(panel)) for x in g]
    assert (
        c.digest(c.orjson.dumps(group, option=c.orjson.OPT_SORT_KEYS))
        == closed["replay"]["predict"]["order"]
    )
    answers = {}
    agreement = []
    seen = set()
    stops = Counter()
    drift = 0.0
    with ZipFile(HOME / FILES[2]) as z:
        for row, key, score, u, p in zip(rows, group, scores, *originals, strict=True):
            assert (
                key
                == {k: row[k] for k in key}
                == {k: u[k] for k in key}
                == {k: p[k] for k in key}
            )
            drift = max(drift, abs(score - row["score"]))
            assert drift < 1e-11 and (score > collect.benefit.COST) == row[
                "active"
            ] == (row["score"] > collect.benefit.COST)
            stops[r.replay(z, row, seen).stop] += 1
            answers[row["id"], row["view"]] = row["record"]
            agreement.append(
                dict(
                    id=row["id"],
                    view=row["view"],
                    task=row["task"],
                    active=row["active"],
                    agreement=grade.agreement(row, u, p),
                )
            )
        assert len(seen) == len(z.namelist()) == proof["packets"]
    assert len(answers) == len(rows) == proof["n"] == sum(x["n"] for x in times)
    frozen, arms = prior.open_all(reference["freeze"])
    assert frozen == panel and set(answers) == set(arms["untouched"])
    refs, official, files = prior.gold(panel)
    mapped = dict(untouched=arms["untouched"], answers=arms["predict"], predict=answers)
    grades = []
    for x in panel:
        i = x["id"]
        scores = {
            a: {
                v: prior.rate(x["task"], mapped[a].get((i, v)), refs[i], official)
                for v in s.VIEWS
            }
            for a in c.ARMS
        }
        grades.append(
            dict(
                id=i,
                task=x["task"],
                overlap=x["overlap"],
                previous=x["previous"],
                scores=scores,
            )
        )
    detail = grade.names(prior.report(grades))
    for name, measure in detail["cohorts"].items():
        for arm in b.CAL:
            assert measure["metrics"][arm] == reference["cohorts"][name]["metrics"][arm]
    result = c.rows(
        q.W / "ordinary-scores.jsonl.gz",
        (dict(x, scores=grade.names(x["scores"])) for x in grades),
    )
    matches = c.rows(q.W / "ordinary-matches.jsonl.gz", agreement)
    accepted = record["decision"]["repair"] and detail["retained"]["adaptive"]
    pins.update(files)
    c.verify(pins)
    obj = dict(
        bindings=pins,
        grade=result,
        matches=matches,
        transfer=grade.transfers(agreement),
        selected={
            t: {
                v: grade.transfers(
                    [x for x in agreement if x["task"] == t and x["view"] == v]
                )
                for v in s.VIEWS
            }
            for t in s.LIMIT
        },
        **detail,
        seed=prior.SEED,
        ordinary=latest,
        repair=record["decision"]["repair"],
        max_error=float(drift),
        pass_all=accepted,
        cost=c.cost(start),
    )
    print("retention", c.save(q.E / "retention.json", obj), accepted, obj["cost"])


if __name__ == "__main__":
    {"run": run, "evaluate": evaluate}[sys.argv[1]](*sys.argv[2:])
