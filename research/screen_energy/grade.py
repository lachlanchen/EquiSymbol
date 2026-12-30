"""First protected label join. Article resampling includes all pictures and turns together."""

from collections import Counter
from statistics import median
import sys
import numpy as np
from research.stream_camera import grade as old, origin
from . import study as s, emit, render, seal, select
from .study import c

REPEATS = 10000
TABLE = "scores.jsonl.gz"
FIELDS = (
    "exact",
    "f1",
    "answered",
    "physical",
    "both_questions",
    "both_screens",
    "present",
    "paired",
    "seconds",
)
LENS = ("wiki", "reddit")


def cases(pin):
    gate = s.read("closure", pin)
    assert gate["verified"] and set(gate["emissions"]) == set(s.ARMS)
    screen = s.read("render", gate["render"])
    source = s.read("source", screen["source"])
    papers = list(s.rows(source, select.SOURCES))
    shape = {(v["index"], v["view"]): v for v in s.rows(screen, render.GEOMETRY)}
    assert len(shape) == len(papers) * 2
    runs = {arm: s.read(arm, gate["emissions"][arm]) for arm in s.ARMS}
    for arm, run in runs.items():
        checked = s.read("seal-" + arm, gate["seals"][arm])
        assert checked["verified"] and checked["emission"] == gate["emissions"][arm]
        assert run["render"] == gate["render"]
        for file in run["files"]:
            s.file(run, file)
    return papers, shape, runs


def index(records):
    out = {}
    for r in records:
        if r["part"] == "warm":
            continue
        v = r["ref"]
        key = (v["position"], v["slot"], v["view"], r["part"])
        assert key not in out
        out[key] = r
    return out


def scores(pin):
    papers, shape, runs = cases(pin)
    raw = {k: origin.original(k) for k in LENS}
    evals = {arm: index(seal.records(v)) for arm, v in runs.items()}
    census = {k: Counter() for k in LENS}
    grades = []
    for i, row in enumerate(papers):
        source = row["corpus"]
        group = census[source]
        group["cases"] += 1
        p = raw[source][row["document"]]["paragraphs"][row["paragraph"]]
        assert (
            c.digest(old.select.preserve(p["context"])) == row["id"]
            and i == row["ordinal"]
        )
        y = []
        for j, r in enumerate(p["qas"][:2]):
            assert (
                c.digest(r["id"]) == row["identifiers"][j]
                and old.select.preserve(r["question"]) == row["questions"][j]
            )
            refs = old.targets(row["passage"], r["answers"])
            group["references"] += len(refs)
            group["unlocated"] += sum(not b for _, b in refs)
            group["unreferenced"] += int(not refs)
            y.append(refs)
        for part in emit.TIMED:
            for j in (0, 1) if part == "intact" else (0,):
                for layout in render.VIEWS if part == "intact" else ("phone",):
                    pic = shape[i, layout]
                    assert pic["id"] == row["id"]
                    entry = dict(
                        position=i,
                        cluster=row["cluster"],
                        id=row["id"],
                        slot=j,
                        view=layout,
                        part=part,
                        corpus=source,
                    )
                    arms = {}
                    for arm, table in evals.items():
                        a = table.pop((i, j, layout, part))
                        r = a["ref"]
                        assert r["id"] == row["id"] and r["source"] == (
                            i if part == "intact" else row["partner"]
                        )
                        z = a["reply"]
                        closed = z["stop"] in ("complete", "eos")
                        text = z["text"] if closed else None
                        act = a["trace"]
                        corrected = (
                            arm == "lines"
                            and closed
                            and act["word"] is None
                            and part == "intact"
                        )
                        covered = (
                            old.positions(row["passage"], pic["items"][0], act["boxes"])
                            if corrected
                            else set()
                        )
                        exact = physical = False
                        f1 = 0.0
                        for ref, loc in y[j]:
                            same, w = old.score(text, ref)
                            exact |= same
                            if (
                                corrected
                                and same
                                and loc
                                and len(loc & covered) * 5
                                >= max(len(loc), len(covered)) * 4
                            ):
                                physical = True
                            f1 = max(w, f1)
                        present = bool(
                            text
                            and text.strip()
                            and text in papers[r["source"]]["passage"]
                        )
                        arms[arm] = dict(
                            exact=int(exact),
                            f1=f1,
                            answered=int(closed and bool(text and text.strip())),
                            physical=int(physical),
                            present=int(present),
                            ns=a["ns"],
                            stop=z["stop"],
                            decisions=len(z.get("ids", [])),
                            marks=len(z["text"] or ""),
                        )
                    grades.append(dict(**entry, arms=arms))
    assert all(not v for v in evals.values())
    return grades, census, runs


def matrix(rows):
    z = {}
    members = {}
    for e in rows:
        i = e["position"]
        members[i] = (e["corpus"], e["cluster"])
        z[i, e["part"], e["slot"], e["view"]] = e["arms"]
    assert len(rows) == len(z) == len(members) * 5
    x = []
    for i in range(len(members)):
        block = []
        for name in s.ARMS:
            values = [z[i, "intact", j, v][name] for j in (0, 1) for v in render.VIEWS]
            whole = {
                k: sum(e[k] for e in values) / 4
                for k in ("exact", "f1", "answered", "physical", "present")
            }
            y = [r["exact"] for r in values]
            whole["both_questions"] = (y[0] * y[2] + y[1] * y[3]) / 2
            whole["both_screens"] = (y[0] * y[1] + y[2] * y[3]) / 2
            whole["paired"] = (
                z[i, "intact", 0, "phone"][name]["f1"]
                - z[i, "other", 0, "phone"][name]["f1"]
            )
            whole["seconds"] = sum(e["ns"] for e in values) * 0.25e-9
            block.append([whole[k] for k in FIELDS])
        x.append(block)
    return np.array(x), [members[i] for i in range(len(members))]


def statistic(x, clusters):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draws = {}
    for group in LENS:
        names = sorted({label for cohort, label in clusters if cohort == group})
        addr = np.array([int(g == group) for g, name in clusters], dtype=float)
        vec = np.array(
            [
                [float((g, name) == (group, id_)) for g, name in clusters]
                for id_ in names
            ]
        )
        sample = rng.integers(len(names), size=(REPEATS, len(names)))
        freq = np.zeros_like(sample)
        np.add.at(freq, (np.arange(REPEATS)[:, None], sample), 1)
        weights = np.concatenate([addr[None, :], freq @ vec])
        assert len(names) >= 2 and np.all(weights.sum(1) > 0)
        normalized = weights / weights.sum(1, keepdims=True)
        draws[group] = np.einsum("mn,nak->mak", normalized, x, optimize=True)
    n0 = sum(g == LENS[0] for g, name in clusters) / len(clusters)
    pooled = (draws[LENS[0]] + draws[LENS[1]]) * 0.5
    pooled[:, :, -1] = draws[LENS[0]][:, :, -1] * n0 + draws[LENS[1]][:, :, -1] * (
        1 - n0
    )
    draws["all"] = pooled

    def interval(y):
        lo, hi = np.quantile(y[1:], [0.025, 0.975], method="linear")
        return dict(value=float(y[0]), lo=float(lo), hi=float(hi))

    out = {}
    for group, arr in draws.items():

        def features(a, native):
            return {
                f: interval(a[:, k])
                for k, f in enumerate(FIELDS)
                if f != "physical" or native
            }

        out[group] = dict(
            measured={k: features(arr[:, j], j == 0) for j, k in enumerate(s.ARMS)},
            difference={
                k: features(arr[:, 0] - arr[:, j], False)
                | dict(ratio=interval(arr[:, j, -1] / arr[:, 0, -1]))
                for j, k in enumerate(s.ARMS)
                if j
            },
        )
    return out


def report(grades, models):
    out = {}
    for name, run in models.items():
        item = {}
        for part in emit.TIMED:
            for screen in (*render.VIEWS, "all"):
                selected = [
                    e["arms"][name]
                    for e in grades
                    if e["part"] == part and (screen == "all" or e["view"] == screen)
                ]
                if not selected:
                    continue
                n = len(selected)
                wall = [e["ns"] * 1e-9 for e in selected]
                d = {
                    k: sum(row[k] for row in selected)
                    for k in ("exact", "answered", "present", "marks", "decisions")
                }
                if name == "lines":
                    d["physical"] = sum(row["physical"] for row in selected)
                d.update(
                    n=n,
                    seconds=sum(wall),
                    median=median(wall),
                    p95=float(np.quantile(wall, 0.95)),
                    f1=sum(row["f1"] for row in selected) / n,
                    stops=Counter(row["stop"] for row in selected),
                )
                if screen == "all":
                    stamp = run["sessions"][part]
                    assert abs(stamp["seconds"] - d["seconds"]) < 1e-7
                    energy = stamp["board"]["joules"]
                    assert energy > 0
                    d.update(
                        joules=energy,
                        exact_per_second=d["exact"] / d["seconds"],
                        exact_per_joule=d["exact"] / energy,
                        acquisition=stamp["wall"],
                    )
                item[part + "_" + screen] = d
        item.update(
            peak_bytes=run["board"]["allocated"],
            parameters=run["model"]["parameters"],
            setup_seconds=run["setup_seconds"],
        )
        out[name] = item
    return out


def compare(estimates, census, totals):
    a = estimates["all"]["measured"]["lines"]
    b = totals["lines"]["intact_all"]
    gate = (
        a["paired"]["lo"] > 0
        and b["answered"] >= 0.95 * b["n"]
        and all(row["cases"] >= 64 for row in census.values())
    )
    claims = {}
    for k in s.GEN:
        t = estimates["all"]["difference"][k]
        quality = bool(gate and t["f1"]["lo"] > -0.03)
        z = totals[k]["intact_all"]
        claims[k] = dict(
            quality=quality,
            better=bool(gate and t["f1"]["lo"] > 0),
            advantage=quality and t["ratio"]["lo"] > 1,
            ratio_board=z["joules"] / b["joules"],
            ratio_parameters=totals[k]["parameters"] / totals["lines"]["parameters"],
        )
    return claims


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.OLD / "grade.py",
        s.OLD / "origin.py",
        c.check(s.path("closure"), pin),
    )
    grades, census, models = scores(pin)
    totals = report(grades, models)
    est = statistic(*matrix(grades))
    claims = compare(est, census, totals)
    files = {TABLE: c.rows(s.W / TABLE, grades)}
    s.finish(
        "result",
        t,
        b,
        closure=pin,
        totals=totals,
        census=census,
        repeats=REPEATS,
        seed=s.SEED,
        measurements=est,
        decision=claims,
        files=files,
    )
    print(claims, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
