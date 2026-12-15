"""Compare two cameras at exactly one set of weights under both row assumptions.

The two released dimensions are camera and decoding rule.
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from research import audit_ilm_texture as audit
from research.ilm_biography_data import check, read, write, pack, unpack, sha

images = audit.images
grade = images.grade
recount = images.recount
emit = audit.emit
course = emit.course
VIEWS = ("original", "local")
FINAL = images.HOME / "result.json"


def answers(archive, overlay, method):
    prior = emit.original(archive, method)
    if "prior" in overlay:
        check(overlay["prior"] == course.code(archive), "cached")
        current = prior
    else:
        current = overlay["answers"]
    check(set(current) == set(prior), "prompts")
    return prior, current


def freeze_check(pin, proof):
    x = audit.verified(pin, proof)
    for s in images.TEST:
        for a in unpack(emit.path(s)):
            if "prior" in a:
                continue
            check(sha(emit.scores(a["page"])) == a["scores"], "raw scores")
            for entry in a["cells"].values():
                for h in entry["frames"]:
                    check(sha(emit.HERE / "pixels" / (h + ".png")) == h, "output")
    return x


def analyse(page, refs, boxes, lines, reply, trained, eye):
    check(page["page"] == refs["page"] and page["group"] == refs["group"], "cohort")
    people = refs["entries"]
    by_id = {a["id"]: a for a in people}
    check(list(by_id) == page["subjects"], "identity")
    table = {}
    grid = grade.regions.Grid(boxes, lines)
    cells = boxes.tolist()
    ids = lines.tolist()
    optical = {}
    for r in people:
        items = [recount.available(cells, ids, r, field) for field in ("date", "heading")]
        optical[r["id"]] = (all(p[0] for p in items), all(p[1] for p in items))
    for request in page["queries"]:
        subject = by_id[request["id"]]
        others = [r for r in people if r != subject]
        reachable, strict = optical[subject["id"]]
        for rule in ("independent", "grouped"):
            pred = reply[request["query"]][rule]
            obs = grade.verdict(pred, request, subject, others, grid)
            check(
                obs == recount.physical(pred, request["role"], subject, others, cells, ids),
                "ink and identity",
            )
            check(not obs["joint"] or reachable, "interval")
            check(not obs["strict"] or strict, "complete ink")
            key = (subject["id"], request["role"], request["view"], request["form"], rule)
            check(key not in table, "unique")
            table[key] = dict(
                **request,
                **obs,
                arm=eye + "/" + rule,
                group=page["group"],
                page=page["page"],
                new_year=subject["answer"] not in trained,
                optical=reachable,
            )
    for (s, r, w, f, d), item in table.items():
        partner = by_id[s]["donor"]
        rev = table[s, "heading" if r == "date" else "date", w, f, d]
        both = None if partner is None else item["joint"] and table[partner, r, w, f, d]["joint"]
        item.update(
            turns=item["joint"] and rev["joint"],
            two=both,
            different=(None if partner and by_id[partner]["answer"] == by_id[s]["answer"] else both),
        )
    return table, optical


def comparison(records, seed):
    groups = {g: i for i, g in enumerate(sorted({r["group"] for r in records}))}
    n = len(groups)
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(n, size=(10000, n))
    sampled = np.zeros((10000, n))
    np.add.at(sampled, (np.arange(10000)[:, None], idx), 1)
    tests = {}
    for eye in VIEWS:
        for rule in course.MODES:
            k = eye + "/" + rule
            rows = [r for r in records if r["arm"] == k]
            report, persons = grade.outcomes(rows)
            metrics = list(next(iter(persons.values()))["counts"])
            m = np.zeros((n, len(metrics), 2))
            for r in persons.values():
                m[groups[r["group"]]] += np.array([r["counts"][metric] for metric in metrics])
            # Compare with a second reducer, working directly from individual queries.
            independent = np.zeros_like(m)
            where = {k: j for j, k in enumerate(metrics)}
            for q in rows:
                for desc, ok in recount.events(q):
                    cell = independent[groups[q["group"]], where[desc]]
                    cell[1] += 1
                    if ok:
                        cell[0] += 1
            check(np.array_equal(m, independent), "denominators")
            tests[k] = (m, report, persons)
    results = {}
    rows = {}
    for k, (m, h, people) in tests.items():

        def rate(v):
            a, b = v[..., 0], v[..., 1]
            return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)

        totals = m.sum(0)
        sim = rate((sampled @ m.reshape(n, -1)).reshape(10000, -1, 2))
        results[k] = dict(h, counts={})
        for j, desc in enumerate(metrics):
            row = totals[j]
            passed = rate(row[None])[0]
            bygroup = rate(m[:, j])
            active = np.isfinite(bygroup)
            results[k]["counts"][desc] = dict(
                hits=int(row[0]),
                n=int(row[1]),
                groups=int(active.sum()),
                mean=None if not row[1] else float(passed),
                equal=None if not active.any() else float(bygroup[active].mean()),
            )
            rows[k, desc] = passed, sim[:, j]

    def difference(left, right):
        p, a = rows[left]
        q, b = rows[right]
        d = p - q
        sample = (a - b)[np.isfinite(a - b)]
        return dict(
            estimate=None if not np.isfinite(d) else float(d),
            ci=None if not len(sample) else np.quantile(sample, [0.025, 0.975]).tolist(),
            empty=10000 - len(sample),
        )

    compared = {}
    for rule in course.MODES:
        new, old = "local/" + rule, "original/" + rule
        delta = {k: difference((new, k), (old, k)) for k in metrics}
        sense = {}
        for name in ("familiar", "changed"):
            for control in ("unnamed", "blank"):
                sense[name + "/" + control] = difference(
                    (new, name + "/joint"), (new, name + "/" + control)
                )
        ok = delta["familiar/turns"]["ci"][0] > 0 and delta["familiar/absent"]["ci"][0] > -0.03
        safe = (
            sense["familiar/unnamed"]["ci"][0] > 0
            and rows[new, "familiar/absent"][0] >= 0.8
            and rows[new, "familiar/joint"][0] > 0.5
        )
        pairs = {}
        for k in ("familiar/turns", "familiar/strict", "familiar/absent", "familiar/joint"):
            group = tests[new][2]
            other = tests[old][2]
            g = [v["counts"][k][0] - other[s]["counts"][k][0] for s, v in group.items()]
            pairs[k] = dict(
                better_people=sum(x > 0 for x in g),
                worse_people=sum(x < 0 for x in g),
                neutral_people=g.count(0),
            )
        compared[rule] = dict(
            delta=delta, local_erasures=sense, by_person=pairs, better=bool(ok), operational=bool(safe)
        )
    return dict(groups=n, seed=seed, draws=10000, arms=results, contrasts=compared)


def sides(a, b):
    counts = Counter()
    check(a.keys() == b.keys(), "matched cases")
    for k, x in a.items():
        y = b[k]
        check(
            all(x[key] == y[key] for key in ("query", "page", "group", "form", "view", "role", "id")),
            "paired roles",
        )
        topic = "familiar" if x["form"] < 8 else "changed"
        if x["view"] == "absent":
            tests = ["refused"]
        elif x["view"] == "present":
            tests = ["date", "heading", "joint", "strict", "one_wrong_person"]
            if x["role"] == "date":
                tests.append("turns")
        else:
            continue
        decoding = x["arm"].split("/")[1]
        for key in tests:
            event = 2 * int(x[key]) + int(y[key])
            counts[f"{decoding}/{topic}/{key}/{event}"] += 1
    return counts


def evaluate(split, config, trained, seed):
    old = read(grade.FINAL)["splits"][split]
    f = grade.filename(split, "rectangles")
    g = grade.filename(split, "outcomes")
    check(sha(f) == old["references"] and sha(g) == old["grades"], "closed labels")
    method, chosen = config["selected"].split("/")
    prior = {
        (q["id"], q["role"], q["view"], q["form"], q["arm"].split("/")[1]): q
        for q in unpack(g)
        if q["arm"].split("/")[0] == method
    }
    records = []
    caps = {view: Counter() for view in VIEWS}
    transitions = Counter()
    for (page, claim, base, extra), ref in zip(audit.inputs(split, config), unpack(f), strict=True):
        old_outputs, local_outputs = answers(base, extra, method)
        n = page["page"]
        original = course.file(n)
        check(sha(original) == page["file"], "unchanged control view")
        with np.load(original, allow_pickle=False) as file:
            control, can = analyse(
                page, ref, file["boxes"], file["lines"], old_outputs, trained, "original"
            )
        for k, case in control.items():
            historic = prior.pop(k)
            check(case == dict(historic, arm="original/" + k[-1]), "prior grades")
        if claim["changed"]:
            _, boxes, lines = images.retrieve(split, claim, page)
            alternative, now = analyse(page, ref, boxes, lines, local_outputs, trained, "local")
        else:
            check(local_outputs == old_outputs, "unchanged control")
            alternative = {k: dict(c, arm="local/" + k[-1]) for k, c in control.items()}
            now = can
        for view, value in zip(VIEWS, (can, now), strict=True):
            caps[view].update(
                n=len(value),
                attainable=sum(z[0] for z in value.values()),
                clean=sum(z[1] for z in value.values()),
            )
        transitions.update(sides(control, alternative))
        records.extend(control.values())
        records.extend(alternative.values())
    check(not prior and len(records) == old["n"], "same denominator")
    comp = comparison(records, seed)
    for rule in course.MODES:
        new = comp["arms"]["original/" + rule]["counts"]
        check(new == old["comparison"]["counts"][method + "/" + rule], "original rates")
    file = images.ROOT / (split + ".grades.jsonl.gz")
    pack(file, records)
    check(list(unpack(file)) == records, "per-answer receipts")
    primary = comp["contrasts"][chosen]
    return dict(
        n=len(records),
        grade=sha(file),
        caps=caps,
        events=transitions,
        comparison=comp,
        passed=bool(primary["better"] and primary["operational"]),
    )


def run(pin, proof):
    start = course.optics.begin()
    check(not FINAL.exists(), "fresh result")
    guard = freeze_check(pin, proof)
    config = images.sealed(guard["config"]["pages"])
    trained = {
        r["answer"]
        for p in course.source.inputs(read(course.READY)["config"]["data"], "fit", training=True)
        for r in p["entries"]
    }
    parts = {s: evaluate(s, config, trained, 606282 + i) for i, s in enumerate(images.TEST)}
    check(guard == audit.verified(pin, proof), "input hashes")
    decision = all(s["passed"] for s in parts.values())
    report = dict(
        freeze=pin,
        proof=proof,
        selected=config["selected"],
        code=sha(Path(__file__)),
        splits=parts,
        decision=decision,
        cost=course.optics.cost(start),
    )
    write(FINAL, report)
    print(sha(FINAL), decision, report["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
