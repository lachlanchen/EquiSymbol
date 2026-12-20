"""Reopen transmitted packets before reporting earlier scores or new consistency."""

from __future__ import annotations

from collections import Counter
import sys

from research.visual_retention import report, collect
from . import projection as proj, individual as x
from .projection import c, s, E, R, r

OUT = E / "result.json"
EXPECTED = (("734", "784"), ("C", "H"), ("周三", "周五"), ("杭州", "苏州"))


def replay(scores, source, observations):
    baseline = c.read(s.E / "freeze.json", scores["freeze"])
    assert baseline["src"] == source
    anchors, models, panel, _ = collect.setup(
        source, baseline["bindings"][str(c.E / "freeze.json")]
    )
    seen = {h["id"]: h for h in c.consume(s.W / "grades.jsonl.gz", scores["rows"])}
    assert len(panel) == len(observations) == len(seen)
    for q, proof in zip(panel, observations, strict=True):
        assert (
            proof["id"] == q["id"]
            and proof["question"] == q["wording"]
            and proof["task"] == q["task"]
        )
    grades = {}
    batches = {}
    for name, h in baseline["arms"].items():
        assert (
            collect.replay(name, h, panel, anchors, models) == baseline["replay"][name]
        )
        kept = Counter()
        hits = Counter()
        for out in collect.stream(name, h):
            i = out["i"]
            kind = out["view"]
            entry = observations[i]
            assert out["id"] == entry["id"]
            if name == "predict":
                batches[i, kind] = out
            m = seen[out["id"]]["scores"][name][kind]
            assert m["stop"] == out["record"]["stop"]
            if kind == "typed":
                ok = (
                    entry["line"]["exact_prompt"]
                    and entry["line"]["coverage"] == "typed"
                )
            else:
                ok = entry["photo"]["exact_prompt"] and entry["photo"]["same_ink"]
            if ok:
                kept[entry["task"], kind] += 1
                hits[entry["task"], kind] += int(m["hit"])
        grades[name] = {
            task: {
                kind: dict(
                    observed=kept[task, kind],
                    correct=hits[task, kind],
                    enrolled=s.COUNTS[task],
                    untransferred=s.COUNTS[task] - kept[task, kind],
                )
                for kind in s.VIEWS
            }
            for task in s.LIMIT
        }
    for task in s.LIMIT:
        originals = [seen[r["id"]] for r in panel if r["task"] == task]
        assert (
            report.summarize(originals)["metrics"] == scores["cohorts"][task]["metrics"]
        )
    return grades, batches, panel


def read(obs):
    base = x.DIR / obs["name"]
    info = c.read(base / "reply.json", obs["record"])
    for file, value in info["files"].items():
        c.check(base / file, value)
    q = r.folder(base / "question")
    assert q.glyphs.fingerprint == obs["request"]
    assert info["files"]["answer.eqg"] == obs["packet"]
    assert info["files"]["decisions.eqg"] == obs["marks"]
    assert (
        info["answer"]["visible"] == obs["visible"]
        and c.digest(c.orjson.dumps(info["answer"]["feedback"])) == obs["feedback"]
    )
    assert r.opaque((base / "answer.eqg").read_bytes()).fingerprint == obs["visible"]
    assert info["stop"] == info["answer"]["stop"] == obs["stop"]
    assert info["text"] == info["answer"]["text"]
    assert r.png(q.picture()) == (base / "question.png").read_bytes()
    return q, info["answer"]


def same(grp):
    return all(
        len({r[k] for r in grp}) == 1
        for k in (
            "packet",
            "marks",
            "visible",
            "feedback",
            "decisions",
            "stop",
            "request",
            "positions",
            "lexical",
        )
    )


def compare(data, records, panels):
    by = {}
    counts = Counter()
    batch = Counter()
    fresh = Counter()
    for case, item in zip(x.roster(panels), data["individual"], strict=True):
        i = item["i"]
        assert i == case["i"]
        fields = item["outputs"]
        assert set(fields) == set(x.FIVE)
        for form, o in fields.items():
            q, ans = read(o)
            view = "picture" if form in proj.IM else "typed"
            if view == "typed":
                assert q == r.take(case["text"])
            else:
                assert r.ink.visual_hash(q.picture()) == case["visual"]
            assert (
                o["lexical"] == (view == "typed")
                and o["positions"] == case["views"][view]["n"]
            )
            if form in ("text", "image"):
                k = records[i, view]
                batch[view + "_same"] += int(
                    k["packet"] == o["packet"]
                    and k["marks"] == o["marks"]
                    and k["record"]["feedback"] == ans["feedback"]
                    and k["record"]["stop"] == ans["stop"]
                )
                batch[view + "_sample"] += 1
            fresh[form] += int(o["complete"])
        by[i] = dict(
            readback=same([fields[k] for k in ("text", "native", "eqg")]),
            vision=same([fields[k] for k in proj.IM]),
        )
        counts.update({k: int(ok) for k, ok in by[i].items()})
    return dict(sample=len(by), consistent=counts, batched=batch, stopped=fresh)


def changes(data):
    pairs = x.edits(data["bindings"][str(E / "edits.md")])
    cases = {}
    for row in data["edits"]:
        j, u = row["pair"], row["variant"]
        q, ans = read(row)
        assert q == pairs[j][u] and row["lexical"] and (j, u) not in cases
        want = EXPECTED[j][u]
        cases[j, u] = dict(
            variant=u,
            pair=j,
            record=row["record"],
            exact=ans["valid"] and ans["text"] == want,
            stop=ans["stop"],
            matches_substring=bool(ans["text"] and want in ans["text"]),
            packet=row["packet"],
        )
    assert len(cases) == 2 * len(pairs)
    row = data["insertion"]
    drawing, out = read(row["output"])
    digest, g = x.draw()
    assert digest == row["raw"] and g.digest == row["original"]
    assert pairs[-1][0].replace(row["position"], g) == drawing
    return dict(
        examples=list(cases.values()),
        whole=sum(int(a["exact"]) for a in cases.values()),
        paired=sum(
            cases[j, 0]["exact"] and cases[j, 1]["exact"] for j in range(len(pairs))
        ),
        changed=sum(
            cases[j, 0]["packet"] != cases[j, 1]["packet"] for j in range(len(pairs))
        ),
        unencoded=bool(
            row["verified"]
            and drawing.spelling() is None
            and not row["output"]["lexical"]
        ),
    )


def run(pin):
    clock = c.start()
    if OUT.exists():
        raise FileExistsError(OUT)
    data = c.read(x.OUT, pin)
    c.verify(data["bindings"])
    projected, rows = proj.closed(data["projection"])
    earlier = c.read(s.E / "result.json", data["retention"])
    c.verify(earlier["bindings"])
    scores, batches, panel = replay(earlier, projected["src"], rows)
    checks = compare(data, batches, panel)
    edits = changes(data)
    passed = bool(
        projected["approved"]
        and checks["sample"]
        == checks["consistent"]["readback"]
        == checks["consistent"]["vision"]
        == 12
        and edits["unencoded"]
    )
    bindings = {
        str(proj.OUT): data["projection"],
        str(x.OUT): pin,
        str(s.E / "result.json"): data["retention"],
        **c.pins([R / "check.py", s.C / "report.py"]),
    }
    c.verify(bindings)
    output = dict(
        bindings=bindings,
        transport=passed,
        projection=projected["total"],
        transferred=scores,
        individual=checks,
        interventions=edits,
        cost=c.cost(clock),
    )
    print(
        "checked",
        c.save(OUT, output),
        passed,
        checks,
        edits["paired"],
        output["cost"],
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
