"""Post-release reconstruction of visible procedures across quantities.

One row per held strip. The sole interface to the computation for variant j
accepts its input quantities and the other three printed calculations.
"""

from collections import Counter
import sys

from . import study as s, grade as g, procedure as p
from .study import c

OUTCOMES = (
    "missing",
    "width",
    "inconsistent",
    "structure",
    "constant",
    "unsupported",
    "ambiguous",
    "undefined",
    "success",
)
COUNTS = (
    "requests",
    "sources",
    "consistent",
    "structure",
    "varied",
    "supported",
    "success",
    "answer",
    "sound",
    "replay_correct",
    "same_final",
    "same_record",
    "joint",
    "joint_groups",
    "conserved",
)
PLAN = "512d7fdb1d27cb1cc296f587d90371ddad75ae18a95b1fcbb09b82ad06398612"
PROOF = "e7c5bc6c5ab9e619ba37c9c2b1e99849bcdd96fcd0a167ae589d330bd2562f0f"


def replay(queries, written):
    """No reference answers or grades are arguments to this function."""
    assert len(queries) == len(written) == 4
    return [
        p.predict([(queries[j], written[j]) for j in range(4) if j != i], queries[i])
        for i in range(4)
    ]


def compare(rows):
    queries = [d["input"] for d in rows]
    written = [p.observe(d["reply"]) for d in rows]
    predictions = replay(queries, written)
    out = []
    for row, held, (status, values) in zip(rows, written, predictions, strict=True):
        key = row["key"]
        answer = row["reply"]
        primary = g.math.grade(answer, "work", row["label"])
        assert primary == row["grade"]["trial"]
        assert bool(held) == bool(primary["consistent"] and primary["answered"])
        number = g.math.value(row["label"])
        same = bool(values and held and values[-1].result == held[-1].result)
        correct = bool(values and values[-1].result == number)
        full = bool(values and values == held)
        assert status in OUTCOMES and (status == "success") == bool(values)
        assert not full or same
        assert not same or correct == bool(primary["exact"])
        n = OUTCOMES.index(status)
        stats = dict(
            requests=1,
            sources=int(n >= 2),
            consistent=int(n >= 3),
            structure=int(n >= 4),
            varied=int(n >= 5),
            supported=int(n >= 6),
            success=int(bool(values)),
            answer=primary["exact"],
            sound=primary["joint"],
            replay_correct=int(correct),
            same_final=int(same),
            same_record=int(full),
            joint=int(full and correct),
            conserved=row["grade"]["source"]["same"],
        )
        data = [
            dict(
                shape=q.shape,
                operands=[str(v) for v in q.operands],
                result=str(q.result),
            )
            for q in (values or ())
        ]
        out.append(dict(key=key, status=status, counts=stats, visible=data))
    return out


def index(source, field):
    lookup = {}
    for r in source:
        if not r["key"].startswith("symbolic."):
            continue
        identity = tuple(r[k] for k in field.split())
        assert identity not in lookup
        lookup[identity] = r
    return lookup


def main(pin):
    t, b = s.begin(
        "transport",
        c.check(s.path("check"), pin),
        *g.CODE,
        s.R / "transport.py",
        s.R / "procedure.py",
        "tests/test_written_procedure.py",
        "tests/test_transport_questions.py",
        "research/formal/WrittenProcedure.lean",
        c.check(s.A / "transport.md", PLAN),
        c.check(s.A / "procedure-kernel.json", PROOF),
    )
    report = s.read("check", pin)
    doc = s.read("result", report["result"])
    prior = s.read("reopen", doc["reopen"])
    emission = s.read("emit", prior["emit"])
    observations = s.read("observe", prior["observe"])
    inputs = s.read("panel", prior["panel"])
    assert (
        report["estimates"] == 102
        and emission["panel"] == observations["panel"] == prior["panel"]
    )
    first = index(s.rows(inputs, g.panel.QUESTIONS), "key")
    labels = index(s.rows(inputs, g.panel.LABELS), "key")
    observed = index(s.rows(observations, g.observe.OBSERVED), "key")
    closed = index(s.rows(emission, g.emit.REPLIES), "key view model")
    graded = index(s.rows(doc, g.RESULTS), "key view arm")
    assert (
        len(graded) == 3200
        and len(closed) == 1600
        and len(observed) == len(labels) == len(first) == 400
    )
    current = doc["report"]["symbolic"]
    all_rows = []
    results = {}
    for mode in ("frozen", "trained"):
        arm = mode + "_work"
        results[arm] = {}
        for view, field in [("typed", "typed_print"), ("picture", "observed")]:
            totals = Counter(dict.fromkeys(COUNTS, 0))
            statuses = Counter(dict.fromkeys(OUTCOMES, 0))
            for i in range(100):
                rows = []
                for j in range(4):
                    identity = f"symbolic.{i}.{j}"
                    query = first[identity,]
                    obs = observed[identity,]
                    label = labels[identity,]["answer"]
                    read = obs[field]
                    claim = graded[identity, view, arm]
                    response = closed[identity, view, mode]
                    answer = response["answers"].get("work")
                    assert (answer and answer["output"]) == claim["answer"]
                    assert claim["source"] == g.math.visible(query["text"], read, label)
                    assert claim["target"] == str(g.math.value(label))
                    assert claim["group"] == i and claim["instance"] == j
                    proposal = (
                        None if response["status"] != "ready" else g.math.printed(read)
                    )
                    rows.append(
                        dict(
                            key=identity,
                            input=proposal,
                            label=label,
                            grade=claim,
                            reply=answer,
                        )
                    )
                generated = compare(rows)
                totals["joint_groups"] += int(
                    all(d["counts"]["joint"] for d in generated)
                )
                for item in generated:
                    totals.update(item["counts"])
                    statuses[item["status"]] += 1
                    all_rows.append(dict(arm=arm, view=view, **item))
            old = current["arms"][arm]["views"][view]
            assert sum(statuses.values()) == totals["requests"] == 400
            assert (
                totals["answer"] == old["counts"]["exact"]
                and totals["sound"] == old["counts"]["joint"]
            )
            assert totals["conserved"] == old["source"]["same"]
            assert (
                totals["joint"] <= totals["sound"]
                and totals["joint_groups"]
                <= current["arms"][arm]["families"][view]["complete"]
            )
            assert totals["supported"] == sum(
                statuses[k] for k in ("success", "ambiguous", "undefined")
            )
            results[arm][view] = dict(totals=totals, reason=statuses)
    assert len(all_rows) == 1600
    name = "calculation-replay.gz"
    files = {name: c.rows(s.W / name, all_rows)}
    assert (s.W / name).stat().st_size < 128 << 20
    cost = c.cost(t)
    assert int(cost["memory.max"]) <= 4 << 30 and cost["wall_s"] < 1800
    s.finish(
        "transport",
        t,
        b,
        files=files,
        check=pin,
        result=report["result"],
        proof=PROOF,
        rows=len(all_rows),
        results=results,
        groups=100,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
