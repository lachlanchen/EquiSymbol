"""Definitions, primary and component contrasts on intact, closed replies."""

from collections import Counter, defaultdict
import sys
import numpy as np

from equisymbol.visual_dialogue.answer_extent import position_error
from research.visual_dialogue import common as c
from research.printed_language import grade as pilot
from research.twin_print import draw, pairs
from . import study as s, project, seal

MODES = ("original", "initial") + s.MODES
AGAINST = ("initial", "alone", "exchanged", "original")
COMPARISONS = (
    ("complete", "initial"),
    ("visible", "complete"),
    ("alone", "complete"),
    ("own", "visible"),
    ("own", "complete"),
) + tuple(("own", k) for k in AGAINST)
LEDGER = s.W / "grades.jsonl.gz"
SHORT = ("prefix", "suffix", "interior")
STAT = draw.LAYOUTS + ("both", "article")


def answers(meta):
    rec = s.base.read("pairs", meta["course"])

    def read(file):
        return c.consume(file, rec["files"][file.name])

    for i, (p, q) in enumerate(
        zip(read(pairs.RESERVED), read(pairs.ANSWERS), strict=True)
    ):
        assert p["ordinal"] == i and q["id"] == p["id"]
        assert len(q["answers"]) == 2
        for k, (a, b) in enumerate(zip(q["answers"], p["examples"], strict=True)):
            assert a["source"] == b["source"] and p["passage"].count(a["answer"]) == 1
            assert p["passage"].startswith(a["answer"], a["offset"])
            yield (p["id"], i, k), pilot.normalized(a["answer"])


def original(meta):
    _, old = project.flow.restore(meta["earlier"])
    return [
        dict(r, id=r["case"], mode="original", shown=r["source"])
        for r in old
        if r["arm"] == "original" and r["version"] == "flow"
    ]


def distance(read, target):
    """Minimum number of visible normalized characters that must be reopened."""
    same = 0
    for a, b in zip(read, target):
        if a != b:
            break
        same += 1
    return len(read) - same


def rows(meta, records):
    pool = dict(answers(meta))
    assert len(pool) == 192
    for r in records + original(meta):
        if r["panel"] != "reserved":
            continue
        gold = pool[r["id"], r["article"], r["question"]]
        reply = pilot.normalized(r["answer"] or "")
        phase = position_error(reply, gold)
        stopped = r["stop"] in c.STOP
        ready = r["clear"] and stopped and r["size"] <= 128
        yield dict(
            article=r["article"],
            layout=r["layout"],
            q=r["question"],
            mode=r["mode"],
            phase=phase,
            rewind=distance(reply, gold) if r["clear"] else 0,
            exact=ready and phase == "right",
            stop=stopped,
            clear=r["clear"],
            size=len(reply),
            steps=r["steps"],
            packet=r["packet"],
            page=r["shown"],
        )


def ordered(flags):
    assert len(flags) == 384 * len(MODES)
    by = {}
    for mode in MODES:
        group = sorted(
            (f for f in flags if f["mode"] == mode),
            key=lambda r: (r["article"], r["q"], r["layout"]),
        )
        assert len(group) == 384
        for i, r in enumerate(group):
            assert (r["article"], r["q"], r["layout"]) == (
                i // 4,
                (i // 2) % 2,
                draw.LAYOUTS[i % 2],
            )
            assert mode == "original" or r["page"] == by["original"][i]["page"]
        by[mode] = group
    return by


def table(group):
    yes = np.array([r["exact"] for r in group], np.int16).reshape(96, 2, 2)
    return {
        draw.LAYOUTS[0]: yes[:, :, 0],
        draw.LAYOUTS[1]: yes[:, :, 1],
        "both": yes.all(2).astype(np.int16),
        "article": yes.all((1, 2)).astype(np.int16)[:, None],
    }


def compare(a, b, draws):
    u = (a - b).astype(np.int16)
    lo, h = np.quantile(u.mean(1)[draws].mean(1), [0.025, 0.975])
    return dict(
        n=int(u.size),
        gain=int((u > 0).sum()),
        loss=int((u < 0).sum()),
        delta=float(u.mean()),
        ci=[float(lo), float(h)],
    )


def analyze(flags):
    seq = ordered(flags)
    matrices = {k: table(z) for k, z in seq.items()}
    tally = {k: {j: int(v.sum()) for j, v in m.items()} for k, m in matrices.items()}
    order = np.random.default_rng(s.SEED).integers(96, size=(10000, 96))
    effects = {
        a + "-" + b: {j: compare(matrices[a][j], matrices[b][j], order) for j in STAT}
        for a, b in COMPARISONS
    }
    pieces = {}
    transitions = {}
    for name, runs in seq.items():
        pieces[name] = {}
        for f in draw.LAYOUTS:
            group = [r for r in runs if r["layout"] == f]
            pieces[name][f] = dict(
                stopped=sum(r["stop"] for r in group),
                clear=sum(r["clear"] for r in group),
                glyphs=sum(r["size"] for r in group),
                steps=sum(r["steps"] for r in group),
                phases=Counter(r["phase"] for r in group),
            )
        pairs0 = list(zip(seq["initial"], runs, strict=True))
        transitions[name] = dict(
            fixed=Counter(
                a["phase"] for a, b in pairs0 if not a["exact"] and b["exact"]
            ),
            failed=Counter(
                b["phase"] for a, b in pairs0 if a["exact"] and not b["exact"]
            ),
            changed=sum(a["packet"] != b["packet"] for a, b in pairs0),
            short=sum(b["phase"] in SHORT for _, b in pairs0),
        )
    tests = {k: effects["own-" + k]["article"]["ci"][0] > 0 for k in AGAINST}
    minimum = np.array([v["rewind"] for v in seq["initial"]]).reshape(96, 4)
    revised = matrices["own"]["article"].reshape(-1)
    ceilings = {
        str(k): dict(
            question_prints=int((minimum <= k).sum()),
            articles=int((minimum.max(1) <= k).sum()),
            successes_beyond=int((revised * (minimum.max(1) > k)).sum()),
        )
        for k in (0, 1, 2, 4, 8, 16, 32, 64)
    }
    return dict(
        rewind=ceilings,
        tally=tally,
        effects=effects,
        phase=pieces,
        revisions=transitions,
        criteria=tests,
        article_passed=all(tests.values()),
        seed=s.SEED,
        draws=10000,
    )


def small(meta, records):
    _, raw, votes, pool = pilot.load(meta["history"])
    frozen = pilot.evaluate(
        [x for x in raw if x["arm"] == "plane" and "__book_" in x["case"]], votes, pool
    )
    assert len(frozen) == 24
    stats = {}
    for name in MODES[1:]:
        group = defaultdict(list)
        calls = pilot.evaluate(
            [
                dict(r, case=r["id"], arm=name)
                for r in records
                if r["mode"] == name and r["panel"] == "pilot"
            ],
            None,
            pool,
        )
        assert len(calls) == 192
        for r in calls + frozen:
            group[
                ("book" if r["task"] == "book" else r["layout"]) + "/" + r["view"]
            ].append(r)
        scores = {k: pilot.summary(v) for k, v in group.items()}
        stats[name] = dict(scores=scores, decision=pilot.decision(scores))
    return stats


def main(pin):
    tick = s.begin("result")
    meta, records = seal.read(pin)
    flags = list(rows(meta, records))
    test = analyze(flags)
    base = small(meta, records)
    qualified = base["own"]["decision"]["passed"] and test["article_passed"]
    trace = c.rows(LEDGER, flags)
    b = meta["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        s.A / "proof.json",
        "research/formal/AnswerExtent.lean",
        "research/printed_language/grade.py",
    )
    print("complete", test["tally"], qualified, flush=True)
    s.publish(
        "result",
        tick,
        b,
        sealed=pin,
        ledger=trace,
        eligible=qualified,
        measures=test,
        pilot=base,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
