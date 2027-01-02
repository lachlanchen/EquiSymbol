"""Paired changes in accuracy and quote availability. No rescoring selection."""

from collections import Counter, defaultdict
import sys

from research.answer_runs import emit, grade, audit, course
from . import study as s, reopen, responses, capacity
from .study import previous as p, c

DETAIL = "outcomes.jsonl.gz"


def compare(log, previous, known, source):
    find = audit.answers()
    archive = p.read("score", previous["score"])
    outputs = p.read("outputs", log["outputs"])
    assert archive["outputs"] == log["outputs"] == previous["outputs"]
    origin = course.tapes()
    wide = responses.a.expand(origin)
    assert responses.a.manifest(origin, wide) == log["alphabet"]
    original = p.rows(archive, grade.DETAIL)
    old = p.rows(outputs, emit.BOOK)
    stream = responses.inputs(source, origin, wide)
    rows = []
    counts = defaultdict(Counter)
    independence = defaultdict(list)
    for i, (case, v, q, (x, y, extended)) in enumerate(
        zip(old, s.rows(log, responses.RECORDS), original, stream, strict=True)
    ):
        assert i == case["index"] == q["index"] == v["index"]
        obj = case["case"]
        assert obj == x[0]["case"] == y[0]["case"] and v["changed"] == extended
        panel = q["panel"]
        probe = counts[panel]
        probe.update(capacity.counts(x[1].page, y[1].page))
        yes, gold = find(obj)
        assert yes == q["positive"] and panel == grade.panel_id(obj)
        new = v["reply"]
        older = case["arms"]["trained_page"]
        lang = obj["lang"]
        label = "en" if lang == "en" else "zh"
        trial = grade.grade_line(new, gold, yes, lang, "trained_page")
        assert (
            grade.grade_line(older, gold, yes, lang, "trained_page")
            == q["stats"]["trained_page"]
        )
        again = audit.reconsider("full", new, yes, gold, label)
        assert (trial["show"], trial["decline"], trial["ok"]) == (
            again[0],
            again[1],
            again[3],
        ) and abs(trial["f1"] - again[2]) < 1e-12
        scores = {"previous": q["stats"]["trained_page"], "trained_page": trial}
        if "forced" in q["stats"]:
            scores["forced"] = q["stats"]["forced"]
        changes = trial["ok"] - scores["previous"]["ok"]
        probe["gains"] += int(changes == 1)
        probe["losses"] += int(changes == -1)
        probe["changed_input"] += int(extended)
        probe["old_unread"] += sum(x[1].blocked().values())
        probe["new_unread"] += sum(y[1].blocked().values())
        probe["changed_reply"] += int(
            (not new)
            or new["packet"] != older["packet"]
            or new["stop"] != older["stop"]
        )
        if not extended:
            assert not changes and new == older
        if yes:
            # Literal occurrence is stricter than normalized exact agreement.
            # Recover both surfaces from the picture-addressed cells.
            old_text = grade.canonical(origin, x[1].page)
            new_text = grade.canonical(wide, y[1].page)
            start = any(word and word in old_text for word in gold)
            final = any(word and word in new_text for word in gold)
            assert (not start) or final
            probe["positive"] += 1
            probe["old_literal"] += int(start)
            probe["new_literal"] += int(final)
            probe["literal_added"] += int(final and not start)
            probe["solved_added"] += int(final and not start and trial["exact"])
            probe["gain_added"] += int(final and not start and changes == 1)
            probe["gain_both"] += int(start and changes == 1)
            probe["loss_both"] += int(start and changes == -1)
            if new and new["packet"]:
                uses = any(c not in origin.ink.destination for c in new["text"])
                probe["extra_answer"] += int(uses)
                probe["extra_exact"] += int(uses and trial["exact"])

        def get(z):
            return (z["show"], z["decline"], z["f1"], z["ok"])

        check = {k: get(t) for k, t in scores.items()}
        check["trained_page"] = again
        independence[panel].append((q["group"], q["pair"], yes, check))
        rows.append(
            dict(
                **{
                    k: q[k]
                    for k in ("panel", "pair", "group", "index", "positive", "lang")
                },
                stats=scores,
                same_field=None,
                same_interval=None,
                missing=v["missing"],
                barriers=v["unknown"],
                new=extended,
            )
        )
    assert (
        len(rows) == known["parity"]["inherited"] + known["parity"]["new_input"] == 1910
    )
    report = grade.report(rows)
    replay = {k: audit.verify_estimates(v, independence[k]) for k, v in report.items()}
    for k, v in report.items():
        assert (
            v["outcomes"]["previous"]
            == archive["panels"][k]["outcomes"]["trained_page"]
        )
        if "forced" in v["outcomes"]:
            assert v["outcomes"]["forced"] == archive["panels"][k]["outcomes"]["forced"]
    return rows, report, dict(counts), replay


def decide(panels):
    p = panels["traditional"]
    assert p["n"] == 246
    candidates = ["previous", "forced"]
    positive = {k: p["contrasts"][k]["low"] > 0 for k in candidates}
    keep = {}
    for k, v in panels.items():
        left = v["outcomes"]["previous"]
        right = v["outcomes"]["trained_page"]
        yes = v["positive"]
        no = v["n"] - yes
        keep[k] = bool(
            (left["exact"] - right["exact"] <= 0.03 * yes)
            and (left["refused"] - right["refused"] <= 0.03 * no)
        )
    return dict(
        comparison=positive,
        keep=keep,
        optional=positive["previous"],
        default=all(positive.values()) and all(keep.values()),
    )


def main(pin):
    t, b = s.begin(
        "score",
        *reopen.CODE,
        *grade.CODES,
        p.R / "audit.py",
        s.R / "grade.py",
        s.R / "capacity.py",
        c.check(
            s.path("kernel"),
            "7e4193b7d88e08ce446c00b9d40cf1e69e38cb4f8a74611330ac15c362a6f21b",
        ),
        c.check(
            "research/formal/FullScript.lean",
            "cbcf62d8277ffac35ceee345f26a3640ef67c8809a25a2af13907f05e6c0b749",
        ),
        c.check(s.path("verification"), pin),
    )
    known = s.read("verification", pin)
    log = s.read("responses", known["responses"])
    previous = p.read("audit", log["previous"])
    source = p.read("camera", log["camera"])
    rows, panels, probe, checks = compare(log, previous, known, source)
    decision = decide(panels)
    print(probe["traditional"], decision, flush=True)
    files = {DETAIL: c.rows(s.W / DETAIL, rows)}
    s.finish(
        "score",
        t,
        b,
        verification=pin,
        files=files,
        responses=known["responses"],
        panels=panels,
        availability=probe,
        checks=checks,
        decision=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
