"""Compare the frozen application choice with each of its controls."""

from collections import defaultdict
import sys
import numpy as np
from research.ink_translation import grade as old
from research.following_ink import grade as prior
from . import study as s, verify, ballot, emit, choice
from .study import c

FILE = "scores.jsonl.gz"
VIEWS = prior.VIEWS
MODES = (*choice.METHODS, "full", "write")
DRAWS = 10000
total = prior.total
join_line = prior.join_line
details = prior.details


def join(pin):
    seal = s.read("ballot", pin)
    check = s.read("verification", seal["verification"])
    doc = s.read("outputs", seal["outputs"])
    assert (
        check["outputs"] == seal["outputs"]
        and doc["choice"]
        and doc["previous"] == s.ARCHIVES["outputs"]
    )
    assert s.read("choice", doc["choice"])["method"] == doc["method"]
    for source in (check, doc, seal):
        for name in source["files"]:
            s.file(source, name)
    _, cases, keys, access = emit.questions()
    stored = s.prior("outputs")
    choices = []
    for i, (item, before) in enumerate(
        zip(
            s.rows(doc, emit.ROWS),
            s.old.rows(stored, emit.original.ANSWERS),
            strict=True,
        )
    ):
        assert item["index"] == before["index"] == i and item["runs"] == before[
            "runs"
        ] == list(keys[i])
        entries = item["answers"]
        entries.update({k: before["answers"][k] for k in ("full", "write")})
        choices.append(dict(answers=entries))
    lookup = {(x["panel"], x["id"], x["view"]): x["location"] for x in access}
    records = list(prior.material(s.prior("reservation"), cases))
    votes = {r["id"]: r["grade"] for r in s.rows(seal, ballot.VOTES)}
    naming = {"full": doc["method"], "write": "full"}
    cards = {
        (r["case"], naming[r["arm"]]): (votes[r["id"]], r["stop"])
        for r in s.rows(check, verify.JOIN)
    }
    assert len(cards) == 64 and len(votes) == check["cards"]
    rows = panel_rows(cases, choices, lookup, records, cards)
    assert len(rows) == 459
    return doc, seal, rows


def panel_rows(cases, proposals, access, records, cards):
    by = defaultdict(list)
    for r in records:
        by[r["panel"]].append(r)
    result = []
    for label, items in by.items():
        for i, v in enumerate(items):
            donor = next(
                z for z in items[i + 1 :] + items[:i] if z["group"] != v["group"]
            )

            def outputs(case, view, mode):
                written = []
                for address in case["windows"]:
                    loc = access[address + (view,)]
                    written.append(
                        join_line(
                            address,
                            None if loc is None else proposals[loc]["answers"][mode],
                        )
                    )
                return written

            src, ref = v["source"], v["reference"]
            eligible = bool(old.runs(src)) and old.runs(src) == old.runs(ref)
            methods = {}
            masked = {}
            windows = v["windows"]
            for mode in MODES:
                methods[mode] = {}
                for view in VIEWS:
                    exact = outputs(v, view, mode)
                    out = details(v, exact, ref, src)
                    out["exchanged"] = old.measures(
                        "".join(r["text"] for r in outputs(donor, view, mode)), ref
                    )["order"]
                    methods[mode][view] = out
                    key = windows[0][1], mode
                    if view == "picture" and key in cards:
                        grade, reason = cards[key]
                        assert exact[0]["stop"] == reason
                        masked[mode] = dict(
                            grade=grade,
                            stopped=bool(exact[0]["text"].strip()) and reason == "eos",
                        )
            result.append(
                dict(
                    panel=label,
                    group=v["group"],
                    domain=v["domain"],
                    fresh=v["fresh"],
                    donor=donor["group"],
                    eligible=eligible,
                    methods=methods,
                    windows=windows,
                    masked=masked,
                )
            )
    return result


def compare(rows, pick):
    core = {k: {m: total(rows, m, k) for m in MODES} for k in VIEWS}

    def distribution(records, difference):
        groups = sorted({v["group"] for v in records})
        index = {g: i for i, g in enumerate(groups)}
        keys = np.asarray([index[r["group"]] for r in records])
        draws = np.random.default_rng(s.SEED).integers(
            len(index), size=(DRAWS, len(index))
        )
        return old.estimate(
            np.asarray([difference(r) for r in records], dtype=float),
            (keys, draws, np.bincount(keys)[draws].sum(1)),
        )

    def diff(left, right, exchange=False):
        other = "exchanged" if exchange else "order"
        return distribution(
            rows,
            lambda r: r["methods"][left]["picture"]["order"]
            - r["methods"][right]["picture"][other],
        )

    contrasts = {k: diff(pick, k) for k in MODES if k != pick}
    contrasts["switch"] = diff(pick, pick, True)
    matched = {
        **{
            "training_" + mode: diff("adapted_" + mode, "frozen_" + mode)
            for mode in choice.RULES
        },
        **{
            "grouping_" + w: diff(w + "_mark", w + "_run")
            for w in ("frozen", "adapted")
        },
    }
    return dict(
        units=len(rows),
        documents=len(set(q["group"] for q in rows)),
        score=core,
        contrasts=contrasts,
        matched=matched,
    )


def decision(panels, pick):
    checks = {}
    for p in ("typeset", "document"):
        item = panels[p]
        r = item["score"]["picture"][pick]
        checks[p + "_overlap"] = r["order"] >= 0.25
        checks[p + "_stop"] = r["complete"] >= 0.95 * r["parts"]
        checks[p + "_initial"] = item["contrasts"]["write"]["ci"][0] > 0
        checks[p + "_prior"] = item["contrasts"]["full"]["ci"][0] > 0
        checks[p + "_switch"] = item["contrasts"]["switch"]["ci"][0] > 0.12
    text = panels["typeset"]["score"]["picture"]
    assert text[pick]["digits"] == 57 and text["write"]["sequences"] == 36
    checks["digits"] = text[pick]["sequences"] >= 36
    checks["screens"] = panels["screen"]["contrasts"]["write"]["ci"][0] > -0.025
    impact = {
        key: all(
            panels[p]["matched"][key]["ci"][0] > 0 for p in ("typeset", "document")
        )
        for key in panels["typeset"]["matched"]
    }
    return dict(checks=checks, numerical=all(checks.values()), matched=impact)


def main(pin):
    t, b = s.begin(
        "score",
        *emit.BINDINGS,
        s.R / "verify.py",
        s.R / "ballot.py",
        s.R / "grade.py",
        s.old.R / "grade.py",
        s.old.R / "reserve.py",
        s.old.path("score"),
        s.initial.R / "grade.py",
        c.check(s.path("ballot"), pin),
    )
    doc, seal, rows = join(pin)
    pick = doc["method"]
    panels = {
        k: compare([r for r in rows if r["panel"] == k], pick)
        for k in ("typeset", "screen", "document")
    }
    before = s.prior("score")
    for label, panel in panels.items():
        for view in VIEWS:
            for name in ("full", "write"):
                a = panel["score"][view][name]
                ref = before["panels"][label]["score"][view][name]
                assert all(
                    a[k] == ref[k]
                    for k in a
                    if k not in ("grades", "whole", "readings")
                )
    assert panels["document"]["score"]["picture"][pick]["readings"] == 32
    decision_ = decision(panels, pick)
    print(pick, decision_, flush=True)
    s.finish(
        "score",
        t,
        b,
        ballot=pin,
        outputs=seal["outputs"],
        verification=seal["verification"],
        choice=doc["choice"],
        method=pick,
        seed=s.SEED,
        draws=DRAWS,
        prior=s.ARCHIVES["score"],
        panels=panels,
        decision=decision_,
        files={FILE: c.rows(s.W / FILE, rows)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
