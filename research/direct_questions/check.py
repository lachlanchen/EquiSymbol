"""Independent recount from the question archive and both persisted generations."""

from collections import Counter
import sys
import unicodedata

import numpy as np
import regex

from . import study as s, grade, panel, greedy as plain, emit, course
from .study import c

PIECES = regex.compile(r"(?V1)\p{Han}|[\p{Letter}--\p{Han}]+|\d+")


def words(v):
    return tuple(PIECES.findall(unicodedata.normalize("NFKC", v).casefold()))


def spell(v):
    return c.digest(
        "".join(x for x in unicodedata.normalize("NFKC", v).casefold() if x.isalnum())
    )


def recount(value, ok, aliases):
    terms = words(value) if ok else ()
    hit = 0
    f = 0.0
    for y in aliases:
        overlap = sum(min(n, terms.count(t)) for t, n in Counter(y).items())
        f = max(f, overlap * 2 / (len(y) + len(terms)))
        pos = 0
        while pos + len(y) <= len(terms):
            if terms[pos : pos + len(y)] == y:
                hit = 1
            pos += 1
    return int(terms in aliases), hit, f


def independent(requests, training):
    ids = {row["id"] for row in requests}
    assert len(ids) == s.GROUPS
    store = {}
    sources = set()
    excluded = set()
    for row in panel.first.records():
        k = row["example_id"]
        sources.add(str(k))
        for lang in s.LANGS:
            u = row["queries"].get(lang)
            if isinstance(u, str) and u.strip():
                excluded.add(spell(u))
        if k in ids:
            for lang in s.LANGS:
                aliases = set()
                for a in row["answers"].get(lang) or []:
                    for value in [a.get("text")] + (a.get("aliases") or []):
                        if isinstance(value, str) and words(value):
                            aliases.add(words(value))
                assert store.setdefault((k, lang), aliases) == aliases
    assert len(store) == s.COUNT
    roster = list(s.rows(training, course.ROSTER))
    assert len(roster) == training["retained"] == len({q["identity"] for q in roster})
    assert all(
        q["uid"] not in sources and q["identity"] not in excluded for q in roster
    )
    old, prior = panel.previous()
    assert ids.isdisjoint(old)
    seen = {}
    for item in requests:
        tag = spell(item["text"])
        assert tag not in prior and seen.setdefault(tag, item["id"]) == item["id"]
    return store


def conditions(visual, control):
    answers = {}
    for doc, file, visual_arm in (
        (visual, emit.REPLIES, True),
        (control, plain.OUTPUT, False),
    ):
        for row in s.rows(doc, file):
            name = row["model"] if visual_arm else "text"
            key = (row["key"], name, row["view"])
            assert key not in answers
            answers[key] = row["answers"].get("ask") if visual_arm else row["answer"]
    return answers


def verify(row, answer, aliases, wrong):
    value = answer["text"] if answer else ""
    eos = bool(answer and answer["stop"] == "eos")
    whole, mention, f1 = recount(value, eos, aliases)
    displaced = int(eos and words(value) in wrong)
    expected = dict(
        whole=whole,
        occurrence=mention,
        f1=f1,
        displaced=displaced,
        eos=int(eos),
        missing=int(answer is None),
        empty=int(not value),
        aliases=len(aliases),
        characters=len(value),
        unsupported=int(not aliases),
        output=c.digest(value),
    )
    assert all(row[k] == v for k, v in expected.items())
    return expected


def intervals(block, truth):
    # A draw is the number of appearances of each group. Express a paired
    # difference as a dot product with that vector of bootstrap weights.
    seed = np.random.default_rng(30270531)
    idx = seed.choice(s.GROUPS, size=(10000, s.GROUPS))
    mat = np.zeros_like(idx, dtype=np.int16)
    np.add.at(mat, (np.arange(len(idx))[:, None], idx), 1)
    drifts = []

    def compare(key, a, b):
        dif = np.asarray(a, dtype=int) - np.asarray(b, dtype=int)
        v = mat @ dif.sum(axis=1) / dif.size
        lo, hi = np.percentile(v, [2.5, 97.5])
        assert (key["groups"], key["items"], key["gains"], key["losses"]) == (
            s.GROUPS,
            dif.size,
            int((dif > 0).sum()),
            int((dif < 0).sum()),
        )
        drifts.extend(
            [
                abs(key["low"] - lo),
                abs(key["high"] - hi),
                abs(key["difference"] - dif.mean()),
            ]
        )
        return lo, dif.mean()

    criteria = []
    for grouping, d in truth.items():
        current = {}
        langs = s.LANGS if grouping == "all" else [grouping]
        for view in ("typed", "picture"):
            src = d[view]
            for arm, summary in src["summary"].items():
                rows = [block[a, k, arm, view] for a in range(s.GROUPS) for k in langs]
                for metric in (
                    "whole",
                    "occurrence",
                    "displaced",
                    "eos",
                    "unsupported",
                    "missing",
                    "empty",
                    "characters",
                ):
                    assert sum(r[metric] for r in rows) == summary[metric]
                assert (
                    abs(sum(r["f1"] for r in rows) / len(rows) - summary["f1"]) < 1e-12
                )
                assert summary["n"] == len(rows)
                matched, foil = (
                    np.reshape([r[field] for r in rows], (s.GROUPS, -1))
                    for field in ("whole", "displaced")
                )
                current[arm, view] = matched
                assert summary["all_languages"] == sum(int(all(r)) for r in matched)
                low, _ = compare(src["paired"][arm + "_specificity"], matched, foil)
                if grouping == "all" and arm == "trained":
                    criteria.append(low > 0)
            for a, b in (
                ("trained", "frozen"),
                ("trained", "text"),
                ("frozen", "text"),
            ):
                low, effect = compare(
                    src["paired"][a + "_" + b], current[a, view], current[b, view]
                )
                if a == "trained" and b == "frozen":
                    criteria.append(low > 0 if grouping == "all" else effect >= -0.05)
        for arm, res in d["typed_minus_picture"].items():
            compare(res, current[arm, "typed"], current[arm, "picture"])
    assert len(criteria) == 10 and len(drifts) == 180 and max(drifts) < 1e-12
    return all(criteria), float(max(drifts)), len(drifts) // 3


def main(pin):
    t, b = s.begin(
        "check", *grade.CODE, s.R / "check.py", c.check(s.path("grade"), pin)
    )
    d = s.read("grade", pin)
    q = s.read("panel", d["panel"])
    visual = s.read("emit", d["emit"])
    control = s.read("greedy", d["greedy"])
    ad = s.read("ask", visual["training"])
    training = s.read("course", ad["course"])
    roster = list(s.rows(q, panel.QUESTIONS))
    refs = independent(roster, training)
    answers = conditions(visual, control)
    items = {(r["group"], r["language"]): r for r in roster}
    block = {}
    for row in s.rows(d, grade.LEDGER):
        g, lang = row["group"], row["lang"]
        name = (g, lang, row["arm"], row["view"])
        assert name not in block
        own = items[g, lang]
        donor = items[(g + 1) % s.GROUPS, lang]
        assert own["key"] == row["key"] and donor["id"] != own["id"]
        answer = answers.pop((row["key"], row["arm"], row["view"]))
        block[name] = verify(
            row, answer, refs[own["id"], lang], refs[donor["id"], lang]
        )
    assert not answers and len(block) == d["requested"] == 4608
    eligible, drift, n = intervals(block, d["sections"])
    assert eligible == d["eligible"]
    print("recount", len(block), eligible, drift, n, flush=True)
    s.finish(
        "check",
        t,
        b,
        grade=pin,
        requests=len(roster),
        training=ad["course"],
        fitted=training["retained"],
        answers=len(block),
        eligible=bool(eligible),
        maximum_error=drift,
        intervals=n,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
