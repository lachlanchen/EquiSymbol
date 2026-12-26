"""Independent reconstruction from the articles, the two labeled spans and emitted packets."""

from collections import Counter
from math import floor, isclose
import sys
import unicodedata
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import ink
from . import grade, project, study as s
from .study import c


def audit_inputs(panel, labels):
    book = s.read("sources", panel["sources"])
    texts = {x["id"]: x["text"] for x in c.read(s.W / "leads.json", book["projection"])}
    stream = iter(project.inputs(panel))
    n = 0
    for a in labels:
        if len(a) != 5:
            continue
        key, question1, x, question2, y = a
        article = int(key)
        p = texts[article]
        assert x != y and p.count(x) == p.count(y) == 1
        assert x not in y and y not in x and "\0" not in p
        other = p.replace(x, "\0").replace(y, x).replace("\0", y)
        assert p != other and Counter(p) == Counter(other)
        pictures = [ink.compose(ink.typeset(z, serif=True)) for z in (p, other)]
        prompts = [
            ink.compose(ink.typeset(q, serif=True)) for q in (question1, question2)
        ]
        boundary = max(pic.height for pic in pictures) + 12
        h = boundary + max(pic.height for pic in prompts)
        for j, q in enumerate([question1, question2]):
            for v in s.VIEWS:
                r, img = next(stream)
                assert r["id"] == f"{key}-{j}-{v}"
                if v.startswith("type"):
                    assert img is None and r["typed"] == "\n\n".join(
                        [p if v == "type" else other, q, s.TYPED]
                    )
                else:
                    replica = Image.new("RGB", (960, h), (255, 255, 255))
                    if v != "no_article":
                        replica.paste(pictures[v == "swap"])
                    if v != "no_question":
                        replica.paste(prompts[j], (0, boundary))
                    assert (
                        img.size == replica.size and replica.tobytes() == img.tobytes()
                    )
                n += 1
    assert next(stream, None) is None
    return n


def quantile(ordered, frac):
    h = frac * (len(ordered) - 1)
    lo = floor(h)
    return ordered[lo] + (ordered[lo + 1] - ordered[lo]) * (h - lo)


def comparison(left, right, record, weights):
    n = len(left)
    diff = [int(x) - int(y) for x, y in zip(left, right, strict=True)]
    assert record["gain"] == diff.count(1) and record["loss"] == diff.count(-1)
    assert record["estimate"] == sum(diff) / n
    replicate = sorted((weights @ np.asarray(diff, dtype=int) / n).tolist())
    assert isclose(record["lower"], quantile(replicate, 1 / 120), abs_tol=1e-12)
    assert isclose(record["upper"], quantile(replicate, 119 / 120), abs_tol=1e-12)


def tally(scores, panel, originals, labels, marks, pilot):
    ans = {a[0]: [a[2], a[4]] for a in labels if len(a) == 5}
    names = list(ans)
    n = len(names)
    assert n == panel["articles"] and len(originals) == len(marks) == n * 4 * 12
    rec = {}
    for raw, score in zip(originals, marks, strict=True):
        key, which, v = raw["case"].split("-", 2)
        idx = int(which)
        target = idx if v not in {"swap", "type_swap"} else 1 - idx
        txt = unicodedata.normalize("NFC", (raw["answer"] or "").strip(" "))
        complete = raw["stop"] in ("stop", "close")
        eligible = bool(raw["clear"] and complete and len(raw["answer"]) <= 128)
        got = eligible and txt == ans[key][target]
        prior = eligible and txt == ans[key][1 - target]
        assert (
            raw["arm"],
            raw["case"],
            got,
            prior,
            eligible,
            complete,
            raw["clear"],
            raw["visible"],
        ) == tuple(
            score[f]
            for f in (
                "arm",
                "case",
                "exact",
                "other",
                "eligible",
                "stopped",
                "clear",
                "visible",
            )
        )
        pos = raw["arm"], key, v, idx
        assert pos not in rec
        rec[pos] = dict(
            score, exact=got, other=prior, eligible=eligible, stopped=complete
        )
    draw = np.random.Generator(np.random.PCG64(1200721)).integers(0, n, size=(10000, n))
    w = np.stack([np.bincount(row, minlength=n) for row in draw])
    success = {}
    for k in s.ARMS:
        reported = scores["counts"][k]
        flags = {}
        for v in s.VIEWS:
            both = []
            group = []
            for a in names:
                entries = [rec[k, a, v, j] for j in (0, 1)]
                both.append(all(p["exact"] for p in entries))
                group.extend(entries)
            stat = reported["views"][v]
            assert stat["pairs"] == sum(both) and stat["n"] == len(group)
            assert isclose(
                sum(x["seconds"] for x in group), stat["model_s"], abs_tol=1e-7
            )
            for f in ("exact", "other", "eligible", "stopped", "within", "clear"):
                assert stat[f] == sum(bool(x[f]) for x in group)
            flags[v] = both
        answers = {}
        for label, real, fake in (
            ("printed", "intact", "swap"),
            ("typed", "type", "type_swap"),
        ):
            answers[label] = [
                x and y for x, y in zip(flags[real], flags[fake], strict=True)
            ]
            m = reported[label]
            assert m["four"] == sum(answers[label]) and m["reports"] == n
            po = [
                (rec[k, a, real, j], rec[k, a, fake, j])
                for a in names
                for j in range(2)
            ]
            assert m["identical"] == sum(u["visible"] == v["visible"] for u, v in po)
            assert m["identical_after_hit"] == sum(
                u["exact"] and u["visible"] == v["visible"] for u, v in po
            )
            assert m["changed_correctly"] == sum(
                u["exact"] and v["exact"] for u, v in po
            )
        for which, field in [("non_travel", "travel"), ("not_positional", "position")]:
            keep = [j for j, v in enumerate(panel["cases"]) if not v[field]]
            assert reported[which] == dict(
                n=len(keep), **{t: sum(a[j] for j in keep) for t, a in answers.items()}
            )
        success[k] = answers["printed"]
        comparison(success[k], answers["typed"], reported["printed_minus_typed"], w)
        low = all(
            sum(rec[k, a, v, j]["exact"] for a in names for j in range(2)) <= n / 4
            for v in ("no_question", "no_article")
        )
        half = sum(success[k]) >= n / 2
        passed = low and half and n >= 24
        better = None
        if k != "original":
            comparison(success[k], success["original"], reported["over_original"], w)
            better = reported["over_original"]["lower"] > 0
        assert scores["decision"][k] == dict(
            half=half,
            low_erasure=low,
            absolute=passed,
            better=better,
            improved_reliability=passed and better,
            prior_pass=pilot[k],
            confirmed_qa=passed and pilot[k],
        )


def main(pin):
    t = s.begin("recount")
    evidence = s.read("result", pin)
    _, panel, rows, passed, labels = grade.inputs(evidence["sealed"], restore=True)
    n = audit_inputs(panel, labels)
    ledger = list(c.consume(grade.LEDGER, evidence["private"]))
    tally(evidence, panel, rows, labels, ledger, passed)
    b = evidence["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        requests=n,
        responses=len(rows),
        paired_intervals=7,
        passed=True,
        method="Shared glyph replay, independent text span exchange, all page pixels, all strict decisions and bootstrap frequencies.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
