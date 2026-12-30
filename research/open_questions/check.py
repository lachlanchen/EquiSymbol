"""Reconstruct reference units character by character and resample whole question triplets."""

from collections import Counter
from hashlib import sha256
import math
import sys
import unicodedata
import numpy as np
import regex

from . import study as s, questions, seal, grade

FILES = (
    s.R / "check.py",
    s.R / "grade.py",
    s.path("seal"),
    s.path("result"),
    s.path("responses"),
    s.path("questions"),
)
HAN = regex.compile(r"\A\p{sc=Han}\Z")


def units(value):
    result = []
    last = "boundary"
    for letter in unicodedata.normalize("NFKC", value or "").casefold():
        cat = unicodedata.category(letter)
        kind = (
            "ideograph"
            if HAN.fullmatch(letter)
            else (
                "number"
                if cat == "Nd"
                else "letters"
                if cat.startswith("L")
                else "boundary"
            )
        )
        if kind != "boundary":
            if kind == last and kind != "ideograph":
                result[-1] += letter
            else:
                result.append(letter)
        last = kind
    return result


def independently(value, answers):
    unique = {
        tuple(units(option))
        for ref in (answers or [])
        for option in [ref.get("text")] + (ref.get("aliases") or [])
    }
    unique.discard(())
    sequence = units(value)
    exact = int(tuple(sequence) in unique)
    supported = 0
    best = 0.0
    passage = " " + " ".join(sequence) + " "
    for target in unique:
        phrase = " " + " ".join(target) + " "
        if phrase in passage:
            supported = 1
        overlap = sum(min(sequence.count(t), target.count(t)) for t in set(target))
        best = max(best, (2 * overlap) / (len(sequence) + len(target)))
    return len(unique), supported, exact, best


def intervals(panels, results, n):
    ix = np.random.Generator(np.random.PCG64(30270107)).choice(
        n, (10000, n), replace=True
    )
    limits = []
    for lang in ("all", *s.LANGS):
        for arm, control in (
            ("photograph", "vision"),
            ("combined", "photograph"),
            ("symbols", "vision"),
        ):
            stats = results[lang][arm + "_minus_" + control]
            for name, report in stats.items():

                def batches(t):
                    col = "seconds" if name == "time_ratio" else name
                    x = [
                        a[col] for a in panels[t] if lang == "all" or a["lang"] == lang
                    ]
                    return np.asarray(x, dtype=np.float64).reshape(n, -1).mean(1)

                a = batches(arm)
                b = batches(control)
                if name == "time_ratio":
                    estimate = b.mean() / a.mean()
                    values = b[ix].sum(1) / a[ix].sum(1)
                else:
                    estimate = (a - b).mean()
                    values = (a - b)[ix].mean(1)
                lo, hi = np.percentile(values, [2.5, 97.5])
                for k, truth in (("point", estimate), ("low", lo), ("high", hi)):
                    assert math.isclose(
                        truth, report[k], abs_tol=1e-8, rel_tol=1e-10
                    ), (lang, arm, name, k)
                    limits.append(abs(truth - report[k]))
    return dict(contrasts=len(limits) // 3, max_error=float(max(limits)))


def main(pin):
    t, b = s.begin("check", *FILES)
    d = s.read("result", pin)
    v = s.read("seal", d["seal"])
    req, _ = questions.read(v["source"])
    bank = {}
    for r in questions.records():
        k = r["example_id"]
        texts = [r.get("queries", {}).get(a) or "" for a in ("en", "zh_cn", "zh_tw")]
        kind = (r.get("answers", {}).get("en") or [{}])[0].get("type")
        if (
            kind in ("date", "entity", "number", "number_with_unit")
            and min(map(len, texts)) >= 1
            and max(map(len, texts)) <= 192
        ):
            bank[k] = r
    chosen = sorted(
        bank, key=lambda k: (sha256(f"free-question/v1/{k}".encode()).digest(), k)
    )[:96]
    assert [r["id"] for r in req] == [k for k in chosen for _ in range(3)]
    panels = {k: [] for k in s.ARMS}
    for i, (a, g) in enumerate(
        zip(s.rows(v, seal.ROWS), s.rows(d, grade.LEDGER), strict=True)
    ):
        r = req[i // 4]
        doc = bank[r["id"]]
        assert r["question"] == doc["queries"][r["lang"]]
        assert (
            a["ordinal"] == i // 4
            and a["arm"] == s.ARMS[(i // 4 + i % 4) % 4]
            and a["lang"] == r["lang"]
        )
        assert all(a[k] == g[k] for k in a.keys() & g.keys())
        valid = (
            a["stop"] in ("stop", "close")
            and isinstance(a["text"], str)
            and not a["failed"]
        )
        got = independently(a["text"] if valid else None, doc["answers"].get(a["lang"]))
        assert got == (g["aliases"], g["occurrence"], g["whole"], g["f1"])
        assert bool(g["cap"]) == (a["stop"] == "cap") and valid == g["valid"]
        panels[a["arm"]].append(g)
    for mode, rows in panels.items():
        assert len(rows) == 3 * s.SIZE
        for lang in (*s.LANGS, "all"):
            part = [r for r in rows if lang == "all" or r["lang"] == lang]
            totals = d["descriptive"][lang][mode]
            assert Counter(a["route"] for a in part) == totals["routes"]
            for field, col in {
                "occurrence": "occurrence",
                "whole": "whole",
                "steps": "feedback_steps",
                "chars": "output_marks",
                "cap": "caps",
                "valid": "complete",
                "positions": "prompt_positions",
                "failed": "unavailable",
            }.items():
                assert sum(a[field] for a in part) == totals[col]
        for key in ("occurrence", "whole"):
            triples = Counter(
                sum(a[key] for a in rows if a["group"] == i) for i in range(s.SIZE)
            )
            assert [triples[k] for k in range(4)] == d["joint"][mode][key]
    diagnostics = intervals(panels, d["contrasts"], s.SIZE)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        observations=sum(map(len, panels.values())),
        groups=s.SIZE,
        **diagnostics,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
