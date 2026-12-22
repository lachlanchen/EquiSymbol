"""Recount from emitted addresses, slot identities and an independent bootstrap implementation."""

from collections import Counter
from statistics import mean
import sys
import numpy as np
from equisymbol.visual_dialogue import atlas_book, visual_binding as v
from . import result as grade, study as s, emit
from .study import old, c
from .emit import forms


def fresh(rows, z):
    assert len(rows) == 256

    def key(r):
        return (r["rank"], r["view"], r["index"])

    h = sorted(rows, key=key)
    assert len(set(map(key, h))) == 256
    out = {}
    for name in v.MODES:
        one = np.array([r["arms"][name]["correct"] for r in h], dtype=np.int64).reshape(
            64, 2, 2
        )
        both = np.min(one, 2)
        out[name] = np.concatenate([one.reshape(-1, 4), both], axis=1)
        g = z["summary"][name]
        assert g["single"] == int(one.sum()) and g["pair"] == int(both.sum())
        assert g["both_views"] == int((one.sum((1, 2)) == 4).sum())
        assert list(both.sum(0)) == [g["by_view"][p] for p in sorted(grade.VIEWS)]
        for m in z["total"][name]:
            assert z["total"][name][m] == sum(r["arms"][name][m] for r in h)
    return out


def repeat(panels, manifest):
    rng = np.random.default_rng(s.SEED)
    errors = []
    hits = {}
    for cohort in ("original", "further"):
        for group in ("sign", "word"):
            key = cohort + "/" + group
            z = manifest[key]
            values = fresh(
                [r for r in panels if r["cohort"] == cohort and r["pool"] == group], z
            )
            weights = np.empty((10000, 64), np.int32)
            for i in range(10000):
                weights[i, :] = np.bincount(rng.choice(64, size=64), minlength=64)
            scores = values.pop("replace")
            for mode, control in values.items():
                diff = scores - control
                for k, a in [("single", diff[:, :4]), ("pair", diff[:, 4:])]:
                    rec = z["contrasts"][mode][k]
                    assert (
                        rec["gains"] == (a > 0).sum() and rec["losses"] == (a < 0).sum()
                    )
                    assert rec["delta"] == mean(a.astype(float).reshape(-1).tolist())
                    changes = weights @ a.sum(-1) / a.size
                    ci = np.percentile(changes, [2.5, 97.5])
                    errors.append(float(abs(np.array(rec["limits"]) - ci).max()))
            if key == "further/sign":
                hits["enough"] = scores[:, 4:].sum(0).min().item() >= 32
                for m in ("legal", "original"):
                    hits[m] = z["contrasts"][m]["pair"]["limits"][0] > 0
            else:
                hits[key] = z["contrasts"]["original"]["pair"]["limits"][0] >= -0.03
    assert max(errors) < 1e-13 and len(errors) == 40
    return dict(
        max_error=max(errors), intervals=len(errors), primary=all(hits.values())
    )


def run(pin):
    t = s.begin("recount")
    p, b = s.read("result", pin)
    meta, _ = s.read("seal", p["seal"])
    files = meta["files"]
    old_receipt = c.read(old.path("result"), b[str(old.path("result"))])
    expected = grade.prior.seal.pointers(
        list(c.consume(grade.prior.GRADES, old_receipt["ledger"]))
    )
    local = list(c.consume(grade.LEDGER, p["grades"]))
    count = 0
    for (desc, _), z, w in zip(
        emit.sources(b), c.consume(emit.ROWS, files["private"]), local, strict=True
    ):
        assert desc.items() <= z.items() and desc.items() <= w.items()
        prev = expected.pop((w["cohort"], w["rank"], w["index"], w["view"]))
        assert prev["language"] == w["language"]
        for arm, rec in z["arms"].items():
            pred = rec["answer"]
            old_answer = prev["target"]
            in_book = w["arms"][arm]
            got = pred.get("ink") == old_answer
            # Each requested answer is unique within its source sheet.
            assert got == in_book["ink"]
            count += 1
    assert not expected
    panel = c.read(old.path("panel"), b[str(old.path("panel"))])
    sources, _ = emit.base.access(panel)
    for r, y in zip(c.consume(emit.ROWS, files["private"]), local, strict=True):
        page = sources[y["cohort"]][y["ordinal"]]
        assert page["rank"] == y["rank"]
        for k, resp in r["arms"].items():
            grade_k = y["arms"][k]
            assert grade_k["title"] == (resp["opening"]["title"] == page["title"])
            assert grade_k["right"] == (resp["answer"].get("page") == page["sheet"])
            assert grade_k["correct"] == (grade_k["right"] and grade_k["ink"])
    stats = repeat(local, p["book"])
    assert p["decision"]["primary"] == stats["primary"]
    src = c.read(forms.file("source"), b[str(forms.file("source"))])
    goals = (z for z in c.consume(forms.GOALS, src["files"]["answers"]) if z["damage"])
    counts = Counter()
    prev = Counter()
    with atlas_book.open_book() as book:
        for r, y, z in zip(
            c.consume(emit.PUBLIC, files["forms"]),
            goals,
            c.consume(grade.OPEN, p["supplement"]),
            strict=True,
        ):
            assert emit.source.keys(r) == emit.source.keys(y) == emit.source.keys(z)
            for k, u in r["arms"].items():
                q = z["arms"][k]
                ok = u["opening"]["title"] == y["heading"] and "page" in u["answer"]
                assert ok == q["opened"]
                available = y["source"] is not None
                status = u["guard"]["decision"]["strongest"]
                if available:
                    answer = False
                    if ok and status == "quoted":
                        slot = v.output.table_for(book, y["heading"]).rows[
                            u["answer"]["position"]
                        ]
                        answer = (
                            slot.field == y["role"]
                            and slot.ink.digest == y["source"]["ink"]
                        )
                else:
                    answer = ok and status == "declined"
                assert answer == q["correct"]
                counts[y["language"], k] += int(answer)
                prev[y["language"], k] += int(not available and status == "quoted")
                count += 1
    assert count == 10752
    for (lang, arm), n in counts.items():
        table = p["atlas"][lang]["arms"][arm]
        assert (
            table["records"] == 384
            and table["correct"] == n
            and table["false_returns"] == prev[lang, arm]
        )
    b |= s.bind(s.R / "recount.py")
    s.end("recount", t, b, result=pin, verified=count, **stats)


if __name__ == "__main__":
    run(*sys.argv[1:])
