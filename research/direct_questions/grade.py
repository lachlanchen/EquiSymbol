"""Rebuild source records, including the text-only reference run, before alias scoring."""

from collections import Counter
import sys
import numpy as np

from equisymbol.direct_questions.forms import VIEWS, tidy
from research.open_questions import grade as method
from . import study as s, panel, greedy as plain, emit
from .study import c

CODE = [*plain.CODE, s.R / "grade.py", "research/open_questions/grade.py"]
ARMS = (*emit.STAGES, "text")
LEDGER = "scores.gz"
DRAW = 10000


def recover(doc):
    c.verify(doc["bindings"])
    old = s.read("reopen", doc["reopen"])
    saved = s.read("emit", doc["emit"])
    camera = s.read("observe", doc["observe"])
    cohort = s.read("panel", doc["panel"])
    assert old["emit"] == doc["emit"] and old["observe"] == doc["observe"]
    assert old["panel"] == saved["panel"] == doc["panel"] == camera["panel"]
    assert doc["writer"] == plain.PINS
    records = list(s.rows(cohort, panel.QUESTIONS))
    visual = iter(s.rows(saved, emit.REPLIES))
    output = {}
    for arm in emit.STAGES:
        for request in records:
            for view in VIEWS:
                row = next(visual)
                assert (
                    row["key"] == request["key"]
                    and row["model"] == arm
                    and row["view"] == view
                )
                key = (request["key"], arm, view)
                answer = row["answers"].get("ask")
                assert (answer is not None) == (row["status"] == "ready")
                output[key] = answer
    assert next(visual, None) is None
    text = s.rows(doc, plain.OUTPUT)
    tok = plain.tokenizer()
    for (name, view, value), row in zip(
        plain.source(camera, cohort), text, strict=True
    ):
        assert row["view"] == view and row["key"] == name
        assert row["input"] == (c.digest(value) if value else None)
        obj = row["answer"]
        assert (obj is not None) == bool(value)
        if obj is not None:
            assert obj["prompt"] == plain.encode(tok, value)
            assert all(i not in plain.EOS for i in obj["ids"])
            assert len(obj["ids"]) <= plain.LIMIT
            if obj["stop"] == "eos":
                assert obj["end"] in plain.EOS and len(obj["ids"]) < plain.LIMIT
            else:
                assert (
                    obj["stop"] == "limit"
                    and obj["end"] is None
                    and len(obj["ids"]) == plain.LIMIT
                )
            assert (
                tok.decode(
                    obj["ids"],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                == obj["text"]
            )
        output[name, "text", view] = obj
    assert (
        len(output) == s.COUNT * 6
        and sum(v is not None for v in output.values())
        == saved["trials"] + doc["issued"]
    )
    return records, output


def join(records, data):
    ids = {row["id"] for row in records}
    store = {}
    for r in data:
        if r["example_id"] in ids:
            assert store.setdefault(r["example_id"], r) == r
    assert set(store) == ids
    bank = {}
    for row in records:
        original = store[row["id"]]
        assert tidy(original["queries"][row["language"]]) == row["text"]
        assert original["answers"]["en"][0]["type"] == row["category"]
        bank[row["group"], row["language"]] = method.accepted(
            original["answers"].get(row["language"])
        )
    return bank


def score(records, answers, bank, n=s.GROUPS):
    for row in records:
        g, lang = row["group"], row["language"]
        exact = bank[g, lang]
        displaced = bank[(g + 1) % n, lang]
        for arm in ARMS:
            for view in VIEWS:
                reply = answers[row["key"], arm, view]
                eos = reply is not None and reply["stop"] == "eos"
                txt = reply["text"] if reply is not None else ""
                a = method.match(txt, eos, exact)
                foil = method.match(txt, eos, displaced)
                yield dict(
                    key=row["key"],
                    group=g,
                    lang=lang,
                    arm=arm,
                    view=view,
                    missing=int(reply is None),
                    eos=int(eos),
                    empty=int(not txt),
                    aliases=len(exact),
                    unsupported=int(not exact),
                    output=c.digest(txt),
                    characters=len(txt),
                    **a,
                    displaced=foil["whole"],
                )


def contrast(advantage, index):
    n = len(advantage)
    delta = advantage.mean(axis=1)
    low, high = np.quantile(delta[index].mean(axis=1), [0.025, 0.975])
    return dict(
        groups=n,
        items=advantage.size,
        difference=float(delta.mean()),
        low=float(low),
        high=float(high),
        gains=int((advantage > 0).sum()),
        losses=int((advantage < 0).sum()),
    )


def summary(rows):
    fields = (
        "whole",
        "occurrence",
        "eos",
        "missing",
        "empty",
        "unsupported",
        "displaced",
        "f1",
        "characters",
    )
    data = {}
    for r in rows:
        k = (r["arm"], r["view"], r["group"], r["lang"])
        assert k not in data
        data[k] = r
    assert len(data) == s.COUNT * 6
    draw = np.random.Generator(np.random.PCG64(s.SEED)).integers(
        0, s.GROUPS, size=(DRAW, s.GROUPS)
    )
    orders = {}
    result = {}
    for name in ("all", *s.LANGS):
        langs = s.LANGS if name == "all" else (name,)
        for view in VIEWS:
            arrays = {}
            tab = {}
            for arm in ARMS:
                items = [
                    data[arm, view, g, lang] for g in range(s.GROUPS) for lang in langs
                ]
                arrays[arm] = a = {
                    k: np.array([r[k] for r in items]).reshape(s.GROUPS, -1)
                    for k in fields
                }
                orders[arm, view, name] = a["whole"]
                tab[arm] = {k: int(v.sum()) for k, v in a.items() if k != "f1"}
                tab[arm].update(
                    n=len(items),
                    f1=float(a["f1"].mean()),
                    all_languages=int(a["whole"].all(axis=1).sum()),
                )
            paired = {
                f"{a}_{b}": contrast(arrays[a]["whole"] - arrays[b]["whole"], draw)
                for a, b in (
                    ("trained", "frozen"),
                    ("trained", "text"),
                    ("frozen", "text"),
                )
            }
            for arm, v in arrays.items():
                paired[arm + "_specificity"] = contrast(
                    v["whole"] - v["displaced"], draw
                )
            result.setdefault(name, {})[view] = dict(summary=tab, paired=paired)
        result[name]["typed_minus_picture"] = {
            a: contrast(orders[a, "typed", name] - orders[a, "picture", name], draw)
            for a in ARMS
        }
    decision = {}
    for view in VIEWS:
        for field in ("trained_frozen", "trained_specificity"):
            decision[view + "_" + field] = (
                result["all"][view]["paired"][field]["low"] > 0
            )
        for lang in s.LANGS:
            decision[view + "_" + lang] = (
                result[lang][view]["paired"]["trained_frozen"]["difference"] >= -0.05
            )
    return result, decision


def main(pin):
    t, b = s.begin("grade", *CODE, c.check(s.path("greedy"), pin))
    doc = s.read("greedy", pin)
    assert doc["argmax_verified"] >= doc["issued"] > 0
    records, output = recover(doc)
    # The aliases are only joined once all original text and visual outputs are present.
    bank = join(records, panel.first.records())
    rows = list(score(records, output, bank))
    assert len(rows) == s.COUNT * 6
    sections, criteria = summary(rows)
    files = {LEDGER: c.rows(s.W / LEDGER, rows)}
    print(criteria, Counter(r["arm"] for r in rows), flush=True)
    s.finish(
        "grade",
        t,
        b,
        files=files,
        greedy=pin,
        emit=doc["emit"],
        reopen=doc["reopen"],
        panel=doc["panel"],
        observe=doc["observe"],
        requested=len(rows),
        sections=sections,
        draws=DRAW,
        seed=s.SEED,
        criteria=criteria,
        eligible=all(criteria.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
