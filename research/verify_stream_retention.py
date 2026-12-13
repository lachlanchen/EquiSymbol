"""Recount the five conditions from pointer coordinates, glyph streams and generated IDs."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from time import perf_counter
import sys
import numpy as np
from research import check_stream_referents as replay
from research import grade_stream_retention as grade
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

S = grade.score
E = S.emit
OUT = grade.PUB / "verification.json"
ALL = ("spell", "paired", "intact", "average", "retained")
OLD = ALL[1:]


def recover(measures, counts):
    doc = read(S.REPORT)
    assert (
        measures == sha(S.REPORT)
        and doc["freeze"] == sha(E.FREEZE)
        and sha(E.panel.SELECTION) == E.ROSTER
    )
    prev = read(S.previous.REPORT)
    assert (
        sha(S.previous.REPORT) == S.BASELINE
        and sha(S.prior.FREEZE) == E.before.FIRST
        and sha(E.before.FREEZE) == E.FIRST
    )
    old = read(S.prior.FREEZE)
    frozen = read(E.FREEZE)
    assert sha(replay.ANSWERS) == read(replay.RESERVE)["answers"]
    enroll = read(E.panel.SELECTION)
    examples = read(replay.ANSWERS)["entries"]
    assert sha(E.panel.PROMPTS) == enroll["questions"]
    prev_enroll = read(E.before.panel.REGISTER)
    assert (
        sha(E.before.panel.PROMPTS) == prev_enroll["queries"]
        and sha(E.before.panel.REGISTER) == E.before.ROSTER
    )
    prev_q = read(E.before.panel.PROMPTS)
    middle = read(E.before.FREEZE)
    qs = read(E.panel.PROMPTS)
    rows = list(load_rows(S.SCORES, doc["scores"]))
    prior = list(load_rows(S.previous.SCORES, prev["scores"]))
    j = replay.Joint(
        replay.Alphabet.native(
            replay.Spellings(replay.Tiles.load()), replay.StreamCodec.load(replay.ASSETS / "bytes.json")
        )
    )
    assert len(j.alphabet.words) == 16368
    physical = Counter()
    with ExitStack() as f:
        lib = {k: f.enter_context(replay.reader(k, pictures=False)) for k in ("test", "fit")}
        assert {k: v.identity for k, v in lib.items()} == frozen["meta"]["writer"]["indices"]
        for i, (r, mark) in enumerate(zip(rows, frozen["files"], strict=True)):
            x = replay.observation(E.OUTPUT, i, mark, "sha")
            inputs = [replay.pixels(j, p) for p in x["streams"]]
            counts["input_cells"] += sum(map(len, inputs))
            fresh = i >= 6258
            if not fresh:
                last = replay.observation(E.before.OUTPUT, i, middle["files"][i], "sha")
                assert last["source"] == x["source"] and last["streams"] == x["streams"]
                for k in ("paired", "intact"):
                    old_arm = last["results"][k]
                    new_arm = x["results"][k]
                    assert (
                        old_arm["title"] == new_arm["title"]
                        and old_arm["call"]["selected"] == new_arm["call"]["selected"]
                    )
                    counts["earlier_choice"] += 1
            if i >= 5234:
                n = i - (6258 if fresh else 5234)
                tag = (enroll if fresh else prev_enroll)["cases"][n]
                text = (qs if fresh else prev_q)[n]
                entry = examples[tag["family"]]
                wanted = entry["raw"]["c"]
                assert x["source"]["ask"] == text and replay.h(text) == tag["digest"]
                assert tag["images"] == entry["targets"][:: -1 if tag["reverse"] else 1]
                assert (
                    wanted == r["key"]
                    and n == r["id"]
                    and all(r[k] == tag[k] for k in ("family", "form", "reverse"))
                )
                book = lib["fit"]
            else:
                earlier = prior[i]
                task = earlier["item"]
                before = replay.observation(
                    S.prior.ROWS / task["phase"], task["i"], old["files"][i], "sha"
                )
                assert before["streams"] == x["streams"] and before["source"] == x["source"]
                a = before["results"]["paired"]
                b = x["results"]["paired"]
                assert a["call"]["selected"] == b["call"]["selected"] and a["title"] == b["title"]
                assert task["task"] == r["task"] and all(
                    r[k] == earlier[k] for k in ("id", "cluster", "lang")
                )
                wanted = earlier.get("key")
                book = lib[task["index"]]
                counts["repeat"] += 1
            page = book.lookup(wanted) if wanted else None
            assert tuple(r["rows"]) == tuple(x["results"]) == (ALL if fresh else OLD)
            for k, v in x["results"].items():
                if k != "spell":
                    s = v["call"]["selected"]
                    y = inputs[int(s["field"] == "subject")].take(range(s["begin"], s["end"]))
                    assert replay.pixels(j, v["title"]).fingerprint == s["pixels"] == y.fingerprint
                    assert r["detail"][k]["position"] == [s["field"], s["begin"], s["end"]]
                    key = v["call"]["raw"]
                    counts["ranges"] += 1
                else:
                    key = v["literal"]
                    assert key is None or (
                        v["call"]["raw"] == key and v["call"]["reply"]["stop"] == "eos"
                    )
                if r["task"] in ("ink", "replaced"):
                    correct = len(y) == 1 and y.cells[0].digest == earlier["wanted"]
                    assert r["rows"][k] == dict(span=correct, single=len(y) == 1, unread=key is None)
                    counts["drawing"] += 1
                    continue
                doc = book.lookup(key) if key else None
                z = dict(
                    title=key == wanted,
                    entry=bool(doc and page and doc.head == page.head),
                    returned=doc is not None,
                )
                assert r["detail"][k]["literal"] == key
                if r["task"] == "name":
                    z["span"] = s["field"] == "question" and (s["begin"], s["end"]) == (
                        earlier["index"],
                        earlier["index"] + 1,
                    )
                if fresh:
                    assert v["literal"] == key and v["entry"] == (replay.h(doc.text()) if doc else None)
                    p = x["results"][v.get("reuse", k)]["reply"]
                    z.update(
                        replay.earlier.fields(
                            p,
                            j.alphabet.words,
                            {**entry, "targets": tag["images"]},
                            wanted,
                            page,
                            z["entry"],
                        )
                    )
                    assert replay.pixels(j, p["visual"]).fingerprint == r["detail"][k]["output"]
                    counts["logical"] += 1
                    if "reply" in v:
                        physical[k] += 1
                assert z == r["rows"][k]
    counts["physical"] = sum(physical.values())
    assert (
        physical == frozen["written"]
        and counts["logical"] == 5120
        and len(rows) == 7282
        and counts["earlier_choice"] == 12516
    )
    return rows


def recount(r, rows, c):
    old, middle, news = rows[:5234], rows[5234:6258], rows[6258:]

    def verify(data, out):
        assert out["n"] == len(data)
        for arm, tests in out["hits"].items():
            for test, hit in tests.items():
                assert sum(x["rows"][arm][test] for x in data) == hit
                c["totals"] += 1

    def together(data, key, n):
        parts = defaultdict(list)
        for x in data:
            parts[key(x)].append(x)
        out = []
        for batch in parts.values():
            assert len(batch) == n
            a = batch[0]
            out.append(
                {
                    **a,
                    "rows": {
                        k: {name: all(t["rows"][k].get(name) for t in batch) for name in fields}
                        for k, fields in a["rows"].items()
                    },
                }
            )
        return out

    for label, out in r["earlier"].items():
        if label.startswith("inserted_"):
            sub = [x for x in middle if x["reverse"] == (label == "inserted_reverse")]
        elif label == "sixteen":
            sub = together([x for x in old if x["task"] in ("ink", "name")], lambda x: x["cluster"], 16)
        elif label in ("both_origins", "competition"):
            tasks = ("word-en", "word-zh") if label == "both_origins" else ("first", "last")
            sub = together([x for x in old if x["task"] in tasks], lambda x: x["id"], 2)
        elif label.startswith("stages_"):
            _, language, mode = label.split("_")
            pool = [x for x in old if x["task"] == "stages" and x["lang"] == language]
            sub = (
                together(pool, lambda x: x["id"], 2)
                if mode == "both"
                else [x for x in pool if x["reverse"] == int(mode)]
            )
        elif "_" in label:
            kind, language = label.split("_")
            sub = together(
                [x for x in old if x["task"] == kind and x["lang"] == language],
                lambda x: x["cluster"],
                2 if kind == "replaced" else 4,
            )
        else:
            sub = [x for x in old if x["task"] == label]
        verify(sub, out)
    draws = {
        k: np.random.default_rng(841802).choice(n, (10000, n))
        for k, n in (("family", 256), ("form", 32))
    }
    for label in ("primary", "reverse", "both"):
        z = r["new"][label]
        sub = (
            together(news, lambda x: (x["family"], x["form"]), 2)
            if label == "both"
            else [x for x in news if x["reverse"] == (label == "reverse")]
        )
        verify(sub, z)
        if label == "primary":
            for key, out in r["new"]["by_form"].items():
                verify([x for x in sub if x["form"] == int(key)], out)
        for test, out in z["contrasts"].items():
            actions = {k: np.array([int(x["rows"][k][test]) for x in sub]) for k in ALL}
            assert {k: a.sum() for k, a in actions.items()} == out["count"]
            for k, u in out["retained_minus"].items():
                d = actions["retained"] - actions[k]
                assert u["gain"] == sum(d == 1) and u["loss"] == sum(d == -1) and u["mean"] == d.mean()
                for axis, w in draws.items():
                    m = [x[axis] for x in sub]
                    ci = np.quantile(
                        np.bincount(m, d)[w].sum(1) / np.bincount(m)[w].sum(1), [0.025, 0.975]
                    )
                    np.testing.assert_allclose(ci, u[axis], atol=1e-15, rtol=0)
                    c["intervals"] += 1

    earlier = read(replay.ANSWERS)["entries"]
    splits = defaultdict(list)
    for x in news:
        if x["reverse"] == 0:
            kind = earlier[x["family"]]["prior"]
            splits[kind + ("_brief" if 16 <= x["form"] else "_full")].append(x)
    assert set(splits) == set(r["new"]["primary_splits"])
    for key, batch in splits.items():
        verify(batch, r["new"]["primary_splits"][key])

    def positive(key, other):
        d = r["new"]["primary"]["contrasts"][key]["retained_minus"][other]
        return min(d["form"][0], d["family"][0]) > 0

    freq = r["new"]["primary"]["hits"]
    checks = {
        "complete_spell": positive("main", "spell"),
        "higher_than_paired": freq["retained"]["main"] > freq["paired"]["main"],
    }
    for k in "last replaced_en replaced_zh name_en name_zh ink_en ink_zh direct-en word-en word-zh both_origins listed absent dureader stages_en_0 stages_en_1 stages_en_both".split():
        v = r["earlier"][k]
        f = "span" if k.startswith(("name_", "ink_", "replaced_")) else "title"
        checks[k] = (v["hits"]["retained"][f] - v["hits"]["paired"][f]) / v["n"] >= -0.03
    t = r["earlier"]["absent"]["hits"]
    checks["absent_pages"] = t["retained"]["returned"] - t["paired"]["returned"] <= 2
    assert r["decision"] == dict(checks=checks, option=all(checks.values()), default="spell")


def main(pin):
    start = perf_counter()
    c = cpu()
    assert __debug__ and sha(grade.RESULT) == pin and not OUT.exists()
    doc = read(grade.RESULT)
    assert doc["seed"] == 841802 and doc["draws"] == 10000
    totals = Counter()
    rows = recover(doc["measurements"], totals)
    recount(doc, rows, totals)
    assert totals["intervals"] == 96
    write(
        OUT,
        dict(
            source=pin,
            code=sha(__file__),
            imports={
                f: sha(f)
                for f in (
                    "research/check_stream_referents.py",
                    "research/check_stream_question_transfer.py",
                )
            },
            decision=doc["decision"],
            totals=totals,
            cost=receipt(c, start),
        ),
    )
    print(sha(OUT), totals, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
