"""Unpack every native address and image before grading two questions on one page."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import unicodedata

import numpy as np

from radial.stream_edition import bind_plain, bind_page, portfolio
from radial.stream_folio import Folio
from radial.stream_local_words import Bound
from research import emit_stream_excerpts as trial
from research import grade_stream_dialogue as earlier
from research import stream_excerpt_controls as controls
from research import stream_excerpt_panel as panel
from research import stream_excerpt_sources as docs
from research.emit_stream_foreign import fingerprint
from research.emit_stream_inline import cpu, receipt
from research.grade_stream_entry_pairs import norm
from research.grade_stream_history import fields, INVALID
from research.stream_complete_sentences import facts
from research.stream_exam_kit import save_rows
from research.stream_history_pairs import h
from research.stream_legend import read, write, sha

RESULT = panel.OUT / "result.json"
PRIVATE = panel.HERE / "graded"
ARM = trial.ARMS
LANGS = ("en", "zh")
POLICIES = ("consult", "given", "moved", "donor")
SEED = 848103
REPEATS = 10000


def fixed():
    return {
        str(k): sha(k)
        for k in (
            "research/grade_stream_excerpts.py",
            "research/grade_stream_dialogue.py",
            "research/grade_stream_history.py",
            "research/grade_stream_illustrated.py",
            "research/grade_stream_entry_pairs.py",
            "research/stream_complete_sentences.py",
            "research/emit_stream_foreign.py",
            "radial/stream_shelf.py",
            panel.REPORT,
            controls.REPORT,
            panel.previous.REPORT,
        )
    }


def restore_answer(joint, call, prompt, indices, images, limit):
    entry = Bound(tuple(prompt), (), tuple(indices))
    assert call["length"] == len(prompt)
    assert call["prompt"] == fingerprint(joint.code, entry)
    n = min(limit, 1024 - len(prompt) + 1)
    seq = call["actions"]
    assert (
        n < 1 and not seq
        if call["stop"] == "capacity"
        else 1 <= len(seq) <= n and (call["stop"] == "eos" or len(seq) == n)
    )
    result = earlier.material("native", call, Folio(tuple(images)), joint, None)
    assert all(0 <= k < len(images) for k in result["addresses"])
    return result


def unpack(joint, arm, release, trace, folder):
    """Resolve actual lookups. Every text and drawing is decoded from the action tape."""
    requests, records, pages, original = release
    visits, additional, answers, extra = trace
    prompts = original + additional
    root = trial.locations(arm)[1]
    idx = {}
    prepared = []
    for j, record in enumerate(pages + extra):
        path = docs.FOLDER if j < len(pages) else root
        cells = docs.reopen(joint, path, record["sha"])
        line, images = docs.inspect(cells)
        assert [g.digest for g in images] == record["bank"]
        indices = tuple(idx.setdefault(g.digest, len(idx)) for g in images)
        prepared.append((line, indices, images))
    keys = []
    ask = []
    physical = {}
    titles = []
    stack, books = docs.openbooks()
    with stack:
        for i, (request, visit) in enumerate(zip(requests, visits, strict=True)):
            query = docs.reopen(joint, docs.FOLDER, request["packet"]).project()
            ask.append(query)
            expected = bind_plain(joint.alphabet.encode, query, title=True)
            call = visit["call"]
            assert visit["index"] == request["index"] == call["id"] == i
            assert tuple(request["lookup"]) == expected.prompt
            name = restore_answer(joint, call, expected.prompt, (), [], 96)
            literal = name["raw"] if name["valid"] and name["stop"] == "eos" else None
            assert visit["selection"] == literal
            record = records[request["article"]]
            shelf = books[record["repository"]]
            found = shelf.lookup(literal)
            actual = h(found.text()) if found else None
            assert visit["record"] == actual
            same = actual == record["record"]
            assert visit["equivalent"] == same
            a = visit["article"]
            assert (a == record["given"]) if same else a >= len(pages)
            assert (pages + extra)[a]["record"] == actual
            if a not in physical:
                artwork = portfolio(found) if found else ()
                reference = panel.previous.views(shelf, artwork) if artwork else ()
                assert [earlier.picture(g) for g in reference] == [
                    earlier.picture(g) for g in prepared[a][2]
                ]
                physical[a] = actual
            assert physical[a] == actual
            keys.append((same, literal))
            titles.append(name)
    complete = {}
    written = []
    for j, (request, call) in enumerate(zip(prompts, answers, strict=True)):
        i = request["index"]
        key = i, request["view"]
        page = request["article"]
        spec = requests[i]
        article = spec["article"]
        if key[1] == "donor":
            assert spec["set"] == "history"
            assert page == records[(article + 1) % sum(rec["new"] for rec in records)]["given"]
        elif key[1] == "consult":
            assert j >= len(original) and not visits[i]["equivalent"] and page == visits[i]["article"]
        else:
            assert page == records[article][key[1]]
        assert call["id"] == j and key not in complete
        line, indices, images = prepared[page]
        args = bind_page(joint.alphabet.encode, ask[i], line)
        assert tuple(request["prompt"]) == args.prompt
        cap = 112 if spec["set"] in ("dev", "test") else 256
        decoded = restore_answer(joint, call, args.prompt, indices, images, cap)
        complete[key] = j
        written.append(decoded)
        if (j + 1) % 512 == 0:
            print(arm, j + 1, "replayed", flush=True)
    for i, (request, visit) in enumerate(zip(requests, visits, strict=True)):
        if visit["equivalent"]:
            assert (i, "consult") not in complete
            complete[i, "consult"] = complete[i, "given"]
        assert all(
            (i, k) in complete for k in (POLICIES if request["set"] == "history" else POLICIES[:2])
        )
    assert len(complete) == len(original) + len(visits)
    s = save_rows(
        folder / (arm + ".jsonl.gz"),
        (
            dict(phase=phase, id=i, **r)
            for phase, rows in (("title", titles), ("reply", written))
            for i, r in enumerate(rows)
        ),
    )
    summary = dict(
        titles=len(titles),
        replies=len(written),
        logical=len(complete),
        images=sum(len(a["images"]) for a in written),
        title_stops=dict(Counter(r["stop"] for r in titles)),
        reply_stops=dict(Counter(r["stop"] for r in written)),
        cells=sum(r["cells"] for r in titles + written),
        ledger=s,
    )
    return ask, keys, written, complete, summary


def verifiable():
    selected, qs = panel.sources(controls.PANEL)
    aux, qa = controls.inputs(docs.training.CONTROLS)
    _, repeat, _ = docs.old.projections(docs.ORIGINAL)
    assert sha(panel.ANSWER) == selected["protected"] and sha(controls.KEY) == aux["references"]
    main = read(panel.ANSWER)
    checks = read(controls.KEY)
    stack, db = docs.openbooks()
    with stack:
        for j, (item, v) in enumerate(zip(main, selected["roster"], strict=True)):
            assert item["index"] == j and all(item[k] == v[k] for k in item if k in v)
            p = db["fit"].lookup(item["head"])
            assert item["family"] == p.group and item["record"] == h(p.text())
            assert [asdict(f) for f in facts(p)] == [item[k] for k in ("tone", "meaning", "origin")]
            assert item["clipped"] == item["origin"]["shortened"]
            pics = panel.previous.views(db["fit"], portfolio(p))
            assert [g.digest for g in pics] == item["pictures"]
        voc = controls.StreamCodec.load(panel.edition.CODEC)
        for j, (item, v) in enumerate(zip(checks, aux["roster"], strict=True)):
            assert item["index"] == j and all(item[k] == v[k] for k in item if k in v)
            p = db[item["part"]].lookup(item["head"])
            assert item["family"] == p.group and item["record"] == h(p.text())
            assert [k["reference"] for k in controls.old.pair(p, item["group"], voc)] == item["values"]
    old = earlier.sources()
    assert len(set(x["family"] for x in main)) == len(main) == 320
    return (qs, main), (qa, checks), (repeat, old)


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def quote(value):
    return clean(value["body"] + " [" + str(value["section"]) + "]")


def contains_spellings(need, have):
    a, b = fields(need), fields(have)
    return bool(a) and any(b[i : i + len(a)] == a for i in range(len(b) - len(a) + 1))


def history(spec, which, response, entry):
    """Do not turn a winning donor copy into a correct consultation."""
    a, b = (spec["meaning"], spec["origin"])[:: 1 if which == 0 else -1]
    raw = response["raw"] or ""
    text = clean(raw)
    line = (raw.splitlines() or [""])[0]
    name = spec["head"] in line
    tone = contains_spellings(spec["tone"]["body"], line)
    ended = response["stop"] == "eos"
    valid = response["valid"]
    asked = quote(a) in text
    opposite = quote(b) in text
    excerpt = clean(a["body"]) in text
    present = name and tone and ended and valid
    cited = asked and not opposite and ended and valid
    images = response["images"]
    physical = images == spec["pictures"] and not INVALID.search(raw)
    return dict(
        entry=entry,
        head=name,
        tone=tone,
        valid=valid,
        eos=ended,
        clip=response["stop"] in ("cap", "capacity"),
        named=present,
        images=bool(images),
        pictures=physical,
        requested=asked,
        other=opposite,
        both=asked and opposite,
        other_only=opposite and not asked,
        excerpt=excerpt,
        only=cited,
        words=entry and cited,
        no_pictures=entry and present and cited,
        timeline=entry and present and physical,
        full=present and physical and cited,
        main=entry and present and physical and cited,
    )


def dictionary(spec, which, response, entry):
    text = norm(response["raw"] or "")
    good = response["valid"] and response["stop"] == "eos"
    target = norm(spec["values"][which])
    competing = norm(spec["values"][1 - which])
    assert target and target != competing
    return dict(
        entry=entry,
        valid=response["valid"],
        eos=response["stop"] == "eos",
        clip=response["stop"] in ("cap", "capacity"),
        value=good and text == target,
        other=good and text == competing,
        contains=good and entry and target in text,
        main=good and entry and text == target,
    )


def score(release, unpacked, keys):
    requests = release[0]
    (qs, main), (qa, checks), (repeat, old) = keys
    assert len(requests) == len(qs) + len(qa) + len(repeat)
    ledger = []
    for arm, (ask, titles, written, index, _) in unpacked.items():
        for i, (r, word, (same, literal)) in enumerate(zip(requests, ask, titles, strict=True)):
            s = r["set"]
            if s == "history":
                a = qs[i]
                who = main[i // 4]
                j = who["index"]
                z, t = divmod(i % 4, 2)
                assert a["article"] == j == r["article"] and a["task"] == t and a["language"] == z
                group = dict(prior=who["prior"], clipped=who["clipped"], pictures=len(who["pictures"]))
            elif s == "order":
                k = i - len(qs) - len(qa)
                a = repeat[k]
                j = a["index"]
                z, t = a["language"], int(a["reverse"])
                who = old[j][0]
                assert k == 4 * j + 2 * z + t and r["article"] == j + len(main) + len(checks)
                group = {}
            else:
                k = i - len(qs)
                a = qa[k]
                j, t = divmod(k, 2)
                who = checks[j]
                z = LANGS.index(a["language"])
                assert a["article"] == j == r["article"] - len(main) and a["part"] == s == who["part"]
                group = dict(collection=who["group"])
            assert a["question"] == word and who["record"] == release[1][r["article"]]["record"]
            for mode in POLICIES if s == "history" else POLICIES[:2]:
                reply = index[i, mode]
                answer = written[reply]
                entry = same if mode == "consult" else mode != "donor"
                if s == "history":
                    grade = history(who, t, answer, entry)
                elif s == "order":
                    detail = earlier.score("native", "intact", a, old[j], answer, None)
                    grade = dict(
                        main=detail["main"] and entry,
                        entry=entry,
                        images=detail["pictures"],
                        named=detail["language"],
                        cited=entry and detail["full_statement"],
                        valid=detail["valid"],
                        eos=detail["ended"],
                        clip=not detail["ended"],
                    )
                else:
                    grade = dictionary(who, t, answer, entry)
                if mode == "consult":
                    grade["title"] = literal == who["head"]
                ledger.append(
                    dict(
                        arm=arm,
                        selection=mode,
                        cohort=s,
                        question=i,
                        family=j,
                        language=z,
                        task=t,
                        reply=reply,
                        grade=grade,
                        **group,
                    )
                )
    return ledger


def resamples(n):
    return np.random.Generator(np.random.PCG64(SEED)).integers(0, n, (REPEATS, n))


def pair_score(group, metric):
    b = np.array([r["grade"][metric] for r in group], bool)
    return b.reshape(-1, 2)


def dictionary_counts(r):
    answers = {}
    for m in r[0]["grade"]:
        pair = pair_score(r, m)
        answers[m] = dict(
            replies=earlier.rate(pair.flatten()),
            both=earlier.rate(pair.all(1)),
            either=earlier.rate(pair.any(1)),
            language={
                lang: earlier.rate([row["grade"][m] for row in r if row["language"] == z])
                for z, lang in enumerate(LANGS)
            },
        )
    return answers


def comparison(a, b, draws):
    return {lang: earlier.effect(a[:, z], b[:, z], draws) for z, lang in enumerate(LANGS)}


def illustrated_counts(r):
    assert len(r) % 4 == 0 and all(
        r[4 * k + 2 * z + t]["language"] == z
        and r[4 * k + 2 * z + t]["task"] == t
        and r[4 * k + 2 * z + t]["family"] == r[4 * k]["family"]
        for k in range(len(r) // 4)
        for z in range(2)
        for t in range(2)
    )
    assert len(set(d["family"] for d in r)) == len(r) // 4
    ans = {}
    for metric in r[0]["grade"]:
        x = pair_score(r, metric).reshape(-1, 2, 2)
        c = earlier.report(x)
        c["by_question"] = c.pop("order")
        ans[metric] = c
    return ans


def changes(groups, illustrated):
    count = {}
    change = {}
    both = {}
    for (arm, view), rows in groups.items():
        n = len(rows) // (4 if illustrated else 2)
        assert all(
            a["family"] == b["family"] and {a["task"], b["task"]} == {0, 1}
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        )
        assert len({r["family"] for r in rows}) == n
        count.setdefault(arm, {})[view] = (illustrated_counts if illustrated else dictionary_counts)(
            rows
        )
        both[arm, view] = pair_score(rows, "main").all(axis=1).reshape(n, -1)
    draws = resamples(n)
    for view in count["prior"]:
        a = both["continued", view]
        b = both["prior", view]
        assert [x["question"] for x in groups["continued", view]] == [
            x["question"] for x in groups["prior", view]
        ]
        change[view] = (
            comparison(a, b, draws) if illustrated else earlier.effect(a[:, 0], b[:, 0], draws)
        )
    shifts = {}
    if illustrated and ("prior", "moved") in groups:
        for arm in ARM:
            shifts[arm] = {
                v: comparison(both[arm, v], both[arm, "given"], draws) for v in ("moved", "consult")
            }
    return dict(families=n, counts=count, delta=change, versus_given=shifts)


def summarize(ledger):
    outputs = {}
    for cohort in ("history", "dev", "test", "order"):
        obs = [d for d in ledger if d["cohort"] == cohort]
        policies = POLICIES if cohort == "history" else POLICIES[:2]

        def pick(condition):
            return {
                (arm, v): [r for r in obs if r["arm"] == arm and r["selection"] == v and condition(r)]
                for v in policies
                for arm in ARM
            }

        summary = changes(pick(lambda r: True), cohort in ("history", "order"))
        if cohort == "history":
            filters = dict(
                old=lambda r: r["prior"],
                new=lambda r: not r["prior"],
                cut=lambda r: r["clipped"],
                complete=lambda r: not r["clipped"],
                one=lambda r: r["pictures"] == 1,
                many=lambda r: r["pictures"] > 1,
            )
            for label, func in filters.items():
                if not any(map(func, obs)):
                    continue
                selected = pick(func)
                summary.setdefault("slices", {})[label] = changes(
                    {k: v for k, v in selected.items() if k[1] == "consult"}, True
                )
        elif cohort != "order":
            by_group = {}
            for name in sorted(set(r["collection"] for r in obs)):
                sample = pick(lambda r: r["collection"] == name)
                by_group[name] = changes({k: v for k, v in sample.items() if k[1] == "consult"}, False)
            summary["collections"] = by_group
        outputs[cohort] = summary
    return outputs


def can_serve(metrics):
    flags = {}
    primary = metrics["history"]

    def enough(a, b, n):
        return (b - a) * 100 <= n * 5

    for lang in LANGS:
        r = primary["counts"]["continued"]
        n = primary["families"]
        flags[lang + "_gain"] = primary["delta"]["consult"][lang]["interval"][0] > 0
        flags[lang + "_rate"] = 100 * r["consult"]["main"]["both"][lang]["right"] >= 70 * n
        flags[lang + "_picture_reversal"] = enough(
            r["moved"]["main"]["both"][lang]["right"], r["given"]["main"]["both"][lang]["right"], n
        )
        x = metrics["order"]

        def rate(arm):
            return x["counts"][arm]["given"]["main"]["both"][lang]["right"]

        flags[lang + "_earlier_order"] = enough(rate("continued"), rate("prior"), x["families"])
    for s in ("dev", "test"):
        p = metrics[s]

        def rate(arm):
            return p["counts"][arm]["consult"]["main"]["both"]["right"]

        flags[s + "_two_values"] = enough(rate("continued"), rate("prior"), p["families"])
    return dict(checks=flags, eligible=all(flags.values()), requires_interactive_check=True)


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert not RESULT.exists() and not PRIVATE.exists() and __debug__
    bindings = fixed()
    meta, release, traces = trial.verified(pin)
    joint = docs.language()[1]
    with TemporaryDirectory(dir=panel.HERE) as tmp:
        folder = Path(tmp)
        unpacked = {arm: unpack(joint, arm, release, traces[arm], folder) for arm in ARM}
        verification = {arm: r[-1] for arm, r in unpacked.items()}
        # No gold answers until both physical traces have been restored and verified.
        keys = verifiable()
        grades = score(release, unpacked, keys)
        storage = save_rows(folder / "ledger.jsonl.gz", grades)
        metrics = summarize(grades)
        decision = can_serve(metrics)
        assert len(grades) == 2 * (4 * 1280 + 2 * (1024 + 384)) and fixed() == bindings
        report = dict(
            bindings=bindings,
            freeze=pin,
            train=meta["candidate"],
            bootstrap=dict(seed=SEED, repeats=REPEATS),
            replay=verification,
            grades=storage,
            n=len(grades),
            metrics=metrics,
            decision=decision,
            cost=receipt(cg, t),
        )
        folder.rename(PRIVATE)
    write(RESULT, report)
    print("sealed", sha(RESULT), decision, report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
