"""Score both requested orders together. The private archive keeps complete replies."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import time

import numpy as np

from radial.stream_consult import INDEX
from radial.stream_edition import bind_plain, portfolio
from radial.stream_exchange import dumps, loads
from radial.stream_factor_code import VisualChannel
from radial.stream_folio import Folio
from radial.stream_foreign_words import output as mixed_output
from radial.stream_local_words import realize
from radial.stream_output import output
from radial.stream_partner import request, ENTRIES, STOPS, CONTENT
from research import emit_stream_dialogue as trial
from research import grade_stream_illustrated as earlier
from research import stream_dialogue_panel as panel
from research import stream_dialogue_inputs as sheets
from research import grade_stream_foreign as previous
from research import grade_stream_foreign_extension as extension
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows

ARMS = trial.ARMS
LANGUAGES = ("en", "zh")
TASKS = ("hand", "part", "whole")
CODES = (*sheets.LAYOUTS, "common")
FREE = ("compact",)
RESULT = sheets.OUT / "result.json"
PRIVATE = sheets.LOCAL / "grade"
DRAWS = 10000
SEED = 842014
FORMER = "77ab77dc9260097fb0455c4e842e8866714a96399af406f0c27a367887349ae0"
EXTENDED = "5250495678b427bd966f808479a327b966eeda7baad8093586665c264043366e"
GRADERS = (
    "research/grade_stream_dialogue.py",
    "research/grade_stream_history.py",
    "research/grade_stream_illustrated.py",
    "research/grade_stream_foreign.py",
    "research/grade_stream_foreign_extension.py",
    "radial/stream_weave.py",
    "research/stream_edition_data.py",
)


def signed():
    if sha(previous.RESULT) != FORMER or sha(extension.RECEIPT) != EXTENDED or not __debug__:
        raise ValueError("Earlier checks have changed")
    return {k: sha(k) for k in GRADERS} | {
        str(previous.RESULT): FORMER,
        str(extension.RECEIPT): EXTENDED,
    }


def rows(arm, name):
    info, place = trial.locations(arm)
    return load_rows(place / (name + ".jsonl.gz"), read(info)["files"][name])


def picture(g):
    return g.width, g.height, g.rgba


def material(arm, record, bank, native, other):
    a = tuple(record["actions"])
    if record["stop"] == "capacity":
        assert not a
        return dict(
            stop="capacity",
            pixels=None,
            addresses=[],
            images=[],
            raw=None,
            valid=False,
            projection=None,
            packet=None,
            cells=0,
        )
    if arm == "native":
        r = realize(native, bank, a)
    else:
        r = mixed_output(other, native, bank, a, handles=arm == "handles")
    if r.stop != record["stop"] or r.actions != a:
        raise ValueError("Changed stop or trajectory")
    archive = dumps(native.encode(r.visual))
    v = native.read(loads(archive, native))
    assert v.cells.fingerprint == r.visual.fingerprint
    assert all(picture(x) == picture(y) for x, y in zip(r.visual.cells, v.cells.cells, strict=True))
    # Recover copies by actual address in the original page. Anonymous UTF-8
    # fragments without a complete spelling can survive too. Do not count those.
    identity = {picture(x): j for j, x in enumerate(bank.cells)}
    observed = [
        identity[picture(v.cells.cells[i])]
        for i, _ in v.objects
        if picture(v.cells.cells[i]) in identity
    ]
    if observed != list(r.addresses):
        raise ValueError("Output has an untracked source glyph")
    return dict(
        stop=r.stop,
        pixels=r.visual.fingerprint,
        addresses=r.addresses,
        images=[bank.cells[j].digest for j in observed],
        raw=r.raw,
        valid=r.valid_utf8,
        projection=r.projection,
        packet=panel.h(archive),
        cells=len(r.visual),
    )


def stock(call, question, other, *, select):
    ask = request(other, (question,), system=INDEX if select else "")
    assert tuple(call["prompt"]) == ask.ids
    seq = tuple(call["actions"])
    assert not any(k >= CONTENT for k in seq[:-1]) and 0 < len(seq) <= (36 if select else 256)
    local = "eos" if seq[-1] in STOPS else ("control" if seq[-1] >= CONTENT else "cap")
    assert call["stop"] == local
    result = output(other, seq, local, entries=ENTRIES)
    assert call["text"] == result.text and call["valid"] == result.valid_utf8
    assert call["visual"] == result.visible.fingerprint
    return dict(
        stop=local,
        raw=result.text,
        valid=result.valid_utf8,
        projection=result.text,
        pixels=result.visible.fingerprint,
        addresses=[],
        images=[],
        cells=len(result.visible),
        packet=None,
    )


def check_titles(native, other, questions, visits, roster):
    fallback = {}
    partner = VisualChannel(other.alphabet)
    with panel.reader() as lib:
        for i, (question, choice) in enumerate(zip(questions, visits, strict=True)):
            query = question["question"]
            for name in trial.lookup.SOURCES:
                v = choice[name]
                if name == "common":
                    stock(v, query, partner, select=True)
                    key = (v["text"] or "").strip() if v["stop"] == "eos" else ""
                    if key == "-" or not key.isprintable() or len(key) > 96:
                        key = ""
                else:
                    b = bind_plain(native.alphabet.encode, query, title=True)
                    assert tuple(v["prompt"]) == b.prompt
                    r = realize(native, Folio(()), v["actions"])
                    assert v["valid"] == r.valid_utf8 and v["text"] == r.raw
                    assert v["stop"] == r.stop and v["visual"] == r.visual.fingerprint
                    key = r.raw if r.stop == "eos" and r.valid_utf8 else None
                assert key == v["key"]
                p = lib.lookup(key) if key else None
                assert (panel.h(p.text()) if p else None) == v["record"]
                if v["projection"] is None:
                    assert p is None and name == "common"
                    fallback[i] = stock(v["fallback"], query, partner, select=False)
                else:
                    row = roster[v["projection"]]
                    if p is not None and portfolio(p):
                        assert row["bank"] == [g.digest for g in panel.views(lib, portfolio(p))]
                    assert row["question"] == question["sha"] and "fallback" not in v
    return fallback


def confirm_panel(i, selection, expected, head, images):
    """The public roster also has the four question hashes. Rebuild those here."""
    order = sorted(
        range(len(images)), key=lambda j: panel.h("dialogue/842001/" + head + "/" + images[j]["stage"])
    )[:2]
    assert expected["index"] == i and expected["order"] == order
    visible = {
        k: v for k, v in expected.items() if k not in ("head", "family", "pronunciation", "statement")
    }
    checks = []
    for lang in (0, 1):
        k = (i + 3 * lang) % 8
        for rev in (0, 1):
            a, b = [panel.CAPTIONS[images[j]["stage"]][lang] for j in (order[::-1] if rev else order)]
            prompt = panel.FRAMES[lang][k].format(c=head, a=a, b=b)
            checks.append(
                dict(
                    example=4 * i + 2 * lang + rev,
                    index=i,
                    language=lang,
                    form=k,
                    reverse=rev,
                    sha=panel.h(prompt),
                )
            )
    assert selection == dict(**visible, queries=checks)


def sources():
    evidence = read(panel.REPORT)
    if sha(panel.KEY) != evidence["protected"]:
        raise ValueError("Changed reading key")
    key = read(panel.KEY)
    result = []
    with panel.reader() as library:
        for i, (expected, selection) in enumerate(zip(key, evidence["panel"], strict=True)):
            p = library.lookup(expected["head"])
            tone, origin, _ = panel.edition.references(p)
            confirm_panel(i, selection, expected, p.head, portfolio(p))
            assert p.group == expected["family"] and panel.h(p.text()) == expected["record"]
            assert (p.head, tone.text, origin.quote()) == (
                expected["head"],
                expected["pronunciation"],
                expected["statement"],
            )
            assert [g.digest for g in panel.views(library, portfolio(p))] == expected["images"]
            result.append((expected, p, origin))
    return result


def correct(query, layout, images, order):
    # Restore caption identity under reordering and follow the picture
    # at that caption on a page with the wrong pictures substituted.
    delta = int(layout == "substitute")
    take = order[::-1] if query["reverse"] else order
    return [images[(j + delta) % len(images)] for j in take]


def score(arm, layout, q, label, answer, title):
    spec, page, fact = label
    slots = answer["images"]
    words = (answer["projection"] if arm == "handles" else answer["raw"]) or ""
    goal = correct(q, layout, spec["images"], spec["order"])
    matched = title["record"] == spec["record"] if title is not None else True
    key = title["key"] if title is not None else None
    written = bool(answer["valid"])
    tone = bool(written and set(earlier.fields(words)) & set(earlier.fields(spec["pronunciation"])))
    name = bool(written and spec["head"] in words)
    invalid = bool(earlier.INVALID.search(words))
    complete = answer["stop"] == "eos"
    painted = len(slots) == 2 and slots == goal and not invalid
    main = name and tone and complete and written and painted
    cite = earlier.citations(page, words) if written else []
    text = earlier.text(words)
    quotation = earlier.text(fact.text) in text
    primary = (fact.field, fact.section) in cite
    return dict(
        title=key == spec["head"] if title is not None else False,
        entry=matched,
        retrieved=bool(matched and (title is None or title["key"] == spec["head"])),
        name=name,
        tone=tone,
        valid=written,
        ended=complete,
        invalid_mark=invalid,
        two=len(slots) == 2,
        first=slots[:1] == goal[:1],
        second=slots[1:2] == goal[1:],
        reversed=slots == goal[::-1],
        pictures=painted,
        language=name and tone and complete and written,
        literal=main,
        main=main and matched,
        cited=bool(cite and matched),
        statement=bool(matched and written and quotation),
        numbered_statement=bool(matched and primary),
        full_statement=bool(main and matched and primary),
        grounded=bool(main and matched and cite),
        construction=bool(main and matched and any(k != "hint" for k, _ in cite)),
    )


def articles(input_data, folder, native, other):
    questions, roster, visits = input_data
    fallback = check_titles(native, other, questions, visits, roster)
    catalog = sources()
    outputs = {}
    totals = {}
    for arm in ARMS:
        plan = trial.pages(roster, visits, arm)
        index, cells = trial.recover(native, roster, plan)
        intended = trial.requests(roster, plan, index, arm)
        channel = native if arm == "native" else other
        replies = {}
        for j, p, journal in zip(plan, intended, rows(arm, "articles"), strict=True):
            assert journal["id"] == j and len(p.prompt) == journal["length"] and not p.target
            assert journal["prompt"] == trial.compare.fingerprint(channel.code, p)
            length = min(256, (1024 if arm == "native" else 2048) - len(p.prompt) + 1)
            assert (
                length < 1
                if journal["stop"] == "capacity"
                else (
                    0 < len(journal["actions"]) <= length
                    and (journal["stop"] == "eos" or len(journal["actions"]) == length)
                )
            )
            bank = Folio(tuple(cells[i] for i in p.objects))
            replies[j] = material(arm, journal, bank, native, other)
            if not (j + 1) % 512:
                print(arm, j + 1, flush=True)
        outputs[arm] = replies
        totals[arm] = dict(
            prompts=len(plan),
            pictures=sum(len(v["images"]) for v in replies.values()),
            cells=sum(v["cells"] for v in replies.values()),
            **Counter(v["stop"] for v in replies.values()),
        )
    roster_grades = []
    for i, query in enumerate(questions):
        label = catalog[query["index"]]
        for arm in ARMS:
            for layout in CODES + (FREE if arm == "native" else ()):
                pick = visits[i][layout] if layout in trial.lookup.SOURCES else None
                key = pick["projection"] if pick else 3 * i + sheets.LAYOUTS.index(layout)
                answer = outputs[arm][key] if key is not None else fallback[i]
                grade = score(arm, layout, query, label, answer, pick)
                roster_grades.append(
                    dict(
                        example=i,
                        index=query["index"],
                        language=query["language"],
                        reverse=query["reverse"],
                        form=query["form"],
                        arm=arm,
                        layout=layout,
                        projection=key,
                        record=label[0]["record"],
                        source=label[2].source,
                        field=label[2].field,
                        grade=grade,
                    )
                )
    ledger = save_rows(folder / "articles.jsonl.gz", roster_grades)
    replies = save_rows(
        folder / "rendered.jsonl.gz",
        (dict(arm=a, key=k, **v) for a, group in outputs.items() for k, v in group.items()),
    )
    return roster_grades, dict(grades=ledger, replies=replies), totals


def effect(a, b, draws):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    gap = a - b
    delta = gap.mean()
    lo, hi = np.percentile(gap[draws].mean(axis=1), [2.5, 97.5])
    return dict(
        n=len(a),
        left=float(a.mean()),
        right=float(b.mean()),
        delta=float(delta),
        positive=int((gap > 0).sum()),
        negative=int((gap < 0).sum()),
        interval=[float(lo), float(hi)],
    )


def rate(x):
    return dict(n=len(x), right=int(np.sum(x)), fraction=float(np.mean(x)))


def report(x):
    assert x.ndim == 3 and x.shape[1:] == (2, 2)
    both = x.all(2)
    return dict(
        replies=rate(x.ravel()),
        order={lang: [rate(x[:, i, j]) for j in (0, 1)] for i, lang in enumerate(LANGUAGES)},
        both={lang: rate(both[:, i]) for i, lang in enumerate(LANGUAGES)},
        either={lang: rate(x[:, i].any(-1)) for i, lang in enumerate(LANGUAGES)},
        jointly=rate(both.all(1)),
    )


def arrows(a, b, draws):
    x = a.all(2)
    y = b.all(2)
    out = {lang: effect(x[:, i], y[:, i], draws) for i, lang in enumerate(LANGUAGES)}
    out["equal"] = effect(x.mean(-1), y.mean(-1), draws)
    out["joint"] = effect(x.all(-1), y.all(-1), draws)
    lo = min(out[k]["interval"][0] for k in LANGUAGES)
    out.update(parity=bool(lo > -0.03), superior=bool(lo > 0))
    return out


def compare_articles(ledger):
    by = defaultdict(dict)
    for r in ledger:
        key = r["arm"], r["layout"]
        assert r["example"] == r["index"] * 4 + r["language"] * 2 + r["reverse"]
        assert r["example"] not in by[key]
        by[key][r["example"]] = r
    assert set(by) == {(arm, layout) for arm in ARMS for layout in CODES} | {("native", "compact")}
    counts = {}
    data = {}
    sources_by_arm = {}
    for (arm, layout), group in by.items():
        assert sorted(group) == list(range(1024))

        def array(metric):
            return np.array([group[i]["grade"][metric] for i in range(1024)], bool).reshape(256, 2, 2)

        fields = tuple(group[0]["grade"])
        data[arm, layout] = {k: array(k) for k in fields}
        counts.setdefault(arm, {})[layout] = {k: report(data[arm, layout][k]) for k in fields}
        who = defaultdict(list)
        for i in range(256):
            name = group[4 * i]["source"]
            assert all(group[4 * i + t]["source"] == name for t in range(4))
            who[name].append(i)
        sources_by_arm.setdefault(arm, {})[layout] = {
            src: {
                k: report(data[arm, layout][k][ix])
                for k in ("main", "grounded", "full_statement", "construction")
            }
            for src, ix in who.items()
        }
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, 256, (DRAWS, 256))
    effects = {}
    for layout in CODES:
        for pair in (
            ("direct", "handles"),
            ("direct", "native"),
            ("small", "direct"),
            ("small", "handles"),
            ("handles", "native"),
        ):
            a, b = pair
            effects.setdefault(layout, {})[a + "-" + b] = {
                metric: arrows(data[a, layout][metric], data[b, layout][metric], draws)
                for metric in ("main", "grounded", "pictures", "full_statement")
            }
    effects["changes"] = {}
    for arm in ARMS:
        changes = {}
        for layout in ("reverse", "substitute", "common"):
            c = arrows(data[arm, layout]["main"], data[arm, "intact"]["main"], draws)
            # If only the pictures move, does the system actually return both
            # new pixel choices, regardless of language or termination?
            simultaneous = data[arm, layout]["pictures"] & data[arm, "intact"]["pictures"]
            c["both_layouts"] = report(simultaneous)
            changes[layout] = c
        effects["changes"][arm] = changes
    return counts, effects, sources_by_arm


def cluster(a, b, labels, draws, languages=None):
    # One resample for all contrasts in this stratum. In parallel passages
    # the original article is the common cluster for both languages.
    unique, idx = np.unique(labels, return_inverse=True)
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(unique)
    masks = (
        [np.ones(len(diff), dtype=bool)]
        if languages is None
        else [np.asarray(languages) == lang for lang in LANGUAGES]
    )
    effects = []
    samples = []
    for mask in masks:
        total = np.bincount(idx[mask], minlength=n)
        gain = np.bincount(idx[mask], weights=diff[mask], minlength=n)
        denom = total[draws].sum(-1)
        if denom.min() == 0:
            raise ValueError("No language in bootstrap sample")
        effects.append(float(diff[mask].mean()))
        samples.append(gain[draws].sum(-1) / denom)
    return dict(
        groups=n,
        n=len(labels),
        delta=float(np.mean(effects)),
        interval=np.percentile(np.mean(samples, axis=0), [2.5, 97.5]).tolist(),
    )


def before():
    primary = read(previous.RESULT)
    full = read(extension.RECEIPT)
    assert full["first"] == FORMER and primary["frozen"]
    results = {}
    for row in load_rows(previous.ROWS, primary["rows"]):
        if row["task"] == "reading":
            results[row["id"]] = row["scores"]["direct"]["whole"]
    for row in load_rows(extension.LEDGER, full["ledger"]):
        if row["variant"] == "different":
            results[row["id"]] = row["scores"]["direct"]["hit"]
    assert len(results) == 2004
    return results


def regression(ledger):
    rng = np.random.Generator(np.random.PCG64(SEED))
    out = {}
    for task, size, classes, right in zip(
        TASKS, (980, 512, 512), (49, 28, 28), (365, 347, 480), strict=True
    ):
        part = [r for r in ledger if r["task"] == task]
        assert len(part) == size
        labels = [r["cluster"] for r in part]
        assert len(set(labels)) == classes
        draws = rng.integers(0, classes, (DRAWS, classes))
        languages = [r["lang"] for r in part] if task != "hand" else None
        table = {}
        for method in part[0]["scores"]:
            a = [r["scores"][method] for r in part]
            ref = [r["scores"]["parent"] for r in part]
            table[method] = dict(
                **rate(a),
                change=cluster(a, ref, labels, draws, languages),
                languages={
                    k: rate([r["scores"][method] for r in part if r["lang"] == k]) for k in LANGUAGES
                },
            )
            if method in trial.fit.VARIANTS:
                table[method]["presence"] = cluster(
                    a, [r["scores"][method + "-hidden"] for r in part], labels, draws, languages
                )
        assert table["parent"]["right"] == right
        out[task] = table
    return out


def transfer(native, other, folder):
    panel_info, indices = trial.tests()
    glyphs, docs = trial.compare.raw_input(panel_info, indices)
    reused = before()
    assert sorted(reused) == indices
    key = {k["id"]: k for k in load_rows(trial.repeat.KEY, panel_info["private"]) if k["id"] in reused}
    joined = {}
    for i in indices:
        t = key[i]
        if t["task"] == "hand":
            assert t["variant"] == "different"
            task = "hand"
        else:
            assert t["task"] == "reading"
            task = t["variant"][:-1]
            assert task in ("part", "whole")
        joined[i] = dict(
            id=i,
            task=task,
            cluster=t["cluster"],
            lang=t["language"],
            scores=dict(parent=reused[i]),
            replies={},
            stops={},
        )
    for arm in trial.fit.VARIANTS:
        prompts = trial.compare.make_requests(native, other, docs, arm == "handles")
        for mode in ("visible", "hidden"):
            label = arm + ("-hidden" if mode == "hidden" else "")
            for i, q, r, p in zip(indices, docs, rows(arm, mode), prompts, strict=True):
                bank = Folio(tuple(glyphs[k] for k in q["objects"]))
                a = previous.reconstruct(arm, q, bank, dict(r, source=q["bank"]), p, native, other)
                assert i == r["id"] == q["id"]
                ok = a["stop"] == "eos" and a["bytes_ok"] and a["surface"] == key[i]["expected"]
                if ok:
                    assert a["images"] == key[i]["objects"]
                joined[i]["replies"][label] = a["surface"]
                joined[i]["stops"][label] = a["stop"]
                joined[i]["scores"][label] = ok
            print("transfer", label, flush=True)
    ledger = list(joined.values())
    return regression(ledger), save_rows(folder / "transfer.jsonl.gz", ledger)


def decision(counts, effects, checks):
    passes = {}
    for arm in trial.fit.VARIANTS:
        wins = {}
        for lang in LANGUAGES:
            vals = {key: counts[arm][key]["main"]["both"][lang] for key in CODES}
            assert {r["n"] for r in vals.values()} == {256}
            wins[lang + "-common"] = 100 * vals["common"]["right"] >= 80 * 256
            wins[lang + "-intact"] = 100 * vals["intact"]["right"] >= 90 * 256
            for key in ("reverse", "substitute"):
                wins[lang + "-" + key] = 100 * (vals["intact"]["right"] - vals[key]["right"]) <= 5 * 256
        for task in TASKS:
            prior = checks[task]["parent"]
            wins[task] = 100 * (prior["right"] - checks[task][arm]["right"]) <= 5 * prior["n"]
        passes[arm] = dict(eligible=all(wins.values()), checks=wins)

    def parity(a, b):
        return all(effects[k][a + "-" + b]["main"]["parity"] for k in ("intact", "common"))

    wins = {k for k, v in passes.items() if v["eligible"]}
    choice = None
    if "small" in wins and parity("small", "direct") and parity("small", "handles"):
        choice = "small"
    elif "direct" in wins and (parity("direct", "handles") or "handles" not in wins):
        choice = "direct"
    elif "handles" in wins:
        choice = "handles"
    return dict(arms=passes, provisional=choice, requires_browser=choice is not None)


def main(pin):
    t = time.perf_counter()
    root = sheets.cpu()
    assert not RESULT.exists() and not PRIVATE.exists()
    fixed = signed()
    inputs = trial.opened(pin)
    native, other = trial.compare.lexicons()
    with TemporaryDirectory(dir=sheets.LOCAL) as temp:
        folder = Path(temp)
        ledger, receipts, totals = articles(inputs, folder, native, other)
        count, effects, bins = compare_articles(ledger)
        checks, receipts["transfer"] = transfer(native, other, folder)
        selected = decision(count, effects, checks)
        assert fixed == signed() and sha(trial.SEAL) == pin
        report = dict(
            freeze=pin,
            bindings=fixed,
            ledgers=receipts,
            draws=DRAWS,
            seed=SEED,
            coverage=totals,
            articles=count,
            contrasts=effects,
            sources=bins,
            transfer=checks,
            decision=selected,
            cost=sheets.receipt(root, t),
        )
        folder.rename(PRIVATE)
    write(RESULT, report)
    print("terminal", sha(RESULT), selected, report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
