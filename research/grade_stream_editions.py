"""What survives a change of hand? Count exact source pixels before assessing spelling."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from base64 import b64decode
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

import numpy as np

from research import emit_stream_editions as trial
from research import check_stream_image_pointer as audit
from research import grade_stream_image_pointer as parent
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

source = trial.source
arms = trial.ARMS
SCRIPT = "research/grade_stream_editions.py"
OUT = source.OUT / "result.json"
LEDGER = source.OUT / "questions.jsonl.gz"
CONDITIONS = ("mixed", *source.EDITIONS)


def verify_packets(new, joint, archive, pages):
    """Independent edge recovery, log-sum and pixel check across all new inputs."""
    stat = Counter()
    largest = 0.0
    with ExitStack() as stack:
        files = {k: stack.enter_context((trial.ROOT / k).open("rb")) for k in trial.MEASURED}
        for row in new:
            q, p = trial.fetch(pages, joint, row)
            assert (len(q), len(p)) == tuple(map(len, row["words"]))
            for arm, w in (("native", 160), ("partner", 448)):
                audit.checked(
                    files[arm + ".u8"], row["cells"] * w, row["observations"][arm]["attention"]
                )
            for arm, item in row["arms"].items():
                data = audit.checked(files[arm + ".logits"], len(p) * 384, row["scores"][arm])
                addr, a, b, n, ties = audit.replay(data, len(p))
                stat["laws"] += 1
                stat["addresses"] += n
                stat["ties"] += int(ties > 1)
                if item is None:
                    assert row["observations"][arm]["missing"]
                    stat["missing"] += 1
                    continue
                assert audit.coordinate(b64decode(item["code"], validate=True)) == addr
                largest = max(largest, abs(a - item["probability"]), abs(b - item["runner_up"]))
                wire = archive.read(item["surface"] + ".eqg")
                obs = parent.old.packet(joint, p, item, wire)
                again = source.cases.checked(joint, source.dumps(joint.encode(obs)))
                assert audit.content(again) == audit.content(obs) == audit.content(p)[addr[0] : addr[1]]
                stat["reentered"] += 1
                stat["cells"] += len(obs)
    assert stat["laws"] == 688 * 3 == stat["reentered"] + stat["missing"] and largest < 5e-5
    return dict(stat, max_probability_error=largest)


def substitution(doc, c):
    from hashlib import sha256

    def key(prefix):
        return int(sha256(f"editions/1|{prefix}|{doc}|{c}".encode("utf8")).hexdigest(), 16)

    return key("choose") % 5 == 0, key("sample")


def rederive(bank, chars, questions, item, actual, original):
    """Regenerate the two typesets, independently of the original selection code."""
    doc = item["doc"]
    choices = sorted(bank.rows)
    picked = {}
    for c in set(chars + "".join(questions)):
        keep, index = substitution(doc, c)
        if not keep or c not in bank.rows:
            continue
        k = choices.index(c)
        y = []
        for n in [0, 1]:
            available = bank.rows[choices[(k + n) % len(choices)]]
            i = available[index % len(available)]
            tile, att = bank.glyph(i)
            assert att == item["edits"][c][n]
            y.append((tile.width, tile.height, tile.rgba))
        picked[c] = y
    assert set(picked) == set(item["edits"])
    assert all(actual[k][0] and actual[k][1] for k in source.EDITIONS)
    for side, raw in enumerate([questions[item["slot"]], chars]):
        before = audit.content(original[side])
        for n, version in enumerate(source.EDITIONS):
            after = actual[version][side]
            assert len(after) == len(raw) == len(before)
            for j, (c, tile) in enumerate(zip(raw, audit.content(after), strict=True)):
                expected = picked[c][n] if c in picked else before[j]
                assert tile == expected and (tile != before[j]) == (c in picked)
                if c in picked:
                    assert after.cells[j].text is None
    return set(picked)


def occurrences(s, target):
    i = s.find(target)
    while i >= 0:
        yield i, i + len(target)
        i = s.find(target, i + 1)


def cell_metric(chars, observed, selected):
    ids = [i for i, c in enumerate(chars) if c in selected]
    assert len(observed) == len(chars)
    return dict(all=len(ids), correct=sum(chars[i] == observed[i] for i in ids))


def answer(base, arm, raw, readings, marks, alternatives, picture, baseline):
    targets = {picture[a:b] for t in alternatives for a, b in occurrences(raw, t)}
    assert targets
    y = base["arms"][arm]
    initial = baseline["arms"][arm]
    if y is None:
        return dict(
            valid=False,
            exact=False,
            uses_mark=False,
            reading_exact=False,
            mistaken_mark=False,
            same_address=False,
            changed_return=False,
            first=None,
            length=0,
        )
    left, right = y["left"], y["right"]
    reference = raw[left:right]
    actual = picture[left:right]
    opinion = readings[left:right]
    identical = bool(initial and (initial["left"], initial["right"]) == (left, right))
    marked = any(c in marks for c in reference)
    if identical:
        assert (initial["sha256"] != y["sha256"]) == (marked and base is not baseline)
    assert reference not in alternatives or actual in targets
    return dict(
        valid=True,
        exact=actual in targets,
        uses_mark=marked,
        reading_exact=opinion in alternatives,
        mistaken_mark=any(c in marks and c != a for c, a in zip(reference, opinion, strict=True)),
        same_address=identical,
        changed_return=identical and marked and base is not baseline,
        first=left,
        length=right - left,
    )


def ledger(queries, primary, bank, new, oldgrades, oldanswers, joint):
    sources = source.cases.panel.inputs(source.cases.data.SOURCES)
    history = dict(zh=source.Old(), en=source.Hands())
    assert sha(source.cases.panel.KEY) == read(source.cases.panel.REPORT)["references"]
    labels = read(source.cases.panel.KEY)
    logged = []
    for j, item in enumerate(queries):
        doc, lang, slot, i = (item[k] for k in ("doc", "lang", "slot", "index"))
        article = sources[doc]
        assert article["language"] == lang and article["track"] == "new"
        text = article["context"]
        question = article["questions"][slot]
        request = primary[i]
        assert request["document"] == doc and request["pair"] == slot and request["view"] == "mixed"
        original = source.cases.case(joint, request)
        variants = {k: new[j * 2 + r] for r, k in enumerate(source.EDITIONS)}
        assert all(v["edition"] == k and v["initial"] == i for k, v in variants.items())
        inputs = {k: trial.fetch(bank, joint, r) for k, r in variants.items()}
        changed = rederive(history[lang], text, article["questions"], item, inputs, original)
        chosen = labels[doc]["labels"][slot]
        requires = all(bool(set(s) & changed) for s in chosen)
        available = any(bool(set(s) & changed) for s in chosen)
        obs = dict(
            index=i, doc=doc, lang=lang, slot=slot, needs=requires, available=available, editions={}
        )
        responses = {"mixed": oldanswers[i]} | variants
        files = {"mixed": original} | inputs
        for kind in CONDITIONS:
            p = responses[kind]
            known, seen = p["words"]
            out = obs["editions"][kind] = dict(
                question=cell_metric(question, known, changed),
                passage=cell_metric(text, seen, changed),
                arms={},
            )
            original_picture = audit.content(files[kind][1])
            for a in arms:
                result = answer(p, a, text, seen, changed, chosen, original_picture, responses["mixed"])
                if kind == "mixed":
                    assert result["exact"] == oldgrades[i]["arms"][a]["exact"]
                out["arms"][a] = result
        logged.append(obs)
        if (j + 1) % 80 == 0:
            print("scored", j + 1, flush=True)
    return logged


def contrast(a, b):
    n = len(a)
    d = a.astype(int) - b
    draws = np.random.Generator(np.random.PCG64(125396)).integers(0, n, size=(10000, n))
    arr = d.mean(1)
    lo, hi = np.quantile(arr[draws].mean(1), [0.025, 0.975])
    return dict(
        change=float(arr.mean()),
        interval=[float(lo), float(hi)],
        gain=int((d > 0).sum()),
        loss=int((d < 0).sum()),
    )


def summary(records):
    output = {}
    for lang, expected in [("en", 96), ("zh", 76)]:
        items = [y for y in records if y["lang"] == lang]
        assert len(items) == expected * 2 and all(
            r["doc"] == s["doc"] and r["slot"] == 0 and s["slot"] == 1
            for r, s in zip(items[::2], items[1::2], strict=True)
        )
        needs = set(r["doc"] for r in items if r["needs"])
        eligible = set(r["doc"] for r in items if r["available"])
        group = output[lang] = dict(
            articles=expected,
            questions=len(items),
            requiring_substitution=sum(r["needs"] for r in items),
            allowing_substitution=sum(r["available"] for r in items),
            affected_articles=len(eligible),
            necessarily_affected_articles=len(needs),
            enough=len(needs) >= 16,
            entries={},
            contrasts={},
        )
        indicators = {}
        for mode in CONDITIONS:
            rows = [r["editions"][mode] for r in items]
            letters = {
                kind: dict(
                    all=sum(x[kind]["all"] for x in rows), correct=sum(x[kind]["correct"] for x in rows)
                )
                for kind in ("passage", "question")
            }
            scores = {}
            group["entries"][mode] = dict(site_readings=letters, arms=scores)
            for a in arms:
                outcomes = [r["arms"][a] for r in rows]
                success = np.array([y["exact"] for y in outcomes]).reshape(-1, 2)
                assert success.shape == (expected, 2)
                indicators[mode, a] = success
                true = [(x, y) for x, y in zip(items, outcomes, strict=True) if y["exact"]]
                distinct = {x["doc"] for x, y in true if y["uses_mark"]}
                scores[a] = dict(
                    valid=sum(r["valid"] for r in outcomes),
                    exact=len(true),
                    both=int(success.all(1).sum()),
                    unchanged_location=sum(r["same_address"] for r in outcomes),
                    changed_reply=sum(r["changed_return"] for r in outcomes),
                    exact_needs=sum(x["needs"] for x, y in true),
                    exact_including_mark=sum(y["uses_mark"] for x, y in true),
                    exact_despite_error_at_mark=sum(y["mistaken_mark"] for x, y in true),
                    exact_with_wrong_reading=sum(not y["reading_exact"] for x, y in true),
                    exact_after_changing_pixels=sum(y["changed_return"] for x, y in true),
                    articles_with_exact_mark=len(distinct),
                )
        pairs = [
            ((i, a), (j, a)) for i, j in [("matched", "mixed"), ("cipher", "matched")] for a in arms
        ]
        pairs.extend(((k, a), (k, "image")) for k in CONDITIONS for a in ("native", "partner"))
        for high, low in pairs:
            group["contrasts"]["/".join(high + low)] = contrast(indicators[high], indicators[low])
    return output


def main(pin, result, proof):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or LEDGER.exists():
        raise ValueError("Keep the first outcomes")
    info, new = trial.closed(pin)
    if not proof or not result or sha(parent.OUT) != result or sha(audit.REPORT) != proof:
        raise ValueError("Need original assessment and recount")
    previous = read(audit.REPORT)
    assert previous["freeze"] == info["original"] and previous["outcome"] == result
    original, observed = trial.run.verify(info["original"])
    grades = list(parent.load_rows(parent.LEDGER, previous["grades"]))
    _, joint = source.lexicon()
    queries = source.inputs(info["sources"])
    with ZipFile(source.LOCAL / "pages.zip") as bank, ZipFile(trial.ROOT / "answers.zip") as archive:
        counts = verify_packets(new, joint, archive, bank)
        print("checked", counts, flush=True)
        all_items = ledger(queries, original, bank, new, grades, observed, joint)
    scored = summary(all_items)
    ready = {
        a: all(
            g["enough"] and g["entries"]["matched"]["arms"][a]["articles_with_exact_mark"] >= 16
            for g in scored.values()
        )
        for a in arms
    }
    with TemporaryDirectory(dir=source.LOCAL) as tmp:
        path = Path(tmp) / LEDGER.name
        ledger_sha = save_rows(path, all_items)
        path.rename(LEDGER)
    entry = dict(
        script=sha(SCRIPT),
        original=result,
        original_recount=proof,
        freeze=pin,
        sources=info["sources"],
        ledger=ledger_sha,
        packets=counts,
        results=scored,
        minimum=ready,
        application_check_required=True,
        cost=receipt(cg, t),
    )
    write(OUT, entry)
    print(sha(OUT), ready, entry["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
