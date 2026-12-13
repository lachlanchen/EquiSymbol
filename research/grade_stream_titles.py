"""Evaluate only after all physical replies from both forms of consultation have closed."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np

from research import answer_stream_titles as writer
from research import grade_stream_order as original
from research import audit_stream_order as replay
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

loc = writer.loc
section = writer.section
docs, qs = loc.docs, loc.qs
ARMS = writer.ARMS
LANG = original.old.LANGS
SETS = ("history", "fresh", "plain", "order", "dev", "test")
FOLDER = writer.LOCAL / "score"
PUBLIC = writer.PUB / "result.json"


def historic(freeze, score, proof):
    if (
        not __debug__
        or sha(section.RELEASE) != freeze
        or sha(original.RESULT) != score
        or sha(replay.VERIFIED) != proof
    ):
        raise ValueError("Original results and independent audit required")
    old = read(original.RESULT)
    assert old["freeze"] == freeze and old["bindings"] == original.checks()
    assert read(replay.VERIFIED)["result"] == score and read(replay.VERIFIED)["freeze"] == freeze
    return old


def galleries(visits, pages, joint):
    prepared = []
    index = {}
    for page in pages:
        folio = docs.reopen(joint, loc.ASSETS, page["sha"])
        line, ink = docs.inspect(folio)
        assert [g.digest for g in ink] == page["bank"]
        ids = tuple(index.setdefault(g.digest, len(index)) for g in ink)
        prepared.append((line, ids, ink))
    stack, db = docs.openbooks()
    seen = set()
    titles = []
    with stack:
        for idx, v in enumerate(visits):
            source = loc.packet(joint, v)
            selection = loc.decode(joint, source, v["selection"])
            line, ids, ink = prepared[v["article"]]
            assert v["index"] == idx
            source_text = source.project()
            args = loc.bind_page(joint.alphabet.encode, source_text, line)
            assert tuple(v["prompt"]) == args.prompt
            literal = selection.project()
            shelf = db[v["library"]]
            actual = shelf.lookup(literal)
            tag = section.h(actual.text()) if actual else None
            assert tag == pages[v["article"]]["record"]
            if v["article"] not in seen:
                refs = original.portfolio(actual) if actual else ()
                pictures = original.panel.previous.views(shelf, refs) if refs else ()
                assert [original.earlier.picture(g) for g in pictures] == [
                    original.earlier.picture(g) for g in ink
                ]
                seen.add(v["article"])
            titles.append(dict(text=source_text, record=tag, key=literal))
    assert seen == set(range(len(pages)))
    return prepared, titles


def restore(out, visits, joint, prepared, answers):
    decoded = {}
    counts = {}
    for arm in ARMS:
        records = []
        for j, (r, c) in enumerate(zip(visits, answers[arm], strict=True)):
            assert j == c["id"] == r["index"]
            _, indices, images = prepared[r["article"]]
            cap = 112 if r["set"] in ("dev", "test") else 256
            record = original.restore_answer(joint, c, r["prompt"], indices, images, cap)
            records.append(record)
        decoded[arm] = records
        counts[arm] = dict(
            ledger=save_rows(out / (arm + ".jsonl.gz"), records),
            replies=len(records),
            images=sum(len(z["images"]) for z in records),
            cells=sum(z["cells"] for z in records),
            stops=dict(Counter(z["stop"] for z in records)),
        )
    return decoded, counts


def assemble(pack, items, outputs, old_baseline, titles):
    """Use genuine sealed controls for all unaffected interventions. Recheck their grades."""
    request, roster, _, prompts = items
    offset = qs.OLD if pack == "fresh" else 0
    ask = []
    seen = []
    for r in request:
        j = offset + r["index"]
        head = titles[j]
        ask.append(head["text"])
        seen.append((head["record"] == roster[r["article"]]["record"], head["key"]))
    combined = {}
    for arm in ARMS:
        sign = old_baseline["replay"][pack][arm]
        stored = load_rows(original.PRIVATE / (arm + "-" + pack + ".jsonl.gz"), sign["ledger"])
        ledger = [row for row in stored if row["phase"] == "reply"]
        assert len(ledger) == sign["replies"]
        idx = {}
        controls = []
        for i, r in enumerate(prompts):
            assert r["view"] != "consult" and ledger[i]["id"] == i
            idx[r["index"], r["view"]] = len(controls)
            controls.append(ledger[i])
        for i, row in enumerate(request):
            assert i == row["index"]
            idx[i, "consult"] = len(controls)
            controls.append(outputs[arm][offset + i])
        combined[arm] = (ask, seen, controls, idx, None)
    return combined


def field(row):
    return (row["cohort"], row["arm"], row["selection"], row["question"])


def grade(old, outputs, titles):
    # Restore all controls before either answer key.
    inputs = {p: section.layout(p == "fresh") for p in section.PACKS}
    decoded = {p: assemble(p, u, outputs, old, titles) for p, u in inputs.items()}
    labels = original.old.verifiable()
    all_rows = original.old.score(inputs["original"], decoded["original"], labels)
    all_rows.extend(original.fresh_score(inputs["fresh"], decoded["fresh"], labels[0][1]))
    baseline = list(load_rows(original.PRIVATE / "ledger.jsonl.gz", old["grades"]))
    previous = {field(r): r for r in baseline}
    assert len(previous) == len(baseline) == len(all_rows) == old["n"]
    current = []
    for r in all_rows:
        other = previous.pop(field(r))
        if r["selection"] == "consult":
            offset = qs.OLD if r["cohort"] in ("fresh", "plain") else 0
            r["reply"] = offset + r["question"]
            current.append(r)
        else:
            assert r["grade"] == other["grade"]
    assert not previous and len(current) == len(ARMS) * (qs.OLD + qs.NEW)
    return current, [r for r in baseline if r["selection"] == "consult"]


def analyse(current, previous):
    results = {}
    for kind in SETS:
        languages = ("all",) if kind in ("dev", "test") else LANG
        results[kind] = {}
        for arm in ARMS:

            def matrix(rows):
                return original.group_shape(
                    [x for x in rows if x["arm"] == arm and x["cohort"] == kind], kind
                )

            fam, s = matrix(current)
            ids, p = matrix(previous)
            assert ids == fam and s.keys() == p.keys()
            n = len(ids)
            draws = np.random.default_rng(loc.SEED).integers(0, n, (10000, n))
            detail = {}
            for z, lang in enumerate(languages):
                fields = {}
                for measure, raw in s.items():
                    a = raw[:, z, :]
                    b = p[measure][:, z, :]
                    u = a.all(1)
                    v = b.all(1)
                    fields[measure] = dict(
                        positions=a.sum(0).tolist(),
                        count=int(a.sum()),
                        whole=int(u.sum()),
                        prior_positions=b.sum(0).tolist(),
                        prior=int(b.sum()),
                        prior_whole=int(v.sum()),
                    )
                    if measure in ("entry", "main"):
                        fields[measure]["paired"] = original.interval(u, v, draws)
                detail[lang] = fields
            results[kind][arm] = dict(n=n, outcomes=detail)
    return results


def decision(metrics, previous):
    def complete(kind, arm, lang):
        return metrics[kind][arm]["outcomes"][lang]["main"]["whole"]

    # Same given-page order and substitution controls, with all consultation tests updated.
    retention = {}
    for arm in ("early", "late"):
        inherited = previous["decision"]["retention"][arm]["checks"]
        tests = {k: v for k, v in inherited.items() if k.endswith("_moved") or k.startswith("order_")}
        for kind in ("history", "fresh"):
            for lang in LANG:
                tests[kind + "_" + lang + "_complete"] = (
                    10 * complete(kind, arm, lang) >= 7 * metrics[kind][arm]["n"]
                )
        for kind in ("dev", "test"):
            tests[kind] = (
                20 * (complete(kind, "inherited", "all") - complete(kind, arm, "all"))
                <= metrics[kind][arm]["n"]
            )
        assert len(tests) == 12
        retention[arm] = dict(tests=tests, meets_all=all(tests.values()))
    contrast = [metrics["fresh"]["early"]["outcomes"][lang]["main"]["paired"] for lang in LANG]
    primary = all(r["interval"][0] > 0 for r in contrast)
    return dict(
        primary=primary,
        retention=retention,
        eligible_for_browser=all(r["delta"] > 0 for r in contrast),
        replacement_tests=primary and retention["early"]["meets_all"],
        live_check_required=True,
    )


def main(pin, freeze, score, proof):
    t = perf_counter()
    group = cpu()
    if PUBLIC.exists() or FOLDER.exists():
        raise ValueError("An assessment exists")
    baseline = historic(freeze, score, proof)
    visits, pages, answers = writer.verified(pin)
    assert read(writer.OUT)["contract"]["fits"] == baseline["fits"]
    joint = docs.language()[1]
    gallery, titles = galleries(visits, pages, joint)
    with TemporaryDirectory(dir=writer.LOCAL) as tmp:
        dest = Path(tmp)
        decoded, counts = restore(dest, visits, joint, gallery, answers)
        current, prior = grade(baseline, decoded, titles)
        ledger = save_rows(dest / "judgments.jsonl.gz", current)
        result = analyse(current, prior)
        action = decision(result, baseline)
        assert sha(writer.OUT) == pin
        dest.rename(FOLDER)
    write(
        PUBLIC,
        dict(
            subjects=pin,
            placement=freeze,
            baseline=score,
            proof=proof,
            script=sha(__file__),
            decoded=counts,
            rows=ledger,
            n=len(current),
            bootstrap=dict(seed=loc.SEED, draws=10000),
            metrics=result,
            decision=action,
            cost=receipt(group, t),
        ),
    )
    print(sha(PUBLIC), action, flush=True)
    for k in ("history", "fresh", "plain"):
        print(k, [result[k]["early"]["outcomes"][z]["main"] for z in LANG], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
