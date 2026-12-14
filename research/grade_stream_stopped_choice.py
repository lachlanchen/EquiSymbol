"""Compare two ways of reading a candidate with the same unchanged visual logits."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
from research import emit_stream_stopped_choice as run
from research import grade_stream_image_pointer as parent
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

old = parent.old
PARENT = "01696b752d1f510f05d2209e9d4cf0b5eafeeb0152a128712a249ab21680e5c1"
PROOF = "41fb2525cb8680a06b388f5154b4b80b530af94696dbef7668e4f92eb0a8f9e0"
THEORY = "9d7df37e03ce6c7b890d054db36d56ff7e3f79fa599a67082eccc8e9bf240a84"
ARMS = tuple(k + x for k in run.METHODS for x in ("", "-first", "-stopped"))
SEED = 125414
OUT = run.OUT / "result.json"
LEDGER = run.OUT / "questions.jsonl.gz"


def earlier():
    checked = parent.OUT.parent / "verification.json"
    assert sha(checked) == PROOF and sha(parent.OUT) == PARENT
    assert read(checked)["outcome"] == PARENT and read(checked)["freeze"] == run.PRIOR
    assert sha(parent.LEDGER) == read(parent.OUT)["ledger"] == read(checked)["grades"]
    assert sha("evidence/stream-v1/theory/stopped-choice.json") == THEORY
    return dict(
        court=parent.contracts(),
        grade=PARENT,
        ledger=sha(parent.LEDGER),
        proof=PROOF,
        theory=THEORY,
        code=sha("research/grade_stream_stopped_choice.py"),
    )


def authenticate(rows, original, stored, joint):
    stats = Counter()
    for model, answers in stored.items():
        _, path = run.paths(model)
        seen = set()
        with ZipFile(path / run.FILES[0]) as files:
            for src, a, old_a, given in zip(
                rows, answers, original, run.initial(original, model), strict=True
            ):
                prompt, source = run.base.cases.case(joint, src)
                q, p, s = given
                assert (len(prompt), len(source)) == (len(q), len(p))
                spec = a["plan"]
                assert spec["maximum"] == float(s.max())
                assert spec["best"] == int(s.argmax())
                for key, item in a["arms"].items():
                    readout = a["winners"][key.split("-")[1]]
                    assert (
                        key == item["arm"]
                        and readout["address"] == 96 * item["left"] + item["cells"] - 1
                    )
                    assert (
                        item["probability"] == readout["sparse"]
                        and item["runner_up"] == readout["runner"]
                    )
                    name = item["surface"] + ".eqg"
                    selected = old.packet(joint, source, item, files.read(name))
                    if readout["address"] == spec["best"]:
                        assert item["surface"] == old_a["arms"][model]["surface"]
                    stats["checked"] += 1
                    stats["cells"] += len(selected)
                    stats["anonymous"] += len(item["anonymous"])
                    stats[key] += 1
                    seen.add(name)
            assert set(files.namelist()) == seen and len(files.namelist()) == len(seen)
        print("packets", model, dict(stats), flush=True)
    assert stats["checked"] == 12312
    return dict(stats)


def grade(rows, original, releases, joint):
    roster = old.sources.inputs(old.pictures.data.SOURCES)
    assert sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    gold = read(old.sources.KEY)
    previous = list(load_rows(parent.LEDGER, earlier()["ledger"]))
    face = old.marks.Face("eval")
    result = []
    for sheet, ref in zip(roster, gold, strict=True):
        doc = sheet["index"]
        assert ref["index"] == doc
        labels = ref["labels"]
        raw = sheet["context"]
        for j, view in enumerate(old.marks.KINDS):
            bank = [
                {old.marks.paint(joint, face, sheet["key"], view, y).fingerprint for y in group}
                for group in labels
            ]
            for i in (0, 1):
                idx = doc * 6 + 2 * j + i
                assert idx == len(result)
                row = previous[idx]
                assert (idx, doc, i, view) == tuple(
                    rows[idx][k] for k in ("index", "document", "pair", "view")
                )
                assert (idx, doc, i, view, sheet["language"], sheet["track"]) == tuple(
                    row[k] for k in ("index", "doc", "slot", "view", "lang", "task")
                )
                record = {
                    k: row[k]
                    for k in ("index", "doc", "slot", "view", "lang", "task", "query", "length")
                }
                record["arms"] = {}
                for name in ARMS:
                    model = name.split("-")[0]
                    item = (original if name == model else releases[model])[idx]["arms"][name]
                    graded = parent.grade(
                        item,
                        raw,
                        original[idx]["words"][1],
                        labels[i],
                        labels[1 - i],
                        bank[i],
                        bank[1 - i],
                    )
                    if name == model:
                        for key, val in graded.items():
                            assert val == row["arms"][name][key], (idx, name, key)
                    graded.update(anonymous=len(item["anonymous"]))
                    record["arms"][name] = graded
                result.append(record)
    assert len(result) == len(rows) == 3078
    return result


def compare(v, z, s, t):
    diff = v.astype(int) - z.astype(int)
    delta = diff.mean(axis=1)
    ids = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(v), (10000, len(v)))
    low, high = np.percentile(delta[ids].mean(axis=1), [2.5, 97.5])
    return dict(
        gain=int((diff > 0).sum()),
        loss=int((diff < 0).sum()),
        mean=float(delta.mean()),
        lower=float(low),
        upper=float(high),
        treated=s,
        control=t,
    )


def summarize(rows):
    n = len(rows) // 2
    assert len(rows) == 2 * n and n == len({v["doc"] for v in rows})
    assert all(
        a["doc"] == b["doc"] and a["slot"] == 0 and b["slot"] == 1
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    )
    measures = {}
    ok = {}
    for key in ARMS:
        out = [v["arms"][key] for v in rows]
        a = ok[key] = np.array([v["exact"] for v in out], bool).reshape(-1, 2)
        measures[key] = dict(
            **{
                k: sum(int(v[k]) for v in out)
                for k in (
                    "exact",
                    "other",
                    "literal",
                    "normalized",
                    "collision",
                    "spelling",
                    "valid",
                    "anonymous",
                    "unencoded",
                    "answer_length",
                )
            },
            both=int(a.all(1).sum()),
            neither=int((~a.any(1)).sum()),
            exact_unencoded=sum(v["exact"] and v["unencoded"] for v in out),
            exact_spelling=sum(v["exact"] and v["spelling"] for v in out),
        )
    contrasts = {}
    for m in run.METHODS:
        for left, right in (("-stopped", ""), ("-stopped", "-first"), ("-first", "")):
            s, t = m + left, m + right
            a, b = ok[s], ok[t]
            movement = Counter()
            for v in rows:
                new, old0 = v["arms"][s], v["arms"][t]
                movement["displaced"] += int(
                    (new["left"], new["answer_length"]) != (old0["left"], old0["answer_length"])
                )
                movement["visual"] += int(new["sha256"] != old0["sha256"])
            contrasts[s + "/" + t] = dict(
                individual=compare(a, b, s, t),
                paired=compare(a.all(1, keepdims=True), b.all(1, keepdims=True), s, t),
                **movement,
            )
    return dict(articles=n, requests=len(rows), measures=measures, contrasts=contrasts)


def decide(results):
    output = {}
    for m in run.METHODS:
        checks = {}
        net = {}
        for lang in ("en", "zh"):
            s = results["all"][lang]["mixed"]
            for c in (m, m + "-first"):
                checks[lang + "/" + c] = s["contrasts"][m + "-stopped/" + c]["paired"]["lower"] > 0
            for k in ("exact", "both"):
                net[lang + "/" + k] = s["measures"][m + "-stopped"][k] - s["measures"][m][k]
        output[m] = dict(
            test=all(checks.values()),
            checks=checks,
            net=net,
            eligible=min(net.values()) >= 0 and net["en/exact"] + net["zh/exact"] >= 10,
            require_replay=True,
        )
    return output


def main(*pins):
    begin = perf_counter()
    cg = cpu()
    if not __debug__ or LEDGER.exists() or OUT.exists():
        raise ValueError("Preserve original result")
    rows, original, releases = run.verify(pins)
    _, joint = run.lexicon()
    proof = authenticate(rows, original, releases, joint)
    fixed = earlier()
    summary = grade(rows, original, releases, joint)
    results = {
        task: {
            lang: {
                view: summarize(
                    [
                        x
                        for x in summary
                        if x["view"] == view and x["lang"] == lang and task in ("all", x["task"])
                    ]
                )
                for view in old.marks.KINDS
            }
            for lang in ("en", "zh")
        }
        for task in ("all", "new", "repeat")
    }
    decision = decide(results)
    assert earlier() == fixed
    card = dict(
        closures=dict(zip(run.METHODS, pins, strict=True)),
        seed=SEED,
        bindings=fixed,
        check=proof,
        results=results,
        decision=decision,
    )
    card.update(ledger=save_rows(LEDGER, summary), cost=receipt(cg, begin))
    write(OUT, card)
    print("terminal", sha(OUT), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
