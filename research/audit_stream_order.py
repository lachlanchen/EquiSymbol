"""Rebuild every case from the original ink actions and verify the paired estimates."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import sys
import numpy as np
from research import stream_excerpt_replay as earlier
from research import audit_stream_dialogue as audit
from research import emit_stream_order as native
from research import stream_excerpt_sources as sheets
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

RESULT = native.qs.PUB / "result.json"
VERIFIED = RESULT.with_name("recount.json")
LOCAL = native.qs.PRIVATE / "graded"
GRADED = [
    "research/" + f + ".py"
    for f in (
        "grade_stream_order",
        "grade_stream_excerpts",
        "audit_stream_order",
        "stream_excerpt_replay",
        "audit_stream_dialogue",
    )
]
ARMS = ("inherited", "late", "early")
PACKS = ("original", "fresh")
LANG = ("en", "zh")


def tapes(arm, pack, verify, ask, dat, joint):
    visits, more, output, covers = dat
    requests, roster, pages, prompts = ask
    folder = native.locations(arm, pack)
    illustrations = []
    for j, p in enumerate(pages + covers):
        packet = sheets.reopen(joint, sheets.FOLDER if j < len(pages) else folder, p["sha"])
        keep = {}
        for g in packet.cells:
            if g.text is None:
                key = (g.width, g.height, g.rgba)
                keep.setdefault(key, g)
        bank = list(keep.values())
        assert [g.digest for g in bank] == p["bank"]
        illustrations.append(bank)
    audit_rows = iter(load_rows(LOCAL / (arm + "-" + pack + ".jsonl.gz"), verify["ledger"]))

    def decode(actions, objects, i, mode):
        r = next(audit_rows)
        assert r["phase"] == mode and r["id"] == actions["id"] == i
        cells = audit.reconstruct(actions, "native", joint, objects)
        assert all(cells[k] == r[k] for k in cells)
        return cells

    titles = []
    solved = {}
    all_outputs = {}
    stack, library = sheets.openbooks()
    with stack:
        for j, (q, z) in enumerate(zip(requests, visits, strict=True)):
            call = decode(z["call"], [], j, "title")
            selected = call["raw"] if call["stop"] == "eos" else None
            doc = roster[q["article"]]
            obj = library[doc["repository"]].lookup(selected)
            actual = sha256(obj.text().encode()).hexdigest() if obj else None
            assert actual == z["record"] and z["equivalent"] == (doc["record"] == actual)
            titles.append(dict(key=selected, record=actual))
    for k, (request, item) in enumerate(zip(prompts + more, output, strict=True)):
        surface = decode(item, illustrations[request["article"]], k, "reply")
        tag = (request["index"], request["view"])
        assert tag not in solved
        solved[tag] = k
        all_outputs[k] = surface
    assert next(audit_rows, None) is None
    for i, title in enumerate(titles):
        if title["record"] == roster[requests[i]["article"]]["record"]:
            assert (i, "consult") not in solved
            solved[i, "consult"] = solved[i, "given"]
    return titles, solved, all_outputs


def inspect(row, title, answer, keys):
    if row["cohort"] not in ("plain", "fresh"):
        return earlier.inspect(row, title, answer, keys)
    j = row["family"]
    z = row["language"]
    task = row["task"]
    assert row["question"] == j * 6 + 3 * z + task
    assert (task == 2) == (row["cohort"] == "plain")
    # The first two questions follow the same literal rule as in the first study.
    twin = dict(
        row,
        question=j * 4 + 2 * z + min(1, task),
        task=min(1, task),
        cohort="history",
        grade=dict(row["grade"]),
    )
    if task == 2:
        v = twin["grade"]
        raw = earlier.norm(answer["raw"] or "")
        ref = keys[0][j]["origin"]
        literal = earlier.norm(f"{ref['body']} [{ref['section']}]")
        valid = answer["valid"] and answer["stop"] == "eos"
        plain = literal in raw and valid
        assert v.pop("unconditional") == plain and v["main"] == (v["entry"] and plain)
        assert v.pop("illustrated") == (plain and v["entry"] and v["pictures"] and v["named"])
        v["main"] = v["entry"] and v["full"]
    earlier.inspect(twin, title, answer, keys)


def positions(answers, row, answer, labels):
    text = answer["raw"] or ""
    if row["selection"] != "consult" or row["cohort"] not in ("history", "fresh", "plain"):
        return
    cited = labels[0][row["family"]]["origin" if row["task"] else "meaning"]
    sought = earlier.norm(f"{cited['body']} [{cited['section']}]")
    full = earlier.norm(text)
    zero = full.find(sought)
    if zero == -1:
        category = "no_cited_target"
    elif not answer["images"]:
        category = "no_illustration"
    elif zero + len(sought) <= full.find("￼"):
        category = "before"
    elif zero > full.rfind("￼"):
        category = "after"
    else:
        category = "among"
    answers[row["cohort"]][row["arm"]][category] += 1


def contrast(v, w, tag, draws):
    gains = (v & ~w).sum()
    losses = (w & ~v).sum()
    n = len(v)
    assert tag["n"] == n and tag["gains"] == gains and tag["losses"] == losses
    d = (int(gains) - int(losses)) / n
    delta = v.astype(float) - w.astype(float)
    # Common resampling multiplicities rather than indexing a copy of the scores.
    avg = (draws * delta).sum(1) / n
    assert d == tag["delta"] and np.array_equal(np.percentile(avg, [2.5, 97.5]), tag["interval"])


def verify_rows(records, report):
    group = defaultdict(dict)
    for item in records:
        a, p = item["arm"], item["selection"]
        key = (
            item["family"],
            item["language"] if item["cohort"] not in ("test", "dev") else 0,
            item["task"],
        )
        assert key not in group[a, p]
        group[a, p][key] = item["grade"]
    first = sorted(group["inherited", "consult"])
    n = len(set(k[0] for k in first))
    assert n == report["families"]
    assert all(sorted(points) == first for points in group.values())
    v = {}
    scalar = ci = 0
    for (a, p), tags in group.items():
        keys = set(tags[first[0]])
        stats = report["readers"][a][p]
        assert keys == set(stats)
        for name in keys:
            for z, lang in enumerate(sorted(stats[name])):
                values = [tags[k][name] for k in first if k[1] == z]
                if not values:
                    raise ValueError("Empty language")
                m = np.array(values, dtype=bool).reshape(n, -1)
                all_ok = m.min(1)
                expected = stats[name][lang]
                assert m.sum() == expected["total"] and all_ok.sum() == expected["complete"]
                assert list(map(sum, m.T)) == expected["each"]
                scalar += 2 + m.shape[1]
                if name == "main":
                    v[a, p, lang] = all_ok
    draws = np.random.default_rng(848184).integers(0, n, (10000, n))
    multiplicities = np.zeros((10000, n), dtype=np.int16)
    np.add.at(multiplicities, (np.arange(10000)[:, None], draws), 1)
    assert set(report["paired"]) == {"early_minus_late", "early_minus_inherited", "late_minus_inherited"}
    for label, summary in report["paired"].items():
        x, y = label.split("_minus_")
        for p, scores in summary.items():
            for z, comparison in scores.items():
                contrast(v[x, p, z], v[y, p, z], comparison, multiplicities)
                ci += 1
    return scalar, ci


def verify_decision(cases, decision, old):
    def score(arm, name, view, z):
        return cases[name]["readers"][arm][view]["main"][z]["complete"] / cases[name]["families"]

    preferred = None
    for arm in ("early", "late"):
        checks = []
        comparisons = []
        for lang in LANG:
            diff = cases["fresh"]["paired"]["early_minus_late"]["consult"][lang]["interval"]
            comparisons.append(diff[0] > 0 if arm == "early" else diff[1] < 0)
            for name in ("history", "fresh"):
                checks.append(score(arm, name, "consult", lang) >= 0.7)
                checks.append(
                    score(arm, name, "moved", lang) + 0.05 + 1e-12 >= score(arm, name, "given", lang)
                )
            earlier_rate = old["order"]["counts"]["prior"]["given"]["main"]["both"][lang]["fraction"]
            checks.append(score(arm, "order", "given", lang) + 0.05 + 1e-12 >= earlier_rate)
        for name in ("dev", "test"):
            checks.append(
                score(arm, name, "consult", "all") + 0.05 + 1e-12
                >= score("inherited", name, "consult", "all")
            )
        assert decision["retention"][arm]["met"] == all(checks)
        assert sum(checks) == sum(decision["retention"][arm]["checks"].values())
        if all(comparisons):
            preferred = arm
    assert decision["preferred"] == preferred
    assert decision["eligible_for_browser"] == bool(
        preferred and decision["retention"][preferred]["met"]
    )


def run(freeze, pin):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or sha(RESULT) != pin or VERIFIED.exists():
        raise ValueError("Mismatch or pre-existing recount")
    r = read(RESULT)
    assert r["freeze"] == freeze and all(sha(k) == v for k, v in r["bindings"].items())
    _, inputs, ledgers = native.verified(freeze)
    joint = sheets.language()[1]
    decoded = {
        (a, p): tapes(a, p, r["replay"][p][a], inputs[p], ledgers[a, p], joint)
        for a in ARMS
        for p in PACKS
    }
    labels = earlier.checked_labels()
    seen = set()
    items = defaultdict(list)
    placement = defaultdict(lambda: defaultdict(Counter))
    for row in load_rows(LOCAL / "ledger.jsonl.gz", r["grades"]):
        a, i, p = row["arm"], row["question"], row["selection"]
        pack = "fresh" if row["cohort"] in ("fresh", "plain") else "original"
        assert (a, i, p, pack) not in seen
        seen.add((a, i, p, pack))
        titles, table, rows = decoded[a, pack]
        assert row["reply"] == table[i, p]
        answer = rows[table[i, p]]
        inspect(row, titles[i], answer, labels)
        positions(placement, row, answer, labels)
        items[row["cohort"]].append(row)
    assert len(seen) == r["n"] == sum(len(block[1]) for block in decoded.values())
    assert set(items) == set(r["metrics"]) == {"history", "fresh", "plain", "order", "test", "dev"}
    counts = bands = 0
    for key, rows in items.items():
        report = r["metrics"][key]
        groups = {"main": (rows, report)}
        if key in placement:
            for label, select in {
                "one": lambda v: v["pictures"] == 1,
                "many": lambda v: v["pictures"] > 1,
                "unfitted": lambda v: not v["prior"],
                "familiar": lambda v: v["prior"],
            }.items():
                groups[label] = ([v for v in rows if select(v)], report["strata"][label])
            assert groups["unfitted"][1]["families"] == 81
        for subset, detail in groups.values():
            n, b = verify_rows(subset, detail)
            counts += n
            bands += b
    verify_decision(r["metrics"], r["decision"], read(earlier.RESULT)["metrics"])
    body = dict(
        result=pin,
        freeze=freeze,
        bindings={k: sha(k) for k in GRADED},
        logical=len(seen),
        titles=sum(len(v[0]) for v in decoded.values()),
        physical=sum(len(v[2]) for v in decoded.values()),
        illustrated=sum(
            bool(answer["images"]) for _, _, replies in decoded.values() for answer in replies.values()
        ),
        images=sum(
            len(answer["images"]) for _, _, replies in decoded.values() for answer in replies.values()
        ),
        placement=placement,
        counts=counts,
        intervals=bands,
        decision=r["decision"],
        cost=receipt(cg, start),
    )
    write(VERIFIED, body)
    print("replay", sha(VERIFIED), len(seen), counts, bands, body["decision"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
