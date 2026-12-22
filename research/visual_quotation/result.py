"""Compare directly returned pixels, exact source fields and existing written replies."""

from collections import Counter, defaultdict
import sys
import numpy as np
from equisymbol.visual_dialogue import volume
from research.consultation import score as previous
from research.visual_evidence_selection import grade as selection
from . import emit, panel, seal, study as s
from .study import c

GRADES = s.W / "grades.jsonl.gz"
BOOT = 10000
GROUPS = ("sign", "word")
PROOFS = {
    str(previous.RESULT): s.BASEGRADE,
    str(selection.RESULT): s.SUBGRADE,
    str(previous.RESULT.with_name("recount.json")): s.BASEOK,
    str(selection.RESULT.with_name("recount.json")): s.SUBOK,
}
RATES = ("single", "pair", "all_four")


def previous_outcomes():
    c.verify(PROOFS)
    old = c.read(previous.RESULT, s.BASEGRADE)
    sub = c.read(selection.RESULT, s.SUBGRADE)

    def index(rows):
        return {(r["rank"], r["index"], r["view"]): r for r in rows}

    scale = index(c.consume(previous.LOG, old["ledger"]))
    detail = index(
        r for r in c.consume(selection.SCORES, sub["scores"]) if r["task"] == "field"
    )
    assert len(scale) == len(detail) == 512 and scale.keys() == detail.keys()
    values = {}
    for k, x in scale.items():
        y = detail[k]
        assert x["pool"] == y["pool"] and x["right_page"] == y["right_page"]
        assert x["scores"]["opened"]["correct"] == y["scores"]["full"]["correct"]
        values[k] = dict(
            opened=x["right_page"],
            complete=x["scores"]["opened"]["correct"],
            selected=y["scores"]["focus"]["correct"],
        )
    assert tuple(
        sum(v[k] for v in values.values()) for k in ("opened", "complete", "selected")
    ) == (493, 356, 332)
    return values


def references(info):
    src = c.read(emit.old.SOURCE, s.OLD)
    paths = {
        "original": (emit.old.DATA / "references.jsonl.gz", src["files"]["references"]),
        "further": (panel.REFERENCES, info["files"]["references"]),
    }
    data = {}
    for cohort, (path, h) in paths.items():
        for y in c.consume(path, h):
            assert (cohort, y["rank"]) not in data and len(y["answers"]) == 2
            data[cohort, y["rank"]] = y["answers"]
    assert len(data) == 256
    return data


def address(slot, goal):
    return (
        slot.field == goal["field"]
        and len(slot.addresses) == 1
        and previous.equal(slot.addresses[0], goal["address"])
    )


def describe(response, base, goal):
    complete = response["stop"] == "complete"
    right = response.get("page") == base[0]
    slot = base[1].rows[response["position"]] if right and complete else None
    loc = slot is not None and address(slot, goal)
    exact = complete and goal["ink"] == response["ink"]
    wording = (
        None
        if goal["text"] is None
        else bool(
            slot is not None
            and slot.reading is not None
            and c.normalize(slot.reading) == c.normalize(goal["text"])
        )
    )
    return dict(
        correct=loc and exact and wording is not False,
        ink=exact,
        right=right,
        address=loc,
        wording=wording,
        complete=complete,
        tied=complete and response["scores"].count(max(response["scores"])) > 1,
    )


def outcomes(meta, src):
    records = seal.pointers(list(c.consume(emit.OUTPUT, meta["files"]["answers"])))
    c.check(emit.ARCHIVE, meta["files"]["pixels"])
    # All question keys, matching source crops, packet round trips and controls verified at the seal.
    old = previous_outcomes()
    inputs, prior = emit.access(src)
    truth = references(src)
    with volume.library() as book:
        for group, entries in inputs.items():
            for i, row in enumerate(entries):
                raw = truth[group, row["rank"]]
                table = emit.earlier.named_table(book, row)
                rot = table.rotated()
                frames = [
                    (row["sheet"], table),
                    (emit.ink.visual_hash(rot.render()[0]), rot),
                ]
                for j, answer in enumerate(raw):
                    (target,) = [r for r in table.rows if r.ink.digest == answer["ink"]]
                    assert address(target, answer) and target.reading == answer["text"]
                    q = row["questions"][j]
                    for view in emit.old.PRESENTATIONS:
                        key = row["rank"], j, view
                        r = records[(group,) + key]
                        scores = {
                            a: describe(v, frames[int(a == "rotated")], answer)
                            for a, v in r["arms"].items()
                        }
                        history = old[key] if group == "original" else {}
                        if history:
                            assert scores["matched"]["right"] == history["opened"]
                            assert prior[key]["evidence"]["question"] == r["question"]
                        good = {a: d["correct"] for a, d in scores.items()}
                        good.update({a: v for a, v in history.items() if a != "opened"})
                        if group == "original":
                            good |= {
                                a + "_wording": scores[a]["wording"]
                                for a in ("interval", "matched")
                            }
                        assert all(isinstance(x, bool) for x in good.values())
                        yield dict(
                            cohort=group,
                            pool=r["pool"],
                            ordinal=i,
                            rank=r["rank"],
                            index=j,
                            view=view,
                            language=q["language"],
                            family=row["family"],
                            field=answer["field"],
                            target=answer["ink"],
                            drawing=answer["text"] is None,
                            scores=scores,
                            hits=good,
                            queries={
                                a: v["title"] == row["title"]
                                for a, v in r["openings"].items()
                            },
                            status={a: v["stop"] for a, v in r["arms"].items()},
                        )


def contrasts(cohort):
    pairs = [
        ("interval", "individual"),
        ("interval", "other"),
        ("given", "other"),
        ("interval", "given"),
        ("rotated", "given"),
    ]
    if cohort == "original":
        pairs += [
            (k, r)
            for k in ("matched", "interval", "matched_wording", "interval_wording")
            for r in ("complete", "selected")
        ]
    return pairs


def samples():
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    return rng.integers(64, size=(2, BOOT, 64), dtype=np.int64)


def compare(diff, draws):
    point = diff.mean(axis=0)
    values = diff[draws].mean(axis=1)
    ci = np.percentile(values, [2.5, 97.5], axis=0)
    return {
        k: dict(change=float(point[i]), bounds=ci[:, i].tolist())
        for i, k in enumerate(RATES)
    }


def accounting(rows):
    counters = {}
    for a in sorted(rows[0]["scores"]):
        d = [r["scores"][a] for r in rows]
        totals = {k: sum(x[k] is True for x in d) for k in d[0] if k != "wording"}
        totals["stop"] = dict(Counter(r["status"][a] for r in rows))
        if a in rows[0]["queries"]:
            totals["title"] = sum(r["queries"][a] for r in rows)
        counters[a] = totals
    return counters


def summary(cohort, rows, draws):
    assert len(rows) == 512
    order = {str(x): j for j, x in enumerate(emit.old.PRESENTATIONS)}
    entries = defaultdict(dict)
    for r in rows:
        entries[r["pool"], r["ordinal"]][order[r["view"]], r["index"]] = r["hits"]
    assert len(entries) == 128 and all(len(y) == 4 for y in entries.values())
    modes = sorted(rows[0]["hits"])

    def branch(subset):
        pools = list(GROUPS) if subset == "all" else [subset]
        members = [k for p in pools for k in sorted(entries) if k[0] == p]
        assert len(members) == 64 * len(pools)
        ix = np.concatenate(
            [64 * i + draws[GROUPS.index(p)] for i, p in enumerate(pools)], axis=1
        )
        selected = [r for r in rows if r["pool"] in pools]
        reports = {}
        raw = {}
        vectors = {}
        for k in modes:
            raw[k] = y = np.array(
                [
                    [[int(entries[u][v, j][k]) for j in range(2)] for v in range(2)]
                    for u in members
                ]
            )
            pairs = y.all(axis=2)
            both = pairs.all(axis=1)
            vectors[k] = np.stack(
                [y.mean(axis=(1, 2)), pairs.mean(axis=1), both], axis=1
            )
            reports[k] = dict(
                single=int(y.sum()),
                pair=int(pairs.sum()),
                all_four=int(both.sum()),
                views={
                    v: dict(single=int(y[:, i].sum()), pair=int(pairs[:, i].sum()))
                    for v, i in order.items()
                },
            )
        diff = {}
        for a, b in contrasts(cohort):
            unit = raw[a] - raw[b]
            duo = raw[a].prod(axis=2) - raw[b].prod(axis=2)
            diff[a + "-" + b] = dict(
                estimates=compare(vectors[a] - vectors[b], ix),
                single=[int((unit == i).sum()) for i in (1, -1)],
                pair=[int((duo == i).sum()) for i in (1, -1)],
            )
        return dict(
            families=len(members),
            questions=len(selected),
            scores=reports,
            contrasts=diff,
            optical=accounting(selected),
            by_view={
                v: accounting([r for r in selected if r["view"] == v]) for v in order
            },
            by_language={
                lang: {
                    a: sum(r["hits"][a] for r in selected if r["language"] == lang)
                    for a in modes
                }
                for lang in sorted({r["language"] for r in selected})
            },
        )

    return {pool: branch(pool) for pool in (*GROUPS, "all")}


def decision(original, further):
    g = original["all"]["contrasts"]
    passed = {
        k: all(
            g[k + "-complete"]["estimates"][m]["bounds"][0] > 0
            for m in ("single", "pair")
        )
        for k in ("interval", "matched")
    }
    for p in GROUPS:
        group = further[p]
        passed[p] = (
            all(z["pair"] >= 32 for z in group["scores"]["interval"]["views"].values())
            and group["contrasts"]["interval-other"]["estimates"]["pair"]["bounds"][0]
            > 0
        )
    return dict(comparisons=passed, recommend_all=all(passed.values()))


def run(key):
    t = s.start("result")
    meta, b = s.read("seal", key)
    src, _ = s.read("panel", meta["panel"])
    rows = list(outcomes(meta, src))
    draws = samples()
    groups = {
        k: summary(k, [r for r in rows if r["cohort"] == k], draws)
        for k in ("original", "further")
    }
    final = decision(**groups)
    b |= PROOFS | s.bind(
        s.R / "result.py", previous.s.R / "score.py", emit.glances.R / "grade.py"
    )
    s.end(
        "result",
        t,
        b,
        seal=key,
        seed=s.SEED,
        draws=BOOT,
        ledger=c.rows(GRADES, rows),
        groups=groups,
        decision=final,
    )
    print(final, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
