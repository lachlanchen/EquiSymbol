"""Grade complete surfaces after all five free-action logs have been sealed."""

from __future__ import annotations
from collections import defaultdict
import sys
import time

import numpy as np

from radial.stream_folio import Folio
from radial.stream_local_words import realize
from research import emit_stream_visual_match as emit
from research import grade_stream_affinity as practice
from research.emit_stream_visual_match import (
    PUB,
    LOCAL,
    RULES,
    NEW_SET,
    OLD_SET,
    model,
    previous,
    save_rows,
    load_rows,
    read,
    write,
    sha,
)
from research.prepare_stream_visual_match import GOLD, CHANGES, cpu, receipt

RESULT = PUB / "result.json"
LEDGER = LOCAL / "grades.jsonl.gz"
TRIALS = 10_000
SEED = 841103


def weights(groups):
    labels = sorted(set(groups))
    where = {g: i for i, g in enumerate(labels)}
    ids = np.asarray([where[g] for g in groups], np.int32)
    return ids, len(labels)


def paired(groups, y):
    # The same draw applies to the joint model and each of its comparators.
    hit = np.asarray(y, dtype=np.int64)
    assert hit.shape == (len(groups), len(RULES))
    g, n = weights(groups)
    numer = np.zeros((n, len(RULES)), np.int64)
    np.add.at(numer, g, hit)
    counts = np.bincount(g)
    rng = np.random.default_rng(SEED)
    dist = np.empty((TRIALS, len(RULES)))
    for t in range(0, TRIALS, 250):
        picks = rng.integers(n, size=(250, n))
        s = numer[picks].sum(1)
        dist[t : t + 250] = (s[:, -1:] - s) / counts[picks].sum(1)[:, None]
    return {
        rule: dict(
            n=len(groups),
            clusters=n,
            advantage=float((hit[:, -1] - hit[:, j]).mean()),
            interval=np.quantile(dist[:, j], [0.025, 0.975]).tolist(),
            gains=int((hit[:, -1] > hit[:, j]).sum()),
            losses=int((hit[:, -1] < hit[:, j]).sum()),
        )
        for j, rule in enumerate(RULES[:-1])
    }


def records(freeze, group, index):
    counts = freeze["outputs"][group]
    data = {name: load_rows(emit.file(group, name), counts[name]["sha256"]) for name in RULES}
    for i, row in enumerate(zip(*data.values(), strict=True)):
        if i >= index or any(r["id"] != i or r["basis"]["mode_changes"] for r in row):
            raise ValueError("Damaged receipt or field-address disagreement")
        yield dict(zip(RULES, row, strict=True))
    assert i + 1 == index


def pairs(freeze, doc, joint):
    glyphs, order = emit.library(doc)
    cases = load_rows(emit.REQUESTS, freeze["requests"])
    truth = load_rows(GOLD, doc["key"])

    def rendered(g):
        return (g.width, g.height, g.rgba)

    for i, (case, answer, items) in enumerate(
        zip(cases, truth, records(freeze, NEW_SET, doc["cases"]), strict=True)
    ):
        assert case["id"] == answer["id"] == i and answer["view"] == CHANGES[i % 4]
        bank = Folio(tuple(glyphs[j] for j in case["objects"]))
        index = order[answer["expected"]]
        slot = case["objects"].index(index)
        expected = (model.V + slot, model.END)
        labels = {}
        for rule, o in items.items():
            ids = tuple(o["actions"])
            previous.previous.verify_action(o["actions"], o["stop"], len(bank), False)
            x = realize(joint, bank, ids)
            assert x.stop == o["stop"] and x.actions == ids
            hit = (
                x.stop == "eos"
                and len(x.visual) == 1
                and rendered(x.visual.cells[0]) == rendered(glyphs[index])
            )
            assert (ids == expected) == hit
            labels[rule] = dict(
                success=hit,
                surface=x.visual.fingerprint,
                stop=x.stop,
                single=len(x.addresses) == 1 and len(x.visual) == 1,
                field=x.transfer["sha256"],
            )
        yield dict(
            id=i,
            cohort=answer["cohort"],
            table=answer["table"],
            row=answer["row"],
            hand=answer["hand"],
            source=answer["source"],
            view=answer["view"],
            values=labels,
        )
        if (i + 1) % 4096 == 0:
            print("restored", i + 1, flush=True)


def reading(freeze, h, joint):
    pictures, items = emit.regression(h)
    references = read(previous.previous.RESULT)
    if sha(previous.previous.RESULT) != read(emit.past.SCORED)["previous"]:
        raise ValueError("Missing older reading references")
    ids = {r["id"] for r in items}
    key = {r["id"]: r for r in load_rows(previous.previous.ROWS, references["rows"]) if r["id"] in ids}
    prior = {
        r["id"]: r
        for r in load_rows(practice.LEDGER, read(emit.PRIOR)["ledger"])
        if r["panel"] == "reading.whole"
    }
    assert set(key) == set(prior) == ids
    for i, (r, performed) in enumerate(zip(items, records(freeze, OLD_SET, 800), strict=True)):
        index = r["id"]
        ref = key[index]
        archive = prior[index]
        bank = Folio(tuple(pictures[j] for j in r["objects"]))
        assert r["objects"] == ref["objects"] and archive["cluster"] == ref["cluster"]
        result = {}
        for rule, reply in performed.items():
            z = previous.previous.recover(joint, bank, r, reply, "visual")
            correct = previous.hit(z, ref["target"])
            if rule in ("original", "practice"):
                expected = ref["scores"]["visual"] if rule == "original" else archive["response"]
                assert correct == archive["initial" if rule == "original" else "now"]
                assert z["ids"] == expected["ids"] and z["surface"] == expected["surface"]
            result[rule] = dict(success=correct, stop=z["stop"], surface=z["surface"])
        yield dict(id=i, old=index, cohort=OLD_SET, cluster=ref["cluster"], values=result)


def values(rows):
    return np.array([[int(r["values"][k]["success"]) for k in RULES] for r in rows], np.int64)


def totals(y):
    return {k: int(v) for k, v in zip(RULES, y.sum(0), strict=True)}


def strata(rows, attr):
    groups = defaultdict(list)
    for r in rows:
        groups[r[attr]].append(r)
    # Names of writers stay private. Alphabet names come from the public source.
    return {
        str(i + 1) if attr == "hand" else key: dict(
            n=len(groups[key]), correct=totals(values(groups[key]))
        )
        for i, key in enumerate(sorted(groups))
    }


def summarize(rows):
    source = rows[0]["cohort"]
    result = {}
    if source == OLD_SET:
        observed = values(rows)
        return dict(
            n=len(rows),
            correct=totals(observed),
            joint_minus=paired([r["cluster"] for r in rows], observed),
        )
    assert len(rows) % 32 == 0
    all_hits = values(rows).reshape(-1, 4, len(RULES))
    second = rows[::4]
    for j, key in enumerate(CHANGES):
        assert all(r["view"] == key for r in rows[j::4])
        result[key] = totals(all_hits[:, j])
    result["all_three"] = totals(all_hits[:, :3].min(1))
    cluster = "source" if source == "alphabet" else "table"
    aggregate = dict(
        n=len(second),
        correct=result,
        stopped={k: sum(r["values"][k]["stop"] == "eos" for r in second) for k in RULES},
        returned_one={k: sum(r["values"][k]["single"] for r in second) for k in RULES},
        joint_minus=paired([r[cluster] for r in second], all_hits[:, 0]),
    )
    if source == "alphabet":
        aggregate["by_alphabet"] = strata(second, "source")
    elif source in ("stust", "bei", "tie"):
        aggregate["by_query_writer"] = strata(second, "hand")
    return aggregate


def verdict(panels):
    def above(k, v):
        return all(
            panels[k]["joint_minus"][ref]["interval"][0] > v for ref in ("practice", "calibrated")
        )

    test = dict(
        positive_handwriting=above("stust", 0),
        retained_alphabets=above("alphabet", -0.015),
        retained_reading=panels[OLD_SET]["joint_minus"]["practice"]["interval"][0] > -0.02,
    )
    for key in ("stust", "alphabet"):
        p = panels[key]
        exact = p["correct"]["exact"]
        test["exact_" + key] = 100 * (exact["practice"] - exact["joint"]) <= p["n"]
    t = panels["stust"]["correct"]["all_three"]
    test["stable_handwriting"] = t["joint"] >= t["practice"]
    return dict(
        checks=test,
        eligible=all(test.values()),
        positive_both=above("stust", 0) and above("alphabet", 0),
    )


def run(pin):
    root = cpu()
    started = time.perf_counter()
    assert __debug__ and not RESULT.exists() and not LEDGER.exists()
    freeze, h, doc = emit.frozen(pin)
    _, joint = previous.language()
    grouped = defaultdict(list)
    for row in pairs(freeze, doc, joint):
        grouped[row["cohort"]].append(row)
    del row
    assert sum(map(len, grouped.values())) == doc["cases"]
    grouped[OLD_SET] = list(reading(freeze, h, joint))
    summaries = {k: summarize(v) for k, v in grouped.items()}
    verdicts = verdict(summaries)
    for k, z in summaries.items():
        print(k, z["n"], z["correct"], flush=True)
    assert len(grouped[OLD_SET]) == 800 and time.perf_counter() - started < 3600
    ledger = save_rows(LEDGER, (r for group in grouped.values() for r in group))
    write(
        RESULT,
        dict(
            freeze=pin,
            code=sha(__file__),
            panels=summaries,
            ledger=ledger,
            resources=receipt(root, started),
            decision=verdicts,
            replicates=TRIALS,
            seed=SEED,
        ),
    )
    print(sha(RESULT), verdicts)


if __name__ == "__main__":
    run(*sys.argv[1:])
