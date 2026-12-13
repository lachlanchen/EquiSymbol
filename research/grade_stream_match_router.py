"""Compare actual returned glyphs after both new decoding records are complete."""

from __future__ import annotations

from collections import defaultdict
import sys
import time
import numpy as np

from radial.stream_folio import Folio
from radial.stream_local_words import realize
from research import emit_stream_match_router as emit
from research import grade_stream_visual_match as earlier
from research.emit_stream_match_router import (
    PUB,
    LOCAL,
    MODES,
    RULES,
    NEW_SET,
    OLD_SET,
    model,
    previous,
    load_rows,
    save_rows,
    read,
    write,
    sha,
)
from research.prepare_stream_visual_match import GOLD, CHANGES, cpu, receipt

RESULT = PUB / "result.json"
LEDGER = LOCAL / "scores.jsonl.gz"
SEED = 841402
VERIFY = "91ee80e1e0e926a88713be8dea817348216f381e0bed3d1e92d01719548ef0d2"
PRIOR = "a13499a13cbf8c000fce52f4318241db49a05ce0bcd7f9d2135ce067aa04a424"


def verified_rows():
    check = earlier.PUB / "verification.json"
    assert sha(check) == VERIFY and sha(earlier.RESULT) == PRIOR
    first = read(earlier.RESULT)
    assert (
        read(check)["result"] == PRIOR
        and first["freeze"] == emit.EARLIER
        and first["code"] == sha(earlier.__file__)
    )
    return load_rows(earlier.LEDGER, first["ledger"])


def raw(freeze, name):
    seq = [load_rows(emit.file(name, k), freeze["outputs"][name][k]["sha256"]) for k in MODES]
    for i, rows in enumerate(zip(*seq, strict=True)):
        assert all(r["id"] == i and not r["basis"]["mode_changes"] for r in rows)
        a, b = [r["attention"] for r in rows]
        assert (
            a["brush"] == 0.5
            and a["null"][:2] == b["null"][:2]
            and a["preferred"][:2] == b["preferred"][:2]
        )
        assert 0.00999 <= b["brush"] <= 0.99001 and a["images"] == b["images"] and a["time"] == b["time"]
        assert all(
            abs(r["null"][2] - ((1 - r["brush"]) * r["null"][0] + r["brush"] * r["null"][1])) < 2e-7
            for r in (a, b)
        )
        yield dict(zip(MODES, rows, strict=True))


def pairs(freeze, doc, joint, prior):
    pics, order = emit.prior.library(doc)
    bound = load_rows(emit.REQUESTS, freeze["requests"])
    truth = load_rows(GOLD, doc["key"])
    for i, (p, target, outputs) in enumerate(zip(bound, truth, raw(freeze, NEW_SET), strict=True)):
        base = next(prior)
        assert (
            p["id"] == target["id"] == base["id"] == i
            and base["view"] == target["view"] == CHANGES[i % 4]
        )
        assert all(base[k] == target[k] for k in ("table", "cohort", "row", "source", "hand"))
        folio = Folio(tuple(pics[j] for j in p["objects"]))
        where = order[target["expected"]]
        expected = pics[where]
        slot = p["objects"].index(where)
        for k, v in outputs.items():
            ids = tuple(v["actions"])
            previous.previous.verify_action(v["actions"], v["stop"], len(folio), False)
            reply = realize(joint, folio, ids)
            assert reply.stop == v["stop"] and reply.actions == ids
            one = len(reply.visual) == 1 and len(reply.addresses) == 1
            hit = one and reply.stop == "eos" and reply.visual.cells[0] == expected
            assert hit == (ids == (model.V + slot, model.END))
            base["values"][k] = dict(
                success=hit,
                single=one,
                stop=reply.stop,
                surface=reply.visual.fingerprint,
                field=reply.transfer["sha256"],
                attention=v["attention"],
            )
        assert base["values"]["router"]["attention"]["images"] == 17
        yield base
    assert i + 1 == doc["cases"]


def reading(freeze, h, joint, prior):
    letters, inputs = emit.regression(h)
    key = read(previous.previous.RESULT)
    assert sha(previous.previous.RESULT) == read(emit.prior.past.SCORED)["previous"]
    ids = {r["id"] for r in inputs}
    refs = {r["id"]: r for r in load_rows(previous.previous.ROWS, key["rows"]) if r["id"] in ids}
    for i, (p, outputs) in enumerate(zip(inputs, raw(freeze, OLD_SET), strict=True)):
        row = next(prior)
        g = refs[p["id"]]
        assert row["cohort"] == OLD_SET and row["id"] == i and row["old"] == p["id"]
        assert row["cluster"] == g["cluster"] and p["objects"] == g["objects"]
        bank = Folio(tuple(letters[j] for j in p["objects"]))
        for k, v in outputs.items():
            reply = previous.previous.recover(joint, bank, p, v, "visual")
            row["values"][k] = dict(
                success=previous.hit(reply, g["target"]),
                stop=reply["stop"],
                surface=reply["surface"],
                attention=v["attention"],
            )
        yield row
    assert i + 1 == 800 and not list(prior)


def paired(groups, hits):
    pos, n = earlier.weights(groups)
    x = np.zeros((n, len(RULES)), dtype=np.int64)
    np.add.at(x, pos, hits)
    denom = np.bincount(pos)
    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = []
    for _ in range(40):
        i = rng.integers(n, size=(250, n))
        t = x[i].sum(1)
        samples.append((t[:, -1:] - t[:, :-1]) / denom[i].sum(1)[:, None])
    bands = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0).T
    diff = hits[:, -1:] - hits[:, :-1]
    return {
        name: dict(
            clusters=n,
            n=len(groups),
            average=float(diff[:, i].mean()),
            gains=int((diff[:, i] > 0).sum()),
            losses=int((diff[:, i] < 0).sum()),
            interval=bands[i].tolist(),
        )
        for i, name in enumerate(RULES[:-1])
    }


def hits(rows):
    return np.asarray([[int(r["values"][k]["success"]) for k in RULES] for r in rows], np.int64)


def totals(x):
    return dict(zip(RULES, x.sum(0).tolist(), strict=True))


def diagnostic(rows):
    a = [r["values"]["router"]["attention"] for r in rows]
    w = np.array([r["brush"] for r in a])
    p, q, m = np.array([r["preferred"] for r in a]).T
    return dict(
        n=len(a),
        brush=float(w.mean()),
        quantiles=np.quantile(w, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        disagree=int((p != q).sum()),
        null=np.mean([r["null"] for r in a], axis=0).tolist(),
        null_wins=[int(np.count_nonzero(v == -1)) for v in (p, q, m)],
        no_previous=sum(r["images"] == 1 for r in a),
        different_from_equal=sum(
            r["values"]["router"]["surface"] != r["values"]["equal"]["surface"] for r in rows
        ),
    )


def panel(rows):
    key = rows[0]["cohort"]
    if key == OLD_SET:
        main = rows
        groups = [r["cluster"] for r in rows]
        scores = totals(hits(rows))
        route = diagnostic(rows)
    else:
        main = rows[::4]
        groups = [r["source" if key == "alphabet" else "table"] for r in main]
        x = hits(rows).reshape(-1, 4, len(RULES))
        assert all(row["view"] == CHANGES[i % 4] for i, row in enumerate(rows))
        scores = {name: totals(x[:, j]) for j, name in enumerate(CHANGES)}
        scores["all_three"] = totals(x[:, :3].min(1))
        route = {name: diagnostic(rows[j::4]) for j, name in enumerate(CHANGES)}
    data = dict(
        n=len(main),
        correct=scores,
        attention=route,
        router_minus=paired(groups, hits(main)),
        eos={k: sum(r["values"][k]["stop"] == "eos" for r in main) for k in RULES},
    )
    if key in ("alphabet", "bei", "tie", "stust"):
        bins = defaultdict(list)
        public = key == "alphabet"
        for r in main:
            bins[r["source" if public else "hand"]].append(r)
        data["details"] = {
            k if public else str(i + 1): dict(n=len(bins[k]), correct=totals(hits(bins[k])))
            for i, k in enumerate(sorted(bins))
        }
    return data


def decision(panels):
    def lower(name, comparator):
        return panels[name]["router_minus"][comparator]["interval"][0]

    gates = {}
    for tag, cutoff, extra in (("stust", 0, "brush"), ("alphabet", -0.015, "original")):
        for vs in ("practice", "calibrated"):
            gates[tag + "_" + vs] = lower(tag, vs) > cutoff
        gates[tag + "_" + extra] = lower(tag, extra) > -0.015
        q = panels[tag]
        # The earlier exact-key comparator is Practice. Also expose the two strongest specialty controls.
        exact = q["correct"]["exact"]
        gates[tag + "_identical"] = 100 * (exact["practice"] - exact["router"]) <= q["n"]
    conjunction = panels["stust"]["correct"]["all_three"]
    gates["actions"] = conjunction["router"] >= conjunction["practice"]
    gates["reading"] = lower(OLD_SET, "practice") > -0.02
    x, y = [lower(k, "equal") for k in ("alphabet", "stust")]
    return dict(
        checks=gates,
        eligible=all(gates.values()),
        learned_contribution=max(x, y) > 0 and min(x, y) > -0.015,
    )


def main(pin):
    root = cpu()
    t = time.perf_counter()
    assert __debug__ and not RESULT.exists() and not LEDGER.exists()
    freeze, h, doc = emit.frozen(pin)
    old = verified_rows()
    _, joint = previous.language()
    groups = defaultdict(list)
    for row in pairs(freeze, doc, joint, old):
        groups[row["cohort"]].append(row)
    groups[OLD_SET] = list(reading(freeze, h, joint, old))
    summaries = {k: panel(v) for k, v in groups.items()}
    for name, s in summaries.items():
        print(name, s["n"], s["correct"] if name == OLD_SET else s["correct"]["second"], flush=True)
    verdict = decision(summaries)
    ledger = save_rows(LEDGER, (r for g in groups.values() for r in g))
    assert time.perf_counter() - t < 3600
    write(
        RESULT,
        dict(
            freeze=pin,
            previous=PRIOR,
            verification=VERIFY,
            panels=summaries,
            seed=SEED,
            replicates=10000,
            ledger=ledger,
            decision=verdict,
            resources=receipt(root, t),
            code=sha(__file__),
        ),
    )
    print(sha(RESULT), verdict)


if __name__ == "__main__":
    main(*sys.argv[1:])
