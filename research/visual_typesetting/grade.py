"""Score only after reconstructing all physical runs in all views on all three writers."""

from collections import Counter
import sys
import numpy as np

from equisymbol.visual_dialogue import volume, letterpress as lp, ink
from research.visual_dialogue import common as c
from research.inline_glyphs import traces, grade as original
from . import choose as d, prepare, views as v, capture

RESULT = d.E / "result.json"
DETAIL = d.W / "grades.jsonl.gz"


def immediate(claim):
    if claim is None:
        return False
    rec = claim["answer"]["record"]
    events = rec["actions"] if "actions" in rec else rec["boundaries"]
    return (
        len(events) == 1 and rec["stop"] in c.STOP and rec["valid"] and not rec["parts"]
    )


def coverage(refs):
    inventory = lp.alphabet()
    counts = Counter()
    distinct = set()
    for item in refs:
        for q in item["questions"]:
            for part in q["pieces"]:
                if part["picture"]:
                    continue
                text = part["text"]
                run = ink.typeset(text).strip_labels()
                labels = lp.read(run)
                counts["runs"] += 1
                counts["exact"] += int(None not in labels and "".join(labels) == text)
                counts["cells"] += len(run)
                counts["unidentified"] += labels.count(None)
                distinct.update(g.digest for g in run.cells)
                counts["ambiguous"] += sum(
                    len(inventory.get(g.digest, ())) > 1 for g in run.cells
                )
    return dict(
        **counts,
        shapes=len(distinct),
        printed_shapes=len(inventory),
        collisions=sum(len(a) > 1 for a in inventory.values()),
    )


def join(source, refs, records):
    out = []
    with volume.library() as book:
        for i, (r, ref) in enumerate(zip(source, refs, strict=True)):
            assert dict(d.view(book, ref), ordinal=i) == r
            original.verify_reference(ref, book)
            turns = []
            for j, q in enumerate(ref["questions"]):
                methods = {}
                for arm in v.ARMS:
                    result = records[arm][i]["turns"][j]
                    assert result["question"] == q["question"]
                    scores = {}
                    for key, claim in result["views"].items():
                        correct = key != "actual" or result["shared"]
                        grade = original.grade(q["pieces"], claim, correct)
                        if grade["failure"] == "invalid_bytes" and arm != "split":
                            grade["failure"] = "unreadable_cell"
                        scores[key] = dict(**grade, immediate=immediate(claim))
                    methods[arm] = scores
                assert len({p["actual"]["read_page"] for p in methods.values()}) == 1
                turns.append(
                    dict(
                        variant=q["variant"],
                        zh=q["zh"],
                        question=q["question"],
                        methods=methods,
                    )
                )
            out.append(dict(**traces.identity(r), kind=ref["kind"], turns=turns))
    return out


def difference(a, b, draws):
    assert a.shape == b.shape and a.shape[0] == draws.shape[1]
    delta = a - b
    return dict(
        mean=float(delta.mean()),
        gains=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        interval=np.quantile(
            delta.mean(axis=1)[draws].mean(axis=1), [0.025, 0.975]
        ).tolist(),
    )


def binary(data, arm, view):
    return np.array(
        [
            [
                q["methods"][arm][view]["immediate"]
                for q in f["turns"]
                if q["variant"] < 2
            ]
            for f in data
        ],
        dtype=np.float64,
    )


def scores(data):
    draws = np.random.Generator(np.random.PCG64(d.SEED)).integers(
        len(data), size=(10000, len(data))
    )
    full = {}
    for key in ("actual", "supplied", "rotated"):
        table = {}
        arrays = {}
        for arm in v.ARMS:
            table[arm], arrays[arm] = original.summarize(data, arm, key)
            table[arm]["false_stop"] = int(binary(data, arm, key).sum())
        table["omission_vs"] = {
            k: difference(arrays["omission"], arrays[k], draws)
            for k in ("split", "repetition")
        }
        full[key] = table
    refused = {k: binary(data, k, "absent") for k in v.ARMS}
    absent = {
        k: dict(
            stopped=int(x.sum()),
            requests=int(x.size),
            rate=float(x.mean()),
            controls=sum(
                q["methods"][k]["absent"]["immediate"]
                for f in data
                for q in f["turns"]
                if q["variant"] >= 2
            ),
        )
        for k, x in refused.items()
    }
    absent["omission_vs"] = {
        k: difference(refused["omission"], refused[k], draws)
        for k in ("split", "repetition")
    }
    return dict(n=len(data), **full, absent=absent)


def conditions(s):
    actual = s["actual"]
    proposed = actual["omission"]
    default = actual["split"]
    gain = actual["omission_vs"]
    missing = s["absent"]
    false = s["supplied"]["omission"]

    def control(k):
        a, b = proposed[k], default[k]
        assert a["n"] == b["n"] == s["n"]
        return 2 * a["whole"] >= a["n"] and 20 * (a["whole"] - b["whole"]) >= -a["n"]

    return dict(
        paired=proposed["rate"] >= 0.5,
        improved=gain["split"]["interval"][0] > 0,
        type=control("type_only"),
        picture=control("picture_only"),
        preserved=gain["repetition"]["interval"][0] >= -0.05,
        refused=missing["omission"]["rate"] >= 0.80,
        omission_gain=missing["omission_vs"]["repetition"]["interval"][0] > 0,
        false_stops=20 * false["false_stop"] <= false["mixed"]["n"],
    )


def run(pin):
    clock = c.start()
    if DETAIL.exists() or RESULT.exists():
        raise FileExistsError(RESULT)
    _, source, records = capture.reopen(pin)
    spec = c.read(d.SOURCE, prepare.SOURCE)
    refs = list(c.consume(d.D / "key.jsonl.gz", spec["files"]["key"]))
    assert d.m.census(refs) == spec["review"]
    inventory = {p: coverage([r for r in refs if r["pool"] == p]) for p in d.m.DOMAINS}
    cases = join(source, refs, records)
    tables = {p: scores([r for r in cases if r["pool"] == p]) for p in d.m.DOMAINS}
    gates = {p: conditions(v) for p, v in tables.items()}
    output = c.rows(DETAIL, cases)
    decision = dict(
        freeze=pin,
        source=prepare.SOURCE,
        detail=output,
        conditions=gates,
        accepted=all(all(x.values()) for x in gates.values()),
        pools=tables,
        coverage=inventory,
        seed=d.SEED,
        cost=c.cost(clock),
    )
    print("graded", c.save(RESULT, decision), gates, decision["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
