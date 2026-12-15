"""Cross image orientation with page measurement under the common evaluation."""

from __future__ import annotations
import sys
import numpy as np
from research import (
    score_ilm_role as before,
    score_ilm_texture as baseline,
    verify_role_spacing as recheck,
)
from research.ilm_biography_data import check, read, write, sha, unpack, pack

p = recheck.producer
FINAL = p.PUBLIC / "result.json"


def refs(s):
    f = before.original.filename(s, "rectangles")
    check(read(before.original.FINAL)["splits"][s]["references"] == sha(f), "original references")
    return unpack(f)


def closed(pin, proof, earlier, layout):
    z = recheck.verify(pin, proof)
    check(sha(before.FINAL) == earlier and sha(baseline.FINAL) == layout, "two earlier results")
    cfg = z["config"]
    old = read(before.FINAL)
    check(
        old["config"]["freeze"] == cfg["source"] and read(baseline.FINAL)["freeze"] == cfg["texture"],
        "inputs",
    )
    for s in p.early.SPLITS:
        check(
            sha(p.early.data.LOCAL / (s + ".scores.jsonl.gz")) == old["splits"][s]["grades"],
            "earlier ledger",
        )
        check(
            sha(p.local.images.ROOT / (s + ".grades.jsonl.gz"))
            == read(baseline.FINAL)["splits"][s]["grade"],
            "local ledger",
        )
        for r in unpack(p.filename(s)):
            if "scores" not in r:
                continue
            check(sha(p.archive(r["page"])) == r["scores"], "score closure")
            for h in r["cells"].values():
                check(
                    all(sha(p.PRIVATE / "pixels" / (k + ".png")) == k for k in h["frames"]),
                    "complete files",
                )
    return dict(
        freeze=pin,
        audit=proof,
        first=earlier,
        local=layout,
        code=sha(__file__),
        previous=sha(before.__file__),
    )


def identity(x):
    return x["id"], x["form"], x["view"], x["role"]


def updated(s, cfg, earlier):
    camera = {
        identity(z): z
        for z in unpack(p.local.images.ROOT / (s + ".grades.jsonl.gz"))
        if z["arm"] == "local/independent"
    }
    previous = iter(earlier)
    for (page, claim, past, alt, origin), sheet, ref in zip(
        p.entries(s, cfg), unpack(p.filename(s)), refs(s), strict=True
    ):
        check(sheet["page"] == ref["page"] == page["page"], "same source")
        if claim["changed"]:
            _, b, line_ids = p.local.images.retrieve(s, claim, page)
            boxes, lines = b.tolist(), line_ids.tolist()
            grid = before.original.regions.Grid(b, line_ids)
            people = {a["id"]: a for a in ref["entries"]}
            new = dict(unavailable=False, fresh=recheck.candidates(sheet, alt), ordered=sheet["ordered"])
        for request in origin["queries"]:
            prior = next(previous)
            k = identity(prior)
            check(k == identity(request) and prior["query"] == request["query"], "prompt")
            if claim["changed"]:
                case = before.row(people, page, request, past, new, boxes, lines, grid)
            else:
                case = prior
            if request["form"] < 10:
                earlier_decision = camera.pop(k)
                check(
                    all(
                        bool(earlier_decision[m]) == case["arms"]["unchanged"][m] for m in before.METRICS
                    ),
                    "historical optical outcome",
                )
            yield case
    check(next(previous, None) is None and not camera, "same material")


def factor(old, new, weights):
    a = old.reshape(len(old), -1, len(before.ARMS)).mean(1)
    b = new.reshape(len(new), -1, len(before.ARMS)).mean(1)
    # Each column starts from a within-subject, within-form contrast.
    terms = {"camera": b[:, 0] - a[:, 0]}
    for k, idx in [
        ("matched", slice(1, None, 2)),
        ("permuted", slice(2, None, 2)),
        *((n, slice(i, i + 1)) for i, n in enumerate(before.ARMS[1:], 1)),
    ]:
        v = a[:, idx].mean(1)
        w = b[:, idx].mean(1)
        terms[k + "/unchanged_layout"] = v - a[:, 0]
        terms[k + "/local_layout"] = w - b[:, 0]
        terms[k + "/layout_after_orientation"] = w - v
        terms[k + "/interaction"] = (w - v) - (b[:, 0] - a[:, 0])
        terms[k + "/joint_change"] = w - a[:, 0]
    mat = np.stack(list(terms.values()), axis=1)
    estimate = mat.mean(axis=0)
    boot = (weights @ mat) / weights.sum(1, keepdims=True)
    bands = np.quantile(boot, [0.025, 0.975], axis=0)
    return {k: dict(delta=float(estimate[j]), ci=bands[:, j].tolist()) for j, k in enumerate(terms)}


def evaluate(s, seed, cfg):
    prior = list(unpack(p.early.data.LOCAL / (s + ".scores.jsonl.gz")))
    people, forms, _, original, _, _ = before.summarize(prior)
    after = list(updated(s, cfg, prior))
    names, layout, items, local, metrics, stats = before.summarize(after)
    check(people == names and layout == forms, "common enrolment")
    groups = [a for a, _ in people]
    weights = before.bootstrap(groups, seed)
    scores, cases = before.classify(people, forms, items, local, metrics, seed)
    tests = {}
    for name, selected in before.GROUPS.items():
        ix = [forms.index(i) for i in selected]
        a = original[:, ix]
        b = local[:, ix]
        tests[name] = factor(a, b, weights)
        for m, n in (("reader", "matched"), (p.early.ITEMS[0] + "_reader", p.early.ITEMS[0])):
            z = tests[name][n + "/local_layout"]
            direct = scores["components"][name]["contrasts"][m]
            check(
                abs(z["delta"] - direct["delta"]) < 1e-12
                and np.allclose(z["ci"], direct["ci"], rtol=0, atol=1.0e-12),
                "reduced intervals",
            )
        if name == "new":
            tests["wording"] = factor(
                a.transpose(1, 0, 2), b.transpose(1, 0, 2), before.wording_weights(seed)
            )
    file = p.PRIVATE / (s + ".scores.jsonl.gz")
    examples = p.PRIVATE / (s + ".examples.json")
    write(examples, cases)
    pack(file, after)
    check(list(unpack(file)) == after, "decisions")
    return dict(**scores, grades=sha(file), examples=sha(examples), per_form=stats, paired=tests)


def run(*pins):
    start = p.book.optics.begin()
    check(__debug__ and not FINAL.exists(), "new grade")
    c = closed(*pins)
    cfg = read(p.FINAL)["config"]
    splits = {s: evaluate(s, 606314 + i, cfg) for i, s in enumerate(p.early.SPLITS)}
    prior = read(before.FINAL)["decision"]
    now = before.decision(splits)
    d = dict(prior=prior, current=now, optional=prior["optional"] and now["optional"])
    info = dict(config=c, decision=d, splits=splits, cost=p.book.optics.cost(start, 7200))
    write(FINAL, info)
    print(sha(FINAL), d, info["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
