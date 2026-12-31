"""Variable questions and passage-clustered uncertainty at fixed reader weights."""

from collections import defaultdict
import sys
import numpy as np
from equisymbol import number_places as g
from research.reading_quantities import grade as last
from . import data, emit, study as s
from .study import c


def open_data(pin):
    packet = s.read("freeze", pin)
    d = s.read("read", packet["read"])
    assert (
        packet["verified"]
        and d["outputs"] == packet["outputs"]
        and d["files"] == packet["files"]
    )
    assert packet["previous"] == d["previous"] and packet["panel"] == d["panel"]
    for k in d["files"]:
        s.file(d, k)
    panel = s.read("panel", d["panel"])
    proof = emit.parent.read("check", d["previous"])
    earlier = emit.parent.read("result", proof["result"])
    control = emit.parent.read(
        "course", emit.parent.read("freeze", earlier["freeze"])["course"]
    )
    assert proof["verified"] and earlier["verified"] and panel["verified"]
    return packet, panel, control["majority"], earlier["retention"]


def observe(packet, panel, majority):
    refs = list(s.rows(panel, "labels.gz"))
    assert panel["details"]["rows"] == len(refs)
    for row in s.rows(packet, emit.emit.LOG):
        meta = {k: row[k] for k in ("id", "i", "corpus", "group", "view", "mate")}
        ref = refs[row["i"]]
        assert ref["id"] == row["id"] and ref["i"] == row["i"]
        points = [p[2] for p in row.get("points", [])]
        if row["view"] == "typed" and not row.get("error"):
            assert points == ref["values"]
        label = ref["label"]
        text = g.decimal(label[-1])
        if row["corpus"] == "math":
            yield dict(
                meta,
                operator=g.NAMES[label[0]],
                extra=len(ref["values"]) > 2,
                ocr=points == ref["values"],
                majority=last.simple(row, majority, label[-1]),
                fields={k: last.one(row, k, label) for k in s.ALL},
            )
            continue
        other = refs[row["mate"]]
        assert other["values"] == ref["values"]
        wrong = g.decimal(other["label"][-1])
        assert text != wrong
        fields = {}
        for k in s.ALL:
            out, got, status = last.content(row, k)
            fields[k] = dict(
                hit=int(out is not None and got == text),
                swapped=int(out is not None and got == wrong),
                packet=out["output"]["packet"] if out else None,
                status=status,
            )
        yield dict(
            meta,
            kind=data.pair_type(label[0], other["label"][0]),
            ocr=points == ref["values"],
            fields=fields,
        )


def matched(group):
    items = {r["i"]: r for r in group}
    assert len(items) == len(group)
    pairs = []
    for i, a in items.items():
        j = a["mate"]
        if j < i:
            continue
        b = items[j]
        assert (
            i != j
            and b["mate"] == i
            and a["kind"] == b["kind"]
            and a["group"] == b["group"]
        )
        results = {}
        for k in s.ALL:
            x, y = a["fields"][k], b["fields"][k]
            assert x["hit"] + x["swapped"] <= 1 and y["hit"] + y["swapped"] <= 1
            stable = x["packet"] is not None and x["packet"] == y["packet"]
            double = x["hit"] * y["hit"]
            assert not (stable and double)
            results[k] = dict(
                both=double,
                hits=x["hit"] + y["hit"],
                moved=x["swapped"] * y["swapped"],
                stable=int(stable),
                first=x["hit"],
                second=y["hit"],
                declines=int(x["status"] == "decline") + int(y["status"] == "decline"),
            )
        pairs.append(
            dict(
                i=i,
                j=j,
                group=a["group"],
                kind=a["kind"],
                fields=results,
                ocr=a["ocr"] and b["ocr"],
            )
        )
    assert len(pairs) * 2 == len(group) and len({r["group"] for r in pairs}) == len(
        pairs
    )
    return pairs


def summarize(group):
    table = dict(n=len(group), ocr=sum(r["ocr"] for r in group))
    for k in s.ALL:
        table[k] = {
            v: sum(r["fields"][k][v] for r in group)
            for v in ("hits", "both", "moved", "stable", "first", "second", "declines")
        }
    return table


def bootstrap(values, groups, ix):
    d = np.asarray(values)
    n = int(np.max(groups)) + 1
    totals = np.bincount(groups, weights=d, minlength=n)
    sizes = np.bincount(groups, minlength=n)
    sims = totals[ix].sum(1) / sizes[ix].sum(1)
    return dict(
        delta=float(d.mean()),
        ci=np.quantile(sims, [0.025, 0.975]).tolist(),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        n=len(d),
        groups=n,
    )


def compare(rows, metric, exchange, partner=None):
    mapping = {}
    ids = np.array([mapping.setdefault(r["group"], len(mapping)) for r in rows])
    g = len(mapping)
    ix = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, g, (10000, g))
    if partner is not None:
        assert [r["i"] for r in partner] == [r["i"] for r in rows]
    effects = {}
    for a, b in [
        ("result_only", "retained"),
        ("calculation", "retained"),
        ("calculation", "result_only"),
        *((k, "moved") for k in s.ALL),
    ]:
        x = [r["fields"][a][metric] for r in rows]
        if b == "moved":
            y = [
                r["fields"][a][exchange] for r in (rows if partner is None else partner)
            ]
        else:
            y = [r["fields"][b][metric] for r in rows]
        effects[a + "-" + b] = bootstrap(np.subtract(x, y), ids, ix)
    return effects


def evaluate(rows, qualification, retained):
    papers = defaultdict(list)
    switch = defaultdict(list)
    for r in rows:
        (papers if r["corpus"] == "math" else switch)[r["view"]].append(r)
    scores = {k: last.stats(v) for k, v in papers.items()}
    for op in ("difference", "sum"):
        scores[op] = last.stats([x for x in papers["pictured"] if x["operator"] == op])
    effects = defaultdict(dict)
    for k in ("exact", "supported"):
        contrasts = compare(papers["pictured"], k, k, papers["moved"])
        for name, summary in contrasts.items():
            effects[name][k] = summary
    paired = {}
    for key, group in switch.items():
        z = matched(group)
        strata = {
            kind: summarize([r for r in z if r["kind"] == kind])
            for kind in ("retrieval", "mixed", "calculation")
        }
        paired[key] = dict(
            all=summarize(z), scores=strata, comparisons=compare(z, "both", "moved")
        )
    guards = dict(retained)
    if paired["pictured"]["all"]["n"] >= 32:
        tab = paired["pictured"]["all"]
        guards["switch"] = dict(n=tab["n"], **{k: tab[k]["both"] for k in s.ALL})
    return dict(
        transfer=scores,
        comparisons=dict(effects),
        two_questions=paired,
        checks=guards,
        decision=last.decision(scores, effects, guards, qualification),
    )


def main(pin):
    t, b = s.begin("result", s.path("freeze"), s.path("read"), s.path("panel"))
    packet, panel, majority, retained = open_data(pin)
    rows = list(observe(packet, panel, majority))
    assert packet["outputs"] == len(rows) * 3
    report = evaluate(rows, panel["qualification"], retained)
    path = "outcomes.gz"
    print(
        report["transfer"]["pictured"],
        report["two_questions"]["pictured"]["all"],
        flush=True,
    )
    s.finish(
        "result",
        t,
        b,
        verified=True,
        freeze=pin,
        files={path: c.rows(s.W / path, rows)},
        seed=s.SEED,
        draws=10000,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
