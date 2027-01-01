"""Grade the complete new documents and the original two development panels after masking."""

from collections import Counter, defaultdict
from statistics import mean
import sys
import numpy as np
import orjson
from research.ink_translation import grade as old
from equisymbol.ink_translation.reading import Input
from . import study as s, verify, reserve, ballot, emit
from .study import c

FILE = "scores.jsonl.gz"
VIEWS = ("picture", "typed")
MODES = emit.MODES
DRAWS = 10000


def authenticate(pin):
    votes = s.read("ballot", pin)
    verified = s.read("verification", votes["verification"])
    assert verified["outputs"] == votes["outputs"]
    doc = s.read("outputs", votes["outputs"])
    sources = s.read("camera", doc["camera"])
    books = s.read("reservation", sources["reservation"])
    assert (
        verified["reservation"] == sources["reservation"]
        and doc["camera"] == verified["camera"]
    )
    assert doc["old"] == s.OLD["outputs"] and books["source"] == s.WMT_SHA
    for item in (doc, sources, verified, votes, books):
        for name in item["files"]:
            s.file(item, name)
    grading = {r["id"]: r["grade"] for r in s.rows(votes, ballot.VOTES)}
    cards = {
        (r["case"], r["arm"]): (grading[r["id"]], r["stop"])
        for r in s.rows(verified, verify.JOIN)
    }
    assert len(cards) == 64 and len(grading) == verified["cards"]
    return votes, doc, sources, books, cards


def join_line(row, reply):
    if reply is None:
        return dict(text="", stop="unavailable", count=0, packet=None)
    return dict(
        text=reply["text"],
        stop=reply["stop"],
        count=len(reply["actions"]),
        packet=reply["packet"],
    )


def docs(books, cases):
    fields = Input(s.inventory())
    d = list(reserve.docs(fields.table))
    observed = defaultdict(list)
    for row in s.rows(books, reserve.ROWS):
        observed[row["group"]].append(("document", row["id"]))
    assert len(d) == len(observed) == 87
    for source, meta in zip(d, books["index"], strict=True):
        g = source["group"]
        assert source["hash"] == meta["hash"] and meta["group"] == g
        windows = observed[g]
        assert len(windows) == meta["sections"]
        for j, key in enumerate(windows):
            assert cases[key]["section"] == j
        yield dict(
            panel="document",
            group=g,
            domain=source["domain"],
            fresh=not meta["overlap"],
            source=source["text"],
            reference=source["ref"],
            windows=windows,
        )


def material(books, cases):
    old_doc = s.prior("inputs")
    images = s.initial.read("photos", old_doc["photos"])
    panels = s.initial.read("reservation", images["reservation"])
    corpus = [
        orjson.loads(x)
        for x in c.check(s.initial.WIN, s.initial.LABELS).read_bytes().splitlines()
    ]
    for name, src, _, file in old.read.offered(images, panels):
        for v in s.initial.rows(src, file):
            label = corpus[v["ordinal"]]
            assert (
                label["segment_id"] == v["key"]
                and c.digest(label["document_id"]) == v["group"]
            )
            assert (
                c.digest(label["source"]) == v["source"]
                and c.digest(label["target"]) == v["target"]
            )
            assert cases[name, v["order"]]["photo"] == v["photo"]
            yield dict(
                panel=name,
                group=v["group"],
                domain=v["domain"],
                source=label["source"],
                reference=label["target"],
                fresh=False,
                windows=[(name, v["order"])],
            )
    yield from docs(books, cases)


def details(v, reply, ref, src):
    hypothesis = "".join(x["text"] for x in reply)
    st = Counter(x["stop"] for x in reply)
    numbers = old.runs(hypothesis)
    correct = Counter(old.runs(ref))
    given = Counter(old.runs(src))
    common = correct & given

    def n(x):
        return sum(x.values())

    return dict(
        **old.measures(hypothesis, ref),
        sequence=numbers == old.runs(ref),
        common=n(common),
        found=n(common & Counter(numbers)),
        supplied=n(correct),
        shown=len(numbers),
        hit=n(correct & Counter(numbers)),
        exact=old.clear(hypothesis) == old.clear(ref),
        emitted=sum(x["count"] for x in reply),
        parts=len(reply),
        complete=sum(bool(x["text"].strip()) and x["stop"] == "eos" for x in reply),
        empty=sum(not x["text"].strip() for x in reply),
        stops=st,
        spelling=c.digest(hypothesis),
    )


def panel_rows(cases, proposals, access, records, cards):
    by = defaultdict(list)
    for r in records:
        by[r["panel"]].append(r)
    result = []
    for label, items in by.items():
        for i, v in enumerate(items):
            donor = next(
                z for z in items[i + 1 :] + items[:i] if z["group"] != v["group"]
            )

            def outputs(case, view, mode):
                written = []
                for address in case["windows"]:
                    loc = access[address + (view,)]
                    written.append(
                        join_line(
                            address,
                            None if loc is None else proposals[loc]["answers"][mode],
                        )
                    )
                return written

            src, ref = v["source"], v["reference"]
            eligible = bool(old.runs(src)) and old.runs(src) == old.runs(ref)
            methods = {}
            masked = {}
            windows = v["windows"]
            for mode in MODES:
                methods[mode] = {}
                for view in VIEWS:
                    exact = outputs(v, view, mode)
                    out = details(v, exact, ref, src)
                    out["exchanged"] = old.measures(
                        "".join(r["text"] for r in outputs(donor, view, mode)), ref
                    )["order"]
                    methods[mode][view] = out
                    key = windows[0][1], mode
                    if view == "picture" and key in cards:
                        grade, reason = cards[key]
                        assert exact[0]["stop"] == reason
                        masked[mode] = dict(
                            grade=grade,
                            stopped=bool(exact[0]["text"].strip()) and reason == "eos",
                        )
            trace = []
            for key in windows:
                where = access[key + ("picture",)]
                if where is not None:
                    trace.append(proposals[where]["sensitivity"])
            result.append(
                dict(
                    panel=label,
                    group=v["group"],
                    domain=v["domain"],
                    fresh=v["fresh"],
                    donor=donor["group"],
                    eligible=eligible,
                    methods=methods,
                    windows=windows,
                    masked=masked,
                    trace=trace,
                )
            )
    return result


def evaluate(pin):
    votes, doc, sources, books, cards = authenticate(pin)
    cases = emit.verify_inputs(sources, Input(s.inventory()))
    proposals = list(s.rows(doc, emit.ANSWERS))
    access = {
        (r["panel"], r["id"], r["view"]): r["location"]
        for r in s.rows(doc, emit.ADDRESS)
    }
    records = list(material(books, cases))
    items = panel_rows(cases, proposals, access, records, cards)
    assert len(items) == 329 + 43 + 87 and sum(len(q["windows"]) for q in items) == len(
        cases
    )
    return votes, doc, items


def total(rows, mode, view="picture"):
    outputs = [v["methods"][mode][view] for v in rows]
    sums = {
        name: sum(v[name] for v in outputs)
        for name in (
            "complete",
            "empty",
            "parts",
            "emitted",
            "found",
            "common",
            "supplied",
            "hit",
            "shown",
            "exact",
        )
    }

    def ratio(a, b):
        return sums[a] / sums[b] if sums[b] else None

    st = sum((Counter(v["stops"]) for v in outputs), Counter())
    n = [v["methods"][mode][view]["sequence"] for v in rows if v["eligible"]]
    read = [
        v["masked"][mode] for v in rows if view == "picture" and mode in v["masked"]
    ]
    return dict(
        **sums,
        stops=st,
        **{k: mean(z[k] for z in outputs) for k in ("order", "pooled", "exchanged")},
        digit_precision=ratio("hit", "shown"),
        digit_recall=ratio("hit", "supplied"),
        common_digit_recall=ratio("found", "common"),
        digits=len(n),
        sequences=sum(n),
        readings=len(read),
        grades=Counter(x["grade"] for x in read),
        whole=sum(x["stopped"] and x["grade"] == "whole" for x in read),
    )


def compare(rows):
    def distribution(records, difference):
        groups = sorted({v["group"] for v in records})
        index = {g: i for i, g in enumerate(groups)}
        keys = np.asarray([index[r["group"]] for r in records])
        draws = np.random.default_rng(s.SEED).integers(
            len(index), size=(DRAWS, len(index))
        )
        return old.estimate(
            np.asarray([difference(r) for r in records], dtype=float),
            (keys, draws, np.bincount(keys)[draws].sum(1)),
        )

    def eval_pair(v, item, column):
        return (
            v["methods"]["full"]["picture"]["order"]
            - v["methods"][item]["picture"][column]
        )

    result = {
        label: distribution(rows, lambda r: eval_pair(r, k, p))
        for label, k, p in (
            ("earlier", "write", "order"),
            ("generator", "generate", "order"),
            ("source", "full", "exchanged"),
        )
    }
    eligible = [v for v in rows if v["eligible"]]
    for key in ("generate", "write"):
        if eligible:
            result["digits_" + key] = distribution(
                eligible,
                lambda r: int(r["methods"]["full"]["picture"]["sequence"])
                - int(r["methods"][key]["picture"]["sequence"]),
            )
    return result


def describe(rows, detail=True):
    def by(predicate):
        return {m: total([r for r in rows if predicate(r)], m) for m in MODES}

    traces = [q for z in rows for q in z["trace"]]
    core = {k: {m: total(rows, m, k) for m in MODES} for k in VIEWS}
    difference = compare(rows)
    x = np.asarray([q["radius"] for q in traces])
    return dict(
        segments=len(rows),
        documents=len({v["group"] for v in rows}),
        score=core,
        contrasts=difference,
        changed=sum(v["changed"] for v in traces),
        content_changes=sum(
            v["methods"]["full"]["picture"]["spelling"]
            != v["methods"]["generate"]["picture"]["spelling"]
            for v in rows
        ),
        steps=sum(q["actions"] for q in traces),
        paths=len(traces),
        ties=sum(q["ties"] for q in traces),
        radius=np.quantile(x, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist(),
        switched=np.sum([q["departure"] for q in traces], axis=0).tolist(),
        domains={
            d: by(lambda v: v["domain"] == d)
            for d in sorted({v["domain"] for v in rows})
        }
        if detail
        else {},
    )


def decision(out):
    t, scr, x = map(out.__getitem__, ("typeset", "screen", "document"))
    assert t["score"]["picture"]["full"]["digits"] == 57
    checks = {}
    for k, p in (("typeset", t), ("document", x)):
        r = p["score"]["picture"]["full"]
        checks[k + "_overlap"] = r["order"] >= 0.25
        checks[k + "_stop"] = r["complete"] >= 0.95 * r["parts"]
        checks[k + "_previous"] = p["contrasts"]["earlier"]["ci"][0] > 0
        checks[k + "_switch"] = p["contrasts"]["source"]["ci"][0] > 0.12
    checks["digits"] = t["score"]["picture"]["full"]["sequences"] >= 36
    checks["screens"] = scr["contrasts"]["earlier"]["ci"][0] > -0.025
    control = t["contrasts"]["digits_generate"]["ci"][0] > 0 and all(
        w["contrasts"]["generator"]["ci"][0] > -0.01 for w in (t, x)
    )
    return dict(checks=checks, eligible=all(checks.values()), copy_gain=control)


def main(pin):
    t, b = s.begin(
        "score",
        s.R / "grade.py",
        s.R / "ballot.py",
        s.R / "verify.py",
        *emit.BINDINGS,
        s.initial.R / "grade.py",
        s.R / "reserve.py",
        c.check(s.path("ballot"), pin),
    )
    votes, doc, rows = evaluate(pin)
    panels = {
        p: describe([r for r in rows if r["panel"] == p])
        for p in ("typeset", "screen", "document")
    }
    digits = panels["typeset"]["score"]["picture"]["write"]
    assert digits["sequences"] == 36 and digits["digits"] == 57
    for p in ("typeset", "screen"):
        assert (
            abs(
                panels[p]["score"]["picture"]["write"]["order"]
                - s.prior("score")["panels"][p]["score"]["write"]["picture"]["order"]
            )
            < 1e-14
        )
    fresh = [r for r in rows if r["fresh"]]
    gates = decision(panels)
    print(gates, flush=True)
    s.finish(
        "score",
        t,
        b,
        ballot=pin,
        outputs=votes["outputs"],
        seed=s.SEED,
        draws=DRAWS,
        verification=votes["verification"],
        panels=panels,
        unmatched=describe(fresh, False) if fresh else None,
        decision=gates,
        files={FILE: c.rows(s.W / FILE, rows)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
