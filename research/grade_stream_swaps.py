"""Grade the three registered continuations and the frozen shifted reader together."""

from __future__ import annotations
from collections import defaultdict, Counter
from contextlib import ExitStack
from hashlib import sha256
from time import perf_counter
import sys
import numpy as np

from research import check_stream_swaps as check
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

emit = check.emit
grade = check.grade
run = grade.run
PATH = emit.fit.PUBLIC
RESULT = PATH / "result.json"
LEDGER = PATH / "grades.jsonl.gz"
SCORES = "9b123c11baa735b55756a8c46f1d948641dbd82db03c225f927ebcb5f874760c"
ARMS = ("shift", *emit.fit.ARMS)
DRAWS = 10000
SEED = 20261226
PROGRAM = ("research/grade_stream_swaps.py", *grade.BOUND)


def logpost(blob, m, where):
    mat = np.frombuffer(blob, "<f4").reshape(m, 96).astype(np.float64)
    largest = mat.max()
    z = np.exp(mat - largest).sum()
    assert np.isfinite(largest) and np.isfinite(z) and z >= 1
    return float((mat[where, 0] - largest) - np.log(z))


def joined(rows, original):
    data = defaultdict(list)
    offsets = Counter()
    for r, old in zip(rows, original, strict=True):
        assert {k: v for k, v in r.items() if k not in ("arms", "scores")} == {
            k: v for k, v in old.items() if k not in ("arms", "scores")
        }
        for name in ("shift", "shift-erased"):
            if name in old["arms"]:
                r["arms"][name] = old["arms"][name]
                r["scores"][name] = old["scores"][name]
        data[r["section"]].append(r)
        if r["section"] != "transfer":
            for a in ARMS:
                assert a in r["arms"]
                offsets[a] += r["sizes"][1] * 96 * 4
    return data, offsets


def physical(rows, offsets, joint):
    study = run.transfer.study
    transfer = grade.transfer
    requests, manifest = study.requests(run.RESERVED)
    assert sha(study.KEY) == manifest["key"]
    replies = iter(rows)
    with ExitStack() as stack:
        bands = {
            a: stack.enter_context(
                ((run.NEW if a == "shift" else emit.PRIVATE) / (a + ".logits")).open("rb")
            )
            for a in ARMS
        }
        for a, f in bands.items():
            f.seek(offsets[a])
        for req, key, addr in zip(requests, read(study.KEY), manifest["cases"], strict=True):
            assert req["rank"] == key["rank"] == addr["rank"]
            assert study.spans(req, key) == (req["chunks"], key["slot"])
            pictures = study.marks(joint, req["article"], req["digests"])
            assert all(joint.known(g) is None for g in pictures)
            for (side, mode, erase), q, p in study.trials(joint, req):
                r = next(replies)
                size = len(q) + len(p)
                assert r["uid"] == f'{req["rank"]}/{side}/{mode}/{erase}'
                assert [q.fingerprint, p.fingerprint] == [r["q_pixels"], r["p_pixels"]]
                slot = key["slot"][side] ^ int(mode == "exchange")
                if mode != "original":
                    (target,) = [i for i, g in enumerate(p.cells) if g.digest == pictures[slot].digest]
                values = {}
                for a, f in bands.items():
                    emitted = r["arms"].get(a)
                    out = transfer.selected(p, dict(output=emitted, n=size), size, joint.known)
                    if emitted:
                        raw = f.read(4 * 96 * len(p))
                        assert sha256(raw).hexdigest() == r["scores"][a]
                    if mode == "original":
                        score = transfer.score_text(
                            out, key["answers"][side], req["context"], addr["language"], selector=True
                        )
                    else:
                        score = transfer.score_image(
                            out, pictures[slot], pictures[1 - slot], selector=True
                        )
                        if emitted:
                            start = emitted["left"]
                            end = emitted["right"]
                            assert (start <= target < end) == bool(score["has_wanted"])
                            assert (start == target and end == target + 1) == bool(score["exact"])
                            lp = logpost(raw, len(p), target)
                            assert lp <= 0 and (lp <= -np.log(2) or score["exact"])
                            score.update(
                                log_mass=lp,
                                majority=int(lp > -np.log(2)),
                                start_match=int(start == target),
                                length_one=int(end == start + 1),
                                position=start,
                            )
                    assert score["supported"] == int(size <= 960)
                    values[a] = score | dict(sha256=out["hash"])
                yield dict(
                    index=r["index"],
                    doc=req["rank"],
                    slot=side,
                    lang=addr["language"],
                    view=mode,
                    track=addr["track"],
                    blank=erase,
                    arms=values,
                    supported=size <= 960,
                )
        assert next(replies, None) is None and all(not f.read(1) for f in bands.values())


def grades(rows, offsets, joint):
    orig = read(grade.RESULT)
    older = iter(load_rows(grade.LEDGER, orig["evidence"]))
    for sec, generated in zip(
        run.SECTIONS,
        (
            grade.primary.apply(rows["primary"], joint),
            grade.fresh(rows["new"]),
            grade.additional(rows["additional"]),
            physical(rows["transfer"], offsets, joint),
        ),
        strict=True,
    ):
        for r, d in zip(generated, rows[sec], strict=True):
            ref = next(older)
            assert sec == ref["section"] and r["index"] == d["index"]
            fields = {k: v for k, v in ref.items() if k not in ("section", "arms")}
            assert all(r[k] == v for k, v in fields.items())
            items = {}
            for a in (*ARMS, *(a + "-erased" for a in ARMS if a + "-erased" in d["arms"])):
                reply = r["arms"][a]
                if a in d["arms"]:
                    assert reply["sha256"] == d["arms"][a]["sha256"]
                else:
                    assert sec == "transfer" and not r["supported"]
                if a in ("shift", "shift-erased"):
                    assert all(reply[k] == v for k, v in ref["arms"][a].items())
                items[a] = reply
            yield fields | dict(section=sec, arms=items)
        print("verified grade controls", sec, len(rows[sec]), flush=True)
    assert next(older, None) is None


def compare(x, y, seed=SEED):
    x, y = (np.asarray(v, dtype="i1") for v in (x, y))
    if x.shape != y.shape or x.ndim != 1 or not len(x):
        raise ValueError("Paired independent groups required")
    d = x - y
    gen = np.random.Generator(np.random.PCG64(seed))
    bs = np.empty(DRAWS)
    for i in range(0, DRAWS, 250):
        idx = gen.integers(0, len(d), size=(250, len(d)))
        bs[i : i + 250] = d[idx].mean(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(
        n=len(d),
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        change=float(d.mean()),
        lower=float(lo),
        upper=float(hi),
    )


def tallies(items):
    n = len(items)
    if n == 0:
        return {}
    columns = {}
    for k in items[0]["arms"]:
        assert all(k in r["arms"] for r in items)
        col = [r["arms"][k] for r in items]
        columns[k] = {
            p: sum(int(v[p]) for v in col)
            for p in (
                "exact",
                "literal",
                "normalized",
                "has_wanted",
                "foil",
                "extra",
                "neither",
                "start_match",
                "length_one",
                "majority",
            )
            if all(p in v for v in col)
        }
        groups = defaultdict(list)
        for r in items:
            groups[r["doc"]].append(r["arms"][k]["exact"])
        columns[k]["complete"] = sum(all(x) for x in groups.values())
    return dict(groups=len(groups), questions=n, arms=columns)


def evaluate(rows):
    text = defaultdict(list)
    pictures = defaultdict(list)
    league = defaultdict(list)
    for r in rows:
        sec = r["section"]
        lang = r["lang"]
        if sec != "transfer":
            text[sec + "/" + lang + "/" + r.get("view", "all")].append(r)
            if sec == "new":
                league[lang].append(r)
            continue
        title = f'transfer/{lang}/{r["track"]}/{r["view"]}/{r["blank"]}'
        text[title].append(r)
        if r["supported"]:
            text[title + "/within"].append(r)
        if r["view"] != "original":
            pictures[r["doc"]].append(r)
    table = {k: tallies(items) for k, items in sorted(text.items())}
    packets = []
    for group, items in pictures.items():
        assert len(items) == 8 and len({(r["view"], r["blank"], r["slot"]) for r in items}) == 8
        assert len({(r["lang"], r["track"]) for r in items}) == 1
        trial = dict(
            doc=group,
            lang=items[0]["lang"],
            track=items[0]["track"],
            eligible=all(r["supported"] for r in items),
            arms={},
        )
        for a in ARMS:
            x = trial["arms"][a] = {}
            for b, name in ((0, "seen"), (1, "erased")):
                group_rows = sorted(
                    [r for r in items if r["blank"] == b], key=lambda r: (r["view"], r["slot"])
                )
                rr = [r["arms"][a] for r in group_rows]
                x[name] = int(all(z["exact"] for z in rr))
                if not trial["eligible"]:
                    assert not x[name]
                elif not b:
                    x["majority"] = int(all(z["majority"] for z in rr))
                    x["minimum"] = float(np.exp(min(z["log_mass"] for z in rr)))
                    assert x["majority"] <= x["seen"]
                    x["changed_both"] = int(
                        all(v["position"] != w["position"] for v, w in (rr[:2], rr[2:]))
                    )
                    x["all_starts"] = int(all(z["start_match"] for z in rr))
                    x["all_contain"] = int(all(z["has_wanted"] for z in rr))
                    x["all_single"] = int(all(z["length_one"] for z in rr))
        packets.append(trial)

    def summary(leaf):
        return dict(
            n=len(leaf),
            arms={
                a: {
                    k: sum(t["arms"][a][k] for t in leaf)
                    for k in (
                        "seen",
                        "erased",
                        "majority",
                        "changed_both",
                        "all_starts",
                        "all_contain",
                        "all_single",
                    )
                    if all(k in t["arms"][a] for t in leaf)
                }
                | (
                    {"mean_minimum": float(np.mean([t["arms"][a]["minimum"] for t in leaf]))}
                    if all(t["eligible"] for t in leaf)
                    else {}
                )
                for a in ARMS
            },
        )

    supported = [t for t in packets if t["eligible"]]
    assert len(packets) == 180 and len(supported) == 93
    assert sum(x["arms"]["shift"]["seen"] for x in supported) == 0

    def scores(a, k="seen"):
        return [t["arms"][a][k] for t in supported]

    contrasts = {
        a + "-" + b: compare(scores(a), scores(b))
        for a, b in (
            ("worst", "mean"),
            ("worst", "repeat"),
            ("mean", "repeat"),
            ("mean", "shift"),
            ("worst", "shift"),
            ("repeat", "shift"),
        )
    }
    erasures = {a: compare(scores(a), scores(a, "erased")) for a in ARMS}
    strata = {
        lang + "/" + track: summary([t for t in supported if (t["lang"], t["track"]) == (lang, track)])
        for lang, track in sorted({(t["lang"], t["track"]) for t in packets})
    }
    retain = {}
    assert {k: len(v) for k, v in league.items()} == {"en": 374, "zh": 529}
    for lang, part in league.items():
        assert len({r["doc"] for r in part}) == len(part)
        assert sum(r["arms"]["shift"]["exact"] for r in part) == {"en": 109, "zh": 14}[lang]
        retain[lang] = {
            a: compare(
                [r["arms"][a]["exact"] for r in part], [r["arms"]["shift"]["exact"] for r in part]
            )
            for a in emit.fit.ARMS
        }
    specificity = dict(
        mean=contrasts["mean-repeat"]["lower"] > 0,
        worst=min(contrasts["worst-repeat"]["lower"], contrasts["worst-mean"]["lower"]) > 0,
    )
    useful = {a: sum(scores(a)) * 2 > len(supported) and erasures[a]["lower"] > 0 for a in emit.fit.ARMS}
    intact = {a: all(z[a]["lower"] >= -0.03 for z in retain.values()) for a in emit.fit.ARMS}
    return dict(
        all_cases=summary(packets),
        eligible=summary(supported),
        strata=strata,
        contrasts=contrasts,
        erasures=erasures,
        retention=retain,
        details=table,
        specificity=specificity,
        useful=useful,
        intact=intact,
        independent_followup={a: useful[a] and intact[a] and specificity[a] for a in specificity},
    )


def main(pin, verification):
    t = perf_counter()
    root = cpu()
    if RESULT.exists() or LEDGER.exists() or sha(grade.RESULT) != SCORES:
        raise ValueError("Require the original grade and a new verified trial")
    rows = check.verified(pin, verification)
    original, _ = run.authenticated(emit.TAPE)
    groups, offsets = joined(rows, original)
    _, joint = run.lexicon()
    assessed = list(grades(groups, offsets, joint))
    summary = evaluate(assessed)
    save_rows(LEDGER, assessed)
    report = dict(
        freeze=pin,
        verified=verification,
        original=SCORES,
        code={p: sha(p) for p in PROGRAM},
        draws=DRAWS,
        seed=SEED,
        ledger=sha(LEDGER),
        cost=receipt(root, t),
        **summary,
    )
    assert report["cost"]["swap_bytes"] == 0
    write(RESULT, report)
    print(sha(RESULT), report["eligible"], report["intact"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
