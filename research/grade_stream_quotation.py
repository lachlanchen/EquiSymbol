"""Account for exact words, labelled and unlabelled pixels, and complete linked questions."""

from __future__ import annotations
from collections import defaultdict
import sys
import time
import math
import torch
import numpy as np
from radial.stream_weave import Bank
from radial.stream_dialogue import encode_turn, Turn
from research.grade_stream_entry_pairs import native_response, same_json, norm
from research.grade_stream_illustrated import reopen
from research.grade_stream_spot import consult
from research.emit_stream_quotation import (
    FREEZE,
    read,
    sha,
    save_rows,
    write,
    settings,
    stored,
    SEAL,
    read_inputs,
    opened,
    observed,
    CONDITIONS,
    MODES,
    NATIVE,
    PRIVATE,
    PUB,
    native_prefix,
    digest,
)
from research.stream_quotation_panel import TARGET, variants
from research.emit_stream_inline import cpu, receipt

SCORES = PRIVATE / "grade.jsonl.gz"
RESULT = PUB / "result.json"
SEED = 20270104


def close(pin):
    assert __debug__ and pin and pin == sha(FREEZE)
    cfg = read(FREEZE)
    p = cfg["inputs"]
    assert p == settings(p["panel"], p["title"], p["release"])
    assert len(cfg["observations"]) == 170
    for i, r in enumerate(cfg["observations"]):
        stored(i, p, r)
    return cfg


def gold(a, pages, x, meta, refs):
    i = x["i"]
    assert i == refs["i"]
    g = refs["spans"]
    source = pages["supplied"]
    shift, mixed, indices = variants(source, g, i)
    assert indices == x["marks"]
    assert (shift.fingerprint, mixed.fingerprint) == (
        pages["exchanged"].fingerprint,
        pages["marked"].fingerprint,
    )
    original = []
    modified = []
    for j, (lft, rgt) in enumerate(g):
        target = source.take(range(lft, rgt))
        edited = mixed.take(range(lft, rgt))
        u = meta["questions"][j]
        assert target.fingerprint == u["target"] and edited.fingerprint == u["marked"]
        assert a.joint.alphabet.spelling.bytes(target) == refs["answers"][j].encode()
        assert indices[j] in range(lft, rgt) and a.joint.known(mixed.cells[indices[j]]) is None
        original.append(target)
        modified.append(edited)
    assert len(g) == len(refs["answers"]) == 2
    return dict(
        supplied=original, automatic=original, exchanged=original[::-1], marked=modified, donor=original
    )


def candidate(a, k, log, src):
    from radial.stream_folio import Folio

    trace = log["trace"]
    assert trace["found"] == (src is not None)
    assert trace["page"] == (src.fingerprint if src else None)
    w = trace["span"]
    if w:
        assert w["mode"] == k and math.isfinite(w["logp"]) and w["logp"] <= 1.0e-8
        lo, hi = w["begin"], w["end"]
        assert 0 <= lo < hi <= len(src) and src
        p = src.take(range(lo, hi))
        assert w["pixels"] == p.fingerprint
        assert all(g.digest != a.joint.alphabet.spelling.cell("\n").digest for g in p.cells)
    else:
        assert src is None
        p = Folio(())
    stream = reopen(a.joint, log["wire"], p)
    _, summary = a.joint.transfer(p)
    assert same_json(summary, trace["transport"])
    words = [a.joint.known(cell) for cell in stream.cells]
    t = "".join(words) if words and all(x is not None for x in words) else None
    assert t == trace["received"]
    return t, stream, "complete" if w else "absent"


def control(a, q, doc, name, log):
    if doc is None:
        assert log == {"missing": True}
        return None, None, "absent"
    codec = a.model.codec
    call = encode_turn(codec, Turn("lookup", name, "entry"))[1:]
    tokens, mask = native_prefix(codec, q.query.view.text, call, doc)
    bank = Bank.empty().include(q.seen.folio).page(doc, a.model.shelf)
    out = native_response(a.channel, log["reply"], bank, tokens, mask)
    shape = reopen(a.joint, log["reconstructed"], out.drawing.surface)
    return out.text, shape, out.stop


def score(log, target, word, changed):
    literal, physical, termination = log
    valid = termination in ("eos", "complete")
    pix = bool(valid and physical is not None and physical.fingerprint == target.fingerprint)
    if pix:
        assert len(physical) == len(target)
        for x, y in zip(physical.cells, target.cells, strict=True):
            assert (x.width, x.height, x.rgba) == (y.width, y.height, y.rgba)
    clean = valid and literal is not None
    exact = pix if changed else bool(clean and norm(literal) == norm(word))
    if changed and pix:
        assert not clean
    return dict(
        exact=exact,
        pixels=pix,
        bytes=bool(not changed and clean and literal.encode() == word.encode()),
        text=clean,
        stop=termination,
        contains=bool(not changed and clean and norm(word) in norm(literal)),
        literal_cells=len(physical) if physical else 0,
    )


def assess(a, qreader, x, m, refs, obs):
    doc, pages = observed(a, x, m)
    truth = gold(a, pages, x, m, refs)
    readings = []
    for j, (request, record) in enumerate(zip(x["questions"], obs, strict=True)):
        q = a.see(request)
        evidence = record["input"]
        reopen(a.joint, evidence["ask"], q.query.folio)
        record_title = evidence["literal"]
        hit = a.model.shelf.lookup(record_title)
        log = dict(
            call=evidence["trace"],
            title=evidence["title"],
            literal=record_title,
            found=evidence["found"],
            entry=digest(hit.text()) if hit else None,
        )
        label, source, hit = consult(a, qreader, q, log)
        same = bool(hit and doc.head == hit.head)
        assert same == evidence["shared"]
        pages["automatic"] = a.joint.alphabet.spelling.render(hit.text().encode()) if hit else None
        scores = {}
        original = record["outputs"]["supplied"]
        for view in CONDITIONS:
            source_ink = pages[view]
            assert evidence["pixel_sources"][view] == (source_ink.fingerprint if source_ink else None)
            bank = record["outputs"][view]
            y = truth[view][j]
            word = refs["answers"][1 - j if view == "exchanged" else j]
            m0 = view == "marked"
            scores[view] = {}
            if "reuse" in bank:
                assert same and view == "automatic"
            for k in MODES:
                item = (original if "reuse" in bank else bank)[k]
                scores[view][k] = score(candidate(a, k, item, source_ink), y, word, m0)
            if view in NATIVE:
                addr = doc.head if view == "supplied" else label
                if "native" not in bank:
                    assert same and addr == doc.head and "reuse" in bank
                item = bank.get("native", original["native"])
                scores[view]["native"] = score(
                    control(a, q, doc if view == "supplied" else hit, addr, item), y, word, False
                )
        readings.append(
            dict(
                i=m["i"],
                j=j,
                group=m["group"],
                language=m["questions"][j]["language"],
                family=m["family"],
                asked=label == doc.head,
                used=same,
                page=hit is not None,
                reading=source,
                cost=record["cost"],
                scores=scores,
            )
        )
    return readings


MEASURES = ("exact", "bytes", "pixels", "text", "contains")


def summarized(pairs):
    replies = [z for p in pairs for z in p]
    assert len({x[0]["family"] for x in pairs}) == len(pairs)

    def subtotal(k, v, answers):
        return {key: sum(x["scores"][v][k][key] for x in answers) for key in MEASURES}

    total = {}
    for v in CONDITIONS:
        total[v] = {}
        for k in replies[0]["scores"][v]:
            at = defaultdict(int)
            for z in replies:
                at[z["scores"][v][k]["stop"]] += 1
            by_language = {
                lang: subtotal(k, v, [x for x in replies if x["language"] == lang])
                for lang in ("en", "zh")
            }
            both = {key: sum(all(z["scores"][v][k][key] for z in p) for p in pairs) for key in MEASURES}
            total[v][k] = dict(
                both=both, all=subtotal(k, v, replies), language=by_language, terminations=dict(at)
            )
    return dict(
        n=len(pairs),
        questions=len(replies),
        assignment={
            k: dict(n=sum(z[k] for z in replies), both=sum(all(z[k] for z in pair) for pair in pairs))
            for k in ("asked", "used", "page")
        },
        conditions=total,
    )


def paired(pairs, v, k, w, lhs, token):
    def test(arm, setting):
        return np.array([float(all(z["scores"][setting][arm][token] for z in p)) for p in pairs])

    x = test(k, v)
    y = test(lhs, w)
    d = x - y
    ix = np.random.Generator(np.random.PCG64(SEED)).integers(len(d), size=(10000, len(d)))
    return dict(
        n=len(d),
        right=int(x.sum()),
        control=int(y.sum()),
        gain=int((d > 0).sum()),
        loss=int((d < 0).sum()),
        rate=float(d.mean()),
        interval=np.percentile(d[ix].mean(1), [2.5, 97.5]).tolist(),
    )


def outcomes(pairs, method):
    main = summarized(pairs)
    tests = {}
    for field in ("exact", "pixels", "bytes"):
        contrast = {}
        for mode in MODES:
            contrast[mode] = {v: paired(pairs, v, mode, v, "native", field) for v in NATIVE}
            contrast[mode]["donor"] = paired(pairs, "supplied", mode, "donor", mode, field)
        contrast["alignment"] = paired(pairs, "supplied", "match", "supplied", "blind", field)
        tests[field] = contrast
    d = tests["exact"][method]
    gates = {v: d[v]["interval"][0] > 0 for v in (*NATIVE, "donor")}
    for v in (*NATIVE, "marked", "exchanged"):
        gates[v + "_majority"] = 2 * main["conditions"][v][method]["both"]["exact"] > len(pairs)
    choice = dict(
        checks=gates,
        deploy=all(gates.values()),
        visual_match=tests["exact"]["alignment"]["interval"][0] > 0,
    )
    grouped = defaultdict(list)
    clocks = defaultdict(list)
    for pair in pairs:
        grouped[pair[0]["group"]].append(pair)
        for z in pair:
            for name, val in z["cost"].items():
                clocks[name].append(val)
    cost = {k: dict(n=len(v), sum=sum(v), median=float(np.median(v))) for k, v in clocks.items()}
    return dict(
        summary=main,
        by_source={k: summarized(v) for k, v in grouped.items()},
        paired=tests,
        decision=choice,
        timings=cost,
    )


@torch.inference_mode()
def main(pin):
    t = time.perf_counter()
    cg = cpu()
    if RESULT.exists() or SCORES.exists():
        raise FileExistsError("Grade already exists")
    table = close(pin)
    p = table["inputs"]
    seal = read(SEAL)
    assert sha(TARGET) == seal["key"]
    refs = read(TARGET)
    inputs = read_inputs(p["panel"])
    raw = []
    a = opened(p["card"], "cpu")
    try:
        for i, (entry, m, r, h) in enumerate(
            zip(inputs, seal["cases"], refs, table["observations"], strict=True)
        ):
            obs = stored(i, p, h)
            assert digest(inputs[m["donor"]]["page"]) == digest(entry["donor"])
            raw.append(assess(a, p["title_mode"], entry, m, r, obs))
            if i % 20 == 0:
                print(i + 1, round(time.perf_counter() - t, 2), flush=True)
    finally:
        a.close()
    stats = outcomes(raw, p["selected"])
    assert len(raw) == 170 and sha(FREEZE) == pin
    write(
        RESULT,
        dict(
            source=pin,
            program=sha(__file__),
            grades=save_rows(SCORES, raw),
            choice=p["selected"],
            seed=SEED,
            **stats,
            resources=receipt(cg, t),
        ),
    )
    print("result", sha(RESULT), stats["decision"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
