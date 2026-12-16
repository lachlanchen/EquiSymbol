"""Replay physical page-to-reply records before comparing any translations."""

from __future__ import annotations
from collections import Counter
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol.optics import press
from radial.ilm import redraw
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from research.glyph_law.student import translations as reference
from research.glyph_law.student.layout import collect as source
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha

GRADE = source.LOCAL / "scores.jsonl.gz"
RESULT = source.PUBLIC / "result.json"
TRIALS = 10000
SEED = 8126008


def distance(xs, ys):
    """Unit edit cost. A key includes width, height and every RGBA channel."""
    if len(xs) < len(ys):
        xs, ys = ys, xs
    old = list(range(len(ys) + 1))
    for i, x in enumerate(xs, 1):
        row = [i]
        for j, y in enumerate(ys, 1):
            row.append(min(row[-1] + 1, old[j] + 1, old[j - 1] + (x != y)))
        old = row
    return old[-1]


def observed(value, expected):
    if "failure" in value:
        assert "reply" not in value
        return None
    tape = Folio.read(source.decode(value["input"]))
    if tape != expected:
        raise ValueError("Input glyphs differ from the specified construction")
    page = source.record.Page.query(tape)
    answer = source.record.read(page, value["reply"])
    assert source.record.write(page, answer) == value["reply"]
    assert 1 <= len(answer.decisions.events) <= source.CAP
    if answer.stop == "limit":
        assert len(answer.decisions.events) == source.CAP
    return answer


def expected_view(meta, image, register, separator, view):
    """Independent reconstruction. No recognition or projection at replay."""
    out = []
    previous = -1
    for i, h in enumerate(meta):
        row = h["row"]
        assert h["source"] == i and row >= 0 and row >= previous
        if previous >= 0 and row != previous and view != "flat":
            out.append(separator)
        previous = row
        x, y, r, b = h["rect"]
        assert 0 <= x < r <= image.width and 0 <= y < b <= image.height
        k = h["slot"]
        if k is not None:
            assert 0 <= k < len(register)
        out.append(
            Glyph.from_image(image.crop((x, y, r, b))) if view == "cuts" or k is None else register[k]
        )
    return Folio(tuple(out))


def verify(entry, req, faces, register, separator):
    idx, corpus, language, case, page, gpu = req
    assert (entry["index"], entry["id"], entry["corpus"], entry["language"]) == (
        idx,
        case["id"],
        corpus,
        language,
    )
    assert tuple(entry["controls"]) == source.ROUTES and tuple(entry["prints"]) == tuple(faces)
    canonical = page.cells
    assert source.digest(canonical.framed()) == entry["frame"]
    controls = {k: observed(result, canonical) for k, result in entry["controls"].items()}
    scans = {}
    for face, fonts in faces.items():
        row = entry["prints"][face]
        data = source.decode(row["raster"])
        fresh, missing = source.print_page(case["prompt"], *fonts)
        assert fresh == data and source.digest(data) == row["sha256"] and row["missing"] == missing
        if "failure" in row:
            assert "views" not in row
            scans[face] = {v: (None, None) for v in source.VIEWS}
            continue
        assert row["detector"] and tuple(row["views"]) == source.VIEWS
        image = source.photo(data)
        scans[face] = {}
        for v in source.VIEWS:
            tape = expected_view(row["detector"], image, register, separator, v)
            a = observed(row["views"][v], tape)
            scans[face][v] = (tape, a)
    return canonical, controls, scans, gpu


def physical(a, b):
    return a is not None and b is not None and source.check.physical(a) == source.check.physical(b)


def measurement(key, r, donor, answer, net, lex):
    if answer is None:
        return dict(failed=True, chrf=0.0, ended_chrf=0.0, ended=0, wrong=0.0, unknown=0, stop="failure")
    # Identical post-hoc readout to the confirmation cohort, including
    # unknown lifted glyphs. No inferred source spelling is supplied.
    data = reference.grade.reader.inspect(answer, net, lex.known)
    reply = reference.grade.exam.converted(dict(uid=key, answer=data))
    scored = reference.grade.translated(r, reply, donor)
    return dict(
        failed=False,
        chrf=scored["chrf"],
        wrong=scored["wrong"],
        ended=scored["ended"],
        ended_chrf=scored["ended_chrf"],
        stop=reply["stop"],
        unknown=len(data["positions"]),
    )


def case(entry, replayed, r, donor, net, lex):
    assert entry["id"] == r["id"]
    assert (entry["corpus"], entry["language"]) == (r["corpus"], r["direction"])
    canonical, controls, scans, gpu = replayed
    typed = controls["typed"]
    names = {k: physical(typed, v) for k, v in controls.items()}
    durations = {k: v["seconds"] for k, v in entry["controls"].items()}
    baseline = [g.digest for g in canonical.cells]

    def score(a):
        return measurement(r["id"], r, donor, a, net, lex)

    out = {}
    n = len(baseline)
    for name, items in scans.items():
        page = entry["prints"][name]
        hits = page.get("detector", [])
        views = {}
        for key, (tape, ans) in items.items():
            seen = [g.digest for g in tape.cells] if tape is not None else []
            views[key] = dict(
                **score(ans),
                cells=len(seen),
                edits=distance(baseline, seen),
                same_input=baseline == seen,
                same_output=physical(typed, ans),
                seconds=page.get("views", {}).get(key, {}).get("seconds"),
            )
        out[name] = dict(
            seconds=page["seconds"],
            cuts=len(hits),
            absent=page["missing"],
            unidentified=sum(d["slot"] is None for d in hits),
            rows=len(set(d["row"] for d in hits)),
            views=views,
            changed=items["flat"][1] is not None
            and items["lines"][1] is not None
            and not physical(items["flat"][1], items["lines"][1]),
        )
    return dict(
        id=entry["id"],
        index=entry["index"],
        corpus=r["corpus"],
        language=r["direction"],
        pair=r["key"],
        control=names,
        control_seconds=durations,
        exact_gpu=physical(typed, gpu),
        expected=n,
        typed=score(typed),
        prints=out,
        donor=donor["id"],
    )


def view_summary(records):
    return dict(
        n=len(records),
        chrf=float(np.mean([x["chrf"] for x in records])),
        mismatch=float(np.mean([x["wrong"] for x in records])),
        ended_chrf=float(np.mean([x["ended_chrf"] for x in records])),
        failed=sum(x["failed"] for x in records),
        unresolved=sum(x["unknown"] for x in records),
        ended=sum(x["ended"] for x in records),
        stop=dict(Counter(x["stop"] for x in records)),
    )


def timing(records):
    times = [x for x in records if x is not None]
    return dict(n=len(times), median=median(times) if times else None, total=sum(times))


def summarize(rows):
    def same(key):
        return sum(r[key] for r in rows)

    summary = dict(
        n=len(rows),
        typed=view_summary([r["typed"] for r in rows]),
        exact={k: sum(r["control"][k] for r in rows) for k in source.ROUTES},
        gpu=same("exact_gpu"),
        typed_cost={k: timing([r["control_seconds"][k] for r in rows]) for k in source.ROUTES},
        requested_cells=same("expected"),
        faces={},
    )
    for face in source.FACES:
        pages = [r["prints"][face] for r in rows]
        total = {
            k: sum(p[k] for p in pages) for k in ("cuts", "rows", "unidentified", "changed", "absent")
        }
        arms = {}
        for key in source.VIEWS:
            sub = [p["views"][key] for p in pages]
            sums = {k: sum(r[k] for r in sub) for k in ("cells", "edits", "same_input", "same_output")}
            arms[key] = dict(**view_summary(sub), **sums, cost=timing([r["seconds"] for r in sub]))
        summary["faces"][face] = dict(**total, views=arms, reading=timing([p["seconds"] for p in pages]))
    return summary


def estimates(rows):
    if len(rows) != 32 or len(set(r["id"] for r in rows)) != 32:
        raise ValueError("32 distinct prompts required")
    corpus_order = ("opus", "flores")
    index = {}
    groups = {}
    checked = set()
    for row in rows:
        k = (row["corpus"], row["pair"])
        if row["language"] in index.setdefault(k, {}):
            raise ValueError("Repeated direction")
        index[k][row["language"]] = row
    deltas = np.zeros((2, 8, 2, 2))
    for i, c in enumerate(corpus_order):
        scope = [k for k in index if k[0] == c]
        if len(scope) != 8 or any(set(index[k]) != {"en", "zh"} for k in scope):
            raise ValueError("Eight bilingual pairs per corpus required")
        for j, k in enumerate(scope):
            assert k[1] not in checked
            checked.add(k[1])
            for language_id, lang in enumerate(("en", "zh")):
                row = index[k][lang]
                for f, name in enumerate(source.FACES):
                    views = row["prints"][name]["views"]
                    deltas[i, j, language_id, f] = views["lines"]["chrf"] - views["flat"]["chrf"]
    for i, c in enumerate(corpus_order):
        for language_id, lang in enumerate(("en", "zh")):
            groups[c + "_" + lang] = float(deltas[i, :, language_id, :].mean())
    paired = deltas.mean(axis=(2, 3))
    rng = np.random.Generator(np.random.PCG64(SEED))
    sample = rng.integers(0, 8, (TRIALS, 2, 8))
    replicates = paired[np.arange(2)[None, :, None], sample].mean(axis=(1, 2))
    lo, hi = np.quantile(replicates, [0.025, 0.975], method="linear")
    effect = dict(
        gain=float(paired.mean()),
        interval=[float(lo), float(hi)],
        directions=groups,
        faces={k: float(deltas[:, :, :, j].mean()) for j, k in enumerate(source.FACES)},
        wins=int((paired > 0).sum()),
        ties=int((paired == 0).sum()),
        losses=int((paired < 0).sum()),
        seed=SEED,
        trials=TRIALS,
    )
    effect["favorable"] = bool(lo > 0 and min(groups.values()) >= -0.02)
    return effect


def run(pin):
    start = perf_counter()
    torch.set_num_threads(1)
    root = source.check.emit.src.bounds(8, False)
    if RESULT.exists() or GRADE.exists():
        raise FileExistsError(RESULT)
    if not pin or sha(source.FREEZE) != pin:
        raise ValueError("Authenticate the whole physical release")
    f = read(source.FREEZE)
    assert f["source"] == source.bindings() and f["protocol"] == source.PROTOCOL
    requests, card = source.enrollment(f["training"], f["additional"], f["decision"])
    assert (
        f["model"] == card["weights"]
        and f["detector"] == source.PREDICT[1]
        and f["faces"] == source.FACES
    )
    assert f["cap"] == source.CAP and f["requests"] == len(requests) == 32
    faces = dict(source.typefaces())
    lex = lexicon()
    register = lex.alphabet.spelling.render(b" ").strip_labels().cells + press().cells
    separator = lex.alphabet.spelling.render(b"\n").strip_labels().cells[0]
    ledger = list(load_rows(source.LEDGER, f["ledger"]))
    replayed = [verify(r, q, faces, register, separator) for r, q in zip(ledger, requests, strict=True)]
    assert len(replayed) == 32
    # Only after complete physical closure, including both fonts.
    prompts = reference.reserve.prompts(source.ENGINE.PANEL)
    labels = reference.labels_for(reference.SUPPLEMENT, prompts)
    _, other = reference.grade.organize(labels)
    net = redraw.FeedbackPen().readout
    rows = [
        case(e, p, labels[e["index"]], other[e["id"]], net, lex)
        for e, p in zip(ledger, replayed, strict=True)
    ]
    effect = estimates(rows)
    groups = {
        k: summarize([r for r in rows if r["corpus"] + "_" + r["language"] == k])
        for k in effect["directions"]
    }
    summary = summarize(rows)
    controls = all(count == 32 for count in summary["exact"].values())
    verdict = "fail" if not controls else ("positive" if effect["favorable"] else "unconfirmed")
    assert sha(source.FREEZE) == pin and sha(source.LEDGER) == f["ledger"]
    write(
        RESULT,
        dict(
            freeze=pin,
            source=f["source"],
            registration=source.PROTOCOL,
            output=f["ledger"],
            grade=save_rows(GRADE, rows),
            summary=summary,
            groups=groups,
            paired=effect,
            visual_transport=controls,
            layout=verdict,
            default_changed=False,
            seconds=perf_counter() - start,
            peak=int((root / "memory.peak").read_text()),
            swap=int((root / "memory.swap.peak").read_text()),
        ),
    )
    print(sha(RESULT), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
