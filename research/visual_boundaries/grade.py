"""Compare automatic cuts on identical pixel returns, after all outputs are final."""

from __future__ import annotations

from contextlib import ExitStack
from itertools import product
import sys
from time import perf_counter
from zipfile import ZipFile
import numpy as np

from research.inline_reading import grade as g, sources as s, emit as old
from research.context_words import reserve as prior
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.question_change import paths as d
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha
from . import emit as e, sources as src, drawings as a

OUT = a.PUBLIC / "result.json"
SEED = 617281
ROUTES = old.ROUTES


def additional(pages, fonts, pin):
    requests = list(src.inputs(pin))
    meta = read(src.OUT)
    records = load_rows(src.Y, meta["placements"])
    _, docs, feed = src.renew(meta["drawings"])
    for request, record, (sample, doc, letters, answers) in zip(
        requests, records, src.placed(docs, feed), strict=True
    ):
        assert sample["id"] == record["id"] == doc["id"] == request["id"]
        assert sample["i"] == record["i"] == request["i"]
        assert request["key"] == doc["key"] and request["questions"] == doc["questions"]
        for face in s.rr.VIEWS:
            sheet = fonts[doc["key"][:2], face]
            views = sample["views"][face] = {}
            for mode, (image, layout), meta in src.render(
                doc, sample["spans"], sheet, letters, sample["gap"]
            ):
                key = request["views"][face][mode]
                photo = pages.read(key)
                assert s.h(photo) == key and s.png(image) == photo
                if meta:
                    views[mode] = meta
                yield request, face, mode, key, image, g.Marks(layout, image.size), meta, answers
        assert sample == record


def replay(pages, fonts):
    labels = {v["id"]: v for v in d.read(s.rr.Y, read(s.rr.OUT)["targets"])}
    requests = list(s.inputs(a.INLINE))
    poses = load_rows(s.Y, read(s.OUT)["placements"])
    yield from g.actual(pages, requests, poses, s.enroll()[0][: len(requests)], labels, fonts)


def regular(pages, fonts):
    dev = e.original.dev
    _, examples = dev.inputs(e.original.STUDY)
    assert sha(prior.OUT) == read(dev.OUT)["bindings"]["selection"]
    labels = {v["id"]: v for v in d.read(prior.Y, read(prior.OUT)["targets"])}
    for i, face, mode, addr, queries in e.before.ordinary():
        doc = examples[i]
        photo, layout = fonts[doc["key"][:2], face].print(doc["passage"])
        raw = pages.read(addr)
        assert (
            raw == s.rr.old.encode(photo, "clean") and s.h(raw) == addr and doc["questions"] == queries
        )
        yield (
            dict(i=i, **doc),
            face,
            mode,
            addr,
            photo,
            g.Marks(layout, photo.size),
            None,
            labels[doc["id"]]["targets"],
        )


def rows(panel, doc):
    assert panel in e.PANELS
    meta = doc["panels"][panel]
    kw = doc["bindings"]
    fonts = s.fonts()
    calls, blobs, seen, archives = {}, {}, {}, {}
    with ExitStack() as stack:
        path = {"additional": src.PIX, "reused": s.PICS, "ordinary": e.original.previous.PAGES}[panel]
        pages = stack.enter_context(ZipFile(path))
        if panel == "additional":
            ref = additional(pages, fonts, kw["sources"])
        elif panel == "reused":
            ref = replay(pages, fonts)
        else:
            ref = regular(pages, fonts)
        for arm in e.ARMS:
            folder = e.DEST / panel / arm
            calls[arm] = iter(load_rows(folder / e.NAMES[0], meta[arm]["files"][e.NAMES[0]]))
            archive = stack.enter_context(ZipFile(folder / e.NAMES[1]))
            archives[arm] = archive
            seen[arm] = set()
            blobs[arm] = g.blobs(archive, seen[arm])
        for request, face, mode, address, photo, marks, loc, gold in ref:
            i = request["i"]
            for arm in e.ARMS:
                case = next(calls[arm])
                assert (case["i"], case["face"], case["mode"], case["page"]) == (i, face, mode, address)
                camera = case["camera"]
                boxes = camera["boxes"] if camera else []
                if arm == e.ARMS[0]:
                    standard = boxes
                coords = np.asarray(boxes, np.int32).reshape(-1, 4)
                cuts = [p["rect"] for p in case["proposals"] or []]
                if camera and cuts:
                    addresses = {tuple(a): v for a, v in zip(boxes, camera["choices"], strict=True)}
                    assert all(addresses[tuple(r)] == -1 for r in cuts)
                if arm != e.ARMS[0] and not cuts and camera:
                    assert standard == boxes
                distractors = loc["indices"][2:] if loc else []
                matching = set()
                if loc:
                    for j in loc["indices"]:
                        legal = g.candidates(photo, marks.layout[j], coords)
                        matching.update(m for m in legal if boxes[m] in cuts)
                for slot, (q, field) in enumerate(
                    zip(request["questions"], case["queries"], strict=True)
                ):
                    assert s.h(q.encode()) == field["question"]
                    site = loc["indices"][slot] if loc else None
                    other = loc["indices"][1 - slot] if loc else None
                    expected = (
                        [{site}]
                        if loc
                        else [set(range(start, end)) & marks.visible for start, end in gold[slot]]
                    )
                    possible = g.candidates(photo, marks.layout[site], coords) if loc else []
                    if panel == "ordinary":
                        text = request["passage"]
                        valid = {"".join(text[start:end].split()) for start, end in gold[slot]}
                    replies = {}
                    for route in ROUTES:
                        act = field if field.get("failure") else field["answers"][route]
                        hit = g.score(act, marks, photo, boxes, expected, possible, blobs[arm], site)
                        if panel == "ordinary":
                            answer = act.get("spelling")
                            hit["spelling"] = answer is not None and "".join(answer.split()) in valid
                        if loc:
                            delivered = (
                                marks.covered(boxes[act["start"] : act["stop"]])
                                if not hit["failed"]
                                else set()
                            )
                            hit["distractor"] = any(delivered == {j} for j in distractors)
                            hit["partner"] = delivered == {other}
                            hit["cut_match"] = bool(hit["exact"] and act["start"] in matching)
                            assert not hit["exact"] or hit["located"]
                        replies[route] = hit
                    yield dict(
                        i=i,
                        slot=slot,
                        face=face,
                        mode=mode,
                        key=request["key"],
                        arm=arm,
                        possible=bool(possible),
                        proposals=len(cuts),
                        hits=len(matching),
                        changed=standard != boxes,
                        **replies,
                    )
        for arm in e.ARMS:
            assert next(calls[arm], None) is None and set(archives[arm].namelist()) == seen[arm]


def draws(n, k):
    return np.random.Generator(np.random.PCG64(SEED + k)).integers(0, n, size=(10000, n))


def difference(pos, neg, sample):
    delta = pos.astype(float) - neg.astype(float)
    return dict(
        gain=float(delta.mean()),
        interval=np.quantile(delta[sample].mean(1), [0.025, 0.975]).tolist(),
        wins=int(sum(delta > 0)),
        losses=int(sum(delta < 0)),
    )


def signs(ledger, face, lang):
    on = [r for r in ledger if r["key"][:2] == lang and r["face"] == face]
    ids = sorted({r["i"] for r in on})
    assert ids
    choices = draws(len(ids), s.LANGS.index(lang))
    scores, stats = {}, {}
    for arm in e.ARMS:
        plain = [r for r in on if r["arm"] == arm and r["mode"] == "plain"]
        images = {
            (r["i"], r["mode"], r["slot"]): r for r in on if r["arm"] == arm and r["mode"] != "plain"
        }
        ordered = [images[k] for k in product(ids, s.MODES[1:], range(2))]
        assert len(ordered) == 4 * len(ids) == 2 * len(plain) == len(images)

        def count(key):
            return sum(r[key] for r in ordered if r["slot"] == 0)

        def matrix(values):
            return np.array(list(values), bool).reshape(-1, 4)

        available = matrix(r["possible"] for r in ordered)
        full = available.all(1)
        scores[arm, "available"] = full
        rates = stats[arm] = dict(
            possible=int(available.sum()),
            all_possible=int(full.sum()),
            detections=count("proposals"),
            changed=count("changed"),
            proposals_exact=count("hits"),
            ordinary_proposals=sum(r["proposals"] for r in plain if not r["slot"]),
        )
        for route in ROUTES:
            correct = matrix(r[route]["exact"] for r in ordered)
            joint = correct.all(1)
            scores[arm, route] = joint
            assert (available | ~correct).all()
            n = int(correct.sum())
            rates[route] = dict(
                exact=n,
                exact_if_available=n / int(available.sum()) if available.any() else None,
                four=int(joint.sum()),
                four_if_available=int(joint.sum()) / int(full.sum()) if full.any() else None,
                all_locations=int(matrix(r[route]["located"] for r in ordered).all(1).sum()),
                original_locations=sum(r[route]["located"] for r in plain),
                **{
                    k: sum(r[route][k] for r in ordered)
                    for k in ("located", "failed", "partner", "distractor", "cut_match")
                },
            )
    contrasts = {}
    for arm in e.ARMS[1:]:
        checks = contrasts[arm] = {}
        for ref in ("unchanged",) if arm == "single" else ("unchanged", "single"):
            for item in ("available", "asked"):
                checks[item + "_vs_" + ref] = difference(scores[arm, item], scores[ref, item], choices)
        checks["asked_vs_erasure"] = difference(scores[arm, "asked"], scores[arm, "erased"], choices)
    return dict(pages=len(ids), marked=len(ids) * 4, results=stats, contrasts=contrasts)


def ordinary(ledger, face):
    rows = [r for r in ledger if r["face"] == face]
    samples, observed = {}, {}
    totals = {}
    for j, k in enumerate(prior.NAMES):
        group = [r for r in rows if r["key"] == k]
        ids = sorted({r["i"] for r in group})
        assert len(group) == len(ids) * 6
        draws_ = draws(len(ids), j)
        doc = totals[k] = {}
        for arm in e.ARMS:
            by = {(r["i"], r["slot"]): r for r in group if r["arm"] == arm}
            pages = [by[i, 0] for i in ids]
            costs = doc[arm] = dict(
                pages=len(ids),
                proposals=sum(r["proposals"] for r in pages),
                changed=sum(r["changed"] for r in pages),
            )
            for route in ROUTES:
                hits = costs[route] = {}
                for field in ("located", "spelling", "both", "failed"):
                    v = np.array(
                        [
                            by[x][route]["located" if field == "both" else field]
                            for x in product(ids, range(2))
                        ]
                    ).reshape(-1, 2)
                    avg = v.all(1) if field == "both" else v.mean(1)
                    hits[field] = int(avg.sum() if field == "both" else v.sum())
                    if route == "asked":
                        samples[k, arm, field] = avg[draws_].mean(1)
                        observed[k, arm, field] = float(avg.mean())
    macro = {}
    for arm in e.ARMS[1:]:
        gains = macro[arm] = {}
        for f in ("located", "spelling", "both"):
            baseline = e.ARMS[0]
            change = np.mean([samples[k, arm, f] - samples[k, baseline, f] for k in prior.NAMES], axis=0)
            gains[f] = dict(
                gain=float(
                    np.mean([observed[k, arm, f] - observed[k, baseline, f] for k in prior.NAMES])
                ),
                interval=np.quantile(change, [0.025, 0.975]).tolist(),
            )
    return dict(collections=totals, paired=macro)


def reduce(ledgers):
    signs_by_panel = {
        p: {
            language: {face: signs(ledgers[p], face, language) for face in s.rr.VIEWS}
            for language in s.LANGS
        }
        for p in e.PANELS[:2]
    }
    regular = {v: ordinary(ledgers["ordinary"], v) for v in s.rr.VIEWS}
    dec = {
        "coverage": True,
        "four": True,
        "question": True,
        "available": True,
        "pooling": True,
        "ordinary": True,
    }
    for series in signs_by_panel["additional"].values():
        for summary in series.values():
            dec["coverage"] &= summary["pages"] >= 32
            z = summary["contrasts"]["pooled"]
            dec["four"] &= (
                2 * summary["results"]["pooled"]["asked"]["four"] > summary["pages"]
                and z["asked_vs_unchanged"]["interval"][0] > 0
            )
            dec["question"] &= z["asked_vs_erasure"]["interval"][0] > 0
            dec["available"] &= z["available_vs_unchanged"]["interval"][0] > 0
            dec["pooling"] &= z["available_vs_single"]["interval"][0] > 0
    for v in regular.values():
        dec["ordinary"] &= all(
            v["paired"]["pooled"][k]["interval"][0] >= -tol
            for k, tol in [("located", 0.03), ("spelling", 0.03), ("both", 0.05)]
        )
    dec["eligible"] = all(v for k, v in dec.items() if k != "pooling")
    return dict(decision=dec, ordinary=regular, **signs_by_panel)


def main(pin):
    clock = perf_counter()
    root = bounds(8, False)
    if OUT.exists():
        raise FileExistsError("Scores frozen")
    doc = e.verify(pin)
    ledgers = {}
    files = {}
    for panel in e.PANELS:
        data = ledgers[panel] = list(rows(panel, doc))
        assert len(data) == 6 * doc["panels"][panel]["unchanged"]["cost"]["n"]
        target = a.LOCAL / (panel + ".jsonl.gz")
        save_rows(target, data)
        files[panel] = sha(target)
        print(panel, len(data), round(perf_counter() - clock, 3), flush=True)
    outcome = reduce(ledgers)
    d.save(
        OUT,
        dict(
            freeze=pin,
            script=sha(__file__),
            evaluators={
                k: sha(k)
                for k in ("research/inline_reading/grade.py", "research/visual_evidence/grade.py")
            },
            ledgers=files,
            **outcome,
            cost=receipt(root, clock),
        ),
    )
    print(outcome["decision"], sha(OUT))


if __name__ == "__main__":
    main(sys.argv[1])
