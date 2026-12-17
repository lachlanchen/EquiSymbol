"""Trigger the grade only after all arms are frozen, including ordinary regressions."""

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
from . import emit as e, release as r, course as c

OUT = c.PUBLIC / "result.json"
SEED = 617265
VIEWS = s.rr.VIEWS


def signs(doc):
    name = doc["bindings"]["reuse"]
    table = dict(initial=read(old.FREEZE)["arms"][name], **doc["panels"]["signs"])
    paths = dict(initial=old.REPLIES / name, **{a: e.REPLIES / "signs" / a for a in r.ARMS[1:]})
    return g.compare_archives(table, paths)


def ordinary(doc):
    from research.evidence_geometry import emit as x

    _, examples = x.dev.inputs(x.STUDY)
    assert (
        sha(prior.OUT) == read(x.dev.OUT)["bindings"]["selection"]
        and sha(prior.Y) == read(prior.OUT)["targets"]
    )
    labels = {v["id"]: v for v in read(prior.Y)}
    fonts = s.fonts()
    with ExitStack() as stack:
        photos = stack.enter_context(ZipFile(x.previous.PAGES))
        calls = {}
        loaded = {}
        archives = {}
        seen = {}
        for arm, card in doc["panels"]["regular"].items():
            folder = e.REPLIES / "regular" / arm
            calls[arm] = iter(load_rows(folder / "cases.jsonl.gz", card["files"]["cases.jsonl.gz"]))
            z = archives[arm] = stack.enter_context(ZipFile(folder / "answers.zip"))
            seen[arm] = set()
            loaded[arm] = g.blobs(z, seen[arm])
        for i, face, mode, address, qs in e.ordinary():
            page = examples[i]
            k = page["key"]
            text = page["passage"]
            image, layout = fonts[k[:2], face].print(text)
            blob = photos.read(address)
            assert (
                s.h(blob) == address
                and blob == s.rr.old.encode(image, "clean")
                and page["questions"] == qs
            )
            marks = g.Marks(layout, image.size)
            gold = labels[page["id"]]["targets"]
            prior_boxes = None
            for arm in r.ARMS:
                row = next(calls[arm])
                assert (row["i"], row["face"], row["mode"], row["page"]) == (i, face, mode, address)
                boxes = row["camera"]["boxes"] if row["camera"] else []
                if prior_boxes is not None:
                    assert prior_boxes == boxes
                prior_boxes = boxes
                for j, (query, entry, targets) in enumerate(zip(qs, row["queries"], gold, strict=True)):
                    assert entry["question"] == s.h(query.encode())
                    refs = [set(range(a, b)) & marks.visible for a, b in targets]
                    surfaces = {"".join(text[a:b].split()) for a, b in targets}
                    routes = {}
                    for route in old.ROUTES:
                        reply = entry if entry.get("failure") else entry["answers"][route]
                        hit = g.score(reply, marks, image, boxes, refs, [], loaded[arm], None)
                        value = reply.get("spelling")
                        routes[route] = dict(
                            location=hit["located"],
                            spelling=value is not None and "".join(value.split()) in surfaces,
                            failure=hit["failed"],
                        )
                    yield dict(i=i, arm=arm, key=k, face=face, slot=j, **routes)
        for arm, z in archives.items():
            assert next(calls[arm], None) is None and seen[arm] == set(z.namelist())


def draws(n, k):
    return np.random.Generator(np.random.PCG64(SEED + k)).integers(0, n, size=(10000, n))


def estimate(diff, sampled):
    return dict(gain=float(np.mean(diff)), interval=np.quantile(sampled, [0.025, 0.975]).tolist())


def four(marked, language, face):
    panel = [x for x in marked if x["language"] == language and x["face"] == face]
    by_id = sorted({x["i"] for x in panel})
    ids = draws(len(by_id), s.LANGS.index(language))
    totals = {}
    hits = {}
    for arm in r.ARMS:
        plain = [x for x in panel if x["arm"] == arm and x["mode"] == "plain"]
        moved = [x for x in panel if x["arm"] == arm and x["mode"] != "plain"]
        assert len(plain) == len(by_id) * 2 and len(moved) == len(by_id) * 4
        card = totals[arm] = dict(supported=sum(x["possible"] for x in moved), four_possible=0)
        order = []
        for i in by_id:
            cases = [x for x in moved if x["i"] == i]
            assert {(x["mode"], x["q"]) for x in cases} == set(product(s.MODES[1:], range(2)))
            order.append(cases)
            card["four_possible"] += int(all(x["possible"] for x in cases))
        for route in old.ROUTES:
            passed = hits[arm, route] = np.array(
                [all(x[route]["exact"] for x in cases) for cases in order], int
            )
            card[route] = dict(
                **g.row_counts(moved, plain, route),
                joint=int(passed.sum()),
                located_four=sum(all(x[route]["located"] for x in cases) for cases in order),
            )
            assert card[route]["joint"] <= card["four_possible"]
    contrasts = {}
    for i, a in enumerate(r.ARMS):
        z = contrasts[a] = {}
        refs = {name: hits[name, "asked"] for name in r.ARMS[:i]}
        refs["erased"] = hits[a, "erased"]
        for k, values in refs.items():
            diff = hits[a, "asked"] - values
            z[k] = dict(
                **estimate(diff, diff[ids].mean(1)),
                won=int((diff > 0).sum()),
                lost=int((diff < 0).sum()),
            )
    return dict(pages=len(by_id), models=totals, contrasts=contrasts)


def preservation(rows, face):
    aa = r.ARMS
    seen = [x for x in rows if x["face"] == face]
    output = {}
    values = {}
    random = {}
    for j, key in enumerate(prior.NAMES):
        cohort = [x for x in seen if x["key"] == key]
        result = output[key] = {}
        ids = sorted(set(x["i"] for x in cohort))
        random[key] = draws(len(ids), j)
        for name in aa:
            data = {(x["i"], x["slot"]): x for x in cohort if x["arm"] == name}
            assert len(data) == 2 * len(ids)
            scores = result[name] = dict(questions=len(data))
            for route in old.ROUTES:
                totals = scores[route] = {}
                for measure in ("location", "spelling", "failure"):
                    per = np.asarray(
                        [sum(data[i, z][route][measure] for z in (0, 1)) for i in ids], np.float64
                    )
                    totals[measure] = int(per.sum())
                    if route == "asked":
                        values[key, name, measure] = per / 2
    macro = {}
    for name in aa[1:]:
        delta = macro[name] = {}
        for metric in ("location", "spelling"):
            means = []
            samples = []
            for k in prior.NAMES:
                diff = values[k, name, metric] - values[k, "initial", metric]
                means.append(diff.mean())
                samples.append(diff[random[k]].mean(1))
            delta[metric] = estimate(means, np.mean(samples, axis=0))
    return dict(groups=output, versus_initial=macro)


def decide(marked, plain):
    tasks = [doc for lang in s.LANGS for doc in marked[lang].values()]

    def criterion(arm, ref):
        return all(x["contrasts"][arm][ref]["interval"][0] > 0 for x in tasks)

    arms = r.ARMS[1:]
    retained = {
        a: all(
            x["versus_initial"][a][m]["interval"][0] >= -0.03
            for x in plain.values()
            for m in ("spelling", "location")
        )
        for a in arms
    }
    masks = {a: all(criterion(a, ref) for ref in ("initial", "repeat", "erased")) for a in arms[1:]}
    ok = {a: retained[a] and masks[a] for a in arms[1:]}
    boost = ok["predict"] and criterion("predict", "contract")
    choice = "initial"
    if boost:
        choice = "predict"
    elif ok["contract"]:
        choice = "contract"
    elif ok["predict"]:
        choice = "predict"
    return dict(preserve=retained, images=masks, predictive_benefit=boost, eligible=ok, choice=choice)


def reduce(marked, regular):
    page = {lang: {face: four(marked, lang, face) for face in VIEWS} for lang in s.LANGS}
    intact = {face: preservation(regular, face) for face in VIEWS}
    return dict(pictures=page, reading=intact, decision=decide(page, intact))


def main(pin):
    t = perf_counter()
    root = bounds(8, False)
    if OUT.exists():
        raise FileExistsError("Preserve terminal decisions")
    doc = e.verify(pin)
    coded = list(signs(doc))
    plain = list(ordinary(doc))
    assert len(coded) == 6144 and len(plain) == 6160
    result = reduce(coded, plain)
    ledger = {}
    for name, records in (("pictures", coded), ("reading", plain)):
        file = c.LOCAL / (name + ".jsonl.gz")
        save_rows(file, records)
        ledger[name] = sha(file)
    bindings = dict(
        freeze=pin,
        script=sha(__file__),
        transfer=sha(g.__file__),
        regions=sha("research/visual_evidence/grade.py"),
    )
    d.save(OUT, dict(bindings=bindings, ledger=ledger, **result, cost=receipt(root, t)))
    print(result["decision"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
