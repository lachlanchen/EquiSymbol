"""Recover the coordinates and recheck the pixels on every answer before measuring coverage."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from base64 import b64decode
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from time import perf_counter
from io import BytesIO
from types import SimpleNamespace
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein

from radial.stream_selection_base import lexicon
from radial.stream_capture import upright
from radial.stream_vision import image_from
from radial.stream_exchange import loads
from radial.stream_edges import Edges
from radial.stream_folio import Folio
from research import read_stream_paper_questions as obs
from research import prepare_stream_paper_questions as data
from research import stream_letter_coverage as masks
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

METHODS = obs.paper.VIEWS
SEED = 849113
N = 10000
SCRIPT = "research/grade_stream_paper_questions.py"
REPORT = data.PUBLIC / "result.json"
SCORES = data.ROOT / "scores"


def hydrate(name, store, joint, used):
    body = store.read(name)
    assert data.digest(body) == name
    used.add(name)
    return joint.read(loads(body, joint)).cells


def validate(rows):
    _, joint = lexicon()
    used = set()
    count = Counter()
    with ZipFile(data.PAGES / "images.zip") as pictures, ZipFile(obs.ROOT / "ink.zip") as store:
        for r in rows:
            original = pictures.read(r["image"])
            assert data.digest(original) == r["image"]
            if r.get("error"):
                count["declined_pages"] += 1
                assert all(v is None for a in r["questions"] for v in a.values())
                continue
            view = SimpleNamespace(orientation=SimpleNamespace(turns=r["angle"]), deskew=r["deskew"])
            plane = upright(image_from(original), view)
            page = hydrate(r["source"], store, joint, used) if r["source"] else Folio(())
            assert page.fingerprint == r["source_fp"] and list(plane.size) == r["plane"]
            assert len(r["reading"]) == len(r["layout"]) == len(page)
            for g, (pos, method, line, c, p), readout in zip(
                page.cells, r["layout"], r["reading"], strict=True
            ):
                label = joint.known(g)
                if pos is not None:
                    assert g.rgba == plane.crop(pos).convert("RGBA").tobytes()
                    assert g.width == pos[2] - pos[0] and g.height == pos[3] - pos[1]
                    count["cuts"] += 1
                    if label is None and c is not None and method in ("ink", "midpoint"):
                        label = c
                else:
                    assert method == "layout" and label is not None
                    count["layout"] += 1
                assert (label if label is not None else "\ufffc") == readout
            for m in r["questions"]:
                for arm, out in m.items():
                    count["requests"] += 1
                    if "error" in out:
                        count["rejected"] += 1
                        continue
                    result = out["reply"]
                    assert result["source"] == page.fingerprint and result["arm"] == "paper-" + arm
                    signs = b64decode(out["code"], validate=True)
                    address, distance = Edges.receive(signs)
                    assert (
                        distance == (0, 0)
                        and signs == address.pack()
                        and result["coordinate"] == data.digest(signs)
                    )
                    assert address.left == result["left"] and address.length == result["cells"]
                    assert result["right"] == address.left + address.length and result["stop"] == "edge"
                    returned = hydrate(result["surface"], store, joint, used)
                    assert returned.fingerprint == result["sha256"]
                    assert returned.strip_labels() == address.subset(page).strip_labels()
                    assert result["projection"] == returned.project()
                    assert result["anonymous"] == [
                        k for k, g in enumerate(returned.cells) if g.text is None
                    ]
                    count["anonymous"] += len(result["anonymous"])
                    count["copied"] += len(returned)
                    count["replies"] += 1
        assert len(store.namelist()) == len(used) and set(store.namelist()) == used
    assert count["requests"] + count["declined_pages"] * 6 == 2064
    return dict(count)


def one(row, reference, doc, ink, question):
    alts = reference["labels"][question]
    windows = masks.candidates(doc["context"], alts)
    batch = row["questions"][question]
    marks = [ink.target(i, j) for i, j in windows] if ink is not None else []
    possible = any(ink.possible(t) is not None for t in marks)
    strict = possible and any(ink.possible(t, True) is not None for t in marks)
    tab = {}
    for method in METHODS:
        evidence = batch[method]
        hit = exact = literal = unencoded = False
        bounds = None
        if evidence and "reply" in evidence:
            r = evidence["reply"]
            bounds = (r["left"], r["right"])
            v = ink.count(*bounds)
            hit = any(ink.mark(v, t, False) for t in marks)
            exact = any(ink.mark(v, t, True) for t in marks)
            literal = ink.view[slice(*bounds)] in alts
            unencoded = bool(r["anonymous"])
        assert not hit or possible
        assert not exact or strict
        tab[method] = dict(
            covered=hit, strict=exact, literal=literal, anonymous=unencoded, bounds=bounds
        )
    return dict(
        id=doc["index"],
        edition=row["edition"],
        language=doc["language"],
        family=doc["family"],
        question=question,
        occurrences=len(marks),
        possible=possible,
        strict=strict,
        methods=tab,
    )


def evaluate(rows):
    labels = read(data.panel.KEY)
    sources = data.panel.inputs(data.SOURCE)
    material = read(data.DOC)
    links = {r["id"]: r["geometry"] for r in material["roster"]}
    main = []
    pages = []
    with ZipFile(data.PAGES / "geometry.zip") as z:
        for r in rows:
            i = r["id"]
            doc = sources[i]
            assert r["id"] == labels[i]["index"] == doc["index"] and doc["track"] == "new"
            tape = z.read(links[i])
            assert data.digest(tape) == links[i]
            ink = None
            if not r.get("error"):
                with np.load(BytesIO(tape), allow_pickle=False) as a:
                    ink = masks.Ink(a["position"], a["owner"], a["shape"], r, len(doc["context"]))
            main.extend(one(r, labels[i], doc, ink, j) for j in range(2))
            proposed = r.get("reading", "")
            pages.append(
                dict(
                    id=i,
                    language=doc["language"],
                    edition=r["edition"],
                    characters=doc["length"],
                    returned=len(proposed),
                    exact=proposed == doc["context"],
                    edits=Levenshtein.distance(proposed, doc["context"]),
                )
            )
            if len(pages) % 32 == 0:
                print("pages", len(pages), flush=True)
    return main, pages


def contrast(x, y, draw):
    gain = x.astype(np.float64) - y.astype(np.float64)
    lo, hi = np.quantile(gain[draw].mean(axis=1), [0.025, 0.975])
    return dict(
        n=len(x),
        mean=float(gain.mean()),
        lower=float(lo),
        upper=float(hi),
        gains=int((gain > 0).sum()),
        losses=int((gain < 0).sum()),
    )


def estimate(qs, pages):
    assert len(qs) == 2 * len(pages)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(len(pages), size=(N, len(pages)))
    flags = {}
    methods = {}
    for mode in METHODS:
        values = [r["methods"][mode] for r in qs]
        m = np.asarray([r["covered"] for r in values], dtype=bool).reshape(-1, 2)
        flags[mode] = m.all(1)
        methods[mode] = dict(
            questions=len(qs),
            covered=int(m.sum()),
            both=int(flags[mode].sum()),
            strict=sum(r["strict"] for r in values),
            recognized_answer=sum(r["literal"] for r in values),
            covered_with_unnamed_cells=sum(r["covered"] and r["anonymous"] for r in values),
            supplied=sum(r["bounds"] is not None for r in values),
        )
    contrasts = {k: contrast(flags["dual"], flags[k], draws) for k in ("original", "reading")}
    return dict(
        articles=len(pages),
        n=len(qs),
        possible=sum(r["possible"] for r in qs),
        reachable_both=int(np.asarray([r["possible"] for r in qs]).reshape(-1, 2).all(1).sum()),
        strict_possible=sum(r["strict"] for r in qs),
        camera={k: sum(p[k] for p in pages) for k in ("edits", "characters", "returned", "exact")},
        methods=methods,
        dual_minus=contrasts,
    )


def main(freeze, primary, pooled):
    t = perf_counter()
    cg = cpu()
    assert not REPORT.exists() and not SCORES.exists()
    old = data.PUBLIC.parent
    assert sha(old / "verification.json") == primary and sha(old / "comparison.json") == pooled
    verification = read(old / "verification.json")
    assert read(old / "comparison.json")["verification"] == primary
    assert sha(old / "freeze.json") == verification["freeze"]
    assert read(old / "freeze.json")["fits"]["joint"] == read(obs.OUT)["fit"]
    rows = obs.verify(freeze)
    count = validate(rows)
    print("physical", count, flush=True)
    assert sha(data.panel.KEY) == read(data.panel.REPORT)["references"]
    assert sha(data.PAGES / "geometry.zip") == read(data.DOC)["files"]["geometry.zip"]
    questions, pages = evaluate(rows)
    report = {}
    for language in data.panel.LANGS:
        report[language] = {}
        for edition in data.CONDITIONS:

            def subset(entries):
                return [r for r in entries if r["language"] == language and r["edition"] == edition]

            report[language][edition] = estimate(subset(questions), subset(pages))
    limits = {
        k: all(v["clean"]["dual_minus"][k]["lower"] > 0 for v in report.values())
        for k in ("original", "reading")
    }
    with TemporaryDirectory(dir=SCORES.parent) as tmp:
        folder = Path(tmp)
        files = {
            k: save_rows(folder / k, rows)
            for k, rows in (("pages.jsonl.gz", pages), ("questions.jsonl.gz", questions))
        }
        folder.rename(SCORES)
    result = dict(
        freeze=freeze,
        verification=primary,
        comparison=pooled,
        script=sha(SCRIPT),
        geometry=sha("research/stream_letter_coverage.py"),
        checks=count,
        files=files,
        results=report,
        superiority=limits,
        runtime=receipt(cg, t),
    )
    write(REPORT, result)
    print("released", sha(REPORT), limits, result["runtime"])


if __name__ == "__main__":
    main(*sys.argv[1:])
