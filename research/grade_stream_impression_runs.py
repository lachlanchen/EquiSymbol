"""Blind physical replay and paired article uncertainty on the six image paths."""

from io import BytesIO
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np
from radial.stream_edges import Edges
from research import emit_stream_impression_runs as emit
from research import stream_letter_coverage as masks
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

src = emit.src
data = src.data
SCRIPT = "research/grade_stream_impression_runs.py"
OUT = src.PUBLIC / "result.json"
LEDGER = src.PRIVATE / "grades.jsonl.gz"
PRIOR = ("native-cuts", "partner-cuts", "dual", "reading")
KEYS = (*emit.METHODS, *PRIOR)


def restore(z, entry, used):
    files = []
    for k in entry["frames"]:
        body = z.read(k)
        used.add(k)
        assert data.digest(body) == k
        files.append(body)
    page = src.Folio.join(files)
    assert page.fingerprint == entry["pixels"]
    return page


def verify_streams(outputs):
    used = set()
    with ZipFile(emit.DIR / "frames.zip") as z:
        for (r, q, p), o in zip(src.cases(src.app.Shaper()), outputs, strict=True):
            assert o["source"] == r and set(o["answers"]) == set(emit.METHODS)
            for entry in o["answers"].values():
                edge, errors = Edges.receive(bytes.fromhex(entry["address"]))
                assert not any(errors)
                assert (entry["start"], entry["stop"]) == (edge.left, edge.left + edge.length)
                assert restore(z, entry, used) == edge.subset(p.source)
        assert set(z.namelist()) == used and len(z.namelist()) == len(used)


def grade(outputs):
    past = read(src.cuts.OUT / "result.json")
    scores = list(load_rows(src.cuts.OUT / "questions.jsonl.gz", past["rows"]))
    assert len(scores) == len(outputs) == 688
    assert sha(data.panel.KEY) == read(data.panel.REPORT)["references"]
    assert sha(data.PAGES / "geometry.zip") == read(data.DOC)["files"]["geometry.zip"]
    docs = data.panel.inputs(data.SOURCE)
    labels = read(data.panel.KEY)
    index = {s["id"]: s["geometry"] for s in read(data.DOC)["roster"]}
    with ZipFile(data.PAGES / "geometry.zip") as z:
        for j, (plan, layout, queries) in enumerate(src.roster()):
            i = plan["id"]
            assert i == labels[i]["index"] == docs[i]["index"] and docs[i]["track"] == "new"
            context = docs[i]["context"]
            key = index[i]
            pic = z.read(key)
            assert data.digest(pic) == key
            # The mask library checks display length. Carry only the layout,
            # never an old answer or an inferred name, into pixel accounting.
            layout = dict(layout, reading=[None] * len(layout["layout"]))
            with np.load(BytesIO(pic), allow_pickle=False) as a:
                ink = masks.Ink(a["position"], a["owner"], a["shape"], layout, len(context))
            idx = plan["positions"]
            assert all(not len(ink.lines[k]) for k in set(range(ink.n)) - set(idx))
            for slot in range(2):
                n = 2 * j + slot
                base = scores[n]
                r = outputs[n]
                assert [i, plan["edition"], plan["image"], n, slot] == [
                    base[k] for k in ("id", "edition", "source", "index", "question")
                ]
                assert (
                    r["source"]["source"] == plan["fingerprint"]
                    and r["source"]["photo"] == j
                    and r["source"]["slot"] == slot
                )
                targets = [ink.target(*z) for z in masks.candidates(context, labels[i]["labels"][slot])]
                assert len(targets) == base["occurrences"]
                marks = {
                    k: {col: base["methods"][k][col] for col in ("covered", "strict")} for k in PRIOR
                }
                for method, entry in r["answers"].items():
                    addresses = idx[entry["start"] : entry["stop"]]
                    counts = ink.count(addresses[0], addresses[-1] + 1)
                    points = np.unique(np.concatenate([ink.lines[p] for p in addresses]))
                    assert np.array_equal(
                        counts, np.bincount(ink.marks[points], minlength=len(ink.total))
                    )
                    hit = any(ink.mark(counts, t, False) for t in targets)
                    exact = any(ink.mark(counts, t, True) for t in targets)
                    assert not exact or (hit and base["strict"])
                    assert not hit or base["possible"]
                    marks[method] = dict(covered=bool(hit), strict=bool(exact))

                def changed(k):
                    return r["answers"]["marginal"]["address"] != r["answers"][k]["address"]

                yield dict(
                    index=n,
                    **{c: base[c] for c in ("family", "language", "edition", "possible", "strict")},
                    responses=marks,
                    disagreement={k: changed(k) for k in emit.METHODS},
                    difference=r["difference"],
                )


def summarize(rows, step):
    assert len(rows) % step == 0
    groups = [rows[i : i + step] for i in range(0, len(rows), step)]
    assert len(set(r["family"] for r in rows)) == len(groups) and all(
        len({r["family"] for r in g}) == 1 for g in groups
    )
    c = {
        k: np.array([s["responses"][k]["covered"] for s in rows], dtype=np.int8).reshape(-1, step)
        for k in KEYS
    }
    rng = np.random.Generator(np.random.PCG64(821460))
    draw = rng.integers(len(groups), size=(10000, len(groups)))
    summary = {}
    for key in KEYS:
        values = c[key]
        diff = c["marginal"] - values
        lo, hi = np.percentile(diff.mean(1)[draw].mean(1), [2.5, 97.5])
        summary[key] = dict(
            hits=int(values.sum()),
            both=int((values.reshape(-1, 2).sum(1) == 2).sum()),
            all=int((values.sum(1) == step).sum()),
            strict=sum(r["responses"][key]["strict"] for r in rows),
            vs_marginal=dict(
                marginal_gain=int((diff > 0).sum()),
                marginal_loss=int((diff < 0).sum()),
                marginal_minus=float(diff.mean()),
                lower=float(lo),
                upper=float(hi),
            ),
        )
    return dict(
        n=len(rows),
        articles=len(groups),
        possible=sum(r["possible"] for r in rows),
        perfect_possible=sum(r["strict"] for r in rows),
        changed={k: sum(r["disagreement"][k] for r in rows) for k in emit.METHODS},
        changed_inputs=sum(bool(r["difference"]["fields"]) for r in rows),
        maximum=max(r["difference"]["maximum"] for r in rows),
        methods=summary,
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    if OUT.exists() or LEDGER.exists():
        raise FileExistsError("Keep existing grades")
    meta, outputs = emit.verify(pin)
    verify_streams(outputs)
    rows = list(grade(outputs))
    assert len(rows) == 688
    results = {}
    checks = {}
    for language, n in (("zh", 76), ("en", 96)):
        block = [r for r in rows if r["language"] == language]
        assert [r["edition"] for r in block] == [
            s for _ in range(n) for s in data.CONDITIONS for _ in range(2)
        ]
        results[language] = dict(
            both=summarize(block, 4),
            **{s: summarize([r for r in block if r["edition"] == s], 2) for s in data.CONDITIONS},
        )
        values = results[language]["both"]["methods"]
        checks[language] = {
            k: values[k]["vs_marginal"]["lower"] > tol
            for k, tol in (("original", 0), ("print", 0), ("erased", 0), ("native-cuts", -0.03))
        }
    eligible = all(all(v.values()) for v in checks.values())
    assert emit.verify(pin)[0] == meta
    digest = save_rows(LEDGER, rows)
    cost = receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            freeze=pin,
            code={p: sha(p) for p in (SCRIPT, "research/stream_letter_coverage.py")},
            prior=src.PREVIOUS,
            ledger=digest,
            results=results,
            checks=checks,
            eligible=eligible,
            cost=cost,
        ),
    )
    print(sha(OUT), checks, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
