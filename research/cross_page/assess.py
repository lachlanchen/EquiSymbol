"""Open the label table only after checking every original pixel and receipt."""

from base64 import b64decode
from collections import Counter
import math
import sys
from rapidfuzz.distance import LCSseq
import numpy as np

from equisymbol import cross_page
from research.reading_navigation import passages
from . import panels, study as s, seal
from .study import c

SEED = 612311
CONTROLS = ("raw", "navigate", "exchange")
EXTRA = ("certain", "overlap")
ARMS = panels.ARMS
SOURCE = [s.R / "assess.py", *seal.SHARED, "equisymbol/cross_page.py"]


def restore(pin):
    archive = s.read("seal", pin)
    assert archive["verified"]
    writer = s.read("write", archive["write"])
    fitted = s.read("fit", writer["fit"])
    assert fitted["reserve"] == writer["reserve"] == archive["reserve"]
    corpus = panels.Corpus(archive["reserve"])
    s.file(fitted, "judge.safetensors")
    actual = seal.replay(archive)
    for k in writer["files"]:
        s.file(writer, k)
    rows = list(s.rows(writer, "issued.gz"))
    rankings = list(s.rows(writer, "rank.gz"))
    seen = Counter()
    for q, r in zip(corpus.items, rows, strict=True):
        assert all(r[k] == v for k, v in corpus.confirmation(q).items())
        for a in r["picks"].values():
            assert a["stop"] == "interval" and actual[a["display"]] == corpus.ink(
                q.source(a)
            )
            seen[a["display"]] += 1
    assert sum(seen.values()) == writer["answers"] and len(seen) == archive["distinct"]
    print("authenticated", writer["answers"], "answers", flush=True)
    return corpus, rows, rankings, fitted, archive


def web(marks, reference, entry):
    assert reference["id"] == entry.uid
    canonical = marks.physical(b64decode(reference["canonical"], validate=True))
    alternatives = [
        marks.physical(b64decode(t, validate=True)) for t in reference["alternatives"]
    ]
    assert canonical in alternatives and 0 < len(canonical) <= 48

    def measure(addr):
        p = entry.pages[addr["page"]]
        out = entry.source(addr)
        return dict(
            exact=int(out == canonical),
            any=int(out in alternatives),
            presence=int(canonical in p),
            right=int(canonical in p),
            length=len(out),
            f1=2 * LCSseq.similarity(out, canonical) / (len(out) + len(canonical)),
        )

    return measure, int(any(canonical in p for p in entry.pages))


def articles(refs, page, entry):
    assert refs["id"] == page["id"]
    question = refs["questions"][entry.i % 2]
    assert entry.uid == question["id"]
    text = page["passage"]

    def marks(x, y):
        return tuple(j for j in range(x, y) if not text[j].isspace())

    alternatives = [marks(*a) for a in question["sites"]]
    first = marks(*question["span"])
    assert first in alternatives and len(first)

    def measure(addr):
        keep = addr["page"] == entry.reference
        out = marks(addr["start"], addr["end"]) if keep else ()
        score = max(
            2 * LCSseq.similarity(out, alt) / (len(out) + len(alt))
            for alt in alternatives
        )
        return dict(
            exact=int(out == first),
            any=int(out in alternatives),
            presence=int(keep),
            right=int(keep),
            length=addr["end"] - addr["start"],
            f1=score,
        )

    return measure, 1


def certify(choices, success):
    # This diagnostic uses the actual probabilities and per-page hits, never a
    # claim that they are calibrated. A loss on one page can occur if another
    # successful proposal exists. The sum of labelled residuals pays for it.
    p = np.asarray([1 / (1 + math.exp(-a["chosen"])) for a in choices])
    y = np.asarray(success)
    i = max(range(len(p)), key=lambda k: choices[k]["chosen"])
    m = int(y.sum())
    sq = float(np.sum((p - y) ** 2))
    missed = m > 0 and not y[i]
    d = float(p[i] - np.max(p[y == 1])) if missed else 0.0
    lower = m / (m + 1) * (1 + d) ** 2 if missed else 0.0
    assert 0 <= lower <= sq + 1e-13
    return dict(
        possible=int(m > 0),
        matches=m,
        miss=int(missed),
        squares=sq,
        charge=lower,
        gap=d,
        mean=float(p[i]),
    )


def assess(d, records, rankings, fitted):
    marks = passages.Marks(d.tiles)
    references = list(s.rows(d.receipt, "labels.gz"))
    with s.cmrc.edition() as v:
        data, pages = v.inputs(s.PRINT)
        annotations = v.records(data, "answers.gz")
    cases = []
    for q, out, r in zip(d.items, records, rankings, strict=True):
        i = len(cases)
        library = q.reference is not None
        if library:
            j = q.i // 2
            label, possible = articles(annotations[j], pages[j], q)
            domain = "article"
            clean = True
        else:
            label, possible = web(marks, references[i], q)
            domain = d.sources[i]["collection"]
            clean = d.sources[i]["clean"]
        choices = r["options"]
        credit = "any" if library else "exact"
        proposals = [
            label(dict(page=j, start=k["start"], end=k["end"]))[credit]
            for j, k in enumerate(choices)
        ]
        outcome = certify(choices, proposals)
        got = {k: label(v) for k, v in out["picks"].items()}
        assert (
            outcome["possible"] - outcome["miss"] == got["chosen"][credit] <= possible
        )
        assert got["chosen"][credit] <= got["chosen"]["presence"]
        rule = fitted["calibration"]
        decision = cross_page.accepted(out["picks"]["chosen"]["score"], rule["level"])
        cases.append(
            dict(
                q.receipt(),
                domain=domain,
                clean=clean,
                support=possible,
                arms=got,
                accept=int(decision),
                **outcome,
            )
        )
    return cases


def stats(rows):
    methods = sorted(rows[0]["arms"])
    library = rows[0]["panel"] == "library"
    credit = "any" if library else "exact"
    n = len(rows)
    metric = {}
    for k in methods:
        a = {
            m: sum(r["arms"][k][m] for r in rows)
            for m in ("exact", "any", "presence", "f1", "length")
        }
        for m in ("f1", "length"):
            a[m] /= n
        if library:
            a["both"] = sum(
                rows[i]["arms"][k]["any"] * rows[i + 1]["arms"][k]["any"]
                for i in range(0, n, 2)
            )
        metric[k] = a
    top = {
        k: sum(r[k] for r in rows)
        for k in (
            "support",
            "possible",
            "matches",
            "miss",
            "squares",
            "charge",
            "accept",
            "n",
        )
    }
    top["n_prompts"] = n
    top["accepted_exact"] = sum(r["arms"]["chosen"][credit] * r["accept"] for r in rows)
    top["predicted"] = sum(r["mean"] for r in rows) / n
    assert top["miss"] == top["possible"] - metric["chosen"][credit]
    return dict(methods=metric, diagnostic=top)


def compare(rows):
    library = rows[0]["panel"] == "library"
    n = len(rows) // (2 if library else 1)
    which = np.random.default_rng(SEED).integers(n, size=(10000, n), dtype=np.int64)

    def interval(x):
        return list(map(float, np.quantile(x, [0.025, 0.975])))

    def vec(k, what):
        field = "any" if what == "both" else what
        answers = np.array([r["arms"][k][field] for r in rows], float)
        if library:
            answers = answers.reshape(n, 2)
            return answers.prod(axis=1) if what == "both" else answers.mean(axis=1)
        return answers

    contrasts = {}
    for k in (*CONTROLS, *EXTRA):
        tests = {}
        for field in (
            ("exact", "any", "both", "f1", "presence")
            if library
            else ("exact", "any", "f1", "presence")
        ):
            dif = vec("chosen", field) - vec(k, field)
            tests[field] = dict(
                mean=float(dif.mean()),
                interval=interval(dif[which].mean(1)),
                gains=int((dif > 0).sum()),
                losses=int((dif < 0).sum()),
            )
        contrasts[k] = tests
    keep = None
    if not library:
        selected = np.array([r["accept"] for r in rows])
        if selected.sum() >= 30:
            hit = vec("chosen", "exact") * selected
            total = selected[which].sum(1)
            assert total.min() > 0
            keep = dict(
                mean=float(hit.sum() / selected.sum()),
                interval=interval(hit[which].sum(1) / total),
            )
    return dict(n=n, contrasts=contrasts, precision=keep)


def outcomes(cases, archive):
    groups = {}
    for section in s.PANELS:
        use = [r for r in cases if r["panel"] == section]
        if not use:
            continue
        parts = dict(
            search=[r for r in use if r["domain"] == "search"],
            zhidao=[r for r in use if r["domain"] == "zhidao"],
            restricted=[r for r in use if r["clean"]] if section == "further" else [],
        )
        groups[section] = dict(
            total=stats(use),
            paired=compare(use),
            by_source={k: stats(x) for k, x in parts.items() if x},
        )
    library = groups["library"]
    fresh = groups.get("fresh")
    checked = bool(archive["verified"] and archive["original"]["calls"] == 192)
    original = (
        checked
        and archive["original"]["changed"] == 0
        and archive["original"]["mismatch"] == 0
    )

    def ahead(cohort, key):
        return all(
            cohort["paired"]["contrasts"][a][key]["interval"][0] > 0 for a in CONTROLS
        )

    ready = fresh is not None and fresh["paired"]["n"] >= 256 and checked
    ok = (
        ready
        and fresh["paired"]["precision"] is not None
        and fresh["paired"]["precision"]["interval"][0] > 0.5
    )
    decision = dict(
        original=original,
        web=ready and ahead(fresh, "exact"),
        selective=ok,
        library=bool(
            original
            and ahead(library, "both")
            and library["total"]["methods"]["chosen"]["both"] >= 32
        ),
    )
    return groups, decision


def main(pin):
    t, b = s.begin("result", s.path("seal"), *SOURCE)
    corpus, records, rankings, fitted, archive = restore(pin)
    cases = assess(corpus, records, rankings, fitted)
    tables, decision = outcomes(cases, archive)
    files = {"grades.gz": c.rows(s.W / "grades.gz", cases)}
    print(decision, flush=True)
    s.publish(
        "result",
        t,
        b,
        files=files,
        seal=pin,
        seed=SEED,
        panels=tables,
        decision=decision,
        reader=fitted["parameters"],
        select=fitted["calibration"],
        n=len(cases),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
