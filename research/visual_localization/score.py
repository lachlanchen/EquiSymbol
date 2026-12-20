"""Where did the reader point? Grade locations against the original page layout.

No decoding is performed. Reference texts and geometry stay outside published files.
"""

from __future__ import annotations
from collections import Counter
from itertools import combinations
import os
import sys
from time import perf_counter

import numpy as np

from research.document_reading import assess as doc
from research.one_field import grade as field
from . import capture as gen, population as p

RESULT = p.PUB / "result.json"
CASES = p.LOCAL / "grades.jsonl.gz"
SEED = 619307
DRAWS = 10000
EXTERNAL = (
    "original",
    "flat",
    "spatial",
    "direct",
    "next",
    "aligned",
    "assistant",
    "no_page",
)
VIEWS = gen.VIEWS
SYSTEMS = tuple(f"{k}_{v}" for v in VIEWS for k in gen.ARMS)
SCORES = ("anls", "exact", "literal")


def closure(native, doc_freeze, field_freeze, doc_result, field_result):
    records = gen.closed(native)
    if not all((doc_freeze, field_freeze, doc_result, field_result)) or (
        p.sha(doc.OUT),
        p.sha(field.OUT),
    ) != (doc_result, field_result):
        raise ValueError("Separate original reader results required")
    prior = p.read(doc.OUT)
    shared = p.read(field.OUT)
    if (
        not prior["complete"]
        or not shared["complete"]
        or prior["binding"]["freeze"] != doc_freeze
        or shared["bindings"]["freeze"] != field_freeze
        or shared["bindings"]["specialist"] != doc_result
    ):
        raise ValueError("Inconsistent comparison")
    old = doc.seal.check(doc_freeze)
    field.seal.verified(field_freeze)
    if (
        old["binding"]["roster"] != p.PINS["validation"]
        or old["binding"]["requests"] != p.PINS["questions"]
    ):
        raise ValueError("Different official panel")
    original = list(p.load_rows(doc.SCORES, prior["cases"]))
    new = list(p.load_rows(field.PAGES, shared["files"]["documents"]))
    assert len(original) == len(new) == p.enroll.N
    return records, original, new


def location_matches(boxes, reference, targets):
    """All legal output intervals with correct ordered physical overlap.

    Importantly, max over alternatives is here, after the reader committed.
    A single prediction is enough, but every word in it has to match.
    """
    hits = set()
    if not len(boxes):
        return hits
    f = np.asarray(boxes, dtype=np.int64).reshape(-1, 4)
    g = np.asarray(reference, dtype=np.int64).reshape(-1, 4)
    for i, j in targets:
        width = j - i
        if width > len(f) or width > p.WIDTH:
            continue
        valid = np.ones(len(f) + 1 - width, dtype=bool)
        for k, entry in enumerate(g[i:j]):
            pred = f[k : k + len(valid)]
            right = np.minimum(entry[2:], pred[:, 2:])
            left = np.maximum(entry[:2], pred[:, :2])
            both = np.maximum(0, right - left).prod(-1)
            either = (
                (entry[2:] - entry[:2]).prod()
                + (pred[:, 2:] - pred[:, :2]).prod(-1)
                - both
            )
            valid &= 2 * both >= either
            if not valid.any():
                break
        hits.update((int(a), int(a) + width) for a in np.flatnonzero(valid))
    return hits


def first_disjoint(locations):
    covered = [{j for a, b in spans for j in range(a, b)} for spans in locations]
    for i, j in combinations(range(len(covered)), 2):
        if covered[i] and covered[j] and covered[i].isdisjoint(covered[j]):
            return i, j
    return None


def compare(frame, human, legal=None):
    out = {}
    for v, d in frame["results"].items():
        for name, answer in d.items():
            guess = (answer["start"], answer["end"])
            # An unread word remains U+FFFC and cannot disappear into a spurious exact credit.
            metrics = doc.measures(answer["spelling"], human)
            out[f"{name}_{v}"] = dict(
                **metrics,
                interval=list(guess),
                unread=len(answer["uncertain"]),
                location=None if legal is None else int(guess in legal),
            )
    assert out["geometry_typed"] == out["geometry_pictured"]
    return out


def instance(record, question):
    return dict(
        page=record["page"],
        index=record["index"],
        id=question["id"],
        document=record["document"],
        source=record["source"],
        proposals=len(record["boxes"]),
        picture=question["print"],
    )


def regional(page, truth, refs):
    requests = page["queries"]
    assert all(
        a["id"] == r["questionId"]
        and a["question"] == gen.digest(r["question"].encode())
        and r["ucsf_document_id"] == page["document"]
        for a, r in zip(requests, refs, strict=True)
    )
    keys = [p.targets(q["answers"]) for q in refs]
    lookup = p.spans(truth["words"], set().union(*keys))
    targets = [p.candidates(lookup, v) for v in keys]
    successes = [
        location_matches(page["boxes"], truth["rectangles"], t) for t in targets
    ]
    pair = first_disjoint(targets)
    for i, (a, q) in enumerate(zip(requests, refs, strict=True)):
        row = instance(page, a)
        row.update(
            split="diagnostic",
            locations=len(targets[i]),
            legal=len(successes[i]),
            target=[list(t) for t in targets[i]],
            admitted=bool(targets[i]),
            reachable=bool(successes[i]),
            partner=None,
            scores=compare(a, q["answers"], successes[i]),
        )
        if pair is not None and i in pair:
            j = sum(pair) - i
            row["partner"] = requests[j]["id"]
            row["exchanged"] = compare(requests[j], q["answers"], successes[i])
        yield row


def diagnostic(records):
    wanted = {r["page"] for r in records}
    p.projection.check(p.PINS["projection"], ("order.jsonl.gz",))
    refs = p.geometry.texts()
    tables = {key: x for key, x in p.projection.transcripts() if key in wanted}
    assert set(tables) == wanted and len(wanted) == 519
    for page in records:
        yield from regional(page, tables[page["page"]], refs[page["page"]])


def validation(rows, original, new, pin):
    refs = doc.official(pin)
    enrolled = p.enroll.selected(p.enroll.verify(p.PINS["validation"]))
    assert len(refs) == len(original) == len(new)
    for k, (page, item) in enumerate(zip(rows, enrolled, strict=True)):
        (q,) = page["queries"]
        i = page["index"]
        a, b = original[i], new[i]
        assert all(
            r["id"] == q["id"]
            and r["index"] == i
            and r["timing"] == k
            and r["document"] == page["document"]
            for r in (a, b, item)
        )
        assert (
            q["question"] == gen.digest(item["question"].encode())
            and page["source"] == item["encoded"]
        )
        assert (
            a["clean"] == b["clean"] == item["clean"]
            and a["page"] == item["page"] == page["page"]
        )
        scores = compare(q, refs[i])
        for key in EXTERNAL[:-2]:
            scores[key] = b["scores"][key]
            if key in ("original", "flat", "spatial"):
                assert scores[key] == a["scores"][key]
        scores["assistant"] = a["timed"]["image"]
        scores["no_page"] = a["timed"]["question"]
        yield instance(page, q) | dict(
            split="validation", clean=a["clean"], scores=scores
        )


def intervals(ids, values, draws=DRAWS):
    """Whole-document resampling with each question retaining its own weight."""
    _, ix = np.unique(np.asarray(ids), return_inverse=True)
    n = ix.max() + 1
    total = np.bincount(ix, minlength=n).astype(np.float64)
    y = np.zeros((n, values.shape[1]))
    np.add.at(y, ix, values)
    rng = np.random.Generator(np.random.PCG64(SEED))
    pieces = []
    for a in range(0, draws, 500):
        m = min(500, draws - a)
        samples = rng.integers(n, size=(m, n))
        counts = np.zeros((m, n))
        np.add.at(counts, (np.arange(m)[:, None], samples), 1.0)
        pieces.append((counts @ y) / (counts @ total)[:, None])
    return np.percentile(np.vstack(pieces), [2.5, 97.5], axis=0).T.tolist()


def summary(rows, metric, external=(), *, exchange=False, draws=DRAWS):
    if not rows:
        return None
    methods = (*SYSTEMS, *external)
    data = {k: np.array([r["scores"][k][metric] for r in rows], float) for k in methods}
    pairs = []
    for v in VIEWS:
        x = "visual_" + v
        pairs.extend([(x, "geometry_" + v), ("predictive_" + v, x)])
        if exchange:
            y = "exchanged_" + v
            data[y] = np.array([r["exchanged"][x][metric] for r in rows], float)
            pairs.append((x, y))
        for ref in external:
            pairs.append((x, ref))
    pairs.append(("visual_pictured", "visual_typed"))
    diffs = {a + "_minus_" + b: data[a] - data[b] for a, b in pairs}
    all_values = data | diffs
    ids = [r["document"] for r in rows]
    matrix = np.column_stack(list(all_values.values()))
    assert np.isfinite(matrix).all()
    cuts = intervals(ids, matrix, draws)
    stats = {}
    for (key, y), ci in zip(all_values.items(), cuts, strict=True):
        stats[key] = dict(total=float(y.sum()), mean=float(y.mean()), ci=ci)
        if key in diffs:
            stats[key].update(gains=int((y > 0).sum()), losses=int((y < 0).sum()))
    return dict(n=len(rows), documents=len(set(ids)), metric=metric, values=stats)


def pair_statistics(paired):
    by_id = {r["id"]: r for r in paired}
    findings = {k: Counter() for k in SYSTEMS}
    for r in paired:
        nxt = by_id[r["partner"]]
        assert nxt["partner"] == r["id"] and r["page"] == nxt["page"]
        if r["id"] >= r["partner"]:
            continue
        for method in SYSTEMS:
            a, b = (x["scores"][method] for x in (r, nxt))
            findings[method]["pairs"] += 1
            findings[method]["both"] += int(a["location"] and b["location"])
            findings[method]["change"] += int(a["interval"] != b["interval"])
    return {k: dict(v) for k, v in findings.items()}


def totals(rows):
    results = {}
    for k in SYSTEMS:

        def group(r):
            m = r["scores"][k]
            if not r["admitted"]:
                return "no_location"
            if not r["reachable"]:
                return "not_proposed"
            if not m["location"]:
                return "wrong_region"
            return "both" if m["exact"] else "right_region_different_spelling"

        g = Counter(map(group, rows))
        g["unread"] = sum(bool(r["scores"][k]["unread"]) for r in rows)
        g["exact_off_region"] = sum(
            bool(
                r["scores"][k]["exact"]
                and r["admitted"]
                and not r["scores"][k]["location"]
            )
            for r in rows
        )
        results[k] = dict(g)
    return results


def decision(where, paired, validation):
    out = {}
    for v in VIEWS:
        model = "visual_" + v
        out[v] = dict(
            half=where["values"][model]["mean"] >= 0.5,
            layout=bool(
                paired and paired["values"][model + "_minus_geometry_" + v]["ci"][0] > 0
            ),
            exchanged=bool(
                paired
                and paired["values"][model + "_minus_exchanged_" + v]["ci"][0] > 0
            ),
            spelling=validation["values"][model]["mean"] >= 0.4,
        )
    return dict(
        conditions=out,
        passed=all(all(row.values()) for row in out.values()),
        predictive_gain=all(
            where["values"]["predictive_" + v + "_minus_visual_" + v]["ci"][0] > 0
            and validation["values"]["predictive_" + v]["mean"]
            >= validation["values"]["visual_" + v]["mean"]
            for v in VIEWS
        ),
    )


def summarize(diag, official):
    placed = [r for r in diag if r["admitted"]]
    pairs = [r for r in placed if r["partner"] is not None]
    where = summary(placed, "location")
    pair = summary(pairs, "location", exchange=True)
    val = {k: summary(official, k, EXTERNAL) for k in SCORES}
    return dict(
        diagnostic=dict(
            physical=where,
            ceiling=sum(r["reachable"] for r in placed),
            unique=summary([r for r in placed if r["locations"] == 1], "location"),
            repeated=summary([r for r in placed if r["locations"] > 1], "location"),
            proposed=summary([r for r in placed if r["reachable"]], "location"),
            paired=pair,
            pairs=pair_statistics(pairs),
            breakdown=totals(diag),
            text={k: summary(diag, k) for k in SCORES},
        ),
        validation=val,
        clean_validation=summary([r for r in official if r["clean"]], "anls", EXTERNAL),
        decision=decision(where, pair, val["anls"]),
    )


def main(native, doc_freeze, field_freeze, doc_result, field_result):
    os.umask(0o077)
    start = perf_counter()
    root = p.bounds(6, False)
    if RESULT.exists() or CASES.exists():
        raise FileExistsError("Preserve first measurement")
    pins = [native, doc_freeze, field_freeze, doc_result, field_result]
    records, prior, shared = closure(*pins)
    diag = list(diagnostic(records["diagnostic"]))
    official = list(validation(records["validation"], prior, shared, doc_freeze))
    assert len(diag) == 2097 and len(official) == 256
    cases = p.save_rows(CASES, diag + official)
    assert list(p.load_rows(CASES, cases)) == diag + official
    data = summarize(diag, official)
    cost = p.receipt(root, start)
    if cost["seconds"] > 1500 or cost["swap_bytes"]:
        raise RuntimeError("Evaluation limits")
    p.write(
        RESULT,
        dict(
            pins=pins,
            code=p.sha(__file__),
            cases=cases,
            cost=cost,
            draws=DRAWS,
            seed=SEED,
            **data,
        ),
    )
    print("terminal", p.sha(RESULT), data["decision"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
