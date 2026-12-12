"""One graded result for the locked whole-column trial. No inference."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import time
import zipfile

import cv2
import numpy as np

from radial.stream_drawing import events, resolve
from radial.stream_answers import grouped
from radial.stream_factor_code import Factors
from radial.stream_folio import LIMIT, png
from research.emit_stream_whole import (
    FREEZE,
    LOG,
    PIXELS,
    ASK,
    PANELS,
    CONDITIONS,
    D,
    P,
    verify,
    expense,
    sha,
    read,
    write,
    queries,
    picture,
)
from research.grade_stream_drawing import pixels, rotation, iou, digest, time_stats
from research.seal_stream_whole import checked, refs, targets
from research.train_stream_whole import ROSTER

RESULT = P / "result.json"
SCORED = D / "scored.json.gz"


def release(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("Missing external release")
    r = read(FREEZE)
    if (
        r["bindings"] != verify(r["fit"])
        or r["conditions"] != json.loads(json.dumps(CONDITIONS))
        or tuple(r["panels"]) != PANELS
        or r["n"] != 64
        or r["files"] != {f.name: sha(f) for f in (LOG, PIXELS, ASK)}
    ):
        raise ValueError("Damaged emissions")
    return r, checked(ROSTER)


def recover(source, page, out, arm, code):
    ids = tuple(out["indices"])
    model, decoder, view, rows = CONDITIONS[arm]
    if source is None or out["status"] != "ok":
        assert not ids
        if source is None:
            assert out["status"] == "unavailable"
        else:
            assert (decoder == "mass" and out["status"] == "unresolved") or (
                view != "typed" and out["status"] == "empty"
            )
        return False
    keys = page["indices"]
    order = keys[::-1] if rows == "reverse" else keys
    assert all(i in keys for i in ids) and out["count"] == len(ids)
    assert resolve(out["program"], keys, order) == ids
    if decoder == "frame":
        assert tuple(out["program"]) == events(out["path"])
    else:
        assert out["scheme"] == decoder and 0 <= out["answer_mass"] <= 1 + 1e-10
        if decoder == "greedy":
            assert grouped(out["path"], keys, order) == ids
        if decoder == "mass":
            s = out["search"]
            assert s["resolved"] and tuple(s["ids"]) == ids
            assert s["unseen"] < s["mass"] == out["answer_mass"] and s["competitor"] <= s["mass"]
    key, words = source.pointers(ids)
    assert key == out["source"] and digest(words) == out["words"]
    copy, changes = source.dereference(key, words)
    assert not any(changes) and copy == source.take(ids)
    assert copy.fingerprint == out["image"]
    dictionary = {}
    values = [dictionary.setdefault(g.digest, len(dictionary)) for g in copy.cells]
    assert [[j, v] for j, v in enumerate(values)] == out["physical"]
    addresses = tuple(16384 + x for x in values)
    wire = code.pack(addresses)
    assert digest(wire) == out["wire"] and code.recover(wire).ids == addresses
    return True


def match(expected, indices, ok, matrix):
    # A given receipt index has exactly one reference. A repeated desired
    # address needs the same source position at every occurrence.
    free = sorted(set(expected))
    used = {}
    got = []
    for x in indices:
        if x not in used:
            k = next((j for j in free if matrix[x][j] >= 0.5), None)
            if k is not None:
                free.remove(k)
            used[x] = k
        got.append(used[x])
    n = len(got)
    target = Counter(expected)
    good = (Counter(got) & target).total()
    return dict(
        exact=ok and tuple(got) == tuple(expected),
        unordered=ok and n == good == len(expected),
        correct=good,
        requested=len(expected),
        returned=n,
        missing=max(0, len(expected) - n),
        extra=max(0, n - len(expected)),
        substitution=min(n, len(expected)) - good,
        failed=not ok,
    )


def panel_data(page, part, index, hits, folio, matrix, ask, code, ids):
    reports = []
    captions = [v for b, v in hits]
    for q, out in zip(queries(index, part), page["responses"][part], strict=True):
        key = q["prompt"]
        assert out["prompt"] == key and set(out["outputs"]) == set(CONDITIONS)
        assert ask[key]["text"] == q["question"] and ask[key]["lang"] == q["language"]
        desired = targets(q, captions)
        ids.append([page["id"], key, desired])
        a = dict(prompt=key, lang=q["language"], kind=q["kind"], expected=desired, arms={})
        for k, b in out["outputs"].items():
            ok = recover(folio, page["page"], b, k, code)
            r = b["indices"]
            s = b.get("search", {})
            a["arms"][k] = dict(
                indices=r,
                score=match(desired, r, ok, matrix),
                status=b["status"],
                parity=b.get("parity"),
                delta=b.get("direct_max"),
                seconds=b.get("seconds"),
                worst=s.get("expanded"),
                unresolved=not s.get("resolved") if s else None,
                margin=s["mass"] - s["competitor"] if s else None,
                alias=s.get("column_alias"),
                p=b.get("answer_mass"),
            )
        reports.append(a)
    return reports


def rowsets(q):
    yield "all"
    yield q["lang"]
    if q["kind"] in ("all", "column"):
        yield "column"
    else:
        yield "named"
        yield q["kind"]
    yield "positive" if q["expected"] else "absent"
    if len(q["expected"]) > len(set(q["expected"])):
        yield "repeat"


def reduce(pages):
    out = {}
    dims = defaultdict(lambda: defaultdict(Counter))
    for k in CONDITIONS:
        statuses = Counter()
        timing = []
        expansions = []
        margins = []
        checks = equal = alias = 0
        worst = 0.0
        for r in pages:
            for q in r["queries"]:
                v = q["arms"][k]
                n = v["score"]
                for which in (*rowsets(q), ("prior_lines" if r["ocr"] else "no_prior_lines"), r["book"]):
                    dims[k][which].update(n)
                    dims[k][which]["n"] += 1
                if v["seconds"] is not None:
                    timing.append(v["seconds"])
                if v["worst"] is not None:
                    expansions.append(v["worst"])
                    margins.append(v["margin"])
                    alias += int(v["alias"] > 0)
                if v["parity"] is not None:
                    checks += 1
                    equal += v["parity"]
                    worst = max(worst, v["delta"])
                statuses[v["status"]] += 1
        out[k] = dict(
            results=dims[k],
            status=statuses,
            timing=time_stats(timing),
            positive_column_alias=alias,
            parity=dict(checked=checks, same=equal, max_delta=worst),
            search=dict(
                n=len(margins),
                max_expansions=max(expansions, default=None),
                mean=float(np.mean(expansions)) if expansions else None,
                min_margin=min(margins, default=None),
                close=sum(abs(e) <= 1e-10 for e in margins),
            ),
        )
    return out


def paired(pages):
    g = np.random.Generator(np.random.PCG64(321012))
    clusters = defaultdict(list)
    for i, r in enumerate(pages):
        clusters[r["book"]].append(i)
    ids = np.concatenate([g.choice(a, (10000, len(a))) for _, a in sorted(clusters.items())], 1)

    def outcome(q, k):
        return int(q["arms"][k]["score"]["exact"])

    def contrast(a, b):
        out = {}
        for test in ("all", "named", "column"):
            pairs = [[q for q in p["queries"] if test in rowsets(q)] for p in pages]
            vals = np.array([[outcome(q, a) - outcome(q, b) for q in row] for row in pairs])
            m = vals.mean(1)
            samples = m[ids].mean(1)
            lo, hi = np.quantile(samples, [0.025, 0.975])
            out[test] = dict(
                n=vals.size,
                win=int((vals == 1).sum()),
                loss=int((vals == -1).sum()),
                agree=sum(q["arms"][a]["indices"] == q["arms"][b]["indices"] for p in pairs for q in p),
                gain=float(vals.mean()),
                lower=float(lo),
                upper=float(hi),
            )
        return out

    needed = [(m, "v1") for m in ("group", "type", "search", "v2greedy", "full", "small")]
    for k in ("full", "small"):
        needed.extend(((k, v) for v in ["search", k + "_shift", k + "_reverse", k + "_ordinal"]))
        needed.extend(((k + "_" + v, "v1" + v) for v in ["photo", "reread"]))
    needed.append(("small", "full"))
    return {a + "-" + b: contrast(a, b) for a, b in needed}


def decisions(p):
    pairs = p["comparisons"]
    passes = {}
    for model in ("full", "small"):
        rel = pairs[model + "-v1"]
        absent = p["metrics"][model]["results"]["absent"]
        passes[model] = dict(
            overall=rel["all"]["lower"] > 0,
            whole=rel["column"]["lower"] > 0,
            named=rel["named"]["gain"] >= -0.02,
            absent=absent["n"] < 20 or absent["exact"] * 10 >= 7 * absent["n"],
            above_shift=pairs[model + "-" + model + "_shift"]["named"]["lower"] > 0,
            above_position=pairs[model + "-" + model + "_ordinal"]["named"]["lower"] > 0,
            transport=True,
        )
    small = pairs["small-full"]["all"]["lower"] > -0.02
    choice = "v1"
    if all(passes["full"].values()):
        choice = "small" if small and all(passes["small"].values()) else "full"
    return dict(primary=passes, small_bound=small, choice=choice)


def main(pin):
    if RESULT.exists() or SCORED.exists() or not __debug__:
        raise FileExistsError("Earlier grade")
    cv2.setNumThreads(1)
    start, cpu = time.perf_counter(), time.process_time()
    output, study = release(pin)
    inputs = read(ASK)
    for key, info in inputs.items():
        assert key == sha256(info["text"].encode()).hexdigest()
        assert info["scan"] == digest(png(picture(info["text"], info["lang"])))
        assert info["exact"] == (info["text"] == info["reading"])
    cases = defaultdict(list)
    seen = set()
    ids = defaultdict(list)
    code = Factors(16384 + LIMIT)
    with zipfile.ZipFile(PIXELS) as bank, gzip.open(LOG, "rt", encoding="utf8") as f:
        for j, (r, hits) in enumerate(refs()):
            rec = json.loads(next(f))
            assert (
                rec["id"] == r["id"] and r["png"] == rec["png"] and set(rec["responses"]) == set(PANELS)
            )
            p = rec["page"]
            folio = pixels(p, r, bank, seen) if p else None
            mat = []
            if p:
                boxes = [rotation(b, r["size"], p["vote"]["turns"]) for b, _ in hits]
                mat = [[iou(row["box"], b) for b in boxes] for row in p["raw"]]
            for part in PANELS:
                scored = panel_data(rec, part, j, hits, folio, mat, inputs, code, ids[part])
                cases[part].append(
                    dict(
                        id=r["id"],
                        book=r["book"],
                        ocr=bool(r.get("text_rows")),
                        admitted=bool(p),
                        time=rec["seconds"],
                        queries=scored,
                    )
                )
            if (j + 1) % 16 == 0:
                print("Verified", j + 1, round(time.perf_counter() - start, 2))
        assert (
            next(f, None) is None
            and len(seen) == len(bank.namelist()) == output["pictures"]
            and seen == set(bank.namelist())
        )
    reports = {}
    for part, rows in cases.items():
        assert len(rows) == study["n_images"]
        assert (
            digest(json.dumps(ids[part], separators=(",", ":")).encode())
            == study["panels"][part]["roster"]
        )
        keys = {q["prompt"] for z in rows for q in z["queries"]}
        reports[part] = dict(
            n=len(rows),
            admitted=sum(r["admitted"] for r in rows),
            camera=time_stats([r["time"] for r in rows]),
            questions=len(keys),
            photo_exact=sum(inputs[k]["exact"] for k in keys),
            metrics=reduce(rows),
            comparisons=paired(rows),
        )
    assert release(pin) == (output, study)
    with gzip.open(SCORED, "xt", compresslevel=3) as f:
        json.dump(cases, f, allow_nan=False)
    gates = decisions(reports["fresh"])
    write(
        RESULT,
        dict(
            bindings={
                str(p): sha(p)
                for p in (
                    Path("research/grade_stream_whole.py"),
                    Path("research/grade_stream_drawing.py"),
                    Path("research/seal_stream_whole.py"),
                    FREEZE,
                )
            },
            scores=sha(SCORED),
            images=len(seen),
            panels=reports,
            decision=gates,
            cost=expense(start, cpu),
        ),
    )
    print(sha(RESULT), gates)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    main(p.parse_args().pin)
