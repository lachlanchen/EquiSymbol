"""Check the original photographs and held views after the full proposal freeze."""

from __future__ import annotations
from collections import Counter
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from radial.stream_rubbing_camera import Spot, surface, admits
from radial.stream_folio import Folio
from research.stream_localization import overlap, pairing
from research.stream_exam_kit import load_rows, save_rows
from research.stream_rubbings import ROOT, PUBLIC, source, images, rows, verify, sha, write, cpu, receipt
from research.stream_rubbing_baselines import PIN, table, boxes
from research.emit_stream_rubbing_camera import (
    FROZEN,
    TREATMENTS,
    DOMAINS,
    path,
    code,
    controls,
    restore,
)

SEED = 20261231
REPORT = PUBLIC / "result.json"
LEDGER = ROOT / "localization.jsonl.gz"
LEVELS = {"loose": 0.3, "primary": 0.5, "tight": 0.75}


def released(pin):
    result = verify(FROZEN, pin)
    if (
        result["source"] != PIN
        or result["code"] != code()
        or result["swap"]
        or set(result["parts"]) != set(DOMAINS)
    ):
        raise ValueError("untrusted inference")
    info = source(PIN)
    records = {}
    for part in DOMAINS:
        order = list(load_rows(path(part), result["parts"][part]["ledger"]))
        if part != "control" and [r["sample"] for r in order] != rows(info, part):
            raise ValueError("missing or reordered sources")
        if len(order) != sum(result["parts"][part]["counts"].values()) or not all(
            "camera" in r for r in order
        ):
            raise ValueError("incomplete test")
        records[part] = order
    return info, records


def spots(record):
    return tuple(Spot(tuple(s["box"]), s["score"], s["line"]) for s in record["rects"])


def prove(row, r, im):
    if row["sample"] != r or row["size"] != list(im.size):
        raise ValueError("wrong original")
    signs = spots(row["camera"])
    ink = surface(im, signs)
    if row["camera"]["original"] != ink.fingerprint or row["admitted"] != admits(signs):
        raise ValueError("wrong crops or route")
    # Preserve alpha, resolution and order even when a large frame requires paging.
    if len(ink):
        loaded = Folio.join(ink.pages())
        if ink.fingerprint != loaded.fingerprint:
            raise ValueError("visual channel")
        for s, c in zip(signs, loaded.cells, strict=True):
            if im.crop(s.box).convert("RGBA").tobytes() != c.rgba:
                raise ValueError("visual content drift")
    return len(signs)


def assign(iou, level):
    a, b = pairing(iou, level)
    if min(iou.shape) > 0:
        k = maximum_bipartite_matching(csr_matrix(iou >= level), perm_type="column")
        if int((k >= 0).sum()) != len(a):
            raise ValueError("optimal assignment mismatch")
    if not (iou[a, b] >= level).all():
        raise ValueError("edge criterion")
    return a, b


def hits(truth, answer):
    matrix = overlap(boxes(truth), [s.box for s in spots(answer)])
    out = {}
    for k, level in LEVELS.items():
        a, b = assign(matrix, level)
        out[k] = [matrix.shape[0], matrix.shape[1], len(a)]
        if k == "primary":
            out["edges"] = [[int(i), int(j), float(matrix[i, j])] for i, j in zip(a, b, strict=True)]
    return out


def micro(data):
    return dict(**table(data.sum(0)), exact=int((data == data[:, :1]).all(axis=1).sum()))


def pairing_report(methods):
    n = len(methods["camera"])
    rng = np.random.default_rng(SEED)
    intervals = {k: [] for k in TREATMENTS[1:]}

    def f(v):
        return (2.0 * v[..., 2]) / np.maximum(1, v[..., 0] + v[..., 1])

    for _ in range(50):
        boot = rng.integers(n, size=(200, n))
        ref = f(methods["camera"][boot].sum(1))
        for arm in intervals:
            intervals[arm].append(ref - f(methods[arm][boot].sum(1)))
    return {
        a: dict(
            gain=float(f(methods["camera"].sum(0)) - f(methods[a].sum(0))),
            ci=np.quantile(np.concatenate(g), [0.025, 0.975]).tolist(),
        )
        for a, g in intervals.items()
    }


def panel(info, records, part):
    labels = rows(info, part, "reference")
    if info["parts"][part]["shared"] != 0:
        raise ValueError("A secondary exclusion is required")
    ledger = []
    pixels = 0
    first = {}
    for j, ((r, im), row, y) in enumerate(zip(images(info, part), records, labels, strict=True)):
        key = r["piece"]
        if key != y["piece"]:
            raise ValueError("unaligned reference")
        pixels += prove(row, r, im)
        arms = {a: hits(y, row[a]) for a in TREATMENTS}
        matched = {n for n, _, _ in arms["camera"]["edges"]}
        for m in range(len(y["sites"])):
            if row["admitted"] and m in matched:
                first.setdefault("accepted", dict(ordinal=j, site=m))
            if m not in matched:
                first.setdefault("missed", dict(ordinal=j, site=m))
        ledger.append(dict(part=part, piece=key, admitted=row["admitted"], arms=arms))
        if (j + 1) % 200 == 0:
            print(part, j + 1, pixels, flush=True)

    def array(k, level):
        return np.asarray([e["arms"][k][level] for e in ledger], dtype=np.int64)

    summaries = {k: {level: micro(array(k, level)) for level in LEVELS} for k in TREATMENTS}
    choices = {a: array(a, "primary") for a in TREATMENTS}
    comparisons = pairing_report(choices)
    camera = choices["camera"]
    accepted = np.array([row["admitted"] for row in records])
    needs = camera[:, 0] >= 3
    automatic = camera.copy()
    automatic[~accepted, 1:] = 0
    active = int((needs & accepted).sum())
    rate = active / int(needs.sum())
    assert pixels == int(camera[:, 1].sum()) and int(needs.sum()) == info["parts"][part]["three"]
    route = dict(
        active=int(accepted.sum()),
        n=len(accepted),
        at_least_three=int(needs.sum()),
        rate=rate,
        eligible_taken=active,
        auto=micro(automatic),
        unserved_sites=int(camera[~accepted, 0].sum()),
    )
    usable = bool(
        summaries["camera"]["primary"]["f1"] >= 0.65
        and all(r["ci"][0] > 0 for r in comparisons.values())
        and rate >= 0.70
    )
    return dict(
        results=summaries,
        paired=comparisons,
        route=route,
        first=first,
        restored=pixels,
        passes=usable,
        seconds={k: sum(r[k + "_seconds"] for r in records) for k in TREATMENTS},
    ), ledger


def negatives(rows):
    n = Counter()
    taken = Counter()
    cells = Counter()
    for (r, im), row in zip(controls(), rows, strict=True):
        kind = r["kind"]
        cells[kind] += prove(row, r, im)
        taken[kind] += int(row["admitted"])
        n[kind] += 1
    assert sum(n.values()) == 723
    return dict(
        rows=dict(n),
        restored=dict(cells),
        false_routes=dict(taken),
        off=sum(taken.values()),
        rate=sum(taken.values()) / sum(n.values()),
        passes=sum(taken.values()) * 100 <= sum(n.values()) and taken["tablet"] <= 1,
    )


def run(pin):
    clock = time.perf_counter()
    cg = cpu()
    if REPORT.exists() or LEDGER.exists():
        raise FileExistsError("original grades")
    info, records = released(pin)
    frozen = verify(FROZEN, pin)
    restore(frozen["fit"], frozen["clay"], "cpu")
    ledgers = []
    results = {}
    for part in DOMAINS[:2]:
        result, ledger = panel(info, records[part], part)
        results[part] = result
        ledgers.extend(ledger)
        print(
            part, result["results"]["camera"]["primary"], result["paired"], result["route"], flush=True
        )
    other = negatives(records["control"])
    passed = other["passes"] and all(r["passes"] for r in results.values())
    data = save_rows(LEDGER, ledgers)
    write(
        REPORT,
        dict(
            freeze=pin,
            implementation=sha(__file__),
            source=PIN,
            seed=SEED,
            draws=10000,
            parts=results,
            ledger=data,
            controls=other,
            accepted=passed,
            cost=receipt(cg, clock),
        ),
    )
    print(sha(REPORT), passed, other, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
