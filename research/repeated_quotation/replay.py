"""Compare two live approaches to retaining a printed page with rereading its pixels."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter, perf_counter_ns

import numpy as np
import torch

from equisymbol import repeated_quotation as reduced
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from research.optical_scale import replay as prior, recount as earlier

OUT = Path("evidence/stream-v1/repeated-quotation")
RECORD = OUT / "result.json"
LEDGER = OUT / "readings.jsonl.gz"
SEED = 20270130
DRAWS = 10000
ROUTES = ("rescaled", "cached", "reduced")
TIMES = ("pair", "first", "later", "both_selected")
CONTROLS = ROUTES[:2]


def materials(protocol, proof, control, recount):
    assert sha(OUT / "protocol.md") == protocol and sha(OUT / "proof.json") == proof
    formal = "research/formal/RepeatedQuotation.lean"
    info = read(OUT / "proof.json")["modules"][formal]
    assert info["source"] == sha(formal) and info["count"] == 9
    assert sha(prior.RECORD) == control and sha(earlier.OUT) == recount
    test = read(prior.RECORD)
    assert read(earlier.OUT)["result"] == control
    old = test["bindings"]
    assert prior.bindings(old["protocol"], old["proof"]) == old
    files = [
        "research/repeated_quotation/replay.py",
        "research/repeated_quotation/recount.py",
        "equisymbol/ask_print.py",
        "equisymbol/repeated_quotation.py",
        "tests/test_repeated_quotation.py",
        "tests/test_repeated_quotation_timing.py",
        *(
            "equisymbol/" + p + ".py"
            for p in ("open_page", "phrases", "uncertain_page", "quote_or_silence")
        ),
    ]
    return dict(
        protocol=protocol,
        proof=proof,
        control=control,
        recount=recount,
        base=old,
        code={k: sha(k) for k in files},
        prior_ledger=test["ledger"],
    )


def grouped(pin):
    sets = defaultdict(dict)
    for row, (tag, page, query) in zip(
        load_rows(prior.LEDGER, pin), prior.selection(), strict=True
    ):
        assert tag.items() <= row.items()
        k = (tag["collection"], tag["article"], tag["view"])
        assert tag["slot"] not in sets[k]
        sets[k][tag["slot"]] = row, page, query
    assert len(sets) == 32 and all(set(t) == {0, 1} for t in sets.values())
    for group, data in sorted(sets.items()):
        rows, pages, questions = zip(data[0], data[1])
        assert pages[0] == pages[1] and rows[0]["page"] == rows[1]["page"]
        yield group, rows, pages[0], questions


def fingerprint(x):
    return sha256(
        json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
    ).hexdigest()


def measure(model, k, page, questions):
    if k not in ROUTES:
        raise ValueError(k)
    open_sheet = {
        "cached": lambda: model.open(page),
        "reduced": lambda: reduced.open_page(model, page),
    }
    start = perf_counter_ns()
    sheet = None if k == "rescaled" else open_sheet[k]()
    prepare = perf_counter_ns() - start
    times = []
    results = []
    # Both routes use the original page interface after the optical pass.
    # All paths export both page views and both full resolution reply views.
    for q in questions:
        t = perf_counter_ns()
        reply = (
            model.read(q, page)
            if sheet is None
            else sheet.observe(q).answer(model.attention)
        )
        selected = perf_counter_ns()
        values, files = prior.app.prepare(reply)
        done = perf_counter_ns()
        assert len(files) == 8 and values["status"] == "proposed"
        times.append(dict(selection=selected - t, export=done - t))
        results.append((values, files))
    if sheet is None:
        prepare = 0
    else:
        assert sheet.native.optical is not None
    ns = totals(prepare, times)
    optical = 0 if sheet is None else sheet.native.optical.bytes()
    return dict(
        open_ns=prepare, queries_ns=times, ns=ns, optical_bytes=optical
    ), results


def totals(open_ns, reads):
    assert len(reads) == 2 and open_ns >= 0
    for q in reads:
        assert q["export"] > q["selection"] > 0
    first = open_ns + reads[0]["export"]
    return dict(
        pair=first + reads[1]["export"],
        first=first,
        later=reads[1]["export"],
        both_selected=open_ns + sum(q["selection"] for q in reads),
    )


def compare(model, j, page, questions):
    i = j % 3
    order = ROUTES[i:] + ROUTES[:i]
    results = {}
    costs = {}
    for k in order:
        costs[k], results[k] = measure(model, k, page, questions)
    for k in ROUTES:
        a = results[k]
        costs[k].update(
            prints=[fingerprint(v) for v, _ in a],
            same_files=[a[t][1] == results["reduced"][t][1] for t in (0, 1)],
            same_output=[a[t][0] == results["reduced"][t][0] for t in (0, 1)],
        )
    return dict(order=list(order), runs=costs)


def cases(model, pin):
    for j, ((key, n, view), ref, p, qs) in enumerate(grouped(pin)):
        report = compare(model, j, p, qs)
        yield dict(
            collection=key,
            article=n,
            view=view,
            page=ref[0]["page"],
            questions=[r["question"] for r in ref],
            baseline=[r["fingerprints"] for r in ref],
            **report,
        )
        if (j + 1) % 4 == 0:
            print(j + 1, "pages complete", flush=True)


def matrix(rows):
    return np.array(
        [[[r["runs"][k]["ns"][t] for t in TIMES] for k in ROUTES] for r in rows],
        np.int64,
    )


def outcomes(rows):
    return {
        k: dict(
            count=2 * len(rows),
            matches_reference=sum(
                x == r["baseline"][i]["reference"]
                for r in rows
                for i, x in enumerate(r["runs"][k]["prints"])
            ),
            matches_lift=sum(
                x == r["baseline"][i]["lift"]
                for r in rows
                for i, x in enumerate(r["runs"][k]["prints"])
            ),
            metadata=sum(sum(r["runs"][k]["same_output"]) for r in rows),
            files=sum(sum(r["runs"][k]["same_files"]) for r in rows),
        )
        for k in ROUTES
    }


def statistics(rows):
    assert (
        len(rows) == 32
        and len({(r["collection"], r["article"], r["view"]) for r in rows}) == 32
    )
    drawing = np.random.Generator(np.random.PCG64(SEED))
    support = []
    for tag in prior.STRATA:
        by_article = defaultdict(list)
        for r in rows:
            if r["collection"] == tag:
                by_article[r["article"]].append(r)
        assert len(by_article) == 4 and all(
            {r["view"] for r in g} == set(prior.VIEWS) for g in by_article.values()
        )
        costs = np.stack([matrix(by_article[k]).sum(0) for k in sorted(by_article)])
        sample = drawing.integers(4, size=(DRAWS, 4))
        support.append(costs[sample].sum(1))
    resampled = np.sum(support, axis=0)
    points = matrix(rows).sum(axis=0)
    paired = {}
    for idx, k in enumerate(CONTROLS):
        paired[k] = {}
        for j, t in enumerate(TIMES):
            a, b = points[idx, j], points[-1, j]
            left, right = resampled[:, idx, j], resampled[:, -1, j]

            def ci(z):
                return np.quantile(z, [0.025, 0.975]).tolist()

            paired[k][t] = dict(
                ratio=float(a / b),
                difference_s=float((a - b) / 1e9),
                interval=ci(left / right),
                difference_limits=ci((left - right) / 1e9),
            )
    check = outcomes(rows)
    exact = (
        check["reduced"]["matches_reference"] == 64
        and check["cached"]["files"] == check["cached"]["metadata"] == 64
    )
    speed = all(d["pair"]["difference_limits"][0] > 0 for d in paired.values())
    return dict(
        articles=16,
        images=32,
        requests=64,
        draws=DRAWS,
        seed=SEED,
        seconds={
            k: {t: float(points[i, j] / 1e9) for j, t in enumerate(TIMES)}
            for i, k in enumerate(ROUTES)
        },
        comparisons=paired,
        agreement=check,
        exact=exact,
        faster=speed,
        passed=exact and speed,
    )


@torch.inference_mode()
def main(protocol, proof, control, recount):
    t = perf_counter()
    root = cpu()
    if not __debug__ or RECORD.exists() or LEDGER.exists():
        raise ValueError("Expected a fresh CPU measurement")
    b = materials(protocol, proof, control, recount)
    clock = perf_counter()
    model = prior.app.s.System.load(
        prior.app.s.DEEP, prior.app.s.READER, capture=False, device="cpu"
    )
    prior.optical_scale.install(model)
    restored = perf_counter() - clock
    sample = read(prior.DEMO / "desk-questions.json")[0]
    warm = compare(
        model,
        0,
        (prior.DEMO / "desk/notice/page.png").read_bytes(),
        [q["question"] for q in sample["items"][:2]],
    )
    rows = list(cases(model, b["prior_ledger"]))
    aggregate = statistics(rows)
    assert materials(protocol, proof, control, recount) == b
    stamp = save_rows(LEDGER, rows)
    write(
        RECORD,
        dict(
            bindings=b,
            warmup=warm,
            restore_s=restored,
            ledger=stamp,
            resource=receipt(root, t),
            threads=torch.get_num_threads(),
            machine=read(prior.RECORD)["machine"],
            **aggregate,
        ),
    )
    print("result", sha(RECORD), aggregate["passed"])


if __name__ == "__main__":
    main(*sys.argv[1:])
