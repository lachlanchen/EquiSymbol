"""From anonymous input cells to the protected packet, with two short timing populations."""

from base64 import b64encode
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter, perf_counter_ns
import os
import platform
import sys
import cv2
import numpy as np
import torch
from research import (
    grade_continuous_page as grade,
    time_stream_votes as short,
    time_stream_scroll as long,
)
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

run = grade.run
CASSETTE = run.PRIVATE / "timing.gz"
OUTPUT = run.PUB / "cpu.json"
OLD = "33d6433d857dcf0e3331d1da4511cb12da00256edb44f026ca7c13dcb0b76622"
SCORED = "ed3e4135aca6078dc1974509d4d583977c88c3ef738d016c162f70a08b9edabb"
ARMS = ("pages", "together", "native")


def panels():
    meta, fixed = short.choose(OLD, SCORED)
    _, rows = short.run.recorded(OLD)
    used = {(e["section"], e["index"]) for _, _, e in fixed}
    new = {k: [] for k in ("en", "zh")}
    for (info, q, p), r in zip(short.run.requests(), rows, strict=True):
        assert all(v == r[k] for k, v in info.items())
        k = info["section"]
        if k in new and info["view"] == "intact" and len(new[k]) < 32 and (k, info["index"]) not in used:
            new[k].append((q, p, r))
            used.add((k, info["index"]))
    alternate = [t for pair in zip(*new.values(), strict=True) for t in pair]
    assert len(fixed) == len(alternate) == 64
    return meta, dict(mixed=fixed, xquad=alternate)


def restore(meta):
    code = short.run
    device = torch.device("cpu")
    return dict(
        pages=code.base.whole.load(code.base.PAGES, device=device),
        together=code.old.model.load("together", meta["terminals"]["together"], device=device),
        native=run.live.Reader.load("together"),
    )


def stats(log, arms, count, sweeps):
    totals = {}
    for arm in arms:
        cells = [e for e in log if e["model"] == arm]
        assert len(cells) == (sweeps + 1) * count
        durations = (
            np.array([e["duration"] for e in cells if e["sweep"]], dtype=np.float64).reshape(
                sweeps, count
            )
            / 1e6
        )
        totals[arm] = dict(
            ms=durations.sum(axis=1).tolist(),
            sweep=float(np.median(durations.sum(axis=1))),
            median=float(np.median(durations)),
            p95=float(np.percentile(durations, 95)),
            all_calls=len(cells),
            matched={k: sum(e[k] for e in cells) for k in ("address", "ink", "equal")},
        )
    return totals


def benchmark(models, panel, short_input):
    arms = ARMS if short_input else run.VERSIONS
    schedule = list(permutations(arms)) if short_input else [arms[j:] + arms[:j] for j in range(3)]
    data = []
    for i, order in enumerate([arms, *schedule]):
        for arm in order:
            net = models[arm]
            for j, (q, p, bundle) in enumerate(panel):
                if short_input:
                    if arm == "native":
                        tick = perf_counter_ns()
                        output = net.short(q, p)
                        duration = perf_counter_ns() - tick
                        reply = SimpleNamespace(
                            edges=output.coordinate, left=output.start, visual=output.pictures
                        )
                    else:
                        tick = perf_counter_ns()
                        (reply,) = net.predict([(q, p)])
                        duration = perf_counter_ns() - tick
                    gold = bundle["arms"]["together" if arm == "native" else arm]
                    chk = short.verify(reply, gold, p)
                else:
                    tick = perf_counter_ns()
                    output = net.select(q, p)
                    duration = perf_counter_ns() - tick
                    gold = bundle["methods"][arm]["responses"]["aligned"]
                    wire = b64encode(output.packet).decode()
                    same = gold["left"] == output.left and gold["right"] == output.right
                    ident = gold["picture"] == output.visual.fingerprint
                    chk = dict(
                        left=output.left,
                        right=output.right,
                        picture=output.visual.fingerprint,
                        edges=wire,
                        address=same,
                        ink=ident,
                        equal=same and ident and wire == gold["packet"],
                    )
                data.append(dict(model=arm, duration=duration, index=j, sweep=i, **chk))
    metrics = stats(data, arms, len(panel), len(schedule))
    costs = (
        {k: metrics["pages"]["sweep"] / metrics[k]["sweep"] for k in ("native", "together")}
        if short_input
        else {}
    )
    return data, dict(
        readers=metrics, ratios=costs, count=len(panel), cells=sum(len(q) + len(p) for q, p, _ in panel)
    )


def footprint(nets):
    out = {}
    for arm, net in nets.items():
        if arm == "native":
            w = net.eye.weights
            # The executable image includes a derived position table and
            # SIMD padding. Its only special embedding is the live glyph row.
            original = nets["together"].layer
            state = {k: p.detach().cpu().numpy() for k, p in original.state_dict().items()}
            learned = sum(p.numel() for p in original.parameters())
            assert np.array_equal(w, run.live.local.packed(state))
            omitted, padding, positional = 3 * 32, (80 - 66) * 65, 256 * 32
            assert w.size == learned - omitted + padding + positional
            out[arm] = dict(
                package=run.BOOK.stat().st_size,
                model_bytes=w.nbytes,
                parameters=learned,
                packed_floats=w.size,
                omitted_unused=omitted,
                padding=padding,
                positional=positional,
                matches_repacked=True,
            )
        else:
            weights = list(net.layer.parameters())
            if arm == "pages":
                weights += list(net.eye.parameters())
            out[arm] = dict(
                model_bytes=sum(p.nbytes for p in weights), parameters=sum(p.numel() for p in weights)
            )
        assert out[arm]["parameters"] == (40566178 if arm == "pages" else 381666)
    return out


@torch.inference_mode()
def main(pin, score):
    start = perf_counter()
    if not __debug__ or CASSETTE.exists() or OUTPUT.exists() or not score or sha(grade.RESULT) != score:
        raise ValueError("One scored release required")
    cg = cpu()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    short.run.base.previous.fit.data.lens.numerical()
    doc = read(grade.RESULT)
    assert doc["freeze"] == pin and sha(grade.seal.OUT) == doc["verification"]
    _, info, rows = run.frozen(pin)
    examples = long.sample(load_rows(grade.DETAIL, doc["ledger"]), rows, info)
    meta, samples = panels()
    nets = restore(meta)
    size = footprint(nets)
    versions = {k: run.live.Reader.load(k) if k != "together" else nets["native"] for k in run.VERSIONS}
    ledgers = {}
    outcomes = {}
    ledgers["article"], outcomes["article"] = benchmark(versions, examples, False)
    for k, panel in samples.items():
        ledgers[k], outcomes[k] = benchmark(nets, panel, True)
    hundred = all(outcomes[k]["ratios"]["native"] > 100 for k in samples)
    same = all(r["equal"] for rows in ledgers.values() for r in rows)
    merged = [dict(panel=k, **entry) for k, x in ledgers.items() for entry in x]
    assert list(load_rows(CASSETTE, save_rows(CASSETTE, merged))) == merged
    paths = [
        Path("research") / f
        for f in (
            "time_continuous_page.py",
            "time_stream_votes.py",
            "time_stream_scroll.py",
            "grade_continuous_page.py",
            "emit_stream_votes.py",
        )
    ] + [Path("radial/stream_glance_cpu.py")]
    write(
        OUTPUT,
        dict(
            freeze=pin,
            grade=score,
            ledger=sha(CASSETTE),
            previous=OLD,
            previous_grade=SCORED,
            populations=outcomes,
            above_100=hundred,
            same=same,
            python=platform.python_version(),
            torch=str(torch.__version__),
            cpu=sorted(os.sched_getaffinity(0)),
            code={str(f): sha(f) for f in paths},
            size=size,
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUTPUT), hundred, same, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
