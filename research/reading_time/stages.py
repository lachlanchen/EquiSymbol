"""Where does time go on a complete visual question? Original training inputs only."""

from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path
from statistics import median
from time import perf_counter, perf_counter_ns
import sys

import numpy as np
import torch

from equisymbol.alphabet_lines import measure
from equisymbol.uncertain_page import Observation, Field, image, expected, Reply
from radial.stream_folio import Folio, PIXELS
from equisymbol.lines import MAX_CELLS as MAX_OUTPUT
from equisymbol.visual_runs import MAX_CELLS
from research.open_page import compare
from research.stream_legend import sha, write, read
from research.stream_exam_kit import load_rows, save_rows

ROOT = Path("evidence/stream-v1/reading-time")
OUT = ROOT / "stages.json"
LEDGER = Path(".local/stream-v1/reading-time/timings.gz")
base, reserve = compare.base, compare.reserve


def cases():
    faces = {k: reserve.Print(k) for k in reserve.FONTS}
    for i, (group, j, q, body) in enumerate(islice(compare.earlier.index.original(), 32)):
        pic = faces["en" if not group else "zh"].print(body)[0]
        for view in reserve.VIEWS:
            yield (view, i), reserve.encode(pic, view), q


def detailed(r, raw, t):
    stats = Counter()
    device = r.device
    sync = compare.sync
    sync(device)
    start = then = perf_counter_ns()

    def split(key, cuda=False):
        nonlocal then
        if cuda:
            sync(device)
        now = perf_counter_ns()
        stats[key] += now - then
        then = now

    q = r.model.prepare(t).working.visual
    split("question")
    im = image(raw)
    split("decode")
    assert im.mode == "L"
    page = measure(im)
    split("bands")
    regions = []
    features = []
    for a, grid in page.batches():
        split("resample")
        location, states = r.bands(grid)
        loc = location.cpu().numpy()
        split("detect", True)
        box = page.cuts(a, loc)
        if len(box):
            where = torch.as_tensor(box[:, :2].copy(), device=device, dtype=torch.long)
            features.append(states[where[:, 0], where[:, 1]])
            regions.append(box[:, 2:])
        split("cuts", True)
    part = np.concatenate(regions)
    size = part[:, 3:5].astype("i8") - part[:, 1:3]
    assert len(part) <= MAX_OUTPUT and size.prod(1).sum() <= 2 * PIXELS
    boxes, gap, states = part[:, 1:].copy(), part[:, 0].astype(bool), torch.cat(features).float()
    split("cuts", True)
    assert 1 <= len(q) and len(q) + len(part) <= MAX_CELLS
    labels, query, keep, head = r._question(q)
    split("question_keys", True)
    scores, _, mean = r._moments(states, torch.as_tensor(gap, device=device), query, keep, True)
    selected = scores[1].astype("i4")
    confidence = scores[2].copy()
    confidence[gap] = 1
    f = Field(im, boxes, selected, confidence, r.register)
    split("alphabet", True)
    layout = expected(labels, scores[3:])
    obs = Observation(f, q, head, None, mean, None, layout, r.empty)
    split("runs")
    left, right, probability = r.attention(*obs.positions(), len(q))
    split("language", True)
    evidence = f.stream(left, right)
    chosen = Folio(
        tuple(
            f.register[int(j)] if j >= 0 else g
            for j, g in zip(selected[left:right], evidence.cells, strict=True)
        )
    )
    answer = Reply(evidence, chosen, left, right, probability, f)
    split("extract", True)
    text = answer.spelling()
    _ = text.text, list(text.holes)
    split("spell", True)
    assert sum(stats.values()) == then - start
    return answer, text, stats


def key(ans, s):
    return (
        ans.left,
        ans.right,
        ans.probability,
        sha256(base.serialize(ans.evidence)).hexdigest(),
        sha256(base.serialize(ans.visual)).hexdigest(),
        s.text,
        tuple(s.holes),
    )


def baseline(r, raw, q):
    _, ans, record, elapsed = compare.one(r, raw, q)
    assert not record["error"]
    s = ans.spelling()
    assert (record["spelling"], record["holes"]) == (s.text, list(s.holes))
    return key(ans, s), elapsed["ns"]


def result(rows, view):
    sub = [r for r in rows if r["view"] == view]
    assert len(sub) == 5 * 32
    times = [r["elapsed"] for r in sub]
    full = [sum(r["detail"].values()) for r in sub]
    each = {k: [r["detail"][k] for r in sub] for k in sub[0]["detail"]}

    def stats(v):
        return dict(median=median(v), total=sum(v), mean=sum(v) / len(v))

    assert sum(map(sum, each.values())) == sum(full)
    return dict(
        calls=len(sub),
        whole=stats(times),
        detail=stats(full),
        parts={k: dict(**stats(values), fraction=sum(values) / sum(full)) for k, values in each.items()},
    )


@torch.inference_mode()
def main(emission, gpu, plan):
    start = perf_counter()
    if not __debug__ or sha(ROOT / "profile.md") != plan or sha(compare.GPU) != gpu:
        raise ValueError("Specify signed inputs")
    if LEDGER.exists() or OUT.exists():
        raise FileExistsError(OUT)
    base.train.bounds(20, True)
    base.numerical()
    release, b = compare.authenticate(emission)
    assert b == read(compare.GPU)["bindings"] and read(compare.GPU)["result"]["qualified"]
    b = dict(**b, gpu=gpu, profile=plan, measurement=sha(__file__))
    with base.train.job(0.68) as job:
        assert job.world == 1
        start_board = base.train.energy(job.gpus)
        r, setup = compare.open_reader(release, job.device)
        pages = list(cases())
        assert len(pages) == 64
        witnesses = {}
        for ident, raw, q in pages:
            a, lapsed = baseline(r, raw, q)
            ans, s, _ = detailed(r, raw, q)
            assert a == key(ans, s)
            witnesses[ident] = a
        rows = []
        for step in range(5):
            for (view, i), raw, q in pages[:: (-1 if step % 2 else 1)]:
                if (i + step) % 2:
                    ans, s, stats = detailed(r, raw, q)
                    a, lapsed = baseline(r, raw, q)
                else:
                    a, lapsed = baseline(r, raw, q)
                    ans, s, stats = detailed(r, raw, q)
                assert a == witnesses[view, i] == key(ans, s)
                rows.append(
                    dict(
                        view=view,
                        sample=i,
                        step=step,
                        bytes=len(raw),
                        marks=len(ans.field),
                        question=len(q),
                        source=sha256(raw).hexdigest(),
                        elapsed=lapsed,
                        detail=dict(stats),
                        reply=sha256(repr(a).encode()).hexdigest(),
                    )
                )
        LEDGER.parent.mkdir(exist_ok=True, parents=True)
        stamp = save_rows(LEDGER, rows)
        assert rows == list(load_rows(LEDGER, stamp))
        results = {v: result(rows, v) for v in reserve.VIEWS}
        cost = base.train.guard(start)
        assert cost["wall_seconds"] < 1800
        write(
            OUT,
            dict(
                bindings=b,
                setup=setup,
                ledger=stamp,
                passes=5,
                warm_calls=128,
                observations=len(rows),
                result=results,
                cost=cost,
                board=[start_board, base.train.energy(job.gpus)],
            ),
        )
        print("timing", sha(OUT), len(rows), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
