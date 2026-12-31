"""Evaluate both training assignments at one state, retaining only aggregate measurements."""

import math
import sys
from decimal import Decimal, localcontext
from itertools import islice
from statistics import fmean

import torch
from safetensors.torch import load_file

from research.answer_bridge.learning import log_mass, assignment
from . import course, learning, population, study as s
from .train import INITIAL, signature

SPEC = "2bc7aa9778d6fd6c0682237f5b0ad751f4f2032c8ab703586dd6d99f109958da"
SAMPLE = 64


def comparison(up, uq, vp, vq):
    with localcontext() as ctx:
        ctx.prec = 60
        a, b = Decimal(up) - Decimal(vq), Decimal(uq) - Decimal(vp)
        m = (a + b) / 2

        def loss(z):
            return (1 + (-z).exp()).ln()

        x, y, z = loss(a), loss(b), loss(m)
        old = x + y
        remainder = (
            1 + (((-a / 2).exp() - (-b / 2).exp()) / (1 + (-m).exp())) ** 2
        ).ln()
        assert abs(old - 2 * z - remainder) < Decimal("1e-50")
        assert old - 2 * z >= Decimal("-1e-50")
        lower = old < 2 * Decimal(2).ln()
        assert not lower or up > vp or uq > vq
        assert old >= Decimal(2).ln() or (a > 0 and b > 0)
        return dict(
            intact=float(x),
            switched=float(y),
            center=float(z),
            penalty=float(remainder / 2),
            first_margin=int(a > 0),
            second_margin=int(b > 0),
            both=int(min(a, b) > 0),
            below_bit=int(lower),
            per_question=int(up > vp and uq > vq),
            four=int(min(up, uq) > 0 and max(vp, vq) < 0),
        )


def summarize(stats):
    assert len(stats) == SAMPLE
    return {
        k: (fmean if isinstance(x,float) else sum)(r[k] for r in stats)
        for k, x in stats[0].items()
    }


def location(book, batch, labels, member, rows, field):
    # Translate each selected cell back to the exact passage interval.
    expected = []
    for j, item in enumerate(rows):
        starts = []
        windows = []
        q = len(item["question"])
        layout = course.build.net.windows(len(item["passage"]), q)
        for pos, ix in enumerate(member[j].tolist()):
            if ix < 0:
                continue
            w = layout[pos]
            site = book.index[batch.windows[ix]]
            assert site[1] == q and int(site[2]) == w.end - w.origin
            for k in labels[ix].tolist():
                if k < 0:
                    continue
                start, off = divmod(k, course.build.net.INTERVAL)
                start = start - q + w.origin
                end = start + 1 + off
                assert w.first <= start < w.stop and end <= w.end
                starts.append((start, end))
                windows.append((pos, ix, k))
        assert sorted(starts) == sorted(tuple(v) for v in item[field])
        assert len(set(starts)) == len(starts) > 0
        expected.append(windows)
    return expected


def masses(net, book, j, rows):
    batch = book.batch([2 * j, 2 * j + 1])
    args, labels = book.packet(batch)
    positions = args[2].page
    other = book.competitors[batch.windows.astype("i8")]
    r = net(*args).positive
    out = []
    drift = []
    for ids, k in ((labels[0], "sites"), (other, "contrast")):
        places = location(book, batch, ids, positions, rows, k)
        result = log_mass(r, positions, ids)
        for i, entries in enumerate(places):
            scores = [
                float(r.log_view[i, p]) + float(r.log_quote[a, b])
                for p, a, b in entries
            ]
            assert all(math.isfinite(z) for z in scores)
            x = max(scores)
            measured = x + math.log(math.fsum(math.exp(z - x) for z in scores))
            drift.append(abs(measured - float(result[i])))
        out.append(result)
    a, b = (out[0] - out[1]).tolist()
    cost, gain = assignment(r, positions, labels[0], other)
    assert math.isclose(float(gain[0]), a + b, abs_tol=1e-4)
    value = math.log1p(math.exp(-(a + b)))
    return (a, -b), max(drift), abs(float(cost[0]) - value)


@torch.no_grad()
def main(ordinary, crossed):
    t, b = s.begin(
        "assignment",
        *learning.dependencies(),
        s.c.check(s.A / "mechanism.md", SPEC),
        s.A / "kernel.json",
        s.R / "assignment.py",
        "tests/test_crossed_penalty.py",
        "research/formal/CrossedLessons.lean",
        *(s.path(k) for k in s.FITS),
    )
    assert int(s.c.cost(t)["memory.max"]) <= 10 << 30
    torch.set_num_threads(1)
    prior = s.c.read(s.A / "kernel.json")
    assert prior["modules"]["research/formal/CrossedLessons.lean"]["source"] == s.c.sha(
        "research/formal/CrossedLessons.lean"
    )
    assert prior["count"] >= 10
    docs = {
        arm: s.read(arm, k) for arm, k in zip(s.FITS, (ordinary, crossed), strict=True)
    }
    trained = docs["ordinary"]
    assert trained["plan"]["membership"] == docs["crossed"]["plan"]["membership"]
    assert trained["course"] == docs["crossed"]["course"]
    index = s.read("course", trained["course"])
    panel = s.read("population", index["population"])
    cases = list(islice(s.rows(panel, population.TRAIN), SAMPLE))
    parts = (course.TOGETHER, course.CROSSED)
    streams = [learning.Books(index, k, "cpu") for k in parts]
    net = learning.initial("cpu").eval()
    summaries, files, errors = {}, {}, {}
    for arm in s.ARMS:
        if arm == "incoming":
            assert signature(net) == INITIAL
        else:
            key = arm + ".safetensors"
            net.load_state_dict(load_file(str(s.file(docs[arm], key))), strict=True)
            assert signature(net) == docs[arm]["terminal"]
        trials = []
        mass = []
        soft = []
        for i, item in enumerate(cases):
            choices = course.variations(item)
            reads = []
            for k, book in zip(parts, streams, strict=True):
                v, drift, err = masses(net, book, i, choices[k])
                mass.append(drift)
                soft.append(err)
                reads.append(v)
            (up, vq), (uq, vp) = reads
            stats = comparison(up, uq, vp, vq)
            trials.append(dict(row=i, z=[up, uq, vp, vq], stats=stats))
        assert max(mass) < 1e-4 and max(soft) < 1e-4
        summaries[arm] = summarize([v["stats"] for v in trials])
        errors[arm] = dict(site_log_mass=max(mass), loss=max(soft))
        key = arm + "-probe.gz"
        files[key] = s.c.rows(s.W / key, trials)
        assert list(s.rows(dict(files=files), key)) == trials
    s.finish(
        "assignment",
        t,
        b,
        verified=True,
        files=files,
        n=len(cases),
        scores=summaries,
        weights=dict(ordinary=ordinary, crossed=crossed),
        arithmetic=errors,
        course=trained["course"],
        population=index["population"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
