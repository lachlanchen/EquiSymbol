"""Replay the source policy from the original visual registers before grading."""

from collections import Counter
import math
import sys
from time import perf_counter
import torch

from equisymbol.conditional_reader import classes
from equisymbol.context_weights import Condition
from equisymbol.question_evidence import Evidence
from research.question_policy import routes
from research.conditional_reading import seal
from . import fit, study as s
from .study import c

# The prior evaluator expects these three keys for primary, ablation and displacement.
RECORDS = "decisions.jsonl.gz"
MODES = ("balanced", "pooled", "other")
NAMES = dict(zip(MODES, ("persistent", "independent", "displaced"), strict=True))


def follow(rows, freq, targets):
    groups = {}
    for item in rows:
        row = groups.setdefault(routes.endpoint(item), [])
        assert len(row) == item["turn"]
        row.append(item["logits"])
    segment = targets(groups)
    for item in rows:
        if item["index"] in (None, 1):
            clean = other = Evidence.start(freq)
            last = dict.fromkeys(MODES, False)
        if item["missing"]:
            assert item["index"] is None
            yield dict(**item, **dict.fromkeys(MODES))
            continue
        donor = groups[segment[routes.endpoint(item)]]
        clean = clean.see(item["logits"])
        other = other.see(donor[min(item["turn"], len(donor) - 1)])
        assert clean.size == other.size == item["index"]
        assert clean.size != 1 or clean.persistent == clean.independent
        out = dict(item)
        for k, v in zip(
            MODES, (clean.persistent, clean.independent, other.persistent), strict=True
        ):
            chosen = v < 0
            out[k] = dict(motion=chosen, entered=chosen and not last[k])
            last[k] = chosen
        yield dict(**out, odds=[clean.persistent, clean.independent, other.persistent])


def exact_logs(items, weights):
    # Independent reconstruction by summing the four raw logits along the prefix,
    # then weighting sources once. Python doubles avoid product underflow.
    def reduce(xs):
        h = max(xs)
        return h + math.log(sum(math.exp(x - h) for x in xs))

    if not items:
        return 0.0, 0.0
    by_group = [
        math.fsum(a[j + 1] - a[0] for a in items)
        - (len(items) - 1) * math.log(w / sum(weights))
        for j, w in enumerate(weights)
    ]
    return reduce(by_group), math.fsum(reduce([b - x[0] for b in x[1:]]) for x in items)


def verify(rows, freq):
    catalog = {}
    for r in rows:
        catalog.setdefault(routes.endpoint(r), []).append(r["logits"])
    partner = seal.stars(catalog)
    seen = Counter()
    drift = 0.0
    for r in rows:
        if r["index"] in (1, None):
            seq, donor = [], []
            previous = [False] * 3
        if r["missing"]:
            assert all(r[m] is None for m in MODES)
            seen["missing"] += 1
            continue
        d = catalog[partner[routes.endpoint(r)]]
        seq.append(r["logits"])
        donor.append(d[min(len(d) - 1, r["turn"])])
        row = (*exact_logs(seq, freq), exact_logs(donor, freq)[0])
        for j, k in enumerate(MODES):
            motion = row[j] < 0
            assert r[k] == dict(motion=motion, entered=motion and not previous[j])
            drift = max(drift, abs(r["odds"][j] - row[j]))
            previous[j] = motion
            seen[k] += int(motion)
        seen["read"] += 1
        seen["different"] += int(previous[0] != previous[1])
        if r["index"] == 1:
            assert r["balanced"] == r["pooled"]
            seen["intro"] += 1
    assert drift < 1e-9
    return dict(seen), drift


@torch.inference_mode()
def main(pin):
    tick, b = s.begin(
        "decisions",
        s.E / "conditional_reader.py",
        s.old.R / "seal.py",
        s.old.R / "emit.py",
        s.binary.R / "routes.py",
        c.check(s.path("fit"), pin),
        c.check(s.binary.path("routes"), s.prior.ROUTES),
    )
    torch.set_num_threads(1)
    d = s.read("fit", pin)
    frozen = s.binary.read("routes", s.prior.ROUTES)
    assert frozen["fit"] == s.prior.TRAIN
    net = fit.restore(d)
    freq = [d["training"][k] for k in ("independent", "quac", "cjrc")]
    records = []
    seconds = 0.0
    for (r, values), prev in zip(
        routes.clean(), s.binary.rows(frozen, routes.OUTPUT), strict=True
    ):
        assert all(r[k] == prev[k] for k in r)
        if values is None:
            logits = [0.0] * 4
        else:
            t = perf_counter()
            p, q = classes(values, r["marks"])
            logits = net(p, q)
            seconds += perf_counter() - t
            assert torch.equal(logits, Condition.forward(net, q.new_zeros((1, 1)), q))
            logits = logits[0].tolist()
        r.setdefault("register", None)
        records.append(dict(**r, logits=logits))
    rows = list(follow(records, freq, routes.e.cycle))
    counts, drift = verify(rows, freq)
    assert counts["read"] == 10303 and counts["missing"] == 76
    digest = c.rows(s.W / RECORDS, rows)
    assert list(c.consume(s.W / RECORDS, digest)) == rows
    s.finish(
        "decisions",
        tick,
        b,
        fit=pin,
        labels=NAMES,
        counts=counts,
        frequencies=freq,
        records=len(rows),
        max_log_error=drift,
        seconds=seconds,
        verified=True,
        files={RECORDS: digest},
    )


if __name__ == "__main__":
    main(sys.argv[1])
