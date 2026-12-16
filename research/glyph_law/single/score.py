"""Join both closed single-mark runs to the original assignment ledger."""

from __future__ import annotations

from base64 import b64decode
from collections import Counter
from contextlib import ExitStack
from itertools import product
from time import perf_counter
import sys

import numpy as np
from radial.stream_folio import Glyph
from research.glyph_law import inputs as src
from research.glyph_law.emit import old
from research.glyph_law.quotation import data as d, compare, ceiling, ceiling_recount
from research.glyph_law.single import emit
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write

RESULT = emit.PUBLIC / "result.json"
LEDGER = emit.HOME / "grades.jsonl.gz"
STRATA = {"separate/en": 64, "separate/zh": 64, "original/en": 52}
SEED = 8126007
DRAWS = 10000
CONDITIONS = ("intact", "blank")
RULES = (*emit.METHODS, "free")
PAIRS = ("single", "blank", "prefix", "individual", "free")


def authenticate(pin):
    joint = d.checked(emit.SEAL, pin)
    binding, records, roster = emit.closed(joint["arms"])
    assert joint["binding"] == binding
    prior = d.checked(compare.RESULT, binding["comparison"])
    cap = d.checked(ceiling.RESULT, binding["ceiling"])
    inspect = d.checked(ceiling_recount.DEST, binding["check"])
    assert cap["comparison"] == binding["comparison"] and inspect["result"] == binding["ceiling"]
    assert cap["code"] == sha(ceiling.__file__) and inspect["code"] == sha(ceiling_recount.__file__)
    assert inspect["rows"] == emit.TOTAL
    return binding, records, roster, prior


def pixel(obj):
    if obj is None:
        return None
    return Glyph(*obj["shape"], b64decode(obj["pixels"], validate=True)).anonymous()


def hits(result, mark):
    return {name: int(pixel(result[name]) == mark) for name in emit.METHODS}


def grade(record, original, mark, prior):
    if record["page"] is None:
        assert not prior
        return dict(hits={k: 0 for k in RULES}, cost=dict(missing=1))
    detail = record["decision"]
    trial = hits(detail, mark)
    trial["free"] = prior
    assert detail["completed"] is None or detail["completed"] == detail["leading"]
    assert not detail["unrestricted"] or detail["completed"] is not None
    assert record["page"] == original
    assert detail["outcomes"] >= record["raw"]["drawings"] > 0
    events = detail["tested_routes"]
    gathered = dict(
        stopped=int(detail["completed"] is not None),
        unrestricted=int(detail["unrestricted"]),
        unrestricted_hit=int(detail["unrestricted"] and trial["completed"]),
        looked=detail["inspected"],
        conditional=events,
        aliases=detail["aliases"],
        cross_kind=detail["cross_kind"],
        cap=int(detail["inspected"] == 64),
        missing=0,
    )
    return dict(hits=trial, cost=gathered)


def cases(binding, records, roster):
    # Reference-bearing inputs may only be opened after authenticate.
    reg, traces, grades = ceiling.check(binding["comparison"])
    assert reg == roster
    source = old.plan.Sources()
    truth = ceiling.targets(source)
    readers = {name: load_rows(emit.files(name)[0], r["ledger"]) for name, r in records.items()}
    with ExitStack() as exits:
        for x in readers.values():
            exits.callback(x.close)
        for q in emit.pages(source, roster):
            data = truth.pop(q.uid)
            mark = data.pop("picture")
            pos = data["pos"]
            identity = None if q.page is None else old.record.original(q.page)
            count = 0 if identity is None else q.page.positions.count(mark)
            if identity is not None:
                assert q.page.positions[pos] == mark
                # An unseen physical mark may not be read through its code.
                assert source.joint.known(mark) is None
            entry = dict(
                id=q.uid,
                group=data["page"],
                track=data["track"],
                blank=data["blank"],
                side=data["side"],
                mode=data["mode"],
                instances=count,
            )
            answer = old.plan.Folio((mark,)).fingerprint
            outcome = {}
            for a, reader in readers.items():
                item = next(reader)
                assert item["id"] == q.uid and item["page"] == identity
                call = traces[a][q.uid]
                old_hit = grades[a][q.uid]
                if call:
                    assert call["page"] == identity
                    assert int(call["stop"] == "eos" and call["answer"] == answer) == old_hit
                else:
                    assert old_hit == 0
                outcome[a] = grade(item, identity, mark, old_hit)
            yield dict(**entry, arms=outcome)
        assert not truth
        for stream in readers.values():
            assert next(stream, None) is None


def windows(rows, arm):
    """One row per source, both presentation orders and both questions per row."""
    groups = {}
    for item in rows:
        key = (item["mode"], item["side"], item["blank"])
        g = groups.setdefault(item["group"], {})
        if key in g:
            raise ValueError("Repeated assignment")
        g[key] = item["arms"][arm]
    order = sorted(groups)
    totals = {}
    vectors = {}
    for blank, state in enumerate(CONDITIONS):
        slots = list(product(("pictures", "exchange"), (0, 1), (blank,)))
        data = [[groups[g][p] for p in slots] for g in order]
        costs = Counter()
        for sub in data:
            for r in sub:
                costs.update(r["cost"])
        cohort = [r for r in rows if r["blank"] == blank]
        costs["target_once"] = sum(r["instances"] == 1 for r in cohort)
        costs["target_repeated"] = sum(r["instances"] > 1 for r in cohort)
        counts = {}
        for rule in RULES:
            x = np.array([[r["hits"][rule] for r in values] for values in data], dtype=np.int8)
            assert x.shape == (len(order), 4) and np.isin(x, [0, 1]).all()
            vectors[rule, state] = x
            counts[rule] = dict(
                pictures=int(x[:, :2].sum()),
                exchange=int(x[:, 2:].sum()),
                hits=int(x.sum()),
                all_four=int(x.all(axis=1).sum()),
            )
        totals[state] = dict(queries=4 * len(order), sums=counts, work=dict(costs))
    return totals, vectors


def interval(pair, draws):
    delta = pair.mean(1)
    limits = np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist()
    return dict(
        mean=float(delta.mean()), ci=limits, gains=int((pair == 1).sum()), losses=int((pair == -1).sum())
    )


def summary(rows, prior=None):
    rand = np.random.Generator(np.random.PCG64(SEED))
    index = {k: [r for r in rows if r["track"] == k] for k in STRATA}
    assert sum(map(len, index.values())) == len(rows) == emit.TOTAL
    samples = {}
    start = 0
    for label, n in STRATA.items():
        assert len(index[label]) == n * 8 and len(set(r["group"] for r in index[label])) == n
        samples[label] = rand.integers(n, size=(DRAWS, n)) + start
        start += n
    samples["all"] = np.concatenate(list(samples.values()), axis=1)
    out = {}
    for a in emit.ARMS:
        result = {}
        blocks = {}
        for label, cohort in index.items():
            stats, v = windows(cohort, a)
            for key, array in v.items():
                blocks.setdefault(key, []).append(array)
            result[label] = stats
            if prior is not None:
                for state in CONDITIONS:
                    previous = prior["statistics"][label]["arms"][a][state]
                    for key in ("pictures", "exchange", "all_four"):
                        assert previous[key] == stats[state]["sums"]["free"][key]
        assert len(set(r["group"] for r in rows)) == start
        result["all"] = windows(rows, a)[0]
        full = {k: np.concatenate(pieces) for k, pieces in blocks.items()}
        for k, sample in samples.items():
            if k != "all":
                offset = sum(n for g, n in list(STRATA.items())[: list(STRATA).index(k)])
                section = slice(offset, offset + STRATA[k])
                sample = sample - offset
            else:
                section = slice(None)
            s = full["completed", "intact"][section]
            pairs = {}
            for variant in PAIRS:
                other = ("completed", "blank") if variant == "blank" else (variant, "intact")
                control = full[other][section]
                both = s.all(1, keepdims=True).astype(np.int8) - control.all(1, keepdims=True).astype(
                    np.int8
                )
                pairs[variant] = dict(
                    all_four=interval(both, sample), question=interval(s - control, sample)
                )
            result[k]["contrasts"] = pairs
        out[a] = result
    shared = out["shared"]
    joint = shared["all"]
    tests = dict(
        single=joint["contrasts"]["single"]["all_four"]["ci"][0] > 0,
        blank=joint["contrasts"]["blank"]["all_four"]["ci"][0] > 0,
        strata=all(shared[k]["contrasts"]["single"]["all_four"]["mean"] >= 0 for k in STRATA),
        resolved=sum(joint[c]["work"].get("stopped", 0) for c in CONDITIONS) * 100 >= 95 * emit.TOTAL,
    )
    return dict(arms=out, gates=tests, passed=all(tests.values()))


def score(pin):
    timer = perf_counter()
    root = src.bounds(8, False)
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    binding, records, roster, prior = authenticate(pin)
    rows = list(cases(binding, records, roster))
    results = summary(rows, prior)
    for a, r in records.items():
        totals = results["arms"][a]["all"]
        for key, name in (("looked", "responses_checked"), ("conditional", "conditional_stops")):
            assert sum(totals[c]["work"][key] for c in CONDITIONS) == r["work"][name]
    digest = save_rows(LEDGER, rows)
    cost = src.receipt(root, timer)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        RESULT,
        dict(
            code=sha(__file__),
            ledger=digest,
            freeze=pin,
            seed=SEED,
            draws=DRAWS,
            strata=STRATA,
            readings=len(rows),
            cost=cost,
            **results,
        ),
    )
    print("terminal", sha(RESULT), results["gates"])


if __name__ == "__main__":
    score(*sys.argv[1:])
