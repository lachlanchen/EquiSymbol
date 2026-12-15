"""Read the actual stamps only after all three answer streams are frozen."""

from pathlib import Path
from collections import Counter, defaultdict
from time import perf_counter
import sys

import torch
import numpy as np
from research import (
    emit_ilm_external as gen,
    read_stream_written_answers as reader,
    read_stream_renderings as render,
    score_stream_written_answers as exam,
)
from research.stream_legend import read, write, sha

source = gen.registry
RESULT = source.PUBLIC / "result.json"
LEDGER = source.LOCAL / "grades.jsonl.gz"
SEED = 604230
TRIALS = 10000
COMPARE = ("raw", "assistant", "exchanged")
AVERAGES = {"chrf", "wrong", "delta", "ended_chrf", "ended_wrong"}


def authenticated(pin):
    binding, requests = gen.check(pin)
    invitation = read(source.MANIFEST)
    for k in source.FIELDS:
        assert sha(source.LOCAL / (k + ".json")) == invitation["files"][k]
    refs = read(source.LOCAL / "references.json")
    assert [r["id"] for r in requests] == [r["id"] for r in refs]
    assert (requests, refs) == source.materialize(read(source.LOCAL / "origins.json"))
    assert sha(source.MANIFEST) == binding["selection"]
    return requests, refs


def organize(refs):
    by = {c + "_" + d: [] for c in source.CORPORA for d in source.LANG}
    for row in refs:
        by[row["corpus"] + "_" + row["direction"]].append(row)
    rotate = {}
    for group in by.values():
        if len(group) < 2:
            raise ValueError("No cyclic negative control")
        for own, other in zip(group, group[1:] + group[:1], strict=True):
            assert own["key"] != other["key"] and own["answer"] != other["answer"]
            rotate[own["id"]] = other
    assert len(rotate) == len(refs)
    return by, rotate


def translated(r, y, donor):
    task = dict(id=r["id"], task="translate", language=r["direction"], answers=[r["answer"]])
    res = exam.grades(task, y, donor["answer"])
    ok = int(y["stop"] == "eos" and y["valid"])
    return dict(res, ended_wrong=res["wrong"] * ok, ended=ok)


def marks(item, answer, pen, bank, lex, *, enforce):
    page = gen.page(item).page
    a = gen.record.read(page, answer)
    assert gen.record.write(page, a) == answer
    first = reader.inspect(a, pen, lex.known)
    cells = a.cells.cells
    where = 0
    for v in a.decisions.events:
        if v.verb == gen.record.LIFT:
            run = page.positions[v.begin : v.end + 1]
            assert tuple(run) == tuple(cells[where : where + len(run)])
            where += len(run)
        elif v.verb == gen.record.DRAW:
            assert gen.record.read_bytes(cells[where]) == v.ink
            where += 1
    assert where == first["cells"] == len(cells)
    assert first["actions"] <= source.CAP and (
        first["stop"] != "limit" or first["actions"] == source.CAP
    )
    counts = Counter()
    unambiguous = render.match(first, a, bank, counts, require=enforce)
    counts.update(
        lifted=first["lifted"],
        lifted_unnamed=len(first["positions"]),
        actions=first["actions"],
        cells=len(cells),
        below_display=first["low"],
        requested=int(a.lookup),
        complete_projection=int(not unambiguous["low"] and not first["positions"]),
        unresolved=unambiguous["low"] + len(first["positions"]),
    )

    def reply(v):
        return exam.converted(dict(uid=item["id"], answer=v))

    return reply(first), reply(unambiguous), dict(counts), first["hash"]


def answers(requests, refs, rotate):
    codec = source.old.native_codec()
    lex = gen.tokens.lexicon()
    net = gen.redraw.FeedbackPen()
    bank = defaultdict(list)
    for tile, label in zip(net.ink.numpy(), net.labels, strict=True):
        bank[bytes(tile)].append(label)
    streams = [gen.load_rows(gen.raw(k), read(gen.release(k))["file"]) for k in gen.ARMS]
    for prompt, r, *outputs in zip(requests, refs, *streams, strict=True):
        donor = rotate[prompt["id"]]
        grade = {}
        for arm, row in zip(gen.ARMS, outputs, strict=True):
            assert row["id"] == r["id"]
            a = row["reply"]
            if arm == "assistant":
                gen.text.replay("ordinary", codec, prompt, a, source.CAP)
                y = dict(
                    id=row["id"],
                    text=a["text"].strip() if a["valid_utf8"] else "",
                    stop=a["stop"],
                    valid=a["valid_utf8"],
                    lost=0,
                )
                grade[arm] = dict(
                    answer=y, grades=translated(r, y, donor), events=dict(actions=len(a["ids"]))
                )
            else:
                y, z, counts, ink = marks(prompt, a, net.readout, bank, lex, enforce=arm == "address")
                grade[arm] = dict(answer=y, grades=translated(r, y, donor), events=counts, ink=ink)
                grade[arm + "_exact_inverse"] = dict(answer=z, grades=translated(r, z, donor))
        yield dict(id=r["id"], other=donor["id"], outputs=grade)


def group(rows):
    n = len(rows)
    scores = {}
    events = {}
    for name in rows[0]["outputs"]:
        items = [r["outputs"][name] for r in rows]
        scores[name] = {
            k: float(np.mean([a["grades"][k] for a in items]))
            if k in AVERAGES
            else sum(a["grades"][k] for a in items)
            for k in items[0]["grades"]
        }
        if "events" in items[0]:
            tally = Counter()
            for a in items:
                tally.update(a["events"])
            events[name] = dict(tally)
    rng = np.random.Generator(np.random.PCG64(SEED))
    at = rng.integers(n, size=(TRIALS, n))

    def val(name):
        a, k = ("address", "ended_wrong") if name == "exchanged" else (name, "ended_chrf")
        return np.asarray([r["outputs"][a]["grades"][k] for r in rows], dtype=np.float64)

    x = val("address")
    stats = {}
    for k in COMPARE:
        d = x - val(k)
        lo, hi = np.quantile(d[at].mean(1), [0.025, 0.975])
        stats[k] = dict(
            delta=float(d.mean()),
            lo=float(lo),
            hi=float(hi),
            gains=int((d > 0).sum()),
            losses=int((d < 0).sum()),
        )
    transfer = n >= 64 and stats["raw"]["lo"] > 0 and stats["exchanged"]["lo"] > 0
    replacement = transfer and scores["address"]["ended"] >= 0.9 * n and stats["assistant"]["lo"] > -0.02
    return dict(
        n=n,
        scores=scores,
        events=events,
        address_minus=stats,
        transfer=transfer,
        replacement=replacement,
    )


def main(pin):
    start = perf_counter()
    root = source.cpu()
    if LEDGER.exists() or RESULT.exists():
        raise FileExistsError(RESULT)
    requests, refs = authenticated(pin)
    by, rotate = organize(refs)
    with torch.inference_mode():
        rows = list(answers(requests, refs, rotate))
    index = {r["id"]: r for r in rows}
    assert len(index) == len(requests)
    reported = {k: group([index[r["id"]] for r in v]) for k, v in by.items()}
    decision = {k: all(g[k] for g in reported.values()) for k in ("transfer", "replacement")}
    assert authenticated(pin) == (requests, refs)
    cost = source.receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 3600
    receipt = gen.save_rows(LEDGER, rows)
    code = {
        str(Path(p).resolve().relative_to(Path.cwd())): sha(Path(p))
        for p in (__file__, reader.__file__, render.__file__, *exam.CODE)
    }
    write(
        RESULT,
        dict(
            freeze=pin,
            ledger=receipt,
            seed=SEED,
            draws=TRIALS,
            code=code,
            decision=decision,
            groups=reported,
            cost=source.receipt(root, start),
        ),
    )
    print(sha(RESULT), decision, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
