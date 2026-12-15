"""Write on the selected articles and matched next-family controls. No answers supplied."""

from collections import Counter
from functools import lru_cache
from itertools import islice
import sys
from time import perf_counter

import torch

from research import locate_ilm_library as located, emit_stream_renderings as raw
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

FREEZE = located.BASE / "freeze.json"
OUTPUT = located.LOCAL / "writing.jsonl.gz"
ARMS = ("selected", "exchanged")
CODE = "research/emit_ilm_library.py"


def bind(pin, spec):
    return dict(
        visits=pin,
        code=sha(CODE),
        method="address",
        reference=located.SEARCH,
        model=spec["model"],
        fit=spec["fit"],
        options=raw.OPTIONS,
        study=located.PAPER,
        recovery=spec["interpreter"],
    )


def donor(i, arm):
    if not 0 <= i < 1024 or arm not in ARMS:
        raise ValueError("Invalid article index")
    return i if arm == "selected" else (i + 4) % 1024


def cases(source, registry, saved):
    @lru_cache(maxsize=12)
    def article(j):
        return located.restore(source.joint, saved[j])

    for i, q in enumerate(located.questions(source, registry)):
        user = q.page.cells
        assert user.fingerprint == saved[i]["question"]
        for arm in ARMS:
            j = donor(i, arm)
            page = article(j)
            length = len(user) + 6 + len(page) if page is not None else 0
            status = saved[j]["visit"]["status"]
            item = None
            if page is not None:
                status = "found" if length <= 4096 else "too_long"
                if status == "found":
                    joined = raw.plan.app.illustrated(user, page, source.joint)
                    item = raw.plan.Question(f"{i}/{arm}", 128, joined, length)
            if arm == "selected":
                assert status == saved[i]["visit"]["status"]
            assert (item is not None) == (status == "found")
            yield (
                dict(
                    uid=i,
                    arm=arm,
                    source_id=j,
                    question=saved[i]["question"],
                    status=status,
                    article=None if page is None else page.fingerprint,
                    length=length,
                ),
                item,
            )


def roll(registry, saved, source, writer, cache, counts, started):
    requests = cases(source, registry, saved)
    done = 0
    while group := list(islice(requests, 96)):
        active = [request for _, request in group if request is not None]
        outputs = iter(raw.first.evaluate(active, writer, cache))
        for head, item in group:
            wire = None
            if item is not None:
                answer = next(outputs)
                wire = raw.first.record.write(item.page, answer)
                assert raw.first.record.read(item.page, wire) == answer
            raw.first.tally(counts[head["arm"]], wire)
            done += 1
            yield dict(**head, reply=wire)
        assert next(outputs, None) is None
        print(done, "/2048", round(perf_counter() - started, 3), flush=True)
    assert done == 2048


def ledger(note, saved):
    counts = {k: Counter() for k in ARMS}
    for idx, r in enumerate(load_rows(OUTPUT, note["outputs"])):
        i, h = divmod(idx, 2)
        j = donor(i, ARMS[h])
        assert r["uid"] == i and r["arm"] == ARMS[h] and r["source_id"] == j
        assert r["question"] == saved[i]["question"]
        assert r["article"] == saved[j]["visit"].get("source")
        assert (r["reply"] is not None) == (r["status"] == "found")
        raw.first.tally(counts[r["arm"]], r["reply"])
        yield r
    assert counts == note["events"] and idx == 2047


def authenticated(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Check the original outputs")
    note = read(FREEZE)
    key = note["bind"]["visits"]
    registry, spec, saved = located.verified(key)
    if bind(key, spec) != note["bind"] or sha(OUTPUT) != note["outputs"]:
        raise ValueError("Incomplete visual reply release")
    return registry, spec, saved, note


def opened(registry, saved, note, source):
    for out, (expected, q) in zip(ledger(note, saved), cases(source, registry, saved), strict=True):
        if {k: v for k, v in out.items() if k != "reply"} != expected:
            raise ValueError("Question or evidence changed")
        answer = raw.first.record.read(q.page, out["reply"]) if q is not None else None
        yield out, answer


def main(key):
    t = perf_counter()
    if OUTPUT.exists() or FREEZE.exists():
        raise FileExistsError("Already written")
    registry, spec, saved = located.verified(key, weights=True)
    data = bind(key, spec)
    with raw.job(0.69) as gpu:
        assert gpu.world == 1
        initial = raw.energy(gpu.gpus)
        source = raw.plan.Sources()
        writer = raw.first.pen.Writer.load(spec["fit"], device=gpu.device)
        cache = raw.rendering("address", writer)
        counts = {k: Counter() for k in ARMS}
        torch.cuda.synchronize()
        started = perf_counter()
        print("restored", started - t, flush=True)
        signature = save_rows(OUTPUT, roll(registry, saved, source, writer, cache, counts, started))
        torch.cuda.synchronize()
        cost = raw.resources(started)
        terminal = raw.energy(gpu.gpus)
        note = dict(bind=data, outputs=signature, events=counts)
        assert sum(1 for _ in ledger(note, saved)) == 2048
        assert bind(key, spec) == data
        all_cost = raw.resources(t)
        assert not all_cost["swap"] and all_cost["wall_seconds"] < 5400
        assert all_cost["allocated"] <= 18 * 2**30 and all_cost["cgroup_peak"] <= 14 * 2**30
        write(
            FREEZE,
            dict(
                **note,
                device=gpu.usage(),
                preparation=started - t,
                writing=cost,
                cost=all_cost,
                board=[initial, terminal],
                precision=torch.get_float32_matmul_precision(),
                cache_after=cache.info(),
            ),
        )
        print(sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
