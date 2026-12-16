"""One longer trajectory on the same pen, same batch and same source."""

from dataclasses import replace
from time import perf_counter
import sys

import torch
from research.glyph_law import emit as saved, translations
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

ORIGINAL = "f2bc07cb2505b108e18a146445b8f553c42e2e70a67f80793e746ae71c71a85d"
ASSESSMENT = "1b435b493a4219dd6c18bbe149ec660e5f5835e7491d3b786f735ff6cf879b54"
PLAN = "befb290af5389612442b6749367b7ae5560ffc61a2a9076bdbbdba03ba405491"
TASK = "translations"
CAP = 384
ARMS = saved.VISUAL
PUBLIC = saved.src.PUBLIC / "length"
LOCAL = saved.src.LOCAL / "length"
FREEZE = PUBLIC / "freeze.json"


def inputs():
    if not __debug__ or sha(PUBLIC / "protocol.md") != PLAN or sha(translations.RESULT) != ASSESSMENT:
        raise ValueError("Unregistered or missing prior")
    docs, old = saved.check(TASK, ORIGINAL)
    assert translations.grade.source.CAP * 2 == CAP
    return docs[TASK], old


def links():
    return dict(code=sha(__file__), protocol=PLAN, prior=ORIGINAL, old_score=ASSESSMENT, limit=CAP)


def files(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return PUBLIC / (arm + ".json"), LOCAL / (arm + ".jsonl.gz")


def pictures(rows, model):
    gen = saved.external
    opt = saved.old.OPTIONS
    cache = saved.old.CameraCache(
        model.writer.camera, capacity=opt["cache_bytes"], maximum=opt["max_items"]
    )
    for i in range(0, len(rows), opt["lookahead"]):
        group = [gen.page(r) for r in rows[i : i + opt["lookahead"]]]
        longer = [replace(q, limit=CAP) for q in group]
        assert list(saved.old.batch(group)) == list(saved.old.batch(longer))
        replies = saved.old.evaluate(longer, model.writer, cache)
        for question, answer in zip(longer, replies, strict=True):
            pkt = gen.record.write(question.page, answer)
            assert gen.record.read(question.page, pkt) == answer
            yield dict(id=question.uid, reply=pkt)


def verify(arm, pin, requests, prior):
    pub, private = files(arm)
    if not pin or sha(pub) != pin:
        raise ValueError("Expected independent output digest")
    info = read(pub)
    assert info["bindings"] == links() and info["arm"] == arm
    assert info["model"] == prior[arm]["model"] and info["release"] == prior[arm]["release"]
    assert info["parameters"] == prior[arm]["parameters"]
    saved.limits(info["cost"])
    assert info["n"] == len(requests) == 2048
    for r, s in zip(requests, load_rows(private, info["file"]), strict=True):
        assert r["id"] == s["id"]
    return info


def generate(arm):
    begin = perf_counter()
    saved.src.bounds(16, True)
    requests, old = inputs()
    pub, local = files(arm)
    if any(p.exists() for p in (FREEZE, pub, local)):
        raise FileExistsError("One signed run per condition")
    bindings = links()
    pin = old[arm]["release"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with saved.old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        first = saved.old.energy(owner.gpus)
        model, params = saved.restore(arm, pin, owner.device)
        assert model.writer.model.cfg.groups >= CAP
        torch.cuda.synchronize()
        start = perf_counter()
        digest = save_rows(local, pictures(requests, model))
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        last = saved.old.energy(owner.gpus)
        cost = saved.old.resources(begin)
        print("emitted", arm, len(requests), elapsed, flush=True)
        saved.limits(cost)
        assert links() == bindings and saved.validated(arm, pin) == old[arm]["model"]
        write(
            pub,
            dict(
                arm=arm,
                bindings=bindings,
                parameters=params,
                model=old[arm]["model"],
                release=pin,
                n=len(requests),
                file=digest,
                cost=cost,
                seconds=elapsed,
                start=first,
                end=last,
                board_joules=saved.fit.joules(first, last),
            ),
        )
        signature = sha(pub)
        verify(arm, signature, requests, old)
        print("terminal", signature, arm, flush=True)


def check(freeze):
    if not freeze or sha(FREEZE) != freeze:
        raise ValueError("Need external freeze for all four extended writers")
    seal = read(FREEZE)
    requests, old = inputs()
    assert seal["bindings"] == links() and tuple(seal["arms"]) == ARMS
    return requests, old, {a: verify(a, seal["arms"][a], requests, old) for a in ARMS}


def seal(*pins):
    begin = perf_counter()
    cg = saved.src.bounds(8, False)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    requests, old = inputs()
    signals = dict(zip(ARMS, pins, strict=True))
    for arm, pin in signals.items():
        verify(arm, pin, requests, old)
    cost = saved.src.receipt(cg, begin)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(FREEZE, dict(bindings=links(), arms=signals, cost=cost))
    print("terminal", sha(FREEZE), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        generate(*sys.argv[1:])
