"""Repair the eligible-source diagnostic for a three-field citation tuple.

The registered scorer is byte-preserved, including every grading function.
This runner checks the only necessary change against the bound source.
"""

import inspect
import sys
import time

import torch

from research import grade_stream_illustrated as original
from research.grade_stream_illustrated import (
    BASE,
    DEPLOY,
    LEDGER,
    METHODS,
    ORDER,
    RESULT,
    Model,
    capture,
    close,
    control,
    cpu,
    credits,
    decision,
    earned,
    grade as previous_grade,
    h,
    illustrated,
    image,
    intake,
    load_rows,
    location,
    portfolio,
    read,
    receipt,
    same_json,
    save_rows,
    sha,
    sources,
    summarize,
    supplemental,
    targets,
    write,
)


def grade(agent, tag, inp, i, reference):
    page = agent.model.shelf.lookup(reference["raw"]["c"])
    assert (
        h(page.text()) == reference["page"]
        and reference["id"] == tag["id"]
        and reference["family"] == page.group
    )
    wanted = [image(agent.model.shelf, x) for x in reference["items"]]
    if [g.digest for g in wanted] != reference["targets"] or any(
        x not in page.pictures for x in reference["items"]
    ):
        raise ValueError("Changed reference")
    tone = reference["mandarin"]
    assert tone in [s["facts"].get("Mandarin") for s in page.sections if s["source"] == "unihan"]
    q = intake(agent, tag, inp)
    scores = {}
    times = {}
    rotations = {}
    for k in METHODS:
        p, check = location(k, i)
        (item,) = load_rows(p, read(check)["outputs"])
        if tag != item["tag"] or not same_json(item["source"], capture(q)):
            raise ValueError("Camera output or question changed")
        times[k] = item["seconds"]
        original = item["original"]
        if k == BASE:
            key, doc, r, visible = control(agent, q, original)
            scores[k] = supplemental(
                credits(visible, r, page.head, tone, wanted), key, doc, page, r.text
            )
            continue
        key, doc, r = illustrated(agent, k, q, original, False)
        scores[k] = earned(key, doc, r, page, tone, wanted, agent.joint.alphabet.words)
        shift = item["shifted"]
        rotations[k] = len(portfolio(doc)) > 1 if doc else False
        if rotations[k] != (shift is not None):
            raise ValueError("Unpaired layout change")
        if shift is not None:
            assert shift["trace"]["call"] == original["trace"]["call"]
            assert shift["title"] == original["title"]
            key, p, r = illustrated(agent, k, q, shift, True)
            assert p == doc
            scores[k + "_moved"] = earned(key, doc, r, page, tone, wanted, agent.joint.alphabet.words)
        else:
            scores[k + "_moved"] = scores[k]
    return dict(
        **tag,
        group=page.group,
        camera=q.seen.view.text == page.head if q.question else None,
        available=bool(sources(page)),
        has_construction=any(k != "hint" for k, _, _ in sources(page)),
        language=("en", "zh")[tag["ordinal"] % 2],
        scores=scores,
        times=times,
        moved=rotations,
    )


@torch.inference_mode()
def main(pin):
    if (
        not __debug__
        or sha(original.__file__) != "0adcf11463a21bc66ee186fc51019f99a859be5da97f6599678935c1b59a7f20"
    ):
        raise ValueError("Changed scoring source")
    if inspect.getsource(grade) != inspect.getsource(previous_grade).replace(
        "for k, _ in sources(page)", "for k, _, _ in sources(page)"
    ) or inspect.getsource(grade) == inspect.getsource(previous_grade):
        raise ValueError("Only the source eligibility tuple may differ")
    cg = cpu()
    t = time.perf_counter()
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    plan, requests = close(pin)
    refs = targets(plan)
    agent, _ = Model.load(DEPLOY, device="cpu", expected=plan["parent"]["card"])
    rows = []
    try:
        for i, (a, inp) in enumerate(requests):
            rows.append(grade(agent, a, inp, i, refs[a["kind"]][a["ordinal"]]))
            if (i + 1) % 40 == 0:
                print("readback", i + 1, round(time.perf_counter() - t, 2), flush=True)
    finally:
        agent.close()
    summary = {
        k: {v: summarize([r for r in rows if r["kind"] == k and r["view"] == v]) for v in ORDER[k]}
        for k in ORDER
    }
    result = decision(plan["mode"], summary)
    write(
        RESULT,
        dict(
            freeze=pin,
            checks=result,
            by_task=summary,
            ledger=save_rows(LEDGER, rows),
            script=sha(__file__),
            resources=receipt(cg, t),
        ),
    )
    print("assessed", sha(RESULT), result)


if __name__ == "__main__":
    main(sys.argv[1])
