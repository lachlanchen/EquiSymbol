"""Freeze and compare empirical population summaries after all four photographic readers."""

import os
from pathlib import Path
import sys
import torch

from equisymbol.visual_dialogue import prompt
from research.visual_dialogue import common as c
from research.ink_prediction import study as prior, assess as photo, sources, learner
from . import oracle, ten

A = c.BASE / "fair-ink"
D = Path("research/fair_ink")


def actions(tokenizer, answer):
    if not isinstance(answer, str):
        raise ValueError("Expected a verbatim spelling")
    ids = tuple(tokenizer.encode(answer, add_special_tokens=False))
    if any(not 0 <= j < prompt.PAD for j in ids):
        return None
    if (
        tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        != answer
    ):
        return None
    # Mask out PAD. Map the reference close (151645) to the second stop of the compact law.
    return (*ids, prompt.PAD + 1)


def population(transfer, rows, tokenizer, tables, certificate=None):
    bad = 0
    out = []
    for req, ref in zip(transfer, rows, strict=True):
        if not (
            req["id"] == ref["question_id"]
            and req["image_id"] == ref["image_id"]
            and c.digest(ref["question"]) == req["question"]
            and len(ref["answers"]) == 10
        ):
            raise ValueError("Unexpected benchmark linkage")
        paths = [actions(tokenizer, x) for x in ref["answers"]]
        missing = paths.count(None)
        bad += missing
        if missing:
            continue
        stats = oracle.measure(paths, tables, prompt.PAD + 1)
        if certificate is not None:
            certificate.add(paths, tables)
        out.append(dict(photo=req["rgb"], **stats))
    return out, bad


def main(recount, plan, proof, sources_pin, fitink, fitshuffle, ten_proof, stationary):
    begin = c.start()
    if (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(begin)["memory.max"]) > 8 << 30
    ):
        raise RuntimeError("Expected CPU-only assessment")
    torch.set_num_threads(1)
    dest = A / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    c.check(A / "protocol.md", plan)
    lean = Path("research/formal/CalibratedInk.lean")
    theorem = c.read(A / "proof.json", proof)["modules"][str(lean)]
    c.check(lean, theorem["source"])
    assert theorem["count"] == 25
    votes = Path("research/formal/TenVotes.lean")
    checked = c.read(A / "ten-proof.json", ten_proof)["modules"][str(votes)]
    assert checked["count"] == 12
    c.check(votes, checked["source"])
    bounds = Path("research/formal/StationaryInk.lean")
    bar = c.read(A / "stationary.json", stationary)["modules"][str(bounds)]
    assert bar["count"] == 6
    c.check(bounds, bar["source"])
    receipt = prior.read("recount", recount)
    report = prior.read("result", receipt["result"])
    sealed = prior.read("sealed", report["sealed"])
    if receipt["matched"] != 53084 or sealed["cases"] != 53084:
        raise ValueError("Incomplete human photographic assessment")
    expected = receipt["bindings"]
    files = [
        D / "__init__.py",
        D / "oracle.py",
        D / "ten.py",
        A / "ten-proof.json",
        A / "stationary.json",
        bounds,
        votes,
        A / "ten.md",
        D / "assess.py",
        A / "protocol.md",
        A / "proof.json",
        lean,
        prior.path("recount"),
        prior.path("result"),
        prior.path("sealed"),
        prior.path("sources"),
        prior.R / "sources.py",
        prior.R / "learner.py",
        prior.R / "assess.py",
        c.M / "proper_prediction.py",
        c.M / "ink_prediction.py",
        c.M / "lesson.py",
        Path("tests/test_fair_ink.py"),
        Path("tests/test_fair_ink_oracle.py"),
    ]
    tables = {}
    for name, arm, pin in [
        ("physical", "ink", fitink),
        ("shuffle", "shuffle", fitshuffle),
    ]:
        release = prior.read("fit-" + arm, pin)
        levels = learner.hierarchy(arm, "cpu")
        if (
            learner.describe(levels) != release["groups"]
            or len(levels.order) != prompt.PAD + 2
        ):
            raise ValueError("Different visual alphabet")
        files.append(prior.path("fit-" + arm))
        tables[name] = [g.key.numpy() for g in levels.groups]
    bound = c.pins(files)
    for p, v in bound.items():
        if p in expected and expected[p] != v:
            raise ValueError("Changed input")
    certificate = ten.Check()
    proc, _ = sources.processor()
    with sources.Transfer(sources_pin) as data:
        if len(data.turns) != prior.N:
            raise ValueError("Incomplete assessment")
        records, skipped = population(
            data.turns, photo.references(), proc.tokenizer, tables, certificate
        )
    result = oracle.summarize(records)
    assert certificate.histories == 3 * result["branching"]
    c.verify(bound)
    print(
        c.save(
            dest,
            dict(
                stage="result",
                bindings=bound,
                prior_recount=recount,
                photographic_result=receipt["result"],
                input_cases=prior.N,
                unrepresentable=skipped,
                omitted=prior.N - len(records),
                calculation="Constant conditional law of ten replies on their observed next-action support. No fitted output.",
                power_optimum="The empirical distribution at all three groupings, by the proof. Numerical check at branching histories.",
                weighted_visits="Number of annotations visiting the history. Excess bits per answer sum all histories before averaging over questions.",
                vote_check=certificate.summary(),
                **result,
                cost=c.cost(begin),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
