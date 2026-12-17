"""Decide evidence for transfer, useful sharing and matched cost separately."""

from __future__ import annotations
import os
from pathlib import Path
import sys
import gc
from research.context_words import drawing
from research.stream_legend import write, sha
from research.stream_exam_kit import load_rows, save_rows

from . import (
    common as c,
    release,
    seal,
    score_documents as scans,
    score_paragraphs as prints,
    metrics as m,
)

OUT = c.PUBLIC / "result.json"
PAGES = c.PRIVATE / "documents/grades.gz"
LINES = c.PRIVATE / "paragraphs/grades.gz"
CODE = tuple(
    str(Path(k).resolve().relative_to(Path.cwd()))
    for k in (
        __file__,
        seal.__file__,
        scans.__file__,
        prints.__file__,
        m.__file__,
        scans.earlier.__file__,
        prints.first.__file__,
        prints.replay.__file__,
        prints.replay.original.__file__,
        prints.replay.verify.__file__,
        drawing.__file__,
    )
)


def decide(doc, paragraphs, native, large, retained, parity):
    a = doc["decision"]
    p = paragraphs["decision"]
    size = native * 100 < large
    shared = a["sharing"] and p["sharing"] and size
    quality = a["matched"] and p["matched"] and shared and retained and parity
    fast = doc["cost"]["hundred"] and p["hundred"]
    single = doc["cost"]["individual"] and p["individual"]
    return dict(
        document_masked_gain=a["masked_advantage"],
        practical_sharing=shared,
        drawing_retained=retained,
        unchanged_nominee=parity,
        counts=dict(model=native, comparison=large),
        weight_ratio=large / native,
        below_one_percent=size,
        all_quality_conditions=quality,
        matched_size=quality and size,
        matched_time=quality and fast,
        matched_individual=quality and fast and single,
    )


def main(frozen, specialist, confirmation):
    os.umask(0o077)
    cg, t = c.setup([OUT, PAGES, LINES], cpu=True)
    proof = seal.verified(frozen)
    system = release.verified(proof["model"])
    binding = dict(
        **c.bind(c.RULE, *CODE), freeze=frozen, specialist=specialist, paragraphs=confirmation
    )
    assert sha(scans.earlier.OUT) == specialist and sha(prints.first.OUT) == confirmation
    hand = drawing.closed(proof["bindings"]["drawings"], system["bindings"]["study"])
    retained = all(hand["models"]["aligned"]["reference"][k]["retained"] for k in ("visible", "hidden"))
    # The two question and target joins below remain separate and keep every refusal.
    data, info, control, clock = scans.grade(proof, specialist)
    doc = scans.summarize(data, info, control, clock)
    h = save_rows(PAGES, data)
    assert list(load_rows(PAGES, h)) == data
    num = system["models"]["aligned"]["inventory"]["parameters"]
    assert num == info["models"]["aligned"]["inventory"]["parameters"]
    large = control["parameters"]["learned"]
    print("scan scores", len(data), doc["decision"], flush=True)
    del data, clock, info, control
    gc.collect()
    data, info, control = prints.grade(proof, confirmation)
    assert large == control["parameters"]["learned"] == release.f.LARGE
    assert num == info["models"]["aligned"]["inventory"]["parameters"]
    paragraph = prints.summarize(data, info, control)
    prints_digest = save_rows(LINES, data)
    assert list(load_rows(LINES, prints_digest)) == data
    before = proof["prints"]
    parity = before["prior_matches"] == before["prior_calls"] and all(
        z["prior_checks"] == z["prior_matched"] for z in paragraph["views"].values()
    )
    decision = decide(doc, paragraph, num, large, retained, parity)
    write(
        OUT,
        dict(
            bindings=binding,
            files=dict(documents=h, paragraphs=prints_digest),
            documents=doc,
            paragraphs=paragraph,
            decision=decision,
            complete=True,
            bootstrap=dict(seed=m.SEED, draws=m.DRAWS),
            cost=c.cpu_cost(cg, t),
        ),
    )
    print("terminal one model", decision, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
