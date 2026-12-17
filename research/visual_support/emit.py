"""Freeze all real page replies before looking up any support label."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from equisymbol.phrase_system import System
from equisymbol.visual_support import SupportedExecution
from research.emit_stream_glance import serialize
from research.glyph_law.inputs import bounds
from research.stream_exam_kit import save_rows
from research.stream_legend import read, sha
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_evidence import emit as legacy, pictures
from . import train, course as c


ORIGINAL = "818587baca00c9bb63f37297f3c8a71f86c327b5b98ebba95d6dc7248654160f"
FROZEN = c.OUT / "freeze.json"
REPLIES = c.HOME / "replies"
FILES = ("marks.zip", "outputs.jsonl.gz", "timings.jsonl.gz")
KEYS = ("confidence", "context", "scalar")
POLICIES = ("always", *KEYS)


def sources():
    # Import input addresses only. Ground truth and old replies have separate ledgers.
    c.pin(legacy.OUT, ORIGINAL)
    return read(legacy.OUT)["bindings"]


def binding(pin):
    train.authenticated(pin)
    previous = sources()
    assert previous["views"] == read(c.project.OUT)["views"]
    return dict(
        previous_edition=ORIGINAL,
        reader=c.BOUND,
        fit=pin,
        inputs=previous,
        code=c.codes(
            c.HERE / "emit.py",
            "research/visual_evidence/emit.py",
            "research/visual_evidence/pictures.py",
            "research/emit_stream_glance.py",
            "research/stream_exam_kit.py",
            "research/visual_reading/requests.py",
            "equisymbol/page_flow.py",
            "equisymbol/visual_moments.py",
            "equisymbol/uncertain_page.py",
        ),
    )


def accept(scores, rules):
    assert set(scores) == set(rules) and all(math.isfinite(v) for v in scores.values())
    return {"always": True, **{k: scores[k] >= rules[k]["threshold"] for k in scores}}


@torch.inference_mode()
def run(model, path, raw, question):
    attached = isinstance(path, SupportedExecution)
    if attached:
        path.clear()
    try:
        obs = model.observe(question, raw)
    except (ValueError, ArithmeticError) as e:
        return None, dict(failure="camera/" + type(e).__name__, detected=None)
    n = len(obs.field)
    if obs.head is None:
        assert n + len(obs.question) > 960
        return None, dict(failure="width", detected=n)
    reply = obs.answer(path)
    scores = {"confidence": reply.probability}
    if attached:
        scores.update(path.values())
    text = reply.spelling()
    return reply, dict(
        failure=None,
        detected=n,
        scores=scores,
        left=reply.left,
        right=reply.right,
        boxes=reply.boxes,
        spelling=text.text,
        holes=list(text.holes),
    )


def compare_repeat(answer, reference, reply, rules):
    """Measure repeatability without substituting a timed response for an original."""
    numeric = answer.get("scores", {})
    defined = reference.get("scores", {})
    drift = {k: abs(v - defined[k]) for k, v in numeric.items() if k in defined}
    if not all(math.isfinite(x) for x in drift.values()):
        raise ArithmeticError("Nonfinite difference in a repeated call")
    visible = {k: v for k, v in answer.items() if k != "scores"}
    if reply is not None:
        visible["original"] = pictures.rawsha(serialize(reply.evidence))
        visible["working"] = pictures.rawsha(serialize(reply.visual))
    same = all(k in reference and reference[k] == v for k, v in visible.items())
    same_policy = (
        same
        and len(drift) == len(numeric)
        and all((v >= rules[k]["threshold"]) == reference["decisions"][k] for k, v in numeric.items())
    )
    return dict(
        identical=same_policy and not any(drift.values()),
        policy=same_policy,
        visible=same,
        drift=drift,
        repeated=visible,
        scores=numeric,
    )


def timed(model, context, chosen, rules):
    """First sixteen cases of each development language and view, including failures."""
    assert len(chosen) == 64
    paths = {
        "plain": model.attention,
        "context": SupportedExecution(model.attention, {"context": context}),
    }
    calls = []
    for j in range(4):
        for i, (raw, q, reference) in enumerate(chosen):
            names = list(paths)
            if (i + j) % 2:
                names.reverse()
            for mode in names:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                reply, answer = run(model, paths[mode], raw, q)
                torch.cuda.synchronize()
                elapsed = perf_counter_ns() - start
                replica = compare_repeat(answer, reference, reply, rules)
                calls.append(
                    dict(arm=mode, ns=elapsed, pass_id=j, i=i, failure=reference["failure"], **replica)
                )
    return calls


def summarize(calls):
    answer = {}
    for arm in ("plain", "context"):
        x = np.asarray([r["ns"] for r in calls if r["arm"] == arm and r["pass_id"] > 0]).reshape(3, 64)
        answer[arm] = dict(
            median_ns=float(np.median(x)),
            p95_ns=float(np.quantile(x, 0.95)),
            median_pass_ns=int(np.median(x.sum(1))),
            calls=int(x.size),
            exactly=sum(b["identical"] for b in calls if b["arm"] == arm),
            same_decision=sum(b["policy"] for b in calls if b["arm"] == arm),
            same_output=sum(b["visible"] for b in calls if b["arm"] == arm),
            max_distance={
                k: max((b["drift"].get(k, 0.0) for b in calls if b["arm"] == arm), default=0.0)
                for k in KEYS
                if any(k in b["drift"] for b in calls if b["arm"] == arm)
            },
            checks=sum(b["arm"] == arm for b in calls),
        )
    return answer


def seal(key):
    start = perf_counter()
    root = bounds(20, True)
    if FROZEN.exists() or REPLIES.exists():
        raise FileExistsError("Preserve the first outputs")
    auth = binding(key)
    fit = read(train.TRAIN)
    rules = fit["cutoffs"]
    counts = Counter()
    with job(0.8) as worker, TemporaryDirectory(dir=c.HOME) as tmp:
        before = energy(worker.gpus)
        folder = Path(tmp) / "records"
        folder.mkdir()
        model = System.load(c.BASE, c.BOUND, device=worker.device, capture=False)
        heads = {k: train.restore(k, fit["systems"][k]["weights"], worker.device) for k in train.ARMS}
        path = SupportedExecution(model.attention, heads)
        assert model.inventory()["total"] == train.COST
        seen = set()
        chosen = []
        with ZipFile(folder / FILES[0], "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:

            def put(image):
                raw = serialize(image)
                mark = pictures.rawsha(raw)
                if mark not in seen:
                    archive.writestr(mark, raw)
                    seen.add(mark)
                return mark

            def entries():
                for pool, lang, view, p, raw, questions in legacy.source_stream(auth["inputs"]):
                    address = pictures.rawsha(raw)
                    for r in questions:
                        q = r["question"]
                        reply, row = run(model, path, raw, q)
                        if reply is not None:
                            row["original"] = put(reply.evidence)
                            row["working"] = put(reply.visual)
                            row["decisions"] = accept(row["scores"], rules)
                        else:
                            counts["failures"] += 1
                        k = f"{pool}/{lang}/{view}"
                        if pool == "dev" and counts[k] < 16:
                            chosen.append((raw, q, row))
                        counts[k] += 1
                        counts["total"] += 1
                        if counts["total"] % 1024 == 0:
                            print(
                                "emitted", counts["total"], round(perf_counter() - start, 2), flush=True
                            )
                        yield dict(
                            kind=pool,
                            view=view,
                            language=lang,
                            family=r["group"],
                            id=r["id"],
                            passage=pictures.rawsha(p.encode()),
                            image=address,
                            question=pictures.rawsha(q.encode()),
                            **row,
                        )

            save_rows(folder / FILES[1], entries())
        assert counts["total"] == 20618 and len(chosen) == 64
        clock = timed(model, heads["context"], chosen, rules)
        save_rows(folder / FILES[2], clock)
        detail = dict(
            bindings=auth,
            counts=dict(counts),
            images=len(seen),
            files={k: sha(folder / k) for k in FILES},
            execution=summarize(clock),
            cost=train.measured(root, start, worker, before),
        )
        folder.rename(REPLIES)
    c.paths.save(FROZEN, detail)
    print("sealed", sha(FROZEN), flush=True)


def validate(key):
    c.pin(FROZEN, key)
    item = read(FROZEN)
    assert item["bindings"] == binding(item["bindings"]["fit"])
    assert item["counts"]["total"] == 20618
    for f in FILES:
        c.pin(REPLIES / f, item["files"][f])
    return item


if __name__ == "__main__":
    seal(*sys.argv[1:])
