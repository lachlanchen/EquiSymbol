"""Freeze answer alternatives from archived interval logits, without opening a target."""

from __future__ import annotations

from dataclasses import asdict
from math import fsum
from collections import Counter
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
import torch

from radial.stream_interval_likelihood import Likelihood, normalize, INTERVAL, BAND, ROUNDING
from radial.stream_selection_base import lexicon, frozen, ROOT as REPO, CARD, PIN
from radial.stream_visual_answer import output
from radial.stream_partner import Partner
from radial.stream_visual_slots import REV
from research import emit_stream_image_pointer as base
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows

OUT = base.OUT / "stopped"
HERE = base.HERE / "stopped"
PRIOR = "12f16492706c1bd4374ae173118a6bd8caa154b4e2f28db0cc4e662b594a8a7e"
DESIGN = "95c36b2d294865c326c038257c261ba370ab6b34c4b39b0df14b0fab4ef53401"
METHODS = ("native", "partner")
BATCH = 24
FILES = ("answers.zip", "alternatives.jsonl.gz")
SOURCES = (
    *base.PIN,
    "radial/stream_interval_likelihood.py",
    "radial/stream_codec.py",
    "radial/stream_pointer_attention.py",
    "radial/stream_language.py",
    "radial/stream_partner.py",
    "radial/stream_visual_slots.py",
    "radial/stream_actions.py",
    "research/emit_stream_stopped_choice.py",
)
lens = base.lens


def paths(arm):
    if arm not in METHODS:
        raise ValueError(arm)
    return OUT / (arm + ".json"), HERE / arm


def bind(arm):
    assert sha(base.CLOSURE) == PRIOR and sha(OUT / "design.md") == DESIGN and sha(REPO / CARD) == PIN
    return dict(
        method=arm,
        prior=PRIOR,
        design=DESIGN,
        native=PIN,
        partner=REV,
        code={p: sha(p) for p in SOURCES},
    )


def initial(answers, method):
    """All real logits, with source lengths checked before slicing."""
    with (base.ROOT / (method + ".logits")).open("rb") as stream:
        for i, r in enumerate(answers):
            q, p = r["words"]
            assert r["index"] == i
            raw = stream.read(len(p) * INTERVAL * 4)
            assert base.cases.h(raw) == r["scores"][method]
            a = np.frombuffer(raw, dtype="<f4")
            prev = r["arms"][method]
            assert int(a.argmax()) == prev["left"] * INTERVAL + prev["cells"] - 1
            yield q, p, a
        assert not stream.read(1)


def language(method, joint, device):
    if method == "native":
        net, info = frozen(device)
        return Likelihood(method, net, joint.alphabet), None, info
    partner = Partner.load(joint.alphabet.spelling.tiles, device=device)
    assert partner.basis == "direct"
    net = partner.net.model.language_model
    score = Likelihood(method, net, partner.channel.alphabet)
    assert score.output.data_ptr() == partner.net.lm_head.weight.data_ptr()
    return (
        score,
        partner,
        dict(
            revision=REV,
            language=sum(p.numel() for p in net.parameters()),
            whole=sum(p.numel() for p in partner.net.parameters()),
        ),
    )


@torch.inference_mode()
def independent(model, partner, plan, batched):
    """One ordinary decoder forward per distinct complete path."""
    records = []
    worst = 0.0
    for w, trace in zip(plan.paths, batched, strict=True):
        if trace is None:
            assert not plan.fits(w)
            records.append(None)
            continue
        all_ids = torch.tensor([plan.ids + w], device=model.device)
        if model.method == "native":
            logits = model.net(all_ids)[0, len(plan.ids) - 1 :]
        else:
            hidden = model.net(input_ids=all_ids, use_cache=False).last_hidden_state[
                0, len(plan.ids) - 1 :
            ]
            logits = partner.net.lm_head(hidden)
        logp = logits.double().log_softmax(-1)
        ids = torch.as_tensor(w, device=model.device)
        values = logp[:-1].gather(1, ids[:, None]).flatten()
        terminal = logp[-1, list(model.stops)].logsumexp(-1).clamp_max(0.0)
        record = tuple(torch.cat((values, terminal.view(1))).tolist())
        if len(record) != len(trace):
            raise ValueError("Unscored terminal action")
        worst = max(worst, max(abs(a - b) for a, b in zip(record, trace, strict=True)))
        records.append(record)
    return tuple(records), worst


@torch.inference_mode()
def emit(method, rows, old, worker, folder):
    start = perf_counter()
    _, joint = lexicon()
    model, partner, description = language(method, joint, worker.device)
    torch.cuda.synchronize()
    ready = perf_counter()
    results = []
    seen = set()
    counts = Counter()
    n = 0
    peak = 0.0
    samples = []
    prediction = 0.0
    control = 0.0
    stream = initial(old, method)
    with ZipFile(folder / FILES[0], "x") as z:
        for y in range(0, len(rows), BATCH):
            group = rows[y : y + BATCH]
            source = [base.cases.case(joint, r) for r in group]
            given = [next(stream) for _ in group]
            t = perf_counter()
            plans = [model.prepare(*r) for r in given]
            paths0, cost = model.evaluate(plans)
            counts.update(cost)
            prediction += perf_counter() - t
            for r, (question, page), (q, p, a), plan, seq in zip(
                group, source, given, plans, paths0, strict=True
            ):
                assert r["index"] == len(results) and len(question) == len(q) and len(page) == len(p)
                estimates = normalize(plan, seq, a)
                meta = dict(
                    index=r["index"],
                    source=r["source"],
                    question=r["question"],
                    scores=old[r["index"]]["scores"][method],
                    plan=asdict(plan),
                    steps=seq,
                    winners=estimates,
                    arms={},
                )
                counts["eligible"] += sum(v is not None for v in seq)
                counts["legal"] += plan.legal
                counts["kept"] += len(plan.candidates)
                counts["strings"] += len(plan.paths)
                counts["outside"] += sum(v is None for v in seq)
                counts["only_one"] += int(len(plan.candidates) == 1)
                if r["index"] % 128 == 0:
                    now = perf_counter()
                    separate, delta = independent(model, partner, plan, seq)
                    alternative = normalize(plan, separate, a)
                    drift = max(
                        (
                            abs(fsum(s0) - fsum(t0))
                            for s0, t0 in zip(separate, seq, strict=True)
                            if s0 is not None
                        ),
                        default=0.0,
                    )
                    samples.append(
                        dict(
                            index=r["index"],
                            paths=len(seq),
                            absolute=delta,
                            total=drift,
                            same={
                                k: alternative[k]["address"] == v["address"]
                                for k, v in estimates.items()
                            },
                        )
                    )
                    meta["single"] = dict(steps=separate, winners=alternative)
                    control += perf_counter() - now
                for label, v in estimates.items():
                    key = method + "-" + label
                    reply = output(joint, page, v["address"], v["sparse"], v["runner"], key)
                    base.persist(key, reply, meta, z, seen, counts)
                    p0 = old[r["index"]]["arms"][method]
                    counts[label + "_changed"] += int(
                        p0["coordinate"] != meta["arms"][key]["coordinate"]
                    )
                    if v["rival_upper"] is not None:
                        counts[label + "_close"] += int(v["score"] - v["rival_upper"] < 1e-4)
                    peak = max(peak, v["sparse"] - v["full_lower"])
                results.append(meta)
                n += 1
            if y % 240 == 0:
                print(
                    method,
                    n,
                    "kept",
                    counts["kept"],
                    "elapsed",
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    assert next(stream, None) is None and n == len(old) == len(rows) == 3078
    save_rows(folder / FILES[1], results)
    return dict(
        statistics=dict(counts),
        numerics=samples,
        distinct=len(seen),
        model=description,
        largest_probability_interval=peak,
        seconds=dict(
            load=ready - start, evaluate=prediction, independent=control, wall=perf_counter() - start
        ),
    )


def verify(pins):
    """Both original editions and both new editions must close before assessment."""
    if not __debug__:
        raise ValueError("Assertions required")
    rows, old = base.verify(PRIOR)
    ready = {}
    for method, pin in zip(METHODS, pins, strict=True):
        report, folder = paths(method)
        assert pin and sha(report) == pin
        data = read(report)
        assert data["bindings"] == bind(method) and set(data["files"]) == set(FILES)
        assert data["batch"] == BATCH and data["rule"] == dict(band=BAND, outward=ROUNDING)
        assert all(sha(folder / f) == d for f, d in data["files"].items())
        assert data["cost"]["swap"] == 0 and data["cost"]["wall_seconds"] < 14400
        answers = list(load_rows(folder / FILES[1], data["files"][FILES[1]]))
        assert len(answers) == 3078
        for r, answer, o in zip(rows, answers, old, strict=True):
            assert all(r[k] == answer[k] for k in ("index", "source", "question"))
            assert set(answer["arms"]) == {method + "-" + k for k in ("first", "stopped")}
            assert answer["scores"] == o["scores"][method]
        ready[method] = answers
    return rows, old, ready


def main(method, seal):
    report, target = paths(method)
    if seal != DESIGN or report.exists() or target.exists() or not __debug__:
        raise ValueError("Expected a new run with the original rule")
    start = perf_counter()
    torch.set_num_threads(1)
    lens.numerical()
    fixed = bind(method)
    rows, old = base.verify(PRIOR)
    HERE.mkdir(parents=True, exist_ok=True)
    print("checked", method, round(perf_counter() - start, 2), flush=True)
    with lens.job(0.80) as worker, TemporaryDirectory(dir=HERE) as path:
        folder = type(target)(path)
        energy = lens.energy(worker.gpus)
        data = emit(method, rows, old, worker, folder)
        end = lens.energy(worker.gpus)
        assert bind(method) == fixed
        assert set(p.name for p in folder.iterdir()) == set(FILES)
        data.update(
            bindings=fixed,
            rule=dict(band=BAND, outward=ROUNDING),
            batch=BATCH,
            files={k: sha(folder / k) for k in FILES},
            energy_before=energy,
            energy_after=end,
            cost=lens.limits(start, worker),
        )
        folder.rename(target)
    write(report, data)
    print("terminal", sha(report), data["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
