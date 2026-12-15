"""All-view address and pixel agreement, all-window score drift, paired CPU serving."""

from collections import Counter
from base64 import b64encode
from hashlib import sha256
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
from equisymbol.budget import budget
from radial.ilm import budget as local
from radial.stream_folio import Folio
from research import check_stream_landmarks as audit, time_stream_landmarks as timing
from research.ilm_biography_data import read, write, check, sha
from research.emit_stream_inline import cpu, receipt

run = audit.run
PUBLIC = run.PUBLIC / "portable"
RESULT = PUBLIC / "result.json"
CODES = [
    "radial/stream_glance_cpu.cpp",
    "radial/stream_budget_cpu.cpp",
    "radial/stream_thumbnail.cpp",
    "radial/stream_glance_cpu.py",
    "radial/continuous_page.py",
    "radial/stream_scroll.py",
    "radial/ilm/budget.py",
    "radial/ilm/weights.py",
    "radial/ilm/language.py",
    "radial/ilm/workbench.py",
    "research/check_landmark_cpu.py",
    "research/time_stream_landmarks.py",
    "research/time_stream_glance.py",
    "equisymbol/budget.py",
    "tests/test_ilm_budget.py",
]


def benchmark(eye):
    inputs = timing.sample()
    for *_, marks in inputs:
        marks["shift"] = None
    sweeps = []
    for j in range(6):
        rows, _ = timing.old.sweep("native/plain", eye, inputs, "plain", timing.torch.device("cpu"), j)
        sweeps.append(rows)
    check(all(len(batch) == 64 for batch in sweeps), "64 timings")
    check(
        all(
            [(r["answer"], r["begin"], r["count"]) for r in batch]
            == [(r["answer"], r["begin"], r["count"]) for r in sweeps[0]]
            for batch in sweeps
        ),
        "same choice",
    )
    return dict(
        repeated=6,
        outputs=[{k: r[k] for k in ("index", "answer", "begin", "count", "wire")} for r in sweeps[0]],
        ms=[[r["ns"] / 1e6 for r in batch] for batch in sweeps],
        mean_ms=float(np.mean([r["ns"] / 1e6 for batch in sweeps[1:] for r in batch])),
    )


def compare(blob, parts, answer):
    check(len(parts) == len(answer["logits"]), "windows")
    visits = 0
    maximum = 0.0
    for (a, b, scores), item in zip(parts, answer["logits"], strict=True):
        check((item["start"], item["n"]) == (a, b - a), "coordinates")
        blob.seek(item["offset"])
        raw = blob.read(item["bytes"])
        check(sha256(raw).hexdigest() == item["sha"], "stored GPU block")
        ref = np.frombuffer(raw, "<f4").reshape(b - a, 96)
        valid = np.isfinite(ref)
        check(
            scores.shape == ref.shape
            and np.array_equal(np.isfinite(scores), valid)
            and np.isneginf(scores[~valid]).all(),
            "candidate support",
        )
        visits += int(valid.sum())
        maximum = max(maximum, float(np.max(np.abs(scores[valid].astype(float) - ref[valid]))))
    return visits, maximum


def replay(model, replies):
    stats = {}
    times = []
    io = []
    with (run.DEST / "logits.bin").open("rb") as blob, ZipFile(run.DEST / "answers.zip") as ink:
        for (spec, q, p), row in zip(run.data.requests(), replies, strict=True):
            check(row == spec | dict(arms=row["arms"]), "same input")
            key = spec["collection"] + "/" + spec["lang"] + "/" + spec["condition"]
            trial = stats.setdefault(key, Counter())
            erased = spec["condition"] == "erased"
            if not erased:
                question = model.stream(q)
                page = model.page(*(Folio(p.cells[j : j + 960]) for j in range(0, len(p.cells), 960)))
                t = perf_counter()
                result = page.read(question)
                io.append(perf_counter() - t)
            blocks = []
            start = perf_counter()
            selected, _ = model.reader.predict(
                q, p.cells, erased=erased, record=lambda *s: blocks.append(s)
            )
            times.append(perf_counter() - start)
            got = selected["aligned"]
            if not erased:
                check(
                    result.visual == got.visual
                    and result.copy.packet == got.packet
                    and result.stop == "edge"
                    and result.score == got.score,
                    "public interface",
                )
            expected = row["arms"]["budget"]
            count, error = compare(blob, blocks, expected)
            original = ink.read(expected["rgba"])
            drawn = run.views.first.serialize(got.visual)
            site = (got.left, got.right) == (expected["left"], expected["right"])
            same = drawn == original and got.visual.fingerprint == expected["picture"]
            packet = b64encode(got.packet).decode() == expected["packet"] and expected["stop"] == "edge"
            check(got.visual == Folio(p.cells[got.left : got.right]), "source ink")
            trial.update(
                n=1,
                addresses=int(site),
                rgba=int(same),
                stop=int(expected["stop"] == "edge"),
                packets=int(packet),
                exact=int(packet and site and same),
                checked=count,
                windows=len(blocks),
            )
            trial["max_score"] = max(trial["max_score"], error)
            trial["max_winner"] = max(trial["max_winner"], abs(got.score - expected["score"]))
            if len(times) % 1024 == 0:
                print("checked", len(times), flush=True)
    check(len(times) == 6566 and len(io) == 3283, "all questions")

    def cost(values):
        return dict(
            n=len(values),
            seconds=sum(values),
            median_ms=1000 * float(np.median(values)),
            mean_ms=1000 * float(np.mean(values)),
        )

    return dict(
        by_view=stats,
        full=cost(times),
        api=cost(io),
        checked=sum(g["checked"] for g in stats.values()),
        exact=sum(g["exact"] for g in stats.values()),
        max_error=max(g["max_score"] for g in stats.values()),
        max_choice=max(g["max_winner"] for g in stats.values()),
    )


def main(plan, freeze, recount):
    start = perf_counter()
    owner = cpu()
    check(sha(PUBLIC / "design.md") == plan and not RESULT.exists() and __debug__, "plan")
    check(sha(audit.CHECK) == recount and read(audit.CHECK)["freeze"] == freeze, "independent audit")
    release, rows = run.sealed(freeze)
    code = {k: sha(k) for k in CODES}
    t = perf_counter()
    lib = local.library()
    kernel = perf_counter() - t
    t = perf_counter()
    model = budget()
    load = perf_counter() - t
    check(lib is model.reader.eye.library and model.edition == sha(local.FILE), "weight pin")
    totals = replay(model, rows)
    check(5 * totals["checked"] == release["scores"], "all legal intervals")
    matching = benchmark(model.reader.eye)
    check(all(sha(k) == v for k, v in code.items()), "code")
    record = dict(
        plan=plan,
        freeze=freeze,
        audit=recount,
        model=model.edition,
        code=code,
        load=load,
        kernel=kernel,
        compiled=lib.digest,
        bytes=lib.bytes,
        results=totals,
        panel=matching,
        cost=receipt(owner, start),
    )
    write(RESULT, record)
    print(sha(RESULT), totals["checked"], totals["exact"], totals["max_error"], matching["mean_ms"])


if __name__ == "__main__":
    main(*sys.argv[1:])
