"""Local unadapted generator on image, typed passage and question alone.

The only output decoded from the model is its own continuation. Each call is
independent and uses fresh prefilling. No score or reference file is loaded.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile

import numpy as np
import torch

from research.answer_prediction import train
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from . import prepare as prep

OUT = prep.PUBLIC / "freeze.json"
PATH = prep.PRIVATE / "answers.jsonl.gz"
CLOCK = prep.PRIVATE / "clock.jsonl.gz"
LIMIT = prep.LIMIT
CODE = (
    "research/printed_questions/emit.py",
    "research/glyph_law/inputs.py",
    "research/stream_runtime.py",
    "research/answer_prediction/train.py",
    "research/train_stream_corpus.py",
    "research/stream_foreign_features.py",
)


def bind(pin, earlier):
    if not __debug__ or sha(prep.OUT) != pin or sha(prep.large.OUT) != earlier:
        raise ValueError("Need the selected requests and authenticated native pages")
    ref = read(prep.large.OUT)
    b = ref["bindings"]
    assert b == prep.large.binding(prep.large.COHORT, b["earlier"])
    pictures = prep.large.STORE / "pages.zip"
    assert sha(pictures) == ref["files"]["pages.zip"]
    return dict(requests=pin, earlier=earlier, pictures=sha(pictures), code={k: sha(k) for k in CODE})


def inputs(pin):
    requests = prep.authenticated(pin)
    sources = prep.sources.inputs(prep.large.COHORT)
    by_id = {}
    for doc, meta in zip(prep.iterate(sources), requests, strict=True):
        s, j, v, t = doc
        assert (s["id"], s["key"], j, v, t and v == "image") == (
            meta["id"],
            meta["key"],
            meta["slot"],
            meta["view"],
            meta["clock"],
        )
        assert sha256(s["questions"][j].encode()).hexdigest() == meta["question"]
        by_id[s["id"]] = s
    with ZipFile(prep.large.STORE / "pages.zip") as imgs:
        pages = {
            x["raster"]: imgs.read(x["raster"])
            for x in requests
            if x["slot"] == 0 and x["view"] == "image"
        }
        assert set(pages) == set(imgs.namelist())
        assert all(sha256(png).hexdigest() == k for k, png in pages.items())
    return requests, by_id, pages


def decode(proc, ids, stops):
    if not ids or len(ids) > LIMIT or any(i in stops for i in ids[:-1]):
        raise ValueError("Invalid stopping trace")
    eos = ids[-1] in stops
    assert eos or len(ids) == LIMIT
    # Strip exactly the stop decision. All other output pieces are retained.
    text = proc.tokenizer.decode(
        ids[:-1] if eos else ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return dict(text=text, stop="eos" if eos else "limit", ids=ids)


def restore(proc, device):
    from transformers import Qwen3VLForConditionalGeneration

    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            prep.release.ROOT, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    config = model.generation_config
    stops = list(config.eos_token_id)
    assert stops == [151645, 151643] and proc.tokenizer.eos_token_id in stops
    assert not any(x.requires_grad for x in model.parameters())
    learned = sum(x.numel() for x in model.parameters())
    vision = sum(x.numel() for x in model.model.visual.parameters())
    assert 2_000_000_000 < learned < 2_500_000_000 and 100_000_000 < vision < 1_000_000_000
    stats = dict(
        learned=learned,
        vision=vision,
        remaining=learned - vision,
        learned_bytes=sum(x.numel() * x.element_size() for x in model.parameters()),
        stops=stops,
        sha256=read(prep.OUT)["bindings"]["files"]["model.safetensors"],
    )
    return model, stats


def measure(model, proc, device, stops, meta, doc, blob, check=True):
    torch.cuda.synchronize(device)
    tick = perf_counter_ns()
    rendered, batch = prep.encode(proc, doc, meta["slot"], meta["view"], blob)
    args = {k: v.to(device) for k, v in batch.items()}
    size = args["input_ids"].size(1)
    raw = model.generate(
        **args,
        do_sample=False,
        use_cache=True,
        max_new_tokens=LIMIT,
        num_beams=1,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
    )
    ids = raw[0, size:].tolist()
    result = decode(proc, ids, stops)
    torch.cuda.synchronize(device)
    elapsed = perf_counter_ns() - tick
    assert size == meta["pieces"] and raw.shape == (1, size + len(ids))
    if check:
        assert torch.equal(raw[:, :size], args["input_ids"])
        assert meta["prompt"] == sha256(rendered.encode("utf8")).hexdigest()
        assert {k: prep.digest(v) for k, v in batch.items()} == meta["inputs"]
    return result, elapsed


def latency(timing, rows):
    durations = np.asarray([r["ns"] for r in timing], dtype=np.int64)
    expected = [i for i, x in enumerate(rows) if x["clock"]]
    assert durations.size == 192 and durations.min() > 0 and len(expected) == 64
    for j in range(3):
        part = [item["index"] for item in timing if item["sweep"] == j]
        assert part == expected
    assert [r["sweep"] for r in timing] == [i // 64 for i in range(192)]
    return dict(
        verified=int(sum(r["verified"] for r in timing)),
        calls=len(timing),
        limits=sum(rows[r["index"]]["stop"] == "limit" for r in timing),
        total_seconds=durations.sum().item() / 1e9,
        seconds=(durations.reshape(3, -1).sum(1) / 1e9).tolist(),
        median_ms=float(np.median(durations)) / 1e6,
        p95_ms=float(np.percentile(durations, 95)) / 1e6,
    )


def summary(rows):
    groups = {}
    for key in prep.VIEWS:
        rec = [r for r in rows if r["view"] == key]
        assert len(rec) == 512
        groups[key] = dict(
            requests=len(rec),
            eos=sum(r["stop"] == "eos" for r in rec),
            pieces=sum(len(r["ids"]) for r in rec),
            input_pieces=sum(r["pieces"] for r in rec),
            seconds=sum(r["ns"] for r in rec) / 1e9,
            by_source=dict(Counter(r["key"] for r in rec)),
        )
    return groups


def check(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Need the terminal model receipt")
    proof = read(OUT)
    b = proof["bindings"]
    assert b == bind(b["requests"], b["earlier"])
    answers = list(load_rows(PATH, proof["answers"]))
    timings = list(load_rows(CLOCK, proof["timings"]))
    requests = prep.authenticated(b["requests"])
    assert proof["measures"] == latency(timings, answers)
    assert proof["summary"] == summary(answers)
    proc = prep.processor()
    for r, request in zip(answers, requests, strict=True):
        assert r == request | dict(ns=r["ns"], **decode(proc, r["ids"], proof["parameters"]["stops"]))
        assert r["ns"] > 0
    return proof, answers, timings


@torch.inference_mode()
def main(pin, earlier):
    start = perf_counter()
    train.bounds(20, True)
    if any(p.exists() for p in (PATH, CLOCK, OUT)):
        raise FileExistsError("Keep first outputs")
    initial = bind(pin, earlier)
    requests, docs, images = inputs(pin)
    assert (
        prep.release.verified()["model.safetensors"]["sha256"]
        == read(prep.OUT)["bindings"]["files"]["model.safetensors"]
    )
    with train.job(0.78) as owner:
        assert owner.world == 1
        before = train.energy(owner.gpus)
        device = owner.device
        now = perf_counter()
        proc = prep.processor()
        model, details = restore(proc, device)
        torch.cuda.synchronize(device)
        load_seconds = perf_counter() - now
        print("model ready", details["learned"], load_seconds, flush=True)

        def call(r, check):
            return measure(
                model, proc, device, details["stops"], r, docs[r["id"]], images.get(r["raster"]), check
            )

        rows = []
        for i, meta in enumerate(requests, 1):
            reply, elapsed = call(meta, True)
            rows.append(dict(**meta, **reply, ns=elapsed))
            if i % 96 == 0:
                print("completed", i, round(perf_counter() - start, 2), flush=True)
        assert len(rows) == 1536
        marked = train.energy(owner.gpus)
        clock = []
        for j in range(3):
            for i, r in enumerate(requests):
                if r["clock"]:
                    reply, elapsed = call(r, False)
                    ok = all(rows[i][k] == v for k, v in reply.items())
                    clock.append(
                        dict(sweep=j, index=i, ns=elapsed, verified=ok, difference=None if ok else reply)
                    )
        last = train.energy(owner.gpus)
        assert initial == bind(pin, earlier)
        measures = latency(clock, rows)
        sums = summary(rows)
        h = save_rows(PATH, rows)
        timing = save_rows(CLOCK, clock)
        assert list(load_rows(PATH, h)) == rows and list(load_rows(CLOCK, timing)) == clock
        accounting = train.guard(start)
        assert accounting["wall_seconds"] < 5400
        proof = dict(
            bindings=initial,
            parameters=details,
            load=load_seconds,
            summary=sums,
            measures=measures,
            answers=h,
            timings=timing,
            energy=[before, marked, last],
            cost=accounting,
        )
        write(OUT, proof)
        print("collected", len(rows), measures["verified"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
