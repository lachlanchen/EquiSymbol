"""Process a second question from the common visual prefix in the official generator."""

from __future__ import annotations

import os
import sys
from time import perf_counter, perf_counter_ns

import torch

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.evidence_geometry import generator as g, selection, emit
from . import observe, runtime as m

q = g.q
primary = g.primary
prep = primary.prep
train = g.train
OUT = m.PUBLIC / "generator.json"
SESSIONS = m.PRIVATE / "generator.gz"
TIMES = m.PRIVATE / "generator-clock.gz"


def bind(native, prior, original):
    assert __debug__ and sha(selection.RESULT) == original
    x = read(selection.RESULT)
    assert (x["native"], x["generator"]) == (native, prior)
    assert x["code"] == selection.code() and x["ledger"] == sha(selection.ledger("fresh"))
    assert sha(g.OUT) == prior and sha(emit.paths("fresh")[0]) == native
    b = read(g.OUT)["bindings"]
    assert b["deployment"] == native and b == g.bind(b["plan"], b["earlier"], native)
    return dict(
        native=native,
        prior=prior,
        original=original,
        requests=b["plan"],
        kernel=m.code(*observe.SOURCES, "research/page_inquiries/generator.py"),
    )


def suffix(proc, doc, count):
    render = proc.apply_chat_template(
        prep.turn(doc, 1, "image"), tokenize=False, add_generation_prompt=True
    )
    mark = proc.image_token
    if count <= 0 or render.count(mark) != 1:
        raise ValueError("Expected exactly one image")
    expanded = render.replace(mark, mark * count)
    return render, proc.tokenizer([expanded], return_tensors="pt")


def boundary(proc, batch):
    ids = batch["input_ids"][0]
    loc = (ids == proc.vision_end_token_id).nonzero().flatten().tolist()
    assert len(loc) == 1
    edge = loc[0] + 1
    count = int((ids == proc.image_token_id).sum())
    assert count > 0 and count < edge < ids.numel()
    assert (ids[edge - 1 - count : edge - 1] == proc.image_token_id).all()
    return edge, count


def memory(cache):
    storage = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    logical = sum(t.numel() * t.element_size() for t in storage)
    assert len(storage) > 0 and all(t.shape[-2] == cache.get_seq_length() for t in storage)
    return dict(length=int(cache.get_seq_length()), logical=logical, capacity=m.units(storage))


def generation(model, proc, device, batch, stops, past=None):
    args = {k: v.to(device) for k, v in batch.items()}
    if past is not None:
        args["past_key_values"] = past
    size = args["input_ids"].size(1)
    raw = model.generate(
        **args,
        do_sample=False,
        use_cache=True,
        max_new_tokens=primary.LIMIT,
        num_beams=1,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        return_dict_in_generate=True,
    )
    ids = raw.sequences[0, size:].tolist()
    answer = primary.decode(proc, ids, stops)
    return answer, raw.past_key_values, raw.sequences[:, :size]


def verify(doc, proc, blob, meta, cpu, second):
    # Verify each original CPU tensor. Only the visual prefix is shared.
    for j, (text, batch) in enumerate(cpu):
        row = meta[j]
        assert row["slot"] == j and row["id"] == doc["id"] and row["raster"] == m.digest(blob)
        assert row["pieces"] == batch["input_ids"].shape[1] and row["prompt"] == m.digest(text.encode())
        assert row["inputs"] == {k: prep.digest(v) for k, v in batch.items()}
        assert torch.equal(second[j].cpu(), batch["input_ids"])
    assert meta[0]["visual"] == meta[1]["visual"]
    for k in ("pixel_values", "image_grid_thw"):
        assert torch.equal(cpu[0][1][k], cpu[1][1][k])


def request(model, proc, device, stops, doc, blob, meta, trace):
    torch.cuda.synchronize(device)
    start = perf_counter_ns()
    text, batch = prep.encode(proc, doc, 0, "image", blob)
    a, cache, first = generation(model, proc, device, batch, stops)
    torch.cuda.synchronize(device)
    middle = perf_counter_ns()
    edge, count = boundary(proc, batch)
    assert cache.get_seq_length() >= edge
    cache.crop(edge)
    assert cache.get_seq_length() == edge
    # Prefix measurements are charged to Q2. The official cache can retain
    # a larger allocation than its visible sequence after a crop.
    footprint = memory(cache)
    prompt, follow = suffix(proc, doc, count)
    assert torch.equal(batch.input_ids[:, :edge], follow.input_ids[:, :edge])
    b, _, second = generation(model, proc, device, follow, stops, cache)
    torch.cuda.synchronize(device)
    end = perf_counter_ns()
    if trace:
        original, fresh = prep.encode(proc, doc, 1, "image", blob)
        assert original == prompt
        assert all(torch.equal(fresh[k], v) for k, v in follow.items())
        verify(doc, proc, blob, meta, [(text, batch), (original, fresh)], [first, second])
    return [a, b], dict(first=middle - start, second=end - middle, total=end - start), footprint


def old_rows(rows):
    result = {(r["id"], r["format"], r["slot"]): r for r in rows if r["view"] == "image"}
    assert len(rows) * 2 == len(result) * 3
    return result


def match(previous, replies):
    return [
        all(x[k] == y[k] for k in ("ids", "text", "stop"))
        for x, y in zip(previous, replies, strict=True)
    ]


def checked(pin):
    assert __debug__ and sha(OUT) == pin
    x = read(OUT)
    b = x["bindings"]
    assert b == bind(b["native"], b["prior"], b["original"])
    assert sha(SESSIONS) == x["sessions"] and sha(TIMES) == x["samples"]
    assert x["parameters"] == read(g.OUT)["parameters"]
    return x


@torch.inference_mode()
def main(native, prior, original):
    if not __debug__ or any(f.exists() for f in (SESSIONS, TIMES, OUT)):
        raise FileExistsError("Keep original sessions")
    start = perf_counter()
    train.bounds(20, True)
    b = bind(native, prior, original)
    header, predictions, _ = g.check(prior)
    previous = old_rows(predictions)
    _, docs = q.inputs(b["requests"])
    photos = q.page_bytes(docs)
    metas = list(observe.groups(docs, "qwen"))
    assert len(metas) == 714 and len(previous) == 2 * len(metas)
    assert prep.release.verified()["model.safetensors"]["sha256"] == header["parameters"]["sha256"]
    with train.job(0.77) as owner:
        assert owner.world == 1
        device = owner.device
        before = train.energy(owner.gpus)
        tick = perf_counter()
        proc = prep.processor()
        model, p = primary.restore(proc, device)
        torch.cuda.synchronize(device)
        load = perf_counter() - tick
        print("ready", load, p["learned"], flush=True)
        assert p == header["parameters"]

        def call(x, trace):
            doc = q.prompt(docs[x["ordinal"]])
            old = [previous[x["id"], x["format"], j] for j in (0, 1)]
            assert [r["question"] for r in old] == x["questions"]
            reply, ns, space = request(
                model, proc, device, p["stops"], doc, photos[x["raster"]], old, trace
            )
            return x | dict(replies=reply, ns=ns, memory=space, identical=match(old, reply))

        rows = []
        for i, x in enumerate(metas):
            rows.append(call(x, True))
            if i % 64 == 63:
                print("sessions", i + 1, round(perf_counter() - start, 3), flush=True)
        middle = train.energy(owner.gpus)
        timings = []
        for step, i in q.sweeps(rows):
            out = call(metas[i], False)
            same = out["replies"] == rows[i]["replies"]
            timings.append(
                dict(sweep=step, index=i, verified=same, ns=out["ns"], change=None if same else out)
            )
        after = train.energy(owner.gpus)
        assert len(timings) * 2 == q.expected(docs)
        assert b == bind(native, prior, original)
        a = save_rows(SESSIONS, rows)
        h = save_rows(TIMES, timings)
        assert rows == list(load_rows(SESSIONS, a)) and timings == list(load_rows(TIMES, h))
        old = [sum(r["identical"][k] for r in rows) for k in (0, 1)]
        costs = train.guard(start)
        assert costs["wall_seconds"] < 7200 and costs["allocated"] < 19 * 2**30
        write(
            OUT,
            dict(
                bindings=b,
                sessions=a,
                samples=h,
                parameters=p,
                load=load,
                energy=[before, middle, after],
                cost=costs,
                count=len(rows),
                timed=len(timings),
                repeat=sum(r["verified"] for r in timings),
                independent_agreement=old,
                memory={k: m.summary([r["memory"][k] for r in rows]) for k in rows[0]["memory"]},
            ),
        )
        print("terminal", len(rows), old, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
