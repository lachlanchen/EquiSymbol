"""Freeze the real inputs to the three generator conditions without loading a network."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import os
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image
import torch

from radial import stream_visual_slots as release
from research.answer_transfer import emit as large, sources
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/printed-questions")
PRIVATE = Path(".local/stream-v1/printed-questions")
OUT = PUBLIC / "requests.json"
REQUESTS = PRIVATE / "requests.jsonl.gz"
RULE = "c39f89384e3ef97581a09f2680e32d93c662e9af4012dc5fd64659ec01099502"
LIMIT = 96
VIEWS = ("image", "text", "question")
INSTRUCTION = {
    "en": "Copy the shortest continuous passage fragment that exactly answers the question. Give only that fragment in the original language. Question — ",
    "zh": "从原文中摘录能准确回答问题的最短连续片段。只输出原文中的这个片段。问题——",
}
CODE = (
    "research/printed_questions/prepare.py",
    "radial/stream_visual_slots.py",
    "research/answer_transfer/sources.py",
    "research/answer_transfer/printer.py",
    "research/answer_transfer/emit.py",
    "research/stream_exam_kit.py",
)
MAX_TIMED = 8


def binding(rule):
    if not __debug__ or rule != RULE or sha(PUBLIC / "protocol.md") != RULE:
        raise ValueError("Need the recorded benchmark")
    assets = read(release.ASSETS)["base"]
    assert sha(release.ASSETS) == release.PIN and assets["revision"] == release.REV
    files = {f["file"]: f["sha256"] for f in assets["files"]}
    for name, h in files.items():
        if name != "model.safetensors":
            assert sha(release.ROOT / name) == h
    assert sha(sources.OUT) == large.COHORT
    return dict(
        protocol=rule,
        cohort=large.COHORT,
        revision=release.REV,
        assets=release.PIN,
        files=files,
        code={p: sha(p) for p in CODE},
        views=list(VIEWS),
        transforms={
            p: version(p) for p in ("tokenizers", "transformers", "pillow", "torchvision", "torch")
        },
        instructions=INSTRUCTION,
        maximum=LIMIT,
    )


def processor():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(release.ROOT, local_files_only=True)


def turn(doc, slot, view):
    if view not in VIEWS or slot not in (0, 1):
        raise ValueError((view, slot))
    text = INSTRUCTION[doc["key"][:2]] + doc["questions"][slot]
    if view == "text":
        text += "\n\n" + doc["passage"]
    parts = [dict(type="image")] if view == "image" else []
    parts.append(dict(type="text", text=text))
    return [dict(role="user", content=parts)]


def encode(proc, doc, slot, view, png):
    messages = turn(doc, slot, view)
    render = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = None
    if view == "image":
        with Image.open(BytesIO(png)) as im:
            images = [im.convert("RGB")]
    inputs = proc(text=[render], images=images, return_tensors="pt")
    return render, inputs


def digest(tensor):
    raw = tensor.detach().cpu().contiguous()
    return dict(
        type=str(raw.dtype),
        shape=list(raw.shape),
        sha256=sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest(),
    )


def measure(proc, doc, slot, view, png, timed):
    rendered, x = encode(proc, doc, slot, view, png)
    assert x.input_ids.size(0) == 1 and x.input_ids.shape[-1] == x.attention_mask.sum()
    assert ("pixel_values" in x) == ("image_grid_thw" in x) == (view == "image")
    grid = x.image_grid_thw[0].tolist() if view == "image" else None
    nimage = int((x.input_ids == proc.image_token_id).sum())
    assert nimage == (grid[0] * grid[1] * grid[2] // 4 if grid else 0)
    assert x.input_ids.size(1) < 16384
    return dict(
        id=doc["id"],
        key=doc["key"],
        slot=slot,
        view=view,
        clock=timed and view == "image",
        question=sha256(doc["questions"][slot].encode("utf8")).hexdigest(),
        prompt=sha256(rendered.encode("utf8")).hexdigest(),
        raster=sha256(png).hexdigest() if view == "image" else None,
        inputs={k: digest(v) for k, v in x.items()},
        pieces=x.input_ids.size(1),
        grid=grid,
        visual=nimage,
    )


def iterate(documents):
    counts = Counter()
    for d in documents:
        timed = counts[d["key"]] < MAX_TIMED
        counts[d["key"]] += 1
        for slot in range(2):
            for view in VIEWS:
                yield d, slot, view, timed
    assert counts == {k: 64 for k in sources.COLLECTIONS}


def authenticated(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Need a pinned input manifest")
    doc = read(OUT)
    assert doc["bindings"] == binding(RULE)
    requests = list(load_rows(REQUESTS, doc["requests"]))
    assert len(requests) == 1536 and sum(x["clock"] for x in requests) == 64
    return requests


def main(rule):
    start = perf_counter()
    c = cpu()
    if OUT.exists() or REQUESTS.exists():
        raise FileExistsError(OUT)
    b = binding(rule)
    proc = processor()
    press = large.Press()
    docs = sources.inputs(large.COHORT)
    blobs = {d["id"]: large.png(press.item(d)[2]) for d in docs}
    assert len(blobs) == len(docs) == 256
    records = [measure(proc, d, i, view, blobs[d["id"]], timed) for d, i, view, timed in iterate(docs)]
    assert len(records) == 1536 and sum(r["clock"] for r in records) == 64
    summary = {}
    for k in VIEWS:
        selected = [r for r in records if r["view"] == k]
        assert len(selected) == 512
        summary[k] = dict(
            n=len(selected),
            pieces=sum(r["pieces"] for r in selected),
            max_pieces=max(r["pieces"] for r in selected),
            visual=sum(r["visual"] for r in selected),
        )
    h = save_rows(REQUESTS, records)
    assert records == list(load_rows(REQUESTS, h)) and b == binding(rule)
    write(OUT, dict(bindings=b, requests=h, counts=summary, time_subset=64, cost=receipt(c, start)))
    print("prepared", summary, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
