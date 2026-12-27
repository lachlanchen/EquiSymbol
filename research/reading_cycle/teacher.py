"""One contrast experiment on the training photographs. No test file is opened."""

import sys
from time import perf_counter
from collections import Counter

import torch
from PIL import Image
from equisymbol import sightline
from equisymbol.branches import forms
from equisymbol.visual_dialogue import prompt, ink
from research.reading_field import fetch
from research.twin_print import draw
from . import study as a, inversion
from .study import c, b, s

ASK = "请阅读图片里的短文和问题，从四个选项中选出正确答案。只输出答案对应的一个大写英文字母（A、B、C 或 D）。"
ORDERS = ((0, 1, 2, 3), (3, 0, 1, 2), (3, 2, 1, 0))
LETTERS = "ABCD"
PILOT = 256


def render(fields, order):
    if len(fields) != 6 or tuple(sorted(order)) != ORDERS[0]:
        raise ValueError("Expected four numbered alternatives")
    content = [*fields[:2], *(fields[2 + i] for i in order)]
    page, bands = forms.print_page(content, 0)
    out = Image.new("L", (page.width + 64, page.height), 255)
    out.paste(page, (64, 0))
    for j, (top, _) in enumerate(bands[2:]):
        out.paste(Image.fromarray(forms.stencil(LETTERS[j], 0)), (0, top))
        out.paste(Image.fromarray(forms.stencil(".", 0)), (32, top))
    assert out.width % 32 == out.height % 32 == 0
    return out.convert("RGB")


def encode(proc, fields, order):
    image = render(fields, order)
    features = prompt.Plane.prepare(proc, image, 2816)
    expected = (1, image.height // 16, image.width // 16)
    assert features.grid == expected
    tokens = prompt.script(proc.tokenizer, [None, ASK], [features.length])
    return (
        prompt.Prompt(tokens, (features,)),
        dict(
            image=ink.visual_hash(image),
            size=image.size,
            order=order,
            marks=features.length,
            request=c.digest(c.orjson.dumps(tokens)),
        ),
    )


@torch.inference_mode()
def call(owner, fields, orders, keys):
    start = perf_counter()
    packets, records = zip(*(encode(owner.proc, fields, p) for p in orders))
    args, lengths, _ = prompt.batch(owner.net.model, packets, device=owner.net.device)
    assert len(set(lengths)) == 1 and len({item["image"] for item in records}) == len(
        records
    )
    hidden = owner.net.model(**args, use_cache=False).last_hidden_state[:, -1:, :]
    scores = owner.net.lm_head(hidden)[:, 0, :].float()
    assert bool(torch.isfinite(scores).all())
    all_top = scores.argmax(-1).tolist()
    z = scores[:, keys].cpu()
    probability = (z.logsumexp(-1) - scores.logsumexp(-1).cpu()).exp().tolist()
    return [
        row | dict(scores=z[i].tolist(), top=all_top[i], mass=probability[i])
        for i, row in enumerate(records)
    ], perf_counter() - start


def gather(owner, items, pilot):
    tokens = owner.proc.tokenizer
    keys = [tokens.encode(letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(k) == 1 for k in keys)
    keys = [r[0] for r in keys]
    assert len(set(keys)) == 4 and all(
        tokens.decode([k]) == x for k, x in zip(keys, LETTERS, strict=True)
    )
    rows = []
    start = perf_counter()
    for j, item in enumerate(items):
        sheets, duration = call(owner, item["fields"], ORDERS[:2], keys)
        extra = 0.0
        if pilot:
            back, extra = call(owner, item["fields"], ORDERS[2:], keys)
            sheets += back
        rows.append(
            dict(id=item["id"], sheets=sheets, seconds=duration, additional=extra)
        )
        if j == 0 or (j + 1) % 100 == 0 or j + 1 == len(items):
            print(
                "evidence",
                j + 1,
                "of",
                len(items),
                round(perf_counter() - start, 3),
                "s",
                torch.cuda.max_memory_allocated() >> 20,
                "MiB",
                flush=True,
            )
    return rows, keys


def summary(rows, keys):
    sheets = [p for r in rows for p in r["sheets"]]
    return dict(
        calls=len(sheets),
        pairs_s=sum(r["seconds"] for r in rows),
        reversal_s=sum(r["additional"] for r in rows),
        visual_positions=sum(p["marks"] for p in sheets),
        teacher_letter_top=sum(p["top"] in keys for p in sheets),
        letter_mass=sum(p["mass"] for p in sheets) / len(sheets),
        slots=dict(
            Counter(
                LETTERS[keys.index(p["top"])] if p["top"] in keys else "other"
                for p in sheets
            )
        ),
    )


def main(roster, course, prefix=None):
    pilot = prefix is None
    k = "pilot" if pilot else "teacher"
    t, bound = a.begin(
        k,
        *([] if pilot else [a.path("pilot")]),
        a.R / "teacher.py",
        a.R / "inversion.py",
        a.path("roster"),
        a.path("course"),
        b.S / "forms.py",
        "research/twin_print/draw.py",
        c.check(draw.FONT, draw.DIGEST),
        "research/reading_field/fetch.py",
        fetch.PATH,
        "equisymbol/visual_dialogue/prompt.py",
        "equisymbol/visual_trace.py",
        "equisymbol/visual_dialogue/sightline.py",
        gpu=True,
        vl=True,
    )
    assert c.sha(fetch.PATH) == fetch.PIN
    data = a.read("roster", roster)
    optical = a.read("course", course)
    assert optical["roster"] == roster
    real = list(c.consume(a.W / "train.gz", data["files"]["train.gz"]))
    assert len(real) == data["training"]
    first = []
    target = PILOT
    if not pilot:
        previous = a.read("pilot", prefix)
        assert previous["roster"] == roster and previous["course"] == course
        first = list(c.consume(a.W / "pilot.gz", previous["file"]))
        assert len(first) == PILOT
        target = previous["planned"]
    items = real[len(first) : target]
    meter = s.energy()
    with sightline.opened() as owner:
        meta = owner.about
        rows, keys = gather(owner, items, pilot)
        board = s.measure(meter)
    if not pilot:
        assert keys == previous["keys"] and previous["model"] == meta
    merged = first + rows
    assert len(merged) == target
    assert all(r["id"] == q["id"] for r, q in zip(merged, real[:target], strict=True))
    estimates = inversion.measure(merged, [q["index"] for q in real[:target]], pilot)
    stats = summary(rows, keys)
    if pilot:
        forecast = stats["pairs_s"] * len(real) / PILOT
        plan = len(real) if inversion.eligible(estimates, forecast) else 4096
    else:
        forecast = None
        plan = target
    # Store the prefix once. The provenance of the remaining rows stays explicit.
    pin = c.rows(a.W / (k + ".gz"), rows)
    a.emit(
        k,
        t,
        bound,
        roster=roster,
        course=course,
        prefix=prefix,
        model=meta,
        keys=keys,
        orders=ORDERS,
        task=ASK,
        planned=plan,
        covered=target,
        measurements=estimates,
        projected_s=forecast,
        file=pin,
        first=len(first),
        stats=stats,
        board=board,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
