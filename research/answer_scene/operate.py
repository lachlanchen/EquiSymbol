"""Exercise the installed module in a clean directory with no scoring keys."""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import sys
import json
from time import perf_counter

import cv2
import torch
from equisymbol import read_with_evidence as app
from equisymbol.visual_dialogue import reading, exchange
from PIL import Image
from radial.ilm.tokens import vocabulary

PLAIN = "How many minutes are in two hours?"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def issue(output, key, call):
    dest = output / key
    t = clock()
    response = call()
    elapsed = clock() - t
    info = response.save(dest)
    meta = dest / "reply.json"
    data = json.loads(meta.read_bytes())
    assert set(info["files"]) == set(data["files"])
    for k, v in data["files"].items():
        assert digest(dest / k) == v
    ink_out = reading.opaque((dest / "answer.eqg").read_bytes())
    if data.get("task") == "selection":
        assert ink_out == response.answer.glyphs
        assert (
            reading.opaque((dest / "command.eqg").read_bytes())
            == response.result.command.glyphs
        )
    else:
        assert ink_out == response.answer.displayed.ink
        assert (
            reading.opaque((dest / "decisions.eqg").read_bytes()) == response.answer.raw
        )
        assert (dest / "answer.png").read_bytes() == exchange.preview(ink_out)
    if data.get("mode") == "evidence":
        raw = reading.opaque((dest / "evidence.eqg").read_bytes())
        assert len(raw) == 1 and raw.cells[0].digest == data["trace"]["glyph"]
        assert (
            raw.cells[0].rgba
            == Image.open(dest / "page.png")
            .crop(data["trace"]["box"])
            .convert("RGBA")
            .tobytes()
        )
        assert (
            raw.cells[0].rgba
            == Image.open(dest / "evidence.png").convert("RGBA").tobytes()
        )
    serial_s = clock() - t - elapsed
    print("issued", key, round(elapsed, 3), round(serial_s, 3), flush=True)
    return dict(
        path=key,
        manifest=digest(meta),
        answer=data["files"]["answer.eqg"],
        seconds=elapsed,
        save_check_s=serial_s,
    )


def run(root, model):
    tasks = json.loads((root / "requests.json").read_bytes())
    out = root / "output"
    out.mkdir()
    jobs = {}

    def ask(key, flag, value, page):
        args = app.arguments(
            [
                flag,
                str(value),
                "--page",
                str(page),
                "--evidence",
                "--out",
                str(out / key),
            ]
        )
        jobs[key] = issue(out, key, lambda: app.invoke(model, args))

    for case in tasks:
        assert set(case) == {"ask", "key", "image"}
        ask(case["key"], "--text", case["ask"], root / (case["image"] + ".jpg"))
    first = out / "mercer"
    row = next(case for case in tasks if case["key"] == "mercer")
    native = out / "native.json"
    native.write_text(
        json.dumps(dict(vocabulary="native", ids=vocabulary().encode(row["ask"])))
    )
    for key, flag, value in [
        ("pixels", "--image", first / "request.png"),
        ("stream", "--glyphs", first / "question/glyphs.eqg"),
        ("tokens", "--tokens", native),
    ]:
        ask(key, flag, value, root / (row["image"] + ".jpg"))
    ask("again", "--text", "What word is shown?", first / "answer.eqg")
    jobs["ordinary"] = issue(
        out, "ordinary", lambda: model.ask(PLAIN, sight=True, limit=64)
    )
    return dict(jobs=jobs, rows=len(tasks))


def main(directory, stage):
    root = Path(directory)
    assert not list(Path("evidence").rglob("targets.json"))
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    t = perf_counter()
    with app.opened() as model:
        start = clock()
        if stage == "browser":
            from navigate import visit

            result = visit(root, model)
        elif stage == "replay":
            result = run(root, model)
        else:
            raise ValueError(stage)
        assert not any(
            d.in_use for d in model._desk.photo.panel.deltas.values() if d is not None
        )
        end = clock()
        result.update(
            restore_s=start - t,
            installed_s=end - start,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            about=model.about,
        )
    (root / "run.json").write_text(
        json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
