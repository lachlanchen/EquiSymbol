"""Run the released reader only. Input contains no options, keys or history."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys
import cv2
import torch

from equisymbol import read_transport as active, sightline_model as app
from equisymbol.visual_dialogue import reading, exchange

COPY = "Copy exactly the marks on the supplied page."


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def issue(model, root, name, question, sight, *, page=None, photo=False):
    """Go through the real public option parser. Pass only the source files."""
    folder = root / "output" / name
    cmd = [
        "--text",
        question,
        "--limit",
        str(32 if photo else 96),
        "--out",
        str(folder),
    ]
    if sight:
        cmd.append("--sight")
    if page is not None:
        cmd.extend(["--page", str(page)])
    if photo:
        cmd.extend(["--photo", "--phrase"])
    arm = model.about["arm"]
    if arm == "original":
        args = app.arguments(cmd)
    else:
        tag, args = active.arguments(["--map", arm] + cmd)
        assert tag == arm
    seen = []

    def calls(m, x, y):
        seen.append(tuple(y.shape))

    monitor = model.net.lm_head.register_forward_hook(calls)
    try:
        assert len(model.net.lm_head._forward_pre_hooks) == int(arm != "original")
        start = clock()
        reply = app.invoke(model, args)
        elapsed = clock() - start
    finally:
        monitor.remove()
    assert len(seen) == len(reply.answer.feedback) > 0 and len(set(seen)) == 1
    assert reply.turn.lexical != sight
    info = reply.save(folder)
    meta = folder / "reply.json"
    for file, pin in info["files"].items():
        assert digest(folder / file) == pin
    answer = reading.opaque((folder / "answer.eqg").read_bytes())
    decisions = reading.opaque((folder / "decisions.eqg").read_bytes())
    assert answer == reply.answer.displayed.ink and decisions == reply.answer.raw
    assert exchange.preview(answer) == (folder / "answer.png").read_bytes()
    return dict(
        path=name,
        manifest=digest(meta),
        answer=info["files"]["answer.eqg"],
        steps=len(seen),
        shape=seen[0],
        seconds=elapsed,
        save_check_s=clock() - start - elapsed,
        png=info["files"]["answer.png"],
        raw=info["files"]["decisions.eqg"],
        route=info["path"],
        complete=info["complete"],
        marks=len(answer),
        question=info["files"]["question/glyphs.eqg"],
        page=digest(page) if page else None,
    )


def one(reader, root, questions, plain):
    output = {}
    for item in questions:
        sheet = root / (item["source"] + ".png")
        for code in ("pictured", "typed"):
            key = "chart/%02d/" % item["id"] + code
            output[key] = issue(
                reader,
                root,
                reader.about["arm"] + "/" + key,
                item["question"],
                code == "pictured",
                page=sheet,
                photo=True,
            )
    first = None
    for i, question in enumerate(plain, 1):
        for code in ("pictured", "typed"):
            key = f"ordinary/{i:02}/{code}"
            entry = issue(
                reader,
                root,
                reader.about["arm"] + "/" + key,
                question,
                code == "pictured",
            )
            output[key] = entry
            if first is None and entry["complete"] and entry["marks"]:
                first = key
    if first:
        src = root / "output" / output[first]["path"]
        for file in ("answer.eqg", "answer.png"):
            key = "copy/" + file
            output[key] = issue(
                reader,
                root,
                reader.about["arm"] + "/" + key,
                COPY,
                True,
                page=src / file,
            )
    return dict(about=reader.about, copy_of=first, answers=output)


def main(directory):
    root = Path(directory)
    assert (
        not any(Path(".").rglob("targets.json"))
        and not (root / "options.json").exists()
    )
    obj = json.loads((root / "requests.json").read_bytes())
    q = obj["questions"]
    text = obj["ordinary"]
    assert len(q) == 16 and all(set(i) == {"id", "source", "question"} for i in q)
    assert len(text) == 8
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pins = active.released()
    (root / "output").mkdir()
    t = perf_counter()
    with active.sightline.opened("0") as base:
        restored = clock()
        runs = {}
        for method in ("original", "state", "odds"):
            st = clock()
            ctx = (
                app.armed(base, "original")
                if method == "original"
                else active.adapted(base, method, pins)
            )
            with ctx as model:
                ready = clock()
                result = one(model, root, q, text)
                end = clock()
                result.update(load_s=ready - st, operation_s=end - ready)
            assert (
                not base.net.lm_head._forward_pre_hooks
                and not base.net.lm_head._forward_hooks
            )
            runs[method] = result
            print(method, len(result["answers"]), round(end - ready, 2), flush=True)
        with app.armed(base, "original") as original:
            repeat = issue(original, root, "repeat", text[0], True)
        earlier = runs["original"]["answers"]["ordinary/01/pictured"]
        for field in (
            "manifest",
            "answer",
            "png",
            "raw",
            "question",
            "complete",
            "route",
            "steps",
        ):
            if earlier[field] != repeat[field]:
                raise ArithmeticError("Original reader changed on detaching " + field)
        ledger = dict(
            runs=runs,
            repeat=repeat,
            requests=digest(root / "requests.json"),
            load_s=restored - t,
            service_s=clock() - restored,
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )
    (root / "run.json").write_text(
        json.dumps(ledger, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
