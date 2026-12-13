"""Fresh and previously seen control questions. Decode exactly once per resulting entry."""

from __future__ import annotations
import time
import os
import sys
import torch
from radial.stream_phrases import restore
from research import emit_stream_spot as first
from research.stream_phrase_panel import PUB, HOME, CARDS, verify, sha, read, write, h
from research.train_stream_phrase import valid, check
from research.stream_runtime import job
from research.stream_exam_kit import load_rows, save_rows
from research.stream_foreign_features import resources

ARMS = ("spell", "ink", "varied")
FREEZE = PUB / "freeze.json"
CONTROL = "2f6b48b2f88fa50fac9dfddcf33cce763b804cfb0c9ce2e59dda164ed997662d"
FILES = (
    "radial/stream_phrases.py",
    "research/emit_stream_spot.py",
    "radial/stream_indication.py",
    "radial/stream_illustrated_writer.py",
    "research/emit_stream_phrase.py",
    "research/train_stream_phrase.py",
)
EXTRA = ("direct", "drawing", "browser")


def settings(panel, fit):
    r = verify(panel)
    legacy = first.bind(r["old"], CONTROL)
    d = valid(fit)
    check(d["data"], d["replay"])
    return dict(panel=panel, fit=fit, control=legacy, files={k: sha(k) for k in FILES})


def cases(pin):
    manifest = verify(pin)
    out = []
    for m, card in zip(manifest["cases"], read(CARDS), strict=True):
        t = card["tag"]
        v = card["body"]
        assert all(t[k] == m[k] for k in t)
        assert h(v["question"] if m["image"] else v["sentence"]) == m["sha"]
        assert m["image"] == v.get("rgba")
        out.append((t, v))
    return out


def location(i):
    file = HOME / "replies" / f"{i:04d}.jsonl.gz"
    return file, file.with_suffix(".seal")


def restore_row(i, tag, pin, stamp):
    path, rec = location(i)
    if sha(rec) != stamp:
        raise ValueError("Wrong response")
    m = read(rec)
    assert m["batch"] == pin and m["tag"] == tag and m["run"]
    (line,) = load_rows(path, m["rows"])
    assert line["tag"] == tag and tuple(line["results"]) == ARMS
    for k, part in line["results"].items():
        if tag["route"].removeprefix("prior-") not in EXTRA:
            assert not ("reuse" in part or "reply" in part)
            continue
        if "reuse" in part:
            earlier = line["results"][part["reuse"]]
            assert ARMS.index(part["reuse"]) < ARMS.index(k) and "reply" in earlier
            assert (earlier["found"], earlier["entry"]) == (part["found"], part["entry"])
        else:
            assert part["reply"]["answer"] and part["reply"]["visual"]
    return line


def query(a, tag, body, methods):
    # Route determines the requested task only, with no population identifiers.
    task = tag["route"].removeprefix("prior-")
    if task == "browser":
        task = "direct"
    item = first.render(a, dict(view=tag["view"], route=task), body, methods)
    item["tag"] = tag
    return item


def emit(panel, fit):
    if not __debug__ or FREEZE.exists():
        raise ValueError("Unexpected previous study")
    t = time.perf_counter()
    cfg = settings(panel, fit)
    pin = h(str(sorted(cfg.items())))
    requests = cases(panel)
    owner = os.environ["INVOCATION_ID"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with job(0.77) as gpu:
        assert gpu.world == 1
        a, card = first.Model.load(
            first.DEPLOY, device=gpu.device, expected=cfg["control"]["legacy"]["parent"]["card"]
        )
        outputs = []
        try:
            author = first.Illustrator.attach(a, card, first.AUTH)
            original = first.restore(CONTROL, device=gpu.device, mode="ink")
            candidate = restore(fit, device=gpu.device)
            models = dict(
                spell=author, ink=first.Reader(author, original), varied=first.Reader(author, candidate)
            )
            for i, (tag, body) in enumerate(requests):
                path, rec = location(i)
                if not rec.exists():
                    v = query(a, tag, body, models)
                    path.parent.mkdir(exist_ok=True, parents=True)
                    write(rec, dict(batch=pin, tag=tag, rows=save_rows(path, [v]), run=owner))
                stamp = sha(rec)
                restore_row(i, tag, pin, stamp)
                outputs.append(stamp)
                if i in (0, 1) or (i + 1) % 50 == 0:
                    print(i + 1, len(requests), round(time.perf_counter() - t, 2), flush=True)
        finally:
            a.close()
        bill = resources(t)
        assert not bill["swap"] and bill["allocated"] <= 19 * 2**30 and settings(panel, fit) == cfg
        write(FREEZE, dict(settings=cfg, digest=pin, owner=owner, cost=bill, files=outputs))
        print("sealed", sha(FREEZE), bill, flush=True)


if __name__ == "__main__":
    emit(*sys.argv[1:])
