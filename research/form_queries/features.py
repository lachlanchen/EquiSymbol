"""Freeze visual-only training proposals before the link network is initialized."""

from contextlib import ExitStack
from time import perf_counter
import sys
import numpy as np
from safetensors.torch import save_file
import torch
from equisymbol import form_reader as reader
from research.glyph_law.inputs import bounds
from research.question_change import paths as check
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured

from . import train as t, course as c, links


@torch.inference_mode()
def main(pin, eye, word):
    start = perf_counter()
    root = bounds(20, True)
    lock = t.binding(pin)
    if t.MAPS.exists() or t.log("proposals").exists():
        raise FileExistsError("Keep original detections")
    rows = c.d.open_rows(c.MATERIAL, c.d.TRAIN)
    prototypes = np.load(c.STRIPS, allow_pickle=False, mmap_mode="r")
    with job(0.67) as run, ExitStack() as stack:
        initial = energy(run.gpus)
        detector = t.restore("detector", eye, lock, run.device)
        words = t.restore("words", word, lock, run.device)
        store = {}
        view = []
        for i, r in enumerate(rows):
            page = c.read_page(r, store, stack)
            prop, z, _ = reader.proposals(detector, words, page, run.device)
            view.append([tens.cpu() for tens in (prop.boxes, prop.score, prop.roles, z)])
            if i % 100 == 99:
                print(i + 1, round(perf_counter() - start, 1), flush=True)
        ready = []
        for i in range(0, len(prototypes), 128):
            data = prototypes[i : i + 128, 1:].copy().reshape(-1, c.q.HEIGHT, c.q.WIDTH)
            ready.append(words(reader.tensor(data, run.device)).cpu().view(-1, 2, c.q.SIZE))
        payload = {
            name: torch.cat(vals)
            for name, vals in zip(("positions", "score", "roles", "visual"), zip(*view), strict=True)
        }
        payload.update(encodings=torch.cat(ready), temperature=words.strength().detach().cpu().clone())
        assert all(torch.isfinite(v).all() for v in payload.values())
        stage = t.MAPS.with_suffix(".part")
        save_file({k: v.contiguous() for k, v in payload.items()}, str(stage))
        with np.load(c.ARRAYS) as raw:
            gold = {k: torch.from_numpy(raw[k]) for k in raw.files}
        coverage = torch.zeros(3, dtype=torch.int64)
        for i in range(0, len(rows), 8):
            r = slice(i, i + 8)
            kk, vv, _ = links.align(
                payload["positions"][r],
                payload["score"][r],
                gold["boxes"][r],
                gold["roles"][r],
                gold["pairs"][r].long(),
            )
            k, v = kk.any(-1), vv.any(-1)
            coverage += torch.stack((k.sum(), v.sum(), (k & v).sum()))
        stage.rename(t.MAPS)
        cost = measured(root, start, run, initial)
        assert cost["allocated"] < 19 * 2**30
    check.save(
        t.log("proposals"),
        dict(
            bindings=lock,
            detector=eye,
            words=word,
            producer=c.d.sha(__file__),
            contents=c.d.sha(t.MAPS),
            measurement=dict(
                documents=len(rows),
                questions=len(prototypes),
                covered_training_links=coverage.tolist(),
                possible=12562,
            ),
            cost=cost,
        ),
    )
    print(c.d.sha(t.log("proposals")))


if __name__ == "__main__":
    main(*sys.argv[1:])
