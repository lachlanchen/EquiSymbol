"""Frozen inference across the entire held source roster. No access to answer files."""

from __future__ import annotations
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import sys
import numpy as np
import scipy
import torch
from research.follow_ink import machine
from research.stream_runtime import job
from equisymbol.visual_dialogue import idiom_paths as p
from . import study as s, material as m, lens
from .source import c

RESULTS = s.W / "responses"


def name(split, face, reader):
    return f"{split}-{face}-{reader}.npz"


@torch.inference_mode()
def batched(net, eyes, fields, device, block=lens.BATCH):
    x, y = [torch.as_tensor(a, device=device) for a in fields]
    rows = []
    for i in range(0, len(x), block):
        answer = p.read(net, eyes, x[i : i + block], y[i : i + block])
        rows.append(answer)
        if i % (block * 100) == 0:
            print(i, len(x), flush=True)
    return torch.cat(rows).cpu().numpy()


def packet(folder, data, split, f, reader, eye):
    face = m.FACES[f]
    net, eyes = eye.readers[reader]
    t0 = machine.now()
    fields = lens.layouts(data, f)
    t1 = machine.now()
    terms = batched(net, eyes[f], fields, eye.device)
    t2 = machine.now()
    sizes = data["sizes"]
    scores = lens.relations(terms, sizes)
    answers = lens.choose(scores, sizes)
    pictures = lens.choices(answers, data, face)
    t3 = machine.now()
    file = folder / name(split, face, reader)
    with file.open("xb") as stream:
        np.savez(stream, terms=terms, scores=scores, answers=answers, pictures=pictures)
    pin = c.sha(file)
    return (
        file.name,
        pin,
        dict(
            latency_s=dict(
                fields=t1 - t0, read=t2 - t1, decisions=t3 - t2, save=machine.now() - t3
            ),
            operation_count=lens.complexity(net.shape, len(scores), len(sizes)),
            rows=len(scores),
            bits_on_disk=file.stat().st_size * 8,
        ),
    )


def main(pin):
    t = s.begin("emit", True)
    measure, b = s.read("measure", pin)
    meta, bb = s.read("material", measure["material"])
    b |= bb | s.bind(s.R / "emit.py")
    if RESULTS.exists():
        raise FileExistsError(RESULTS)
    files = {}
    times = {}
    before = machine.sample(0)
    with job(0.94) as run, TemporaryDirectory(dir=s.W) as tmp:
        if run.gpus != (0,):
            raise ValueError("One GPU")
        folder = Path(tmp) / "output"
        folder.mkdir()
        origin = machine.now()
        eye = lens.restore(run.device)
        restore = machine.now() - origin
        for split in s.SPLITS:
            data = m.dataset(meta, split)
            for f, face in enumerate(m.FACES):
                for reader in lens.READERS:
                    key, digest, timing = packet(folder, data, split, f, reader, eye)
                    files[key] = digest
                    times[key] = timing
                    print(key, timing["latency_s"], flush=True)
        device = run.usage()
        c.verify(b)
        os.rename(folder, RESULTS)
    after = machine.sample(0)
    s.save(
        "emit",
        t,
        b,
        measure=pin,
        material=measure["material"],
        policies=p.POLICIES,
        decoders=lens.DECODERS,
        readers=lens.READERS,
        faces=m.FACES,
        batch=lens.BATCH,
        files=files,
        timing=times,
        restore_s=restore,
        candidates=10,
        length=4,
        versions=dict(
            scipy=scipy.__version__, numpy=np.__version__, torch=torch.__version__
        ),
        device=device,
        whole_board_j=machine.consumed(before, after),
        samples=[before, after],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
