"""Compare editing one cell at a time to sharing the directional states."""

from __future__ import annotations
import sys
from statistics import median
import numpy as np
import torch

from research.follow_ink import machine
from research.stream_runtime import job
from equisymbol.visual_dialogue import idiom_paths as p
from . import study as s, material as m, lens
from .source import c


def difference(slow, fast, sizes):
    observed = fast.copy()
    observed[:, :, :2] = slow
    exact = lens.relations(observed, sizes)
    paired = lens.relations(fast, sizes)
    dif = np.abs(slow - fast[:, :, :2])
    dif_scores = np.abs(exact - paired)
    if dif.max() > 0.002 or dif_scores.max() > 0.01:
        raise ValueError("Traversal and shared observations disagree")
    outcomes = (lens.choose(exact, sizes) != lens.choose(paired, sizes)).sum(0)
    return dict(
        observations=int(dif.size),
        max_term=float(dif.max()),
        median_term=float(np.median(dif)),
        mean_term=float(dif.mean()),
        max_score=float(dif_scores.max()),
        changes=outcomes.tolist(),
        changed=int(outcomes.sum()),
        literal_sha256=c.digest(slow.tobytes()),
        factored_sha256=c.digest(fast[:, :, :2].tobytes()),
    )


@torch.inference_mode()
def comparison(net, table, x, y, sizes):
    # Same fields and photos on device. All batch and BMM dimensions fixed for each method.
    methods = (p.traverse, p.read)
    values = []
    wall = [[], []]
    for fn in methods:
        values.append(fn(net, table, x, y).cpu().numpy())
    for j in range(5):
        for k in (j % 2, 1 - j % 2):
            start = machine.now()
            steps = methods[k](net, table, x, y)
            wall[k].append(machine.now() - start)
            if not np.array_equal(steps.cpu().numpy(), values[k]):
                raise ValueError("Non-repeatable sweep")
    return dict(
        **difference(*values, sizes),
        times_s=wall,
        fastest_s=list(map(min, wall)),
        median_s=list(map(median, wall)),
        speed=median(wall[0]) / median(wall[1]),
        cost=lens.complexity(net.shape, int(sizes.sum()), len(sizes)),
    )


def main(material_pin):
    t = s.begin("measure", True)
    meta, b = s.read("material", material_pin)
    b |= s.bind(
        s.R / "lens.py",
        s.R / "measure.py",
        "research/stream_runtime.py",
        "research/follow_ink/machine.py",
    )
    start = machine.sample(0)
    comparisons = {}
    with job(0.94) as run:
        if run.gpus != (0,):
            raise ValueError("One GPU")
        eye = lens.restore(run.device)
        for split in s.SPLITS:
            data = m.dataset(meta, split)
            sizes = data["sizes"][:4]
            for f, name in enumerate(m.FACES):
                x, y = [eye.tensor(z) for z in lens.layouts(data, f, len(sizes))]
                for key, (net, table) in eye.readers.items():
                    result = comparison(net, table[f], x, y, sizes)
                    comparisons[f"{split}-{name}-{key}"] = result
                    print(
                        split,
                        name,
                        key,
                        result["max_score"],
                        result["speed"],
                        flush=True,
                    )
        device = run.usage()
    end = machine.sample(0)
    s.save(
        "measure",
        t,
        b,
        material=material_pin,
        device=device,
        measurements=comparisons,
        whole_board_j=machine.consumed(start, end),
        policies=p.POLICIES,
        decoders=lens.DECODERS,
        samples=[start, end],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
