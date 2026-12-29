"""One terminal contextual recognizer. Never read a development input here."""

import sys
import numpy as np
import torch
from safetensors.torch import save, load_file
from equisymbol.document_eye import neighbors as n
from . import study as h, learning as m
from .study import c, s

LOG = "updates.npy"


def main(pin):
    ts, b = h.start(
        "fit", h.path("preflight"), h.R / "fit.py", *m.dependencies(), gpu=True
    )
    pre = h.read("preflight", pin)
    torch.set_float32_matmul_precision("highest")
    before = s.energy()
    clock = m.now()
    run = m.Run(pre["reservation"])
    assert (
        run.initial == pre["reset"] and c.digest(str(run.schedule)) == pre["plan_sha"]
    )
    params = sum(p.numel() for p in run.model.parameters())
    assert params == pre["params"]
    start = m.now()
    stats = []
    passes = []
    for epoch in range(m.PASSES):
        values = []
        visited = []
        for e, indices in run.schedule:
            if e != epoch:
                continue
            values.append(run.update(indices))
            visited.extend(indices)
            if run.step % 500 == 0:
                print(
                    "step",
                    run.step,
                    pre["total"],
                    "loss",
                    float(values[-1][0]),
                    "peak",
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
        assert sorted(visited) == list(range(len(run.train.units)))
        v = torch.stack(values).cpu().numpy()
        assert np.isfinite(v).all()
        sums = v.astype(float).sum(0)
        expected = run.data["population"]
        assert sums[3:7].tolist() == [
            expected[k] for k in ("positions", "assigned", "proposed", "first")
        ]
        details = {
            name: float(z) for name, z in zip(m.COLUMNS, v.mean(0, dtype=np.float64))
        }
        passes.append(
            dict(
                epoch=epoch + 1,
                steps=len(v),
                totals=sums[3:-1].astype(int).tolist(),
                means=details,
                seconds=m.now() - start,
                within_rate=float(sums[-2] / sums[4]),
            )
        )
        stats.append(v)
        print("pass", epoch + 1, passes[-1]["within_rate"], flush=True)
    done = m.now()
    assert run.step == len(run.schedule)
    raw = save(
        {
            k: v.detach().cpu().contiguous()
            for k, v in run.model.eval().state_dict().items()
        }
    )
    weights = c.install(h.W / m.STATE, lambda f: f.write(raw))
    ledger = c.install(
        h.W / LOG, lambda f: np.save(f, np.concatenate(stats), allow_pickle=False)
    )
    restored = n.Context()
    restored.load_state_dict(load_file(c.check(h.W / m.STATE, weights)), strict=True)
    key = m.fingerprint(run.model)
    assert key == m.fingerprint(restored) and key != run.initial
    restored.eval().cuda()
    for i in [0, int(run.train.sizes.argmax())]:
        marks, _ = run.train.item(i)
        u = n.read(run.model, run.prior, marks)
        v = n.read(restored, run.prior, marks)
        assert np.array_equal(u.scores, v.scores) and np.array_equal(
            u.corrected, v.corrected
        )
    h.publish(
        "fit",
        ts,
        b,
        preflight=pin,
        reservation=pre["reservation"],
        files={m.STATE: weights, LOG: ledger},
        base=run.eye.about,
        total_parameters=run.eye.about["parameters"] + params,
        params=params,
        bytes=len(raw),
        begin=run.initial,
        end=key,
        passes=passes,
        updates=run.step,
        columns=m.COLUMNS,
        paired_samples=m.NEGATIVES,
        scope=run.data["population"],
        prepare_s=start - clock,
        training_s=done - start,
        measure=s.measure(before),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
