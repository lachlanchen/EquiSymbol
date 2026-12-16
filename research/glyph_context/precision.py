"""Compare packing and arithmetic precision on training images alone."""

from time import perf_counter
import torch
from torch.nn import functional as F
from . import tower as t


def delta(x, y):
    r = []
    for u, v in zip(x, y, strict=True):
        s = F.cosine_similarity(u[0].float(), v[0].float(), dim=-1)
        r.append(
            dict(
                minimum=float(s.min()),
                mean=float(s.mean()),
                maximum_error=float((u[0].float() - v[0].float()).abs().max()),
            )
        )
    return r


@torch.inference_mode()
def main():
    t.bounds(20, True)
    base = t.ad.certified(t.FIRST)
    _, rows = t.ad.index.certify(t.ad.INDEX)
    patches, keys, *_ = t.ad.inputs(base)
    batches = {}
    for ids, width in t.batches(rows):
        batches.setdefault(width, ids)
    with t.job(0.78) as r:
        torch.set_float32_matmul_precision("highest")
        model = t.source.VisualSlots.load(device=r.device).visual
        bank = torch.from_numpy(patches.copy()).to(r.device)
        results = {}
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            layer = t.Tower(model.to(dtype))
            trials = []
            seconds = 0
            for w, ids in batches.items():
                _, _, addresses = t.gather(rows[ids], keys, w)
                page = bank[torch.from_numpy(addresses.astype("i4")).to(r.device)]
                one = page[:1]
                published = layer.original(one)
                solo = layer.forward(one)
                torch.cuda.synchronize()
                start = perf_counter()
                z = layer.forward(page)
                torch.cuda.synchronize()
                seconds += perf_counter() - start
                record = dict(
                    columns=w, batch=len(ids), solo=delta(solo, published), packed=delta(z, published)
                )
                trials.append(record)
                if len(trials) == 1:
                    print(dtype, record, flush=True)
            vals = [v for row in trials for v in row["packed"]]
            print(
                str(dtype),
                "minimum",
                min(v["minimum"] for v in vals),
                "mean lower",
                min(v["mean"] for v in vals),
                "seconds",
                seconds,
                flush=True,
            )
            results[str(dtype)] = dict(sizes=trials, seconds=seconds)
        out = t.ad.PUBLIC / "precision.json"
        assert not out.exists()
        t.write(
            out, dict(code=t.sha(__file__), original=t.sha(t.__file__), input=t.FIRST, results=results)
        )
        print("terminal", t.sha(out), flush=True)


if __name__ == "__main__":
    main()
