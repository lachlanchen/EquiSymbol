"""Re-expand every fitting primary request on CPU before admitting the optimizer."""

import gc
import sys
from time import perf_counter
import numpy as np
import torch
from research import schedule_stream_visible as z
from research import stream_visible_training as h
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write


def check(archive, lookup, items, part):
    ns = 0
    verb = np.zeros(6, dtype="<i8")
    drawn = np.zeros(z.data.END, dtype=bool)
    lifted = 0
    odd = 0
    for j, block in enumerate(items.batch):
        a = n = g = l = 0
        for lane in (0, 1):
            x, y = archive.pack(items, j, lane, part)
            act, symbol, begin, end = y.transpose(2, 0, 1)
            valid = act != 5
            base = act == 0
            lift = act == 1
            active = valid.any(-1)
            assert np.all(active[:-1]) and (active[-1] or lane == 1)
            odd += int(not active[-1])
            assert np.array_equal((act == 2).sum(-1), active)
            assert np.all((x >= 0) & (x <= z.data.PAD))
            assert lookup[x[x < z.data.END]].min(initial=0) >= 0
            assert np.all(lookup[symbol[base]] >= 0)
            drawn[symbol[base]] = True
            assert not symbol[~base].any()
            assert not end[~lift].any() and not begin[~lift].any()
            assert (begin[lift] <= end[lift]).all() and end.max() < x.shape[1]
            addr, cols = np.nonzero(lift)
            if len(addr):
                lo, hi = begin[addr, cols], end[addr, cols]
                assert np.all(x[addr, lo] < z.data.END) and np.all(x[addr, hi] < z.data.END)
                assert np.array_equal(
                    np.cumsum(x >= z.data.END, 1)[addr, lo], np.cumsum(x >= z.data.END, 1)[addr, hi]
                )
            counts = np.bincount(act.ravel(), minlength=6)
            verb += counts
            n += active.sum()
            g += (x[active] != z.data.PAD).sum()
            a += valid.sum()
            width = (end[lift] - begin[lift] + 1).sum()
            lifted += width
            l += valid.sum() - lift.sum() + width
        if (n, g, a, l) != (block["n"], block["inputs"], block["active"], block["outputs"]):
            raise ArithmeticError((part, j, n, g, a, l, block.tolist()))
        ns += n
        if j % 8192 == 0:
            print(part, j, ns, flush=True)
    totals = items.describe()
    assert odd == totals["padding_rows"] and ns == totals["requests"]
    return dict(
        totals=totals,
        drawn_types=int(drawn.sum()),
        operations=verb.tolist(),
        lifted=int(lifted),
        empty=odd,
    )


def main(pin):
    dest = z.data.PUBLIC / "input-audit.json"
    start = perf_counter()
    cg = cpu()
    if dest.exists():
        raise FileExistsError(dest)
    assert __debug__
    data = z.seal(pin)
    views = h.add_views(torch.device("cpu"))
    assert torch.isfinite(views.ink).all()
    lookup = views.lookup.numpy().copy()
    size = views.n
    del views
    gc.collect()
    archive = z.Archive()
    observed = {}
    for part, k in (("dev", "dev"), ("fit", 0), ("fit", 1)):
        observed[str(k)] = check(archive, lookup, z.load_table(z.TABLE, k), part)
    assert observed["0"]["totals"] == data["stages"][0]["totals"]
    write(
        dest,
        dict(
            plan=pin,
            code=sha("research/check_stream_visible_batches.py"),
            atlas=size,
            details=observed,
            cost=receipt(cg, start),
        ),
    )
    print("input-check", sha(dest), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
