"""Check the real schedule, training-only pixels and agreement of score paths before fitting."""

import hashlib
import resource
import sys
import time
import torch
import cv2
from research import train_stream_brush as t
from radial.stream_brush import Grid


def run(plan):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(t.SEED)
    cv2.setNumThreads(1)
    output = t.PUBLIC / "order.json"
    if output.exists():
        raise FileExistsError(output)
    pins = t.lock(plan)
    data = t.Data("cpu")
    net = t.Brush(data.classes)
    before = hashlib.sha256(b"".join(v.numpy().tobytes() for v in net.state_dict().values())).hexdigest()
    x, y, k = data.draw(0)
    if not (len(x) == t.TOTAL and len(y) == t.SINGLE and len(k) == t.TOTAL and torch.isfinite(x).all()):
        raise ValueError("Schedule mismatch")
    # Probe a strided slice including a group. All example gradients are discarded.
    subset = torch.arange(0, len(x), 16)
    labels = y[subset[subset < len(y)]]
    losses = {}
    for method in t.METHODS:
        net.zero_grad(set_to_none=True)
        loss, m = t.objective(net, x[subset], labels, k[subset], method)
        loss.backward()
        check = [bool(torch.isfinite(p.grad).all()) for p in net.parameters()]
        assert all(check)
        losses[method] = dict(loss=loss.item(), terms=m.tolist(), checked=len(check))
    net.eval()
    margin = {}
    with torch.inference_mode():
        for width in t.WIDTHS:
            small = net.compact(width)
            grid = Grid(small)
            h, _ = small.features(x[:8])
            direct = small.logits(h).double()
            decoded, field = grid.scores(h)
            diff = (direct - decoded).abs().max().item()
            assert diff < 0.00005 and direct.argmax(1).equal(decoded.argmax(1))
            margin[width] = dict(
                max_abs=diff,
                params=sum(p.numel() for p in small.parameters()),
                fixed_field_bytes=grid.projected.numel() * 8,
            )
    t.write(
        output,
        dict(
            code=t.sha(__file__),
            pins=pins,
            classes=data.classes,
            order=data.digest,
            exposure=data.counts,
            initial=before,
            gradient=losses,
            checks=margin,
            updates=0,
            wall=time.perf_counter() - t0,
            cpu=time.process_time(),
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print(t.sha(output), data.digest, margin)


if __name__ == "__main__":
    run(*sys.argv[1:])
