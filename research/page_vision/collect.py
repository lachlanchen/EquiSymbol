"""Reopen each training image at the detector's original sampled sites."""

from collections import Counter
from hashlib import sha256
import sys
import numpy as np
import torch
from research.document_eye import raw
from research.reading_neighbors import population
from equisymbol.document_eye import observe, full_vision as v
from . import study as h, batches as a
from .study import c, z, prior, ENERGY


def page(net, image, attrs, labels, device):
    geom = attrs[:, 2 * observe.K :]
    boxes = a.physical(geom, image.size)
    low, high = v.acquire(net, image, boxes)
    assert torch.isfinite(low).all() and torch.isfinite(high).all()
    location = torch.tensor(geom, dtype=torch.float32, device=device)
    tag = torch.tensor(labels, dtype=torch.long, device=device)
    raw = a.pack(low, high, location, tag)
    x, y, mask = a.unpack(raw)
    read = x[mask]
    assert (
        (y[mask] == tag).all()
        and torch.equal(location, read[:, a.Q :])
        and len(read) == len(tag)
    )
    delta = (read[:, : a.Q] - torch.cat((low, high), dim=-1)).abs().amax()
    assert delta <= 0.5001 / 127
    refs = torch.tensor(attrs[:, 0], device=device, dtype=torch.long)

    def best(x):
        return torch.cat([(q @ net.bank.T).argmax(dim=1) for q in x.split(768)])

    first = best(low)
    lexical = best(read[:, : v.D])
    measured = dict(
        pages=1,
        sites=len(geom),
        pieces=len(raw),
        labels=int((tag >= 0).sum().item()),
        same=int((refs == first).sum().item()),
        stable=int((first == lexical).sum().item()),
    )
    return raw.cpu().numpy(), measured, float(delta.detach())


@torch.inference_mode()
def main(pin):
    t, b = h.start("collect", *h.model_code(), h.R / "collect.py", gpu=True)
    keep = h.record("reservation", pin)
    earlier = prior.read("reservation", keep["neighbors"])
    train = population.Training(keep["streams"])
    _, summary = train.inspect()
    assert earlier["population"] == summary
    assert summary["pages"] == 11073 and summary["assigned"] == 19197673
    stream = z.read("streams", keep["streams"])
    fit = z.read("calibration", stream["calibration"])
    patches = z.read("patches", fit["sample"])
    val = {u["sha"] for u in train.units if u["cal"]}
    assert len(val) == 64 and val == set(patches["calibration"])
    assert val.isdisjoint(u["sha"] for u in train.units if not u["cal"])
    starts = a.arrange(train.units)
    archive = z.source(keep["archive"])
    expected = {u["file"]: i for i, u in enumerate(train.units)}
    assert len(expected) == len(train.units)
    torch.set_float32_matmul_precision("highest")
    before = ENERGY.energy()
    f = a.reader(keep)
    stats = {"train": Counter(), "calibration": Counter()}
    maximum = 0.0
    compressed = [None] * len(train.units)
    rearranged = 0

    def generate(out):
        nonlocal maximum, rearranged
        used = 0
        for _, name, content in raw.blocks(archive, ("train",)):
            if name not in expected:
                continue
            idx = expected.pop(name)
            u = train.units[idx]
            # streams.py orders this roster by source index, not tar traversal.
            # Place the recovered pieces at the original logical addresses.
            assert c.digest(content) == u["sha"] and compressed[idx] is None
            rearranged += int(idx != used)
            out.seek(int(starts[idx, 0]) * a.BYTES * v.PIECE)
            pic = raw.decode(content, "L")
            assert list(pic.size) == u["size"]
            attrs, label = train.item(idx)
            data, counts, drift = page(f.camera.fovea, pic, attrs, label, "cuda")
            maximum = max(maximum, drift)
            stats["calibration" if u["cal"] else "train"].update(counts)
            assert (
                data.shape[0] == starts[idx, 1]
                and out.tell() == starts[idx, 0].item() * a.BYTES * v.PIECE
            )
            buf = data.tobytes()
            assert len(buf) == starts[idx, 1].item() * a.BYTES * v.PIECE
            compressed[idx] = sha256(buf).digest()
            out.write(buf)
            used += 1
            if used % 200 == 0 or used == len(train.units):
                print(
                    used,
                    round(c.cost(t)["wall_s"], 1),
                    stats["train"]["same"],
                    flush=True,
                )
        assert not expected
        assert sum(k["labels"] for k in stats.values()) == summary["assigned"]

    files = {
        h.FEATURES: c.install(h.W / h.FEATURES, generate),
        h.ARCHIVE: c.install(
            h.W / h.ARCHIVE, lambda f: np.save(f, starts, allow_pickle=False)
        ),
    }
    board = ENERGY.measure(before)
    verified = sha256()
    with (h.W / h.FEATURES).open("rb") as archive_read:
        for idx, (_, count, _, _) in enumerate(starts.tolist()):
            value = archive_read.read(count * a.BYTES * v.PIECE)
            assert sha256(value).digest() == compressed[idx]
            verified.update(value)
        assert not archive_read.read(1)
    assert verified.hexdigest() == files[h.FEATURES]
    assert np.array_equal(starts, np.load(h.W / h.ARCHIVE, allow_pickle=False))
    total = sum(x["same"] for x in stats.values())
    qualified = total >= 0.99 * summary["positions"]
    h.finish(
        "collect",
        t,
        b,
        reservation=pin,
        scope=summary,
        course=stats,
        archive_reordered=rearranged,
        max_abs_error=maximum,
        files=files,
        bytes=(h.W / h.FEATURES).stat().st_size,
        board=board,
        qualified=qualified,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
