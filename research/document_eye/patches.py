"""Prepare TRAIN arrays from the authenticated archive with one image resident."""

from collections import Counter
from contextlib import ExitStack
import sys
import os
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo
import numpy as np
from . import atlas as a, raw, study as z
from .study import c
from .atlas import HEIGHT as H, WIDTH as W, SLOTS


def crop(rng, image, addresses, which):
    ww, hh = image.size
    if which % 4 and len(addresses):
        (x, y) = addresses[rng.integers(len(addresses)), :2]
        x, y = (
            round(x - rng.uniform(0.15, 0.85) * W),
            round(y - rng.uniform(0.15, 0.85) * H),
        )
    else:
        x, y = rng.integers(max(1, ww - W + 1)), rng.integers(max(1, hh - H + 1))
    x = int(max(0, min(x, ww - W)))
    y = int(max(0, min(y, hh - H)))
    patch = image.crop((x, y, x + W, y + H))
    if x + W > ww or y + H > hh:
        if x + W > ww:
            patch.paste(255, (ww - x, 0, W, H))
        if y + H > hh:
            patch.paste(255, (0, hh - y, W, H))
    u, v = addresses[:, :2].T
    boxes = addresses[(u >= x) & (u < x + W) & (v >= y) & (v < y + H)]
    if len(boxes) > SLOTS:
        boxes = boxes[np.sort(rng.choice(len(boxes), SLOTS, replace=False))]
    labels = np.zeros((SLOTS, 5), "<f4")
    labels[:, 4] = -1
    labels[: len(boxes)] = boxes[:, :5]
    labels[: len(boxes), :2] -= (x, y)
    return patch.tobytes(), labels


def publish_files(handles):
    files = {}
    for name, h in handles.items():
        h.flush()
        os.fsync(h.fileno())
        target = z.W / name
        os.link(h.name, target)
        files[name] = c.sha(target)
    return files


def stage_files(names, context):
    return {
        name: context.enter_context(NamedTemporaryFile(mode="w+b", dir=z.W))
        for name in names
    }


def addresses(archive, res, calibration):
    table, _ = a.names()
    ledger = []
    qn = dn = 0
    counts = Counter()
    with ExitStack() as ctx:
        out = stage_files([a.BODIES, a.QUESTIONS], ctx)
        rows = raw.rows(archive, "train")
        for meta, (i, sha, row) in zip(z.lines(res, "train.gz"), rows, strict=True):
            assert i == meta["i"] and sha == meta["row"]
            if not meta["allowed"]:
                continue
            q = np.asarray(
                [a.code(table, v) for v in row["question"] if not v.isspace()], "<i4"
            )
            boxes = a.sites(table, row)
            assert (boxes[:, 4] < a.SIZE).all()
            which = boxes[:, 5] == 1
            counts.update(
                documents=1,
                addresses=len(boxes),
                answers=int(which.sum()),
                with_answer=int(which.any()),
                question=len(q),
                unknown=int((boxes[:, 4] < 0).sum()),
                unknown_q=int((q < 0).sum()),
                geometry=int(a.valid(boxes, *meta["size"]).sum()),
            )
            eligible = 0 < len(q) <= 96 and len(boxes) > 0 and bool(which[:8192].any())
            counts["read"] += int(eligible)
            counts["past_cap"] += int(len(boxes) > 8192)
            info = dict(
                i=i,
                file=meta["image"],
                row=sha,
                sha=meta["sha"],
                size=meta["size"],
                start=dn,
                n=len(boxes),
                ask=qn,
                q=len(q),
                eligible=eligible,
                cal=meta["sha"] in calibration,
            )
            out[a.BODIES].write(boxes.astype("<f4", copy=False).tobytes())
            out[a.QUESTIONS].write(q.tobytes())
            ledger.append(info)
            dn += len(boxes)
            qn += len(q)
            if len(ledger) % 2000 == 0:
                print("addresses", len(ledger), dn, flush=True)
        files = publish_files(out)
        files[a.PAGES] = c.rows(z.W / a.PAGES, ledger)
    return files, ledger, counts


def main(pin):
    t, bound = a.start("patches", z.R / "patches.py", z.path("reservation"))
    src = z.read("reservation", pin)
    assert src["qualified"]
    archive = z.source(src["archive"])
    reserve, quotas = a.sample_list(z.lines(src, "train.gz"))
    calibration = {r["sha"] for r in reserve}
    files, ledger, counts = addresses(archive, src, calibration)
    table = np.memmap(
        c.check(z.W / a.BODIES, files[a.BODIES]), dtype="<f4", mode="r"
    ).reshape(-1, 6)
    assert len(table) == counts["addresses"]
    first = {}
    for r in ledger:
        first.setdefault(r["sha"], r)
    images = {r["file"]: r for r in first.values()}
    assert len(first) == len(images) == len(calibration) + len(quotas)
    rng = np.random.default_rng(z.SEED)
    done = set()
    found = Counter()
    seen = []
    valid_entries = 0
    with ExitStack() as ctx:
        out = stage_files([a.PATCHES, a.LABELS, a.EXAMPLES], ctx)
        with ZipFile(out[a.EXAMPLES], "w") as bundle:
            for _, name, data in raw.blocks(archive, ("train",)):
                entry = images.get(name)
                if entry is None or name in done:
                    continue
                key = entry["sha"]
                assert c.digest(data) == key
                done.add(name)
                if entry["cal"]:
                    bundle.writestr(ZipInfo(key), data)
                    continue
                if quotas[key]:
                    image = raw.decode(data, "L")
                    assert list(image.size) == entry["size"]
                    selected = table[entry["start"] : entry["start"] + entry["n"]]
                    boxes = selected[a.valid(selected, *image.size)]
                    start = found["total"]
                    for j in range(quotas[key]):
                        p, b = crop(rng, image, boxes, j)
                        out[a.PATCHES].write(p)
                        out[a.LABELS].write(b.tobytes())
                        occupied = b[:, 2] > 0
                        found.update(
                            total=1,
                            blank=int(not occupied.any()),
                            full=int(occupied.all()),
                            sites=int(occupied.sum()),
                            known=int((b[:, 4] >= 0).sum()),
                        )
                        valid_entries += int(
                            (
                                (b[:, 4] >= 0)
                                & (b[:, 0] > 12)
                                & (b[:, 1] > 12)
                                & (b[:, 0] < W - 12)
                                & (b[:, 1] < H - 12)
                            ).sum()
                        )
                    seen.append((entry["i"], start, found["total"]))
                if len(done) % 500 == 0:
                    print("decoded", len(done), "patches", found["total"], flush=True)
        assert done == set(images) and found["total"] == a.MAX_PATCHES
        files.update(publish_files(out))
    files["patch-addresses.gz"] = c.rows(
        z.W / "patch-addresses.gz",
        (dict(i=i, start=start, end=end) for i, start, end in seen),
    )
    assert not any(r["cal"] and r["sha"] in quotas for r in ledger)
    assert (z.W / a.PATCHES).stat().st_size == a.MAX_PATCHES * W * H
    assert (z.W / a.LABELS).stat().st_size == a.MAX_PATCHES * SLOTS * 20
    counts.update(
        distinct=len(first), calibration=len(calibration), photographs=len(seen)
    )
    z.publish(
        "patches",
        t,
        bound,
        files=files,
        counts=counts,
        patches=found,
        eligible_centres=valid_entries,
        sample=pin,
        calibration=[r["sha"] for r in reserve],
        seed=z.SEED,
        versions=dict(numpy=np.__version__),
        archive=src["archive"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
