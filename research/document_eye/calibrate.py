"""Thresholds fixed entirely from a reserved part of the training release."""

from collections import Counter
from zipfile import ZipFile
import sys
import numpy as np
import torch
import torch.nn.functional as F
from equisymbol.document_eye import retina as r
from . import atlas as a, raw, correspond, fit, study as z
from .study import s, c

THRESHOLDS = (0.10, 0.16, 0.22, 0.28, 0.34, 0.40, 0.46, 0.52, 0.58, 0.64, 0.70)
TEMPERATURES = (0.50, 0.75, 1.0, 1.5, 2.0)


def matched_costs(cam, gray, candidates, codes):
    select = codes >= 0
    if not select.any():
        return np.zeros((0, len(TEMPERATURES) + 2), np.float32)
    boxes = torch.as_tensor(
        candidates[select, :4], dtype=torch.float32, device=gray.device
    )
    t = torch.as_tensor(codes[select], dtype=torch.long, device=gray.device)
    out = []
    for batch, gold in zip(boxes.split(768), t.split(768), strict=True):
        logits = cam.logits(r.sample(gray, batch))
        ranks = logits.argsort(dim=1, descending=True, stable=True)[:, :5]
        loss = [
            F.cross_entropy(logits / T, gold, reduction="none") for T in TEMPERATURES
        ]
        out.append(
            torch.stack(
                [
                    *loss,
                    (ranks[:, 0] == gold).float(),
                    (ranks == gold[:, None]).any(1).float(),
                ],
                dim=1,
            )
        )
    return torch.cat(out).float().cpu().numpy()


def fit_loss(data, known):
    data = np.concatenate(data)
    assert len(data) and np.isfinite(data).all()
    avg = data.mean(axis=0, dtype=np.float64).tolist()
    return dict(
        n=len(data),
        top1=avg[-2],
        top5=avg[-1],
        retained_known=float(data[:, -2].sum()) / known,
        known=known,
        nll=avg[:-2],
        temperature=TEMPERATURES[int(np.argmin(avg[:-2]))],
    )


def gray_image(data):
    return np.asarray(raw.decode(data, "L")).copy()


@torch.inference_mode()
def main(centre_pin, focus_pin):
    t, bindings = a.start(
        "calibration",
        z.R / "fit.py",
        z.R / "correspond.py",
        z.R / "calibrate.py",
        z.S / "retina.py",
        z.path("centres"),
        z.path("fovea"),
        z.path("patches"),
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        gpu=True,
    )
    cen = z.read("centres", centre_pin)
    foc = z.read("fovea", focus_pin)
    assert foc["sample"] == cen["sample"]
    patches = z.read("patches", foc["sample"])
    reserve = patches["calibration"]
    pages = {}
    for row in z.lines(patches, a.PAGES):
        if row["cal"]:
            pages.setdefault(row["sha"], row)
    assert len(pages) == len(reserve) == a.CALIBRATION and set(pages) == set(reserve)
    table = a.as_map(patches, a.BODIES, "<f4", (-1, 6))
    start = s.energy()
    torch.set_float32_matmul_precision("highest")
    local = fit.restore("centres", cen, "cuda")
    local.to(memory_format=torch.channels_last)
    cam = fit.restore("fovea", foc, "cuda")
    cam.trunk.to(memory_format=torch.channels_last)
    totals = {x: Counter() for x in THRESHOLDS}
    stored = []

    def targets(row):
        ref = table[row["start"] : row["start"] + row["n"]]
        return ref[a.valid(ref, *row["size"])]

    def decode(stream, key):
        pixels = stream.read(key)
        assert c.digest(pixels) == key
        return torch.as_tensor(gray_image(pixels), device="cuda")

    with ZipFile(z.file(patches, a.EXAMPLES)) as samples:
        for key in reserve:
            ref = targets(pages[key])
            raw_map = r.locate(local, decode(samples, key), THRESHOLDS[0])
            stats = []
            for threshold in THRESHOLDS:
                sites = raw_map.ordered(threshold)
                counts = correspond.assess(sites.xywh, ref)
                stats.append(counts)
                totals[threshold].update(
                    {
                        name: counts[name]
                        for name in ("predicted", "reference", "matches")
                    }
                )
            stored.append((key, raw_map, stats))
            if len(stored) % 8 == 0:
                print("centres", len(stored), flush=True)
        output = []
        for x in THRESHOLDS:
            row = totals[x]
            output.append(dict(threshold=x, **row, f1=correspond.f1(**row)))
        best = max(output, key=lambda d: (d["f1"], d["threshold"]))
        theta = best["threshold"]
        print("camera", best, flush=True)
        all_ref = 0
        sensed = []
        anchored = []
        rows = []
        for key, raw_map, stats in stored:
            gray = decode(samples, key)
            ref = targets(pages[key])
            sites = raw_map.ordered(theta).xywh
            peers = correspond.align(sites, ref)
            aligned = peers >= 0
            marked = ref[peers[aligned], 4].astype(int)
            all_ref += int((ref[:, 4] >= 0).sum())
            a0 = matched_costs(cam, gray, sites[aligned], marked)
            b0 = matched_costs(cam, gray, ref, ref[:, 4].astype(int))
            sensed.append(a0)
            anchored.append(b0)
            rows.append(
                dict(
                    key=key,
                    reference=c.digest(ref.tobytes()),
                    geometry=c.digest(sites.tobytes()),
                    measurements=stats,
                    matching=c.digest(peers.tobytes()),
                    camera_scores=c.digest(a0.tobytes()),
                    true_scores=c.digest(b0.tobytes()),
                )
            )
    measured = fit_loss(sensed, all_ref)
    supplied = fit_loss(anchored, all_ref)
    assert supplied["n"] == all_ref
    print("visual top one", measured, supplied, flush=True)
    z.publish(
        "calibration",
        t,
        bindings,
        measure=s.measure(start),
        centres=centre_pin,
        fovea=focus_pin,
        sample=foc["sample"],
        calibrated=best,
        thresholds=output,
        temperatures=TEMPERATURES,
        detected=measured,
        anchored=supplied,
        pages=rows,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
