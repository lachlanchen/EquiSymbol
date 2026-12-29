"""Make the proposed answer and pooled activations from visual training records only."""

import sys
from time import perf_counter
import torch
import numpy as np
from research.quote_or_silence import train as prev
from . import study as s, roster
from .study import c, model


def earlier():
    doc = c.read(s.q.OUT / "calibration.json", s.CAL)
    return np.load(c.check(prev.CAL, doc["observations"]), allow_pickle=False)


@torch.inference_mode()
def extract(part):
    t = perf_counter()
    reader, data = prev.load("cuda", part)
    assert not reader.training and not any(p.requires_grad for p in reader.parameters())
    print(part, data.n, len(data.plan), round(perf_counter() - t, 2), flush=True)
    before = prev.signature(reader)
    seen = torch.zeros(data.n, dtype=torch.long, device="cuda")
    x = torch.empty((len(seen), model.VECTOR), device="cuda")
    address = torch.full_like(seen, -1)
    drifts = []
    for k in range(len(data.plan)):
        ids, field = data.batch(k)
        site, states = model.observe(reader, field)
        original = model.old.locate(reader, field)
        drift = (states[:, -1] - original.log_mass[:, 0]).abs()
        drifts.append(
            torch.stack(
                (
                    (site != original.site).float().sum(),
                    drift.ne(0).sum().float(),
                    drift.max(),
                    (states[:, -1].exp() - original.log_mass[:, 0].exp()).abs().max(),
                )
            )
        )
        if k % 200 == 0 or k + 1 == len(data.plan):
            d = torch.stack(drifts)
            print(
                k + 1,
                round(perf_counter() - t, 3),
                d[:, :2].sum(0).tolist(),
                d[:, 2:].amax(0).tolist(),
                flush=True,
            )
        address[ids] = site - field.sizes[:, 0] * model.old.INTERVAL
        x[ids] = states
        seen[ids] += 1
    assert (seen == 1).all() and (address >= 0).all() and torch.isfinite(x).all()
    assert (x[:, -1] <= 1.0e-6).all() and before == prev.signature(reader)
    y = torch.where(data.gold < 0, 2, (address != data.gold).long())
    lang = data.rows[:, 0]
    d = torch.stack(drifts).cpu().numpy()
    replay = dict(
        changed_addresses=int(d[:, 0].sum()),
        unequal_log_mass=int(d[:, 1].sum()),
        max_log_mass=float(d[:, 2].max()),
        max_confidence=float(d[:, 3].max()),
    )
    assert replay["changed_addresses"] == 0 and replay["max_confidence"] <= 4e-6, replay
    block = dict(
        x=x.cpu().numpy(),
        proposed=address.cpu().numpy(),
        truth=y.cpu().numpy(),
        lang=lang.cpu().numpy(),
    )
    groups = torch.bincount(lang * 3 + y, minlength=6).reshape(2, 3)
    return block, dict(
        rows=data.n,
        classes=groups.tolist(),
        reader=before,
        seconds=perf_counter() - t,
        replay=replay,
    )


def main(pin):
    t, b = s.begin(
        "extract",
        s.R / "extract.py",
        s.R / "roster.py",
        *s.corpus(),
        s.path("roster"),
        gpu=True,
    )
    rec = s.read("roster", pin)
    with np.load(s.file(rec, roster.TRAIN), allow_pickle=False) as ar:
        group = {k: ar[k] for k in ar.files}
    meter = s.energy.energy()
    training, one = extract("train")
    assert np.array_equal(training["lang"], group["language"])
    assert np.array_equal(training["truth"] == 2, group["absence"])
    torch.cuda.empty_cache()
    cal, two = extract("calibration")
    assert one["reader"] == two["reader"]
    with earlier() as orig:
        assert np.array_equal(orig["truth"], cal["truth"]) and np.array_equal(
            orig["languages"], cal["lang"]
        )
        err = float(abs(orig["confidence"] - np.exp(cal["x"][:, -1])).max())
        assert err < 1.0e-6
    saved = c.install(
        s.W / s.OBS,
        lambda f: np.savez(f, **training, **{"cal_" + k: v for k, v in cal.items()}),
    )
    s.end(
        "extract",
        t,
        b,
        gpu=meter,
        roster=pin,
        training=one,
        calibration=two,
        old_drift=err,
        width=model.VECTOR,
        files={s.OBS: saved},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
