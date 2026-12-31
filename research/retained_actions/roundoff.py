"""Trace a rejected normalization check through the actual masked logits."""

import collections
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import stability as audit
from . import study as s
from .study import c


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "roundoff",
        s.path("check"),
        s.R / "stability.py",
        s.R / "roundoff.py",
        "equisymbol/addressed_reader.py",
    )
    result = s.read("result", s.read("check", pin)["result"])
    doc = s.read("read", s.read("freeze", result["freeze"])["read"])
    weights = s.read("weights", doc["weights"])
    link = audit.link
    eyes = {
        key: link.live.Reader.load(
            Path(weights["indices"][key]), pin=weights["hashes"][key]
        )
        for key in s.ARMS
    }
    shared = eyes["incoming"]
    counts = collections.Counter()
    tested = 0
    for row, (meta, p, q) in zip(s.rows(doc, link.OLD), link.panel(), strict=True):
        typ = row["corpus"]
        assert meta["id"] == row["id"]
        counts[typ] += 1
        if typ == "switch" or not 16 < counts[typ] <= 24:
            continue
        page = shared.open(p)
        view = page.observe(shared.question(q)[0])
        points, args = shared.fields(view)
        for name, eye in eyes.items():
            original = F.log_softmax
            calls = []

            def record(raw, *a, **kw):
                ans = original(raw, *a, **kw)
                if ans.ndim == 2 and ans.size(-1) > 1024:
                    calls.append((raw, ans))
                return ans

            with patch.object(F, "log_softmax", record):
                forecast = eye.model(*args)
            u = forecast.positive
            parts = [x.double().exp() for x in u]
            kind, windows, marks, *calc = parts
            words = (windows[0] * marks.sum(1)).sum()
            numerics = torch.stack([x.sum() for x in calc])
            total = kind[0, 0] * words + (kind[0, 1:] * numerics).sum()
            tested += 1
            if abs(float(total) - 1) < 4e-5:
                continue
            assert len([1 for _, y in calls if y is u.log_quote]) == 1
            raw = next(x for x, y in calls if y is u.log_quote)
            live = original(raw, -1)
            assert torch.equal(live, u.log_quote)
            active = raw > audit.MASK / 2
            precise = original(raw.double(), -1)
            fixed = (windows[0] * precise.exp().sum(1)).sum()
            revised = kind[0, 0] * fixed + (kind[0, 1:] * numerics).sum()
            dw = torch.where(active, live.double() - precise, 0.0)
            errors = dw.abs().amax(1)
            stats = dict(
                corpus=typ,
                ordinal=counts[typ] - 1,
                model=name,
                positive_sum=float(total),
                corrected_sum=float(revised),
                kind=kind[0].tolist(),
                view=windows[0].tolist(),
                quote=marks.sum(1).tolist(),
                active=active.sum(1).tolist(),
                other=numerics.tolist(),
                quote_drift=errors.tolist(),
                logits=c.digest(raw.contiguous().numpy().tobytes()),
            )
            print(stats, flush=True)
            assert abs(float(revised) - 1) < 4e-5
            s.finish(
                "roundoff", t, b, check=pin, trace=stats, scanned=tested, verified=True
            )
            return
    raise RuntimeError("No rejected total in the logged range")


if __name__ == "__main__":
    main(*sys.argv[1:])
