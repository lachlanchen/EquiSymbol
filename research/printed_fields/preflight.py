"""One reset-only gradient check with actual teaching pictures in every branch."""

import sys
import torch
from . import study as f, train as u
from .study import c


def main(pin):
    t, bind = u.begin("preflight", f.R / "preflight.py")
    meta, source, rows = u.read(pin)
    model, initial = u.initialize()
    examples, digest = u.forming(source, rows, bounded=True)
    banks = u.strip_data(meta, examples, bounded=True)
    batches = {}
    for name in u.SCHEDULE:
        m = getattr(model, name)
        before = u.stable(m.state_dict())
        batches[name] = u.fit(m, name, banks, examples, short=True)
        assert u.stable(m.state_dict()) != before
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
        )
    sample, intermediate = u.check_weights(model)
    assert intermediate != initial
    again, identity = u.initialize()
    assert initial == identity == u.stable(again.state_dict())
    f.publish(
        "preflight",
        t,
        bind,
        preparation=pin,
        sources=meta["sources"],
        initial=initial,
        changed=intermediate,
        restored=True,
        steps=batches,
        teaching=len(examples),
        rasters=digest,
        discarded=c.digest(sample),
        parameters=sum(p.numel() for p in model.parameters()),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
