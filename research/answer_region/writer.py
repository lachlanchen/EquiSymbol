"""Time restoration without creating a GPU context before the exclusive lease.

Training source receipts bind the original study module. All readers use this
owner so that only elapsed wall time includes acquisition of the CUDA context.
"""

from contextlib import contextmanager
from time import perf_counter

import torch
from .study import INK, c


@contextmanager
def opened(meta, fit):
    from equisymbol import sightline_model as app
    from research.ink_prediction import study as old
    from research.follow_ink import machine

    earlier = old.read("fit-ink", fit)
    c.check(INK, earlier["weights"])
    first = machine.sample(0)
    start = perf_counter()
    with app.opened("0", arm="ink") as reader:
        now = machine.now()
        base = machine.sample(0)
        if (
            reader.about["adapter_sha256"] != earlier["weights"]
            or reader.about["arm"] != "ink"
        ):
            raise ValueError("Wrong writer")
        meta.update(model=reader.about, load_s=now - start)
        yield reader
        torch.cuda.synchronize()
        last = machine.sample(0)
        meta.update(
            session_s=machine.now() - now,
            samples=[first, base, last],
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            session_j=machine.consumed(base, last),
            whole_board_j=machine.consumed(first, last),
        )
