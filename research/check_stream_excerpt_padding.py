"""Account for padding with the actual minibatch constructor on every source."""

from __future__ import annotations

from time import perf_counter
import hashlib
from pathlib import Path

import numpy as np
import torch

from research import stream_excerpt_data as data
from research import train_stream_illustrate as prior
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

AUDIT = Path("evidence/stream-v1/excerpts/first-attempt.json")
ORIGINAL = Path(".local/stream-v1/equisymbol-excerpt-fit.log")
OLD = "657478f073b4414b5e2f6833b9336cefabf93f6045bbe5d8a63927ae50a1d178"
FIRST = "6a343a812db6fdb59eb04f01cf18ded2c8fec73414c91062c5576c673d0da4b2"


def main():
    t = perf_counter()
    cg = cpu()
    assert __debug__ and not AUDIT.exists() and sha(ORIGINAL) == FIRST
    src = ORIGINAL.read_text()
    assert 'assert result["padded"] == manifest["order"]["padded_actions"]' in src
    assert "code=exited/status=1" in src and "Memory swap peak: 0B" in src
    info = read(data.FILE)
    assert sha(data.FILE) == "7fe336f15d9eb225f1696c4c3ee1bcd69d6f30f7ee91496f55f59cbf76cf73e3"
    fit = data.Data()
    ink = torch.arange(info["images"])[:, None]
    ids = fit.groups(1)
    table = hashlib.sha256()
    count = work = micro = lower = affected = steps = targets = 0
    for g in ids:
        whole = ((int(fit.lengths[g].max()) + 7) // 8) * 8
        count += len(g) * whole
        here = 0
        pieces = list(fit.chunks(g))
        assert np.array_equal(np.concatenate(pieces), g)
        for rows in pieces:
            batch, *_ = prior.batch(fit, rows, ink, torch.device("cpu"))
            size = batch.ids.numel()
            assert len(rows) == len(batch.ids) and 0 < size <= 8192 and size <= whole * len(rows)
            lower += int(fit.lengths[rows].sum())
            targets += batch.target.numel()
            micro += 1
            here += size
            table.update(np.asarray([*batch.ids.size(), batch.target.numel()], "<u4").tobytes())
        if here < whole * len(g):
            assert len(pieces) > 1
            affected += 1
        steps += int(len(pieces) > 1)
        work += here
    assert len(ids) == info["order"]["updates"] and count == info["order"]["padded_actions"]
    assert lower == info["positions"] and targets == info["supervised"] and lower <= work < count
    result = dict(
        updates=len(ids),
        split_groups=steps,
        affected_groups=affected,
        micro=micro,
        padded=work,
        upper=count,
        saved=count - work,
        positions=lower,
        supervised=targets,
        shapes=table.hexdigest(),
    )
    assert not (data.source.HERE / "reader.safetensors").exists()
    write(
        AUDIT,
        dict(
            attempt=dict(
                exit_code=1,
                trainer=OLD,
                log=FIRST,
                planned_updates=len(ids),
                optimizer_returned=True,
                schedule_and_supervised_checked=True,
                weights_written=False,
                seconds=1680.739,
                cpu_s=1675.182,
                swap_bytes=0,
            ),
            data=sha(data.FILE),
            verifier=sha(__file__),
            constructor=sha(prior.__file__),
            replay=result,
            cpu=receipt(cg, t),
        ),
    )
    print(result, sha(AUDIT))


if __name__ == "__main__":
    main()
