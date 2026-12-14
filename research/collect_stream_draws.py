"""Count each real draw in the first complete layer of the unchanged schedule once."""

from time import perf_counter
import sys
import numpy as np

from radial import stream_visible_reply as pen
from research import stream_cursive_loop as registered
from research import schedule_stream_visible as plan
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

PUBLIC = plan.data.PUBLIC / "whole-ink"
PRIVATE = plan.data.HERE / "whole-ink"
PROTOCOL = "79e9455890e17d6e7a2612e58464a36a9d9d41bd6f802ef1d65aab919648295a"
LAYER = registered.BATCHES
COUNT = PRIVATE / "first.npy"
SEAL = PUBLIC / "counts.json"
CODE = "research/collect_stream_draws.py"


def admit(rule=PROTOCOL):
    if not __debug__ or rule != PROTOCOL or sha(PUBLIC / "design.md") != rule:
        raise ValueError("Authenticate the whole-ink design")
    jobs = plan.seal(LAYER)
    original = plan.load_table(plan.TABLE, 0)
    assert jobs["stages"][0]["method"] == "all"
    assert jobs["stages"][0]["totals"] == original.describe()
    return original


def count_batch(program, table):
    if program.ndim != 3 or program.shape[-1] != 4:
        raise ValueError("Expect four columns in a padded program")
    flag = program[..., 0]
    keys = program[..., 1][flag == pen.DRAW]
    if keys.size and (keys.min() < 0 or keys.max() >= len(table)):
        raise ValueError("Invalid printed target")
    np.add.at(table, keys, 1)
    return int((flag != pen.IGNORE).sum()), len(keys)


def restore(pin):
    if not __debug__ or sha(SEAL) != pin:
        raise ValueError("Need previously authenticated training census")
    stamp = read(SEAL)
    assert stamp["code"] == sha(CODE) and stamp["protocol"] == PROTOCOL and stamp["schedule"] == LAYER
    assert sha(COUNT) == stamp["sha256"]
    freq = np.load(COUNT, allow_pickle=False)
    assert freq.shape == (plan.data.END,) and freq.dtype == np.int64
    assert freq.min() >= 0 and freq.sum() == stamp["drawn"]
    return freq


def main(rule):
    clock = perf_counter()
    root = cpu()
    if COUNT.exists() or SEAL.exists():
        raise FileExistsError("Do not overwrite training counts")
    layout = admit(rule)
    archive = plan.Archive()
    table = np.zeros(plan.data.END, dtype=np.int64)
    tally = layout.describe()
    seen = np.zeros(archive.base + len(archive.illustrations), np.uint8)
    valid = drawn = 0
    for i, row in enumerate(layout.batch):
        start, num = map(int, (row["p"], row["n"]))
        ids = layout.rows[start : start + num]
        if len(ids) != num or np.any(seen[ids]):
            raise ValueError("Unexpected repeated request")
        seen[ids] = 1
        count = 0
        for lane in (0, 1):
            _, y = archive.pack(layout, i, lane, split="fit")
            _, ghost = layout.half(i, lane)
            if ghost and np.any(y[-1, :, 0] != pen.IGNORE):
                raise ValueError("Unmasked padding case")
            active, paint = count_batch(y, table)
            count += active
            drawn += paint
        assert count == row["active"]
        valid += count
        if (i + 1) % 4096 == 0:
            print(i + 1, valid, drawn, round(perf_counter() - clock, 1), flush=True)
    assert seen.sum() == tally["requests"] == 8396580
    assert table.sum() == drawn and valid == tally["actions"] == 634132504
    assert not table[0xD800:0xE000].any() and not table[0x110000:].any()
    sub = table[:0xD800].sum() + table[0xE000:0x110000].sum()
    assert sub == drawn
    PRIVATE.mkdir(exist_ok=True, parents=True)
    with COUNT.open("xb") as f:
        np.save(f, table, allow_pickle=False)
    cost = receipt(root, clock)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    record = dict(
        protocol=rule,
        schedule=LAYER,
        allocation=tally,
        drawn=drawn,
        keys=int(np.count_nonzero(table)),
        sha256=sha(COUNT),
        code=sha(CODE),
        cost=cost,
    )
    write(SEAL, record)
    print(sha(SEAL), record, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
