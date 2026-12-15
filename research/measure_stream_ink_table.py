"""Price the optical count lookup separately on every development input. No labels."""

from pathlib import Path
import sys
from time import perf_counter
import numpy as np

from research import train_stream_count_titles as trained
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

data = trained.data
OUT = data.PUB / "lookup.json"


def main(pin):
    begin = perf_counter()
    root = cpu()
    if OUT.exists():
        raise FileExistsError(OUT)
    fit = trained.authenticate(pin)
    census = read(data.PUBLIC)
    assert sha(data.PUBLIC) == fit["census"]
    with np.load(data.bank.DIR / "dev.npz", allow_pickle=False) as g:
        width = g["row"][:, :2]
        stream = g["cells"]
    with np.load(data.HOME / "features.npz", allow_pickle=False) as g:
        features = g["features"][-1]
    with np.load(data.bank.DIR / "palette.npz", allow_pickle=False) as g:
        bank = g["ink"]
    t = perf_counter()
    b = (data.HOME / "counts.bin").read_bytes()
    table = data.reader.Ledger(b)
    loading = perf_counter() - t
    times = []
    n = unseen = 0
    assert len(width) == 103916
    for source, length in width:
        assert source == n
        keys = stream[source : source + length]
        a = bank[keys]
        t = perf_counter()
        measured = table.encode(a)
        times.append(perf_counter() - t)
        assert np.array_equal(measured[:, :256], a) and np.array_equal(measured[:, 256:], features[keys])
        n += int(length)
        unseen += int(measured[:, -1].sum())
    assert n == len(stream) == census["blocks"]["dev"]["occupied"]
    cost = receipt(root, begin)
    assert not cost["swap_bytes"]
    write(
        OUT,
        dict(
            fit=pin,
            source=sha(Path(__file__)),
            n=len(times),
            cells=n,
            unseen=unseen,
            table_bytes=len(b),
            load_seconds=loading,
            total_seconds=sum(times),
            us_per_query=np.percentile(np.array(times) * 1e6, [50, 95]).tolist(),
            cost=cost,
        ),
    )
    print(sha(OUT), sum(times), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
