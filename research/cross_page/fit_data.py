"""Run the unchanged printed reader over the complete training collection."""

from collections import Counter
from time import perf_counter
import sys

import numpy as np
from rapidfuzz.distance import LCSseq
import torch

from equisymbol import cross_page as net
from research.reading_navigation import course as original, passages
from . import study as s
from .study import c, nav
from .reserve import unpack

SHARED = [
    s.R / "fit_data.py",
    s.R / "reserve.py",
    s.R / "fixture.py",
    "equisymbol/cross_page.py",
    "equisymbol/ink_span/interval.py",
    *original.SOURCES,
]
SIZE = net.SIZE
SLOTS = 4
BATCH = 96
# FP32 teacher, IEEE half storage. Padded entries have no gradient.
TABLE = np.dtype(
    [
        ("data", "<f2", (SLOTS, SIZE)),
        ("labels", "<f4", (SLOTS, 3)),
        ("start", "<i2", SLOTS),
        ("stop", "<i2", SLOTS),
    ]
)


def start():
    torch.manual_seed(s.SEED)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 4090 D"
    assert torch.get_default_dtype() == torch.float32
    torch.cuda.reset_peak_memory_stats()
    return nav.o.s.energy()


def stop(initial):
    torch.cuda.synchronize()
    board = nav.o.s.measure(initial)
    assert board["allocated"] <= 23 << 30
    return board


def group(table):
    # Keep groups together. Pad only the dummy final slots without exposing labels.
    n = (table["q"] != 0).sum(1) + (table["x"] != 0).sum(2).max(1) + 3
    order = np.argsort(n, kind="stable")
    for i in range(0, len(table), BATCH):
        yield order[i : i + BATCH]


def batch(x, ordinals):
    # Deliberately accepts the page and question views only.
    full = x["x"][ordinals]
    questions = x["q"][ordinals]
    a, b = np.nonzero(full[:, :, 0])
    starts = questions[a]
    raw = full[a, b]
    p = np.count_nonzero(raw, axis=1)
    q = np.count_nonzero(starts, axis=1)
    total = p + q + 3
    width = (int(total.max()) + 7) // 8 * 8
    seq = np.zeros((len(a), width), dtype=np.int64)
    seq[:, 1 : 1 + min(width - 1, 80)] = starts[:, : width - 1]
    j = np.arange(min(width, 224))
    # Avoid overwriting the question with any padded cell.
    ok = j[None, :] < p[:, None]
    u, v = np.nonzero(ok)
    seq[u, q[u] + 2 + v] = raw[u, v]
    assert int(np.count_nonzero(seq)) == int((p + q).sum())
    return seq, total, q, int(max(p)), a, b


def match(rows, indices, row, col):
    hints = []
    for i in indices:
        sample = rows[i]
        func = passages.overlap(unpack(sample["q"]))
        hints.extend(func(unpack(line)) for line in sample["x"] if line[0])
    assert len(hints) == len(row) == len(col)
    return np.asarray(hints, dtype="<f4")


def supervision(window, answer, first, end):
    assert 0 <= first < end <= min(len(window), first + net.LIMIT) and len(answer)
    proposal = window[first:end]
    return (
        int(proposal == answer),
        int(answer in window),
        2 * LCSseq.similarity(answer, proposal) / (len(answer) + len(proposal)),
    )


def annotate(rows, ids, pos, col, first, last, info, out):
    for a, j, left, right, choice in zip(pos, col, first, last, info, strict=True):
        i = ids[a]
        row = rows[i]
        window = unpack(row["x"][j])
        answer = unpack(row["y"])
        label = supervision(window, answer, left, right)
        assert bool(label[1]) == bool(row["starts"][j].any())
        out[i]["start"][j] = left
        out[i]["stop"][j] = right
        out[i]["data"][j] = choice
        out[i]["labels"][j] = label


@torch.inference_mode()
def run(teacher, rows, stamp):
    room = original.base()
    basis = original.state(teacher, room)
    initial = c.digest(basis.cpu().numpy().tobytes())
    pre = nav.read("preflight", stamp)
    # The earlier convolution ran with the default cuDNN TF32 flag.
    # Verify its exact original basis separately. Score the new course and
    # its control with FP32 for both convolution and matrix multiplication.
    assert not torch.backends.cudnn.allow_tf32
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=True):
        old = original.state(teacher, original.base())
        confirmed = c.digest(old.cpu().numpy().tobytes())
    assert confirmed == pre["basis"], (initial, confirmed, pre["basis"])
    delta = float((old - basis).abs().max())
    assert delta < 0.1 and not torch.backends.cudnn.allow_tf32
    del old
    lang = room.reader.language.eval().requires_grad_(False)
    required = dict(
        total=sum(p.numel() for p in room.reader.parameters()),
        directions=lang.directions.numel(),
        basis=basis.numel(),
    )
    assert len(rows) == teacher["rows"] == 136557
    start_time = perf_counter()
    assignments = np.zeros(len(rows), dtype="i4")
    counts = Counter()

    def write(f):
        f.truncate(len(rows) * TABLE.itemsize)
        f.flush()
        out = np.memmap(f.name, mode="r+", dtype=TABLE, shape=(len(rows),))
        for step, tags in enumerate(group(rows)):
            assignments[tags] += 1
            seq, n, q, cols, a, j = batch(rows[["q", "x"]], tags)
            hint = match(rows, tags, a, j)

            def put(v):
                return torch.from_numpy(v).to(room.device, non_blocking=True)

            proposed = net.encode(
                lang, basis, put(seq), put(n), put(q), cols, put(hint)
            )
            info = proposed.summary.half().cpu().numpy()
            first = proposed.start.cpu().numpy()
            last = proposed.stop.cpu().numpy()
            assert np.isfinite(info).all()
            annotate(rows, tags, a, j, first, last, info, out)
            counts["calls"] += 1
            counts["windows"] += len(a)
            counts["marks"] += int(n.sum() - 3 * len(a))
            counts["presented"] += int(seq.size)
            if step % 64 == 0:
                print(
                    step,
                    counts["windows"],
                    round(perf_counter() - start_time, 2),
                    flush=True,
                )
        assert (assignments == 1).all()
        out.flush()
        del out

    path = "training.bin"
    digest = c.install(s.W / path, write)
    seconds = perf_counter() - start_time
    restored = np.memmap(s.W / path, dtype=TABLE, mode="r", shape=(len(rows),))
    live = restored["stop"] > 0
    assert np.array_equal(live, rows["x"][:, :, 0] != 0)
    assert int(live.sum()) == counts["windows"] == 542891
    labels = np.array(restored["labels"])
    assert int((labels[:, :, 1] > 0).any(1).sum()) == teacher["exact"] == 28637
    return dict(
        seconds=seconds,
        reader=required,
        bindings_pre=stamp,
        descriptors=net.SIZE,
        groups=len(rows),
        counts=counts,
        correct_windows=int(labels[:, :, 0].sum()),
        correct_groups=int(labels[:, :, 0].max(1).sum()),
        supported_groups=teacher["exact"],
        storage_bytes=TABLE.itemsize * len(rows),
        storage="float16",
        precision="float32",
        basis=initial,
        original_basis=confirmed,
        max_basis_change=delta,
        files={path: digest},
    )


def main(reserved, pre):
    from . import fixture

    t, b = s.begin(
        "features", s.path("reserve"), nav.path("preflight"), *SHARED, gpu=True
    )
    frozen = s.read("reserve", reserved)
    assert frozen["teach"] == s.TEACH and frozen["previous"] == s.PREVIOUS
    checks = fixture.all_checks()
    teacher, rows, _ = s.lessons()
    initial = start()
    report = run(teacher, rows, pre)
    board = stop(initial)
    s.publish(
        "features",
        t,
        b,
        check=checks,
        reserve=reserved,
        training=s.TEACH,
        board=board,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
