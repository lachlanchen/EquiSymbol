"""Common supervised visual reading data for both question sources."""

from __future__ import annotations
from time import perf_counter
import numpy as np
from research.stream_spot_data import Encoded, TRAIN
from research.stream_boundary_data import CODE
from research.stream_boundary_contexts import collect
from research.stream_question_transfer import PUB, HOME, HOLD, inputs, PANEL, bindings, REGRESSION
from research.stream_teacher_frames import SELECTION
from research.stream_history_pairs import h
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

DIR = HOME / "banks"
BASE = PUB / "common.json"
RULE = "a7861d6cacf0bc32d854fe26ed7ccb676fd9f25a25722ba03237d7dad49d5efa"
DUPLICATES = PUB / "data.json"


def restrictions():
    held = read(HOLD)
    return set(held["families"]), set(held["queries"]) | {h(REGRESSION)}, set(held["unavailable"])


def bound():
    if not __debug__ or sha(PUB / "training.md") != RULE:
        raise RuntimeError("training plan mismatch")
    inputs(SELECTION)
    assert read(PANEL)["bindings"] == bindings()
    return dict(
        recipe=RULE,
        panel=SELECTION,
        exclude=sha(HOLD),
        sources={
            k: sha(k)
            for k in CODE + ["research/stream_transfer_sources.py", "research/stream_teacher_frames.py"]
        },
    )


def save(store, name, alphabet):
    r = np.frombuffer(store.rows, dtype=np.int32).reshape(-1, 5)
    pixels = np.frombuffer(store.positions, dtype=np.int32)
    labels = np.frombuffer(store.valid, dtype=np.int32).reshape(-1, 2)
    assert len(pixels) == r[-1, 0] + r[-1, 1] and len(labels) == r[-1, 3] + r[-1, 4]
    assert (r[:, 4] > 0).all() and pixels.max() < len(alphabet)
    file = DIR / f"{name}.npz"
    assert not file.exists()
    np.savez(file, cells=pixels, row=r, valid=labels)
    return dict(
        questions=len(r),
        cells=len(pixels),
        families=len(store.family),
        categories=store.totals,
        requests=store.seq.hexdigest(),
        longest=int(r[:, 1].max()),
        repeated=int((r[:, -1] > 1).sum()),
        alternatives=int(r[:, -1].max()),
        bank_sha=sha(file),
    )


def verified(pin):
    if not pin or sha(BASE) != pin:
        raise ValueError("unbound common data")
    record = read(BASE)
    assert record["inputs"] == bound() and record["alphabet"] == sha(DIR / "alphabet.json")
    for k in TRAIN:
        assert sha(DIR / f"{k}.npz") == record["splits"][k]["bank_sha"]
    return record


def main():
    t = perf_counter()
    cg = cpu()
    assert not BASE.exists() and not DIR.exists()
    pins = bound()
    blocked, held, missing = restrictions()
    train = {k: Encoded() for k in TRAIN}
    names, stats = collect(train, blocked, held, missing)
    assert not train["fit"].family & train["dev"].family
    assert not blocked & (train["fit"].family | train["dev"].family)
    assert bound() == pins and all(names[c] == i for i, c in enumerate(names))
    DIR.mkdir()
    write(DIR / "alphabet.json", "".join(names))
    splits = {k: save(v, k, names) for k, v in train.items()}
    write(
        BASE,
        dict(
            inputs=pins,
            alphabet=sha(DIR / "alphabet.json"),
            splits=splits,
            **stats,
            resources=receipt(cg, t),
        ),
    )
    data = verified(sha(BASE))
    print("closed", sha(BASE), [r["questions"] for r in data["splits"].values()])


if __name__ == "__main__":
    main()
