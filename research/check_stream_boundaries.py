"""Independently read back every span, training family, tile, batch and initial parameter."""

import random
from hashlib import sha256
from time import perf_counter
import sys
import numpy as np
import torch
from safetensors.torch import load_file
from research.stream_boundary_data import (
    DIR,
    AUDIT,
    FIT,
    Finder,
    Tiles,
    SEED,
    TRAIN,
    EPOCHS,
    sources,
    sha,
    write,
    verify,
)
from research.stream_shelf import scan, SHELF
from research.stream_spot_data import BATCH
from research.check_stream_spot_data import count_spans
from research.stream_history_pairs import h
from research.emit_stream_inline import cpu, receipt


def pixels():
    with np.load(DIR / "palette.npz") as archive:
        characters = list(map(chr, archive["chars"]))
        images = archive["ink"]
    assert len(set(characters)) == len(characters)
    grid = Tiles.load()
    whole = sha256(b"folio/1")
    tile = np.full((32, 32, 4), 255, dtype="u1")
    for ch, v in zip(characters, images, strict=True):
        channel = grid.tile(ch)
        tile[:, :, :3] = channel[:, :, None]
        # Sum 2x2 boxes using a second implementation of the ink distribution.
        y = (255 - channel.astype("f8")).reshape(16, 2, 16, 2).sum(axis=(1, 3)) / 1020.0
        assert np.array_equal(v, y.ravel().astype("f4"))
        whole.update(sha256(b"\x20\x00\x00\x00" * 2 + tile.tobytes()).digest())
    return characters, whole.hexdigest()


def batch_order(label, lengths, epoch):
    width = ((lengths.astype(np.int64) + 15) // 16) * 16
    rng = random.Random(SEED + epoch)
    schedule = []
    for n in np.unique(width):
        group = np.where(width == n)[0].tolist()
        if label == "fit":
            rng.shuffle(group)
        for i in range(0, len(group), BATCH):
            schedule.append((int(n), group[i : i + BATCH]))
    if label == "fit":
        rng.shuffle(schedule)
    with np.load(DIR / f"{label}{epoch}.npz") as a:
        indices, plan = a["order"], a["shape"]
    offset = 0
    for (n, items), row in zip(schedule, plan.tolist(), strict=True):
        assert row == [n, offset, len(items)] and indices[offset : offset + len(items)].tolist() == items
        offset += len(items)
    assert offset == len(lengths) == len(indices)
    return len(schedule)


def audit(k, letters, held, summary):
    with np.load(DIR / f"{k}.npz") as a:
        pixels, entries, labels = a["cells"], a["row"], a["valid"]
    assert pixels.min() >= 0 and pixels.max() < len(letters)
    offset = label = 0
    vocabulary = set()
    titles = sha256()
    for start in range(0, len(entries), 8192):
        for at, n, question, i, n_spans in entries[start : start + 8192].tolist():
            assert at == offset and i == label and n_spans > 0 and 0 < question <= n <= 256
            s = "".join(letters[j] for j in pixels[at : at + n].tolist())
            assert h(s[:question]) not in held
            addresses = labels[i : i + n_spans].tolist()
            b, e = addresses[0]
            title = s[b : e + 1]
            assert 0 < len(title) <= 96 and addresses == count_spans(s[:question], s[question:], title)
            titles.update(title.encode() + b"\0")
            vocabulary.add(title)
            offset += n
            label += n_spans
    assert (
        offset == len(pixels) == summary["cells"]
        and label == len(labels)
        and len(entries) == summary["questions"]
    )
    schedule = [batch_order(k, entries[:, 1], i) for i in range(EPOCHS if k == "fit" else 1)]
    assert schedule == summary["applications"]
    return vocabulary, dict(
        questions=len(entries),
        spans=len(labels),
        steps=schedule,
        titles=titles.hexdigest(),
        distinct=len(vocabulary),
    )


def main(pin):
    t = perf_counter()
    root = cpu()
    assert not AUDIT.exists() and not FIT.exists()
    r = verify(pin)
    torch.manual_seed(SEED)
    model = Finder()
    model.load_state_dict(load_file(str(DIR / "initial.safetensors")), strict=True)
    torch.manual_seed(SEED)
    for a, b in zip(model.state_dict().values(), Finder().state_dict().values(), strict=True):
        assert torch.equal(a, b)
    chars, digest = pixels()
    assert digest == r["palette"]["pixels"]
    blocked, held, missing = sources()
    bank = {}
    logs = {}
    for k in TRAIN:
        bank[k], logs[k] = audit(k, chars, held, r["scheduled"][k])
        print(k, logs[k], flush=True)
    assert not bank["fit"] & bank["dev"]
    seen = {k: set() for k in TRAIN}
    families = {k: set() for k in TRAIN}
    for name, page in scan(SHELF / "fit.db"):
        word = page.head
        if word not in bank["fit"] and word not in bank["dev"]:
            continue
        assert page.group not in blocked and h(name) not in missing
        kind = "dev" if int(h("illustrated-calibration-v1/" + page.group)[:8], 16) % 20 == 0 else "fit"
        assert word in bank[kind]
        families[kind].add(page.group)
        seen[kind].add(word)
    assert bank == seen and not families["fit"] & families["dev"]
    for s in TRAIN:
        logs[s]["families"] = len(families[s])
        assert len(families[s]) == r["scheduled"][s]["families"]
    write(
        AUDIT,
        dict(inputs=pin, program=sha(__file__), digest=digest, split=logs, resources=receipt(root, t)),
    )
    print("verified", sha(AUDIT), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
