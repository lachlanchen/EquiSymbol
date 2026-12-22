"""Make a second set of decisions on the publisher's ten options."""

from __future__ import annotations
import sys
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from research.writing_phrases import choices as old
from . import free as e, frozen, study as s
from .free import prior, machine, c, job

ROOT = s.W / "offered"


def panel(folder, nets, books, sheet, letters, split, f):
    label = prior.name(split, f)
    earlier = frozen.read(label)
    now = machine.now()
    ids, slots = old.archive_options(sheet, letters, f, books[f])
    group = old.ordered_rows(sheet)
    start = machine.now()
    marks, weight, scores = e.predict(
        nets, books, f, sheet["x"][f], (ids[group], slots[group])
    )
    after = machine.now()
    if not np.array_equal(marks, earlier["marks"]) or not np.array_equal(
        weight, earlier["weight"]
    ):
        raise ValueError("Irreproducible answer")
    idx = old.choice(scores)
    image = sheet["address_" + s.FACES[f]][group[:, None], idx]
    np.savez(
        folder / label, index=idx, pictures=image, scores=scores, ids=ids, slots=slots
    )
    hi = scores.max(-1, keepdims=True)
    return dict(
        read_s=after - start,
        total_s=machine.now() - now,
        covered=int((slots >= 0).sum()),
        options=slots.size,
        free_check=idx.size,
        ties=(((scores == hi).sum(-1) > 1).sum(0)).tolist(),
        unavailable=np.isneginf(hi[:, :, 0]).sum(0).tolist(),
    )


def main(pin):
    t = s.begin("choices", True)
    b, paths, bank, bundle = frozen.admit(pin)
    if ROOT.exists():
        raise FileExistsError(ROOT)
    b |= s.bind(s.R / "choices.py", s.previous.D / "choices.py")
    metrics = {}
    with TemporaryDirectory(dir=s.W) as w, job(0.94) as owner:
        assert owner.gpus == (0,)
        prior.precision()
        nets, books = e.model(bundle, paths, owner.device)
        folder = Path(w) / "complete"
        folder.mkdir()
        for split in s.SPLITS:
            sheet = prior.held.dataset(bank, split)
            for f in range(2):
                label = prior.name(split, f)
                metrics[label] = panel(
                    folder, nets, books, sheet, bundle["alphabet" + str(f)], split, f
                )
                print(label, metrics[label], flush=True)
        files = {file.name: c.sha(file) for file in folder.iterdir()}
        gpu = owner.usage()
        folder.rename(ROOT)
    s.save(
        "choices", t, b, frozen=pin, panels=metrics, files=files, arms=e.ARMS, gpu=gpu
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
