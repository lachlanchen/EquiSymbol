"""Load unlabelled PNGs and the three fixed models. Produce every score before assessment."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import torch

from research import emit_stream_page_quotation as transfer, print_stream_shaped as printset
from research.stream_legend import sha, write

FREEZE = printset.PUBLIC / "freeze.json"
FOLDER = printset.PRIVATE / "outputs"
SCRIPT = "research/emit_stream_shaped.py"


def validate(pin, roster):
    card, rows = transfer.validate(pin, folder=FOLDER, release=FREEZE)
    assert card["enrollment"] == roster and card["script"] == sha(SCRIPT)
    assert card["packet"] == printset.checked(roster)["packet"] and len(rows) == len(
        printset.inputs(roster)
    )
    return card, rows


def main(roster, *fits):
    t = perf_counter()
    if FOLDER.exists() or FREEZE.exists():
        raise FileExistsError("Preserve original replies")
    transfer.fit.data.lens.numerical()
    torch.set_num_threads(1)
    commitments = transfer.bind(fits)
    info = printset.checked(roster)
    rows = printset.inputs(roster)
    _, joint = transfer.lexicon()
    with transfer.fit.job(0.77) as run, TemporaryDirectory(dir=printset.PRIVATE) as tmp:
        assert run.gpus == (0,)
        start = transfer.fit.energy(run.gpus)
        root = Path(tmp)
        with ZipFile(printset.PACKET) as archive:
            result = transfer.emit(
                fits, run.device, rows, root, joint, lambda _, row: printset.resolve(archive, row)
            )
        result.update(
            bindings=commitments,
            enrollment=roster,
            packet=info["packet"],
            script=sha(SCRIPT),
            begin=start,
            end=transfer.fit.energy(run.gpus),
            cost=transfer.fit.resource(t),
        )
        assert result["bindings"] == transfer.bind(fits) and result["cost"]["wall_seconds"] <= 5400
        assert all(result["counts"][k] == len(rows) for k in transfer.KEYS)
        assert result["counts"]["returned_glyphs"] == result["counts"]["anonymous"]
        assert info == printset.checked(roster)
        root.rename(FOLDER)
        write(FREEZE, result)
        print("freeze", sha(FREEZE), result["counts"], result["timing"], result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
