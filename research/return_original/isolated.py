"""Run the new reader in the installed tree with only the earlier public questions."""

from pathlib import Path
import json
import sys
from time import perf_counter
import cv2
import torch
from equisymbol import read_original
from operate import run, clock


def main(directory):
    folder = Path(directory)
    assert not list(Path("evidence").rglob("targets.json"))
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    t = perf_counter()
    with read_original.opened() as model:
        start = clock()
        result = run(folder, model)
        assert not any(
            x.in_use for x in model._desk.photo.panel.deltas.values() if x is not None
        )
        end = clock()
        result.update(
            restore_s=start - t,
            installed_s=end - start,
            about=model.about,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
    (folder / "run.json").write_text(
        json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
