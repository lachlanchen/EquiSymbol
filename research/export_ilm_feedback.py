"""Extract the ink, three-factor printer and weights. No training examples or optimizer."""

from pathlib import Path
import os
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from safetensors.torch import save_file
from radial import stream_print_feedback as printer, stream_written_page as original
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt

FIT = "f9396a21b4ff61ae76f6e9751379d80164d59844764a89a75f974522cd707415"
FILE = original.DOC / "feedback" / "export.json"
FOLDER = Path(".local/stream-v1/ilm/redraw")


def export(folder):
    writer, spec = original.release(FIT)
    view = original.visual.Interpreter.load(spec["replay"])
    text, ink = printer.standard()
    assert text == Path(next(k for k in printer.CARDS if k.name == "alphabet.txt")).read_bytes().decode()
    assert ink.shape == (34840, 256)
    weights = {f"names.{k}": v.detach().cpu().contiguous() for k, v in view.net.state_dict().items()}
    table = {
        "codepoints": torch.tensor(list(map(ord, text)), dtype=torch.int32),
        "palette": ink.contiguous(),
    }
    save_file({**table, **weights}, str(folder / "projection.safetensors"))
    os.link(writer, folder / "writer.safetensors")
    assert sha(folder / "writer.safetensors") == spec["selected"]["weights"]
    return dict(
        files={k.name: dict(sha256=sha(k), bytes=k.stat().st_size) for k in sorted(folder.iterdir())},
        writer=spec["parameters"]["total"],
        names=sum(x.numel() for x in view.net.parameters()),
        palette=len(text),
        distinct=len(set(bytes(x) for x in ink.numpy())),
        bindings=dict(
            terminal=FIT,
            code=sha(Path(__file__)),
            atlas={str(k): v for k, v in printer.CARDS.items()},
            reader=spec["replay"],
        ),
    )


def main():
    t = perf_counter()
    cage = cpu()
    if FOLDER.exists() or FILE.exists():
        raise FileExistsError(FOLDER)
    FOLDER.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FOLDER.parent) as temp:
        root = Path(temp) / "release"
        root.mkdir()
        meta = export(root)
        root.rename(FOLDER)
        write(FILE, dict(**meta, cost=receipt(cage, t)))
        print(sha(FILE), meta["files"], meta["distinct"], meta["names"])


if __name__ == "__main__":
    main()
