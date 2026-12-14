"""Measure a fresh camera through the first complete physical stream."""

from time import perf_counter
from pathlib import Path
from hashlib import sha256
import json
import sys


def restore(mode):
    if mode == "original":
        from radial.stream_open_print import OpenPrint

        return OpenPrint.load(illustrated=True)
    if mode not in ("compact", "line"):
        raise ValueError("Invalid camera mode")
    from radial.stream_image_input import ImageInput

    return ImageInput.load(illustrated=True, compact=mode == "compact")


def both(obj, blob, mode):
    snapshot = obj.observe(blob)
    if mode == "original":
        return tuple(snapshot.view(regions=r).visual.strip_labels() for r in (False, True))
    return tuple(snapshot.view(regions=r).visual for r in (False, True))


def modules(model, mode):
    eye = model.reader if mode == "original" else model
    objects = {"camera": eye.camera, "flow": eye.layout, "regions": model.regions.net}
    if model.lens is not None:
        objects.update(lens=model.lens.net, extractor=model.lens.eye)
    seen = set()
    counts = {}
    for k, obj in objects.items():
        params = [p for p in obj.parameters() if id(p) not in seen]
        counts[k] = sum(p.numel() for p in params)
        seen.update(map(id, params))
    return counts


def main(mode, key):
    t0 = perf_counter()
    opened = set()
    root = Path.cwd().resolve()

    def visit(event, args):
        if event == "open" and isinstance(args[0], str):
            path = Path(args[0])
            if not path.is_absolute():
                path = root / path
            if path.is_relative_to(root):
                path = path.relative_to(root)
                if path.parts and path.parts[0] in {"models", "evidence"}:
                    opened.add(str(path))

    sys.addaudithook(visit)
    import cv2
    import torch

    cv2.setNumThreads(1)
    assert torch.get_num_threads() == 1 and __debug__
    if mode != "original":
        from radial.stream_codec import StreamCodec
        from radial.stream_raster import Tiles

        def banned(*a, **kw):
            raise RuntimeError("Unexpected language or rendering dependency")

        StreamCodec.__init__ = StreamCodec.load = StreamCodec.project = banned
        Tiles.__init__ = Tiles.load = banned
    blob = sys.stdin.buffer.read()
    assert sha256(blob).hexdigest() == key
    begin = perf_counter()
    obj = restore(mode)
    mid = perf_counter()
    pair = both(obj, blob, mode)
    end = perf_counter()
    peak = int(Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0]) * 1024
    # Some extension modules open weight files outside the Python audit hook.
    # Independently inventory them by construction, including shared weights.
    from radial.stream_unlabelled_reader import CAMERA
    from radial.stream_open_print import DIRECTORY
    from radial.read_lines import materials
    from radial.stream_selection_base import CARD

    base = Path("models/glyph-stream")
    needed = {
        str(base / f)
        for f in (
            "vision.json",
            "alphabet.json",
            "line.safetensors",
            "compass.safetensors",
            "layout.safetensors",
            "flow/boundary.safetensors",
        )
    }
    needed.update(str(p) for p in materials("print"))
    needed.add(str(DIRECTORY / "regions.safetensors"))
    if mode != "line":
        needed.update([str(DIRECTORY / "reader.safetensors"), str(CAMERA)])
    if mode == "original":
        palette = Path(json.loads(CARD.read_bytes())["assets"]["palette"])
        needed.update([str(palette), str(palette.parent / "palette.bin"), str(base / "bytes.json")])
    else:
        assert not any(Path(k).name in ("bytes.json", "palette.bin") for k in opened)
    needed.update(k for k in opened if k.startswith("models/"))
    assert all(Path(k).is_file() for k in needed)
    parameters = modules(obj, mode)
    files = {
        k: dict(size=Path(k).stat().st_size, sha256=sha256(Path(k).read_bytes()).hexdigest())
        for k in sorted(needed)
    }
    print(
        json.dumps(
            dict(
                mode=mode,
                key=key,
                loaded=sorted(opened),
                files=files,
                model_bytes=sum(v["size"] for v in files.values()),
                parameters=parameters,
                total_parameters=sum(parameters.values()),
                fingerprints=[v.fingerprint for v in pair],
                high_water=peak,
                through_first=end - t0,
                load=mid - begin,
                first=end - mid,
            )
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
