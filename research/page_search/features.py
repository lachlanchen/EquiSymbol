"""Recover the image representation before the language stream begins."""

from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import sys

import torch

from equisymbol.visual_dialogue import page_search as p
from research.reading_field import study as device
from research.visual_dialogue import common as c, prepare
from . import project, study as s

ROOT = s.W / "patches"
LEDGER = "patches.jsonl.gz"


def journal(net, fp, data):
    for ix, row, planes in project.planes(data):
        # The three main merger outputs are disjoint by construction.
        # Panel calls use the same singleton shape as the standalone query.
        if row["split"] == "fit":
            out = p.visual(net.model, planes)
        else:
            out = [p.visual(net.model, [x])[0] for x in planes]
        shape = [len(x) for x in out]
        features = torch.cat(out)
        if not (features.dtype == torch.bfloat16 and features.isfinite().all()):
            raise ValueError("Malformed output")
        b = features.cpu().view(torch.uint8).numpy().tobytes()
        assert len(b) == sum(shape) * 2 * p.DIM
        pos = fp[row["split"]].tell()
        fp[row["split"]].write(b)
        yield dict(
            row=ix,
            library=row["library"],
            split=row["split"],
            sizes=shape,
            offset=pos,
            sha256=sha256(b).hexdigest(),
        )
        if (ix + 1) % 256 == 0:
            print(ix + 1, "pages encoded", flush=True)


@contextmanager
def reader(meta, part):
    if part not in ("fit", "panel"):
        raise ValueError("Invalid partition")
    records = [
        r for r in c.consume(ROOT / LEDGER, meta["files"][LEDGER]) if r["split"] == part
    ]
    assert len(records) == (5632 if part == "fit" else 320)
    fd = os.open(c.check(ROOT / part, meta["files"][part]), os.O_RDONLY)
    try:

        def read(k):
            r = records[k]
            size = sum(r["sizes"]) * 2 * p.DIM
            body = bytearray(os.pread(fd, size, r["offset"]))
            if len(body) != size or sha256(body).hexdigest() != r["sha256"]:
                raise ValueError("Visual observation has changed")
            return torch.frombuffer(body, dtype=torch.bfloat16).view(-1, p.DIM)

        yield records, read
    finally:
        os.close(fd)


@torch.inference_mode()
def main(pin):
    t = s.begin("features", True)
    data = s.read("data", pin)
    target = data["positions"] * p.DIM * 2
    if ROOT.exists() or shutil.disk_usage(s.W).free < target + (90 << 30):
        raise OSError("Feature storage unavailable")
    bound = data["bindings"] | s.bind(s.path("data"), s.R / "features.py")
    gpu = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        area = Path(tmp) / "new"
        area.mkdir()
        with (area / "fit").open("xb") as fp, (area / "panel").open("xb") as pp:
            with device.restore(s.old.FOLDER, gpu) as (net, proc):
                prepare.address(proc)
                visual = sum(x.numel() for x in net.model.visual.parameters())
                c.rows(area / LEDGER, journal(net, {"fit": fp, "panel": pp}, data))
            assert fp.tell() + pp.tell() == target
        area.rename(ROOT)
    s.publish(
        "features",
        t,
        bound,
        data=pin,
        files={k: c.sha(ROOT / k) for k in (LEDGER, "fit", "panel")},
        bytes=target,
        positions=data["positions"],
        vision_parameters=visual,
        gpu=gpu,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
