"""An untrained fixture for the file and interaction checks. No quality assessment."""

from pathlib import Path
import torch
from radial import build_chronicle as c, build_form_reader as f, build_stroke_camera as v
from radial.form_selector import Selector
from radial.stream_stroke_recurrence import Strokes


def fixture():
    torch.set_num_threads(1)
    torch.manual_seed(715)
    dir = Path(".local/stream-v1/ancient/chronicle/reader/")
    parts = dict(
        net=f.export(Selector().eval()),
        split=dict(state=c.b64(bytes(34276 * 4)), kernel=c.b64(c.compile_filter())),
        camera=dict(
            eye=v.export(Strokes().eval()),
            counts=[1] * 5,
            vectors=c.pack(bytes(5 * 512)),
            address=list(range(5)),
            kind=[["head"]] * 5,
            cutoff=None,
            criteria=False,
        ),
    )

    data = c.release(
        dict(
            plates="04e93f00b013ef56c5eedaadf4d188fa5b2eb81f743e90f57e6b39794c8b04bb",
            material="0b1c58b68a23608f29025269e2dadf30221d492bced05bf6ffcebe75495a141f",
        ),
        preview=True,
    )
    data.update(parts)
    data.update(
        preview=False, criteria=dict(primary=False), pins=dict(fixture="UNTRAINED / DO NOT DISTRIBUTE")
    )
    doc = c.render(data).replace(
        b"<body>",
        b'<body><div style="position:fixed;z-index:9999;pointer-events:none;top:0;left:0;background:#cc5265;color:white">PRIVATE UI FIXTURE. UNTRAINED.</div>',
        1,
    )
    (dir / "fixture.html").write_bytes(doc)
    print("local QA only", len(doc), flush=True)


if __name__ == "__main__":
    fixture()
