"""Optical and transport fixtures independent of the held study and the fitting process."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
import math
import torch
from equisymbol.visual_dialogue import ink, reading
from research.point_and_read import study as s
from . import export as e


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    output = e.FIXTURE
    torch.manual_seed(12)
    net = s.m.Net().eval()
    assert (output / "eye.bin").read_bytes() == e.weights(net)
    with TemporaryDirectory(dir=output) as tmp:
        d = Path(tmp)
        items = []
        for sample in [
            "请把馬的甲骨文和金文原图给我。",
            "Please draw the seal script of 馬, then its early bronze form.",
            "Can you show both original pictures of 日? I need a bronze form after the oracle bone version. Thanks.",
        ]:
            for k in range(7):
                raw = ink.snapshot(sample, damage=k)
                img = raw.convert("L")
                view = s.m.unroll(raw)
                x = torch.from_numpy(view.ink)[None]
                a, b = net(x)
                pred = torch.cat((a, b), dim=-1)
                i = str(len(items))
                (d / f"{i}.grey").write_bytes(img.tobytes())
                (d / f"{i}.plane").write_bytes(view.ink.tobytes())
                (d / f"{i}.pred").write_bytes(pred.numpy().tobytes())
                items.append(
                    dict(
                        i=i,
                        text=sample if not k else None,
                        w=img.width,
                        h=img.height,
                        shear=view.shear,
                    )
                )
        (d / "cases.json").write_text(json.dumps(items, ensure_ascii=False))
        p = run(
            ["node", "research/atlas_browser/parity.mjs", str(d)],
            capture_output=True,
            text=True,
            timeout=68,
        )
        if p.stderr:
            print(p.stderr)
        print(p.stdout[-750:])
        p.check_returncode()
        verdict = json.loads(p.stdout)
        assert verdict["typed"] == 3 and verdict["shots"] == len(items)
        assert verdict["same"] == len(items) and verdict["diff"] < 1e-4
        assert math.isfinite(verdict["err"])
        assert verdict["err"] < 1e-4
        reply = reading.opaque((d / "transport.eqg").read_bytes())
        book = s.atlas.Atlas()
        tab = s.prior.table(book, "馬")
        assert [q.digest for q in reply.cells] == [r.ink.digest for r in tab.rows]
        print("Native marks read", len(reply.cells))


if __name__ == "__main__":
    main()
