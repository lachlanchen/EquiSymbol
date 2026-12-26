"""Install only the public mark reader's sparse checkout, then use the CLI offline."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

from research.visual_dialogue import common as c
from research.sightline import checkout
from research.page_search import table
from . import study as s

LIST = Path("ilm-marks-files.txt")
EXTRA = (
    "glyph_page.py",
    "glyph_table.py",
    "visual_dialogue/fragment_page.py",
    "ilm_ui/layers.css",
    "ilm_ui/layers.js",
)
EYE = Path("models/glyph-stream/visual-quotation/layout.safetensors")
DETECTOR = "969a0a4021e1abf45a4f5c805b664cb724b2e6ee8264fe0c3ed3c2d652a746d1"


def listing():
    base = set(table.LIST.read_text().splitlines())
    return (
        "\n".join(
            sorted(
                base
                | {"/equisymbol/" + x for x in EXTRA}
                | {"/" + str(EYE), "/" + str(LIST)}
            )
        )
        + "\n"
    ).encode()


def main(pin):
    t = s.begin("install")
    record = table.s.read("table", pin)
    assert table.LIST.read_bytes() == table.listing()
    c.check(table.LIST, record["listing"])
    c.check(EYE, DETECTOR)
    payload = listing()
    files = [x for x in checkout.list_files(payload.decode()) if x != LIST]
    assert all(p.is_file() and not p.is_symlink() for p in files)
    assert len(files) == record["installed"] + len(EXTRA) + 1
    bound = s.bind(
        table.s.path("table"),
        s.R / "install.py",
        "research/page_search/table.py",
        "research/sightline/checkout.py",
        *files,
    )
    with TemporaryDirectory(dir=s.W) as folder:
        root = Path(folder).resolve()
        for p in files:
            (root / p).parent.mkdir(exist_ok=True, parents=True)
            os.link(p, root / p)
        (root / LIST).write_bytes(payload)
        assert not (root / ".local").exists()
        setup = checkout.run(root, "equisymbol.setup_sightline")
        assert setup["result"]["alphabet"] == "linked"
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("EQUISYMBOL_ILM_ROOT", "PYTHONPATH")
        }
        env.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"
        )
        app = "equisymbol.glyph_page"
        report = {}
        for pic in (checkout.PAGE, c.BASE / "reading-desk/parcel-en-0.png"):
            out = "marks" + str(len(report))
            a = checkout.run(root, app, "pack", str(pic), "--out", out)
            b = checkout.run(root, app, "render", out, "--out", out + ".png")
            assert a["result"] == b["result"]
            z = json.loads(
                subprocess.check_output(
                    [sys.executable, "-c", CHECK, str(pic), out],
                    env=env,
                    text=True,
                    cwd=root,
                )
            )
            assert z["rgb"] == a["result"]["rgb_sha256"]
            report[str(pic)] = dict(
                z,
                words=a["result"]["proposals"],
                fragments=a["result"]["fragments"],
                pack_cli_s=a["seconds"],
                read_cli_s=b["seconds"],
            )
        letters = root / ".local/multimodal/base/tokenizer.json"
        assert letters.is_symlink()
        assert {x for x in (root / ".local").rglob("*")} == {
            letters,
            letters.parent,
            letters.parent.parent,
        }
    digest = c.install(LIST, lambda h: h.write(payload))
    s.publish(
        "install",
        t,
        bound | s.bind(LIST),
        listing=digest,
        base=pin,
        installed=len(files) + 1,
        bytes=sum(p.stat().st_size for p in files) + len(payload),
        checks=report,
        detector=DETECTOR,
    )


CHECK = r"""
import json,sys
from PIL import Image
from pathlib import Path
from equisymbol import glyph_table as g
from equisymbol.visual_dialogue import ink
source=ink.photo(Path(sys.argv[1]).read_bytes())
folder=Path(sys.argv[2])
stream=g.glyph_page.read(folder)
out=Image.open(str(folder)+".png").convert("RGB")
assert source.size==out.size and source.tobytes()==out.tobytes()==stream.render().tobytes()
assert g.upload(g.download(g.reading.take(stream.layers()))).picture().tobytes()==source.tobytes()
assert all(b"eqg-page" in g.script(g.table.script(use)) for use in (True,False))
assert not any(x=="research" or x.startswith("research.") for x in sys.modules)
files={p.name:p.stat().st_size for p in folder.iterdir()}
assert all(k=="page.bin" or k.endswith(".eqg") for k in files)
print(json.dumps(dict(rgb=ink.visual_hash(out),bytes=sum(files.values()),packets=len(files)-1)))
"""


if __name__ == "__main__":
    main(*sys.argv[1:])
