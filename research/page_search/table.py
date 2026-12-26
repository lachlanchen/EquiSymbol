"""Check the combined short installation, leaving all private sources outside it."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from research.sightline import checkout
from research.reading_field import fetch
from research.visual_dialogue import common as c
from . import study as s, delivery as d

LIST = Path("ilm-table-files.txt")
MORE = (
    "reading_table.py",
    "study_reader.py",
    "visual_dialogue/entry_vision.py",
    "visual_dialogue/page_phase.py",
    "visual_dialogue/page_rhythm.py",
    "visual_dialogue/reference_action.py",
    "ilm_ui/entry.css",
    "ilm_ui/entry.js",
    "ilm_ui/spacing.css",
    "ilm_ui/spacing.js",
)


def listing():
    prefix = set(d.LIST.read_text().splitlines())
    return (
        "\n".join(
            sorted(
                prefix
                | {"/equisymbol/" + n for n in MORE}
                | {"/" + str(LIST), "/models/glyph-stream/page-rhythm/layout.json"}
            )
        )
        + "\n"
    ).encode()


CHECK = """
import json,sys
from equisymbol import reading_table as t, open_volume as v
from equisymbol.visual_dialogue import reading,layout
from PIL import Image
from types import SimpleNamespace
for illustrated in (False,True):
    src=t.script(illustrated).decode()
    assert ('function attachSearch' in src)==illustrated
    assert src.count('function entrySources')==src.count('function showSpacing')==1
im=Image.new('RGB',(720,480),'white')
for y in range(10,460,28):
    for x in range(10,705,26):
        im.paste((6,7,8),(x,y,x+16,y+17))
def take(payload):
    return reading.take(layout.Page.take(v.ink.photo(payload),()))
item,route=t.show(SimpleNamespace(inspect=take),take(v.png(im)))
assert route.recover(item.picture()).tobytes()==im.tobytes()
detector=t.page_rhythm.Model.load(t.LAYOUT,t.RHYTHM)
projected,inv,info=detector.read(im)
assert len(detector.weight)==40
assert inv is None or inv.recover(projected).tobytes()==im.tobytes()
assert not any(m=='research' or m.startswith('research.') for m in sys.modules)
print(json.dumps(dict(before=im.size,shown=item.picture().size,weights=v.hashfile(v.PATH))))
"""


def main(release, pdf):
    start = s.begin("table")
    base = s.read("delivery", release)
    article = s.read("pdf", pdf)
    assert article["delivery"] == release and d.LIST.read_bytes() == d.listing()
    lines = listing()
    files = [p for p in checkout.list_files(lines.decode()) if p != LIST]
    assert all(p.is_file() and not p.is_symlink() for p in files)
    package = s.bind(
        s.path("delivery"),
        s.path("pdf"),
        s.R / "table.py",
        "research/sightline/checkout.py",
        *files,
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp).resolve()
        for p in files:
            out = root / p
            out.parent.mkdir(exist_ok=True, parents=True)
            os.link(p, out)
        (root / LIST).write_bytes(lines)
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
        import json

        run = subprocess.check_output(
            [sys.executable, "-c", CHECK], env=env, cwd=root, text=True
        )
        result = json.loads(run.strip().splitlines()[-1])
        assert result["weights"] == base["weights"]
        # Setup shares the pinned alphabet; no paper, training input or
        # separate checkpoint is supplied with the short installation.
        local = root / ".local"
        alphabet = local / "multimodal/base/tokenizer.json"
        assert alphabet.is_symlink() and alphabet.samefile(
            fetch.SOURCE / "tokenizer.json"
        )
        assert {x for x in local.rglob("*")} == {
            local / "multimodal",
            alphabet.parent,
            alphabet,
        }
        result.update(alphabet=c.sha(alphabet))
    digest = c.install(LIST, lambda f: f.write(lines))
    s.publish(
        "table",
        start,
        package | s.bind(LIST),
        listing=digest,
        pdf=pdf,
        delivery=release,
        installed=len(files) + 1,
        bytes=sum(p.stat().st_size for p in files) + len(lines),
        check=result,
        scope="Short installation, real alphabet, no generation or private data",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
