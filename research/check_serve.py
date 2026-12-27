"""Check the reader using only its public file list and installed dependencies.

No CUDA or language weights are needed. Hard links exist only for the life of
the check. Edition-specific private files are excluded from this installation.
"""

from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory

from research.visual_dialogue import common as c

LIST = Path("ilm-serve-files.txt")
OUT = c.BASE / "one-reader" / "installation.json"

PROBE = r"""
import json
import sys
from pathlib import Path
from itertools import product
from equisymbol import serve, writing_table, glyph_table, paired_reader
from equisymbol import open_volume, compiled_ink
from equisymbol.visual_dialogue import page_rhythm
from equisymbol import glyph_page
import equisymbol
root=Path.cwd()
assert Path(equisymbol.__file__).resolve().is_relative_to(root)
d=serve.table.desk
d.read_card(d.CARD,d.RELEASE)
model=page_rhythm.Model.load(serve.table.LAYOUT,serve.table.RHYTHM)
fragment=glyph_page.public_detector()
combos=0
for book,course,experimental in product((False,True),repeat=3):
    js=serve.table.script(book)
    if experimental:
        js=writing_table.controls(js)
    js=serve.read_together.script(glyph_table.script(js))
    if course:
        js=serve.lesson_room.interface(js)
    assert js.count(b"function spanControls(")==1
    combos+=1
local={}
for name,m in list(sys.modules.items()):
    if name.split('.')[0] not in ('equisymbol','research','radial'): continue
    if not getattr(m,'__file__',None): continue
    local[name]=str(Path(m.__file__).resolve().relative_to(root))
print(json.dumps(dict(combinations=combos,camera=sum(t.numel() for t in fragment.parameters()),
    spacing=len(model.weight)+1,imports=local)))
"""


def install():
    rows = LIST.read_text().splitlines()
    assert rows == sorted(set(rows)) and "/" + str(LIST) in rows
    files = {}
    for line in rows:
        if not line.startswith("/") or "*" in line:
            raise ValueError("Expected a simple file list")
        f = PurePosixPath(line[1:])
        if (
            f.is_absolute()
            or not f.parts
            or any(
                v.startswith(".") or v in {"artifacts", "private-records"}
                for v in f.parts
            )
        ):
            raise ValueError("Only named public paths are allowed")
        p = Path(f)
        if not p.is_file() or p.is_symlink() or p.resolve() != Path.cwd() / p:
            raise ValueError(f)
        files[p] = c.sha(p)
    return files


def check(files):
    root = Path(".local/stream-v1")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        for p in files:
            target = Path(temp) / p
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, target)
        env = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH="",
            HF_HUB_OFFLINE="1",
            CUDA_VISIBLE_DEVICES="-1",
        )
        raw = subprocess.check_output(
            [sys.executable, "-B", "-c", PROBE], env=env, cwd=temp
        )
        result = json.loads(raw.splitlines()[-1])
        assert all(Path(p) in files for p in result["imports"].values())
        paths = sorted(set(result.pop("imports").values()))
        return dict(
            **result,
            modules=len(paths),
            module_sha256=sha256("\n".join(paths).encode()).hexdigest(),
        )


def main():
    t = c.start()
    if OUT.exists():
        raise FileExistsError(OUT)
    files = install()
    result = check(files)
    assert files == install()
    out = dict(
        **result,
        files=len(files),
        bytes=sum(p.stat().st_size for p in files),
        bindings={str(p): h for p, h in files.items()}
        | {str(Path(__file__).resolve().relative_to(Path.cwd())): c.sha(__file__)},
        loaded_backbone=False,
        cost=c.cost(t),
    )
    OUT.parent.mkdir(exist_ok=True)
    print(c.save(OUT, out), result)


if __name__ == "__main__":
    main()
