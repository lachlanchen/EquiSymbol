"""Check the independent public installation, without a language backend."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from research import check_serve
from . import study as s
from .study import c

LIST = Path("ilm-workbench-files.txt")
ADDITIONS = [
    "equisymbol/named_forms.py",
    "equisymbol/visual_dialogue/named_drawings.py",
    "equisymbol/workbench.py",
    "equisymbol/ilm_ui/reading_tools.js",
    "equisymbol/ilm_ui/reading_tools.css",
    str(s.M / "reader.json"),
    str(s.M / "reader.safetensors"),
    str(LIST),
]
PROBE = check_serve.PROBE.replace(
    "combos=0",
    """from equisymbol import workbench,named_forms
binding=named_forms.Quotes()
assert len(binding.book.entries)==1628
assert sum(p.numel() for p in binding.reader.net.parameters())>0
combos=0""",
).replace(
    "    combos+=1",
    """    for mode in (True,False):
        code=workbench.controls(js,named=mode)
        assert b'function toolRequest(' in code
        combos+=1""",
)


def main(pin):
    t = c.start()
    d = s.read("fit", pin)
    c.check(s.M / "reader.json", d["package"])
    c.check(s.M / "reader.safetensors", d["state"])
    names = {*check_serve.install(), *map(Path, ADDITIONS)}
    assert LIST.read_text().splitlines() == sorted("/" + str(p) for p in names)
    assert all(not p.is_symlink() and p.is_file() for p in names)
    files = c.pins(names)
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        for p in names:
            out = root / p
            out.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, out)
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH="",
            CUDA_VISIBLE_DEVICES="-1",
        )
        raw = subprocess.check_output(
            [sys.executable, "-B", "-c", PROBE], env=env, cwd=root
        )
        info = json.loads(raw.splitlines()[-1])
        assert all(p in files for p in info["imports"].values())
        assert info["combinations"] == 16
    c.verify(files)
    print(
        c.save(
            s.path("installation"),
            dict(
                checks=info,
                files=len(files),
                project_bytes=sum(p.stat().st_size for p in names),
                fit=pin,
                language_weights_loaded=False,
                bindings=files
                | c.pins([s.R / "checkout.py", "research/check_serve.py"]),
                cost=c.cost(t),
            ),
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
