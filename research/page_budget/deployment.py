"""Make one isolated copy by hard links and expose only the public model assets."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from research.sightline import checkout
from research.train_stream_corpus import energy
from . import study as s
from .study import c

DEST = s.W / "client"
LAUNCH = """
import json
from pathlib import Path
import sys
a,b,c,d=sys.argv[1:]
result=read(Path(a),json.loads(Path(b).read_bytes())["question"],Path(c),Path(d))
Path(d,"run.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
"""


def main(pin):
    t = s.begin("edition", True)
    roster = s.read("data", pin)
    items = checkout.list_files(s.L.read_text())
    client = s.R / "client.py"
    paths = [checkout.PAGE, s.PUBLIC / "result.json", s.PUBLIC / "in.eqg"]
    bound = s.bind(
        s.path("data"),
        s.R / "deployment.py",
        client,
        "research/sightline/checkout.py",
        "research/train_stream_corpus.py",
        *items,
        *paths,
    )
    c.check(s.BASE, roster["bindings"][str(s.BASE)])
    assert not DEST.exists()
    with TemporaryDirectory(dir=s.W) as w:
        root = Path(w).resolve()
        for p in items:
            c.check(p, roster["bindings"][str(p)])
            dst = root / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, dst)
        assert not (root / ".local").exists()
        tick = perf_counter()
        setup = checkout.run(root, "equisymbol.setup_sightline")
        assert setup["result"]["alphabet"] == "linked"
        prepare = perf_counter() - tick
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("EQUISYMBOL_ILM_ROOT", "PYTHONPATH")
        }
        env.update(
            TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"
        )
        a = energy([0])
        start = perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-c",
                client.read_text() + LAUNCH,
                *(str(p.resolve()) for p in paths),
                str(DEST.resolve()),
            ],
            check=True,
            cwd=root,
            env=env,
        )
        wall = perf_counter() - start
        b = energy([0])
        result = json.loads((DEST / "run.json").read_bytes())
        assert result["threads"] == 1
        assert all(
            bound[p] == h and Path(p) in items for p, h in result["project"].items()
        )
        result.pop("about")
    archived = {
        p.relative_to(DEST).as_posix(): c.sha(p) for p in DEST.rglob("*") if p.is_file()
    }
    s.publish(
        "edition",
        t,
        bound,
        model=pin,
        files=archived,
        setup_s=prepare,
        subprocess_s=wall,
        samples=[a, b],
        joules=s.electricity(a, b),
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
