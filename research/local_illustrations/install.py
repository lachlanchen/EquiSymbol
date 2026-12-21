"""Install only the CPU edition, build its font index, and replay both public examples."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
import subprocess
import time
from research.sightline.checkout import list_files
from research.pictured_catalogue.desk import QUESTIONS, payload
from . import study as s
from .study import c

SMALL = Path("illustrated-files.txt")


def stage(root):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    paths = list_files(SMALL.read_text())
    assert SMALL in paths
    tree = subprocess.check_output(
        ["git", "ls-tree", "-r", head, "--", *map(str, paths)], text=True
    )
    blobs = {
        name: entry.split()[-1]
        for entry, name in (row.split("\t") for row in tree.splitlines())
    }
    for p in paths:
        assert p.is_file() and not p.is_symlink()
        assert (
            blobs[str(p)]
            == subprocess.check_output(["git", "hash-object", p], text=True).strip()
        )
        (root / p).parent.mkdir(exist_ok=True, parents=True)
        os.link(p, root / p)
    assert not (root / ".local").exists()
    return dict(
        commit=head, files=c.pins(paths), bytes=sum(p.stat().st_size for p in paths)
    )


def main(pin):
    t = s.begin("install")
    desk, b = s.load("desk", pin)
    b.update(c.pins([s.R / "install.py", "research/sightline/checkout.py", SMALL]))
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTHONPATH", None)
    history = []
    with TemporaryDirectory(dir=s.HOME) as tmp:
        root = Path(tmp).resolve()
        stock = stage(root)
        for char, tag in (("水", "water"), ("日", "sun")):
            for k, mode in enumerate(("type", "reverse")):
                ref = Path("local/commons") / tag
                out = root / (tag + mode)
                # The original single-line image and the mobile screenshot are distinct.
                request = ref / "request.png"
                raw = s.HOME / "desk" / request
                assert c.sha(raw) == desk["private_digests"][str(request)]
                assert (
                    raw.read_bytes()
                    == (raw.parent / "reverse/question.png").read_bytes()
                )
                assert c.sha(raw) != desk["private_digests"][str(ref / "reverse.png")]
                args = (
                    ["--image", str(raw.resolve())]
                    if k
                    else ["--text", QUESTIONS[0].replace("水", char)]
                )
                start = time.perf_counter()
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "equisymbol.read_illustrated",
                        *args,
                        "--out",
                        str(out),
                    ],
                    cwd=root,
                    env=env,
                    timeout=1800,
                    stdout=subprocess.PIPE,
                    check=True,
                )
                elapsed = time.perf_counter() - start
                book = ref / mode / "reply.json"
                expected = c.read(
                    s.HOME / "desk" / book, desk["private_digests"][str(book)]
                )
                real = c.read(out / "reply.json")
                for key in (
                    "direction",
                    "status",
                    "title",
                    "stop",
                    "trace",
                    "files",
                    "rows",
                    "fixation",
                ):
                    assert real.get(key) == expected.get(key), key
                assert c.orjson.loads(proc.stdout)["language_model"] is False
                marks = payload(real, out)
                history.append(
                    dict(
                        index=len(history),
                        example=tag,
                        route=mode,
                        output=real["files"].get("answer.eqg"),
                        original_question=real["files"]["question.png"],
                        drawings=len(marks or []),
                        process_s=elapsed,
                    )
                )
                print("public", len(history), round(elapsed, 3), flush=True)
        shape = root / s.original.W / "printed.npz"
        assert shape.exists()
        size = shape.stat().st_size
        assert not list((root / ".local").rglob("*.safetensors"))
    s.publish(
        "install",
        t,
        b,
        desk=pin,
        installation=stock,
        reproduced=history,
        shape_bytes=size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
