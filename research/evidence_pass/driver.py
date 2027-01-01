"""The optional decoder shares the original serial runtime and bitmap adapter."""

from contextlib import contextmanager
import json
import subprocess

from . import study as s
from .study import c, old
from equisymbol.open_reading import bundle
from equisymbol.evidence_pass.bundle import DELTA

ENGINE = "node-runtime.cjs"
SOURCES = [s.R / "node.cjs", s.R / "driver.py"]


@contextmanager
def session(files, meta):
    base = old.read("export", s.EXPORTED)
    args = [
        "node",
        "--experimental-global-webcrypto",
        s.R / "node.cjs",
        old.file(base, bundle.MODEL),
        c.check(s.W / ENGINE, files[ENGINE]),
        json.dumps(base["model"]),
        c.check(s.W / DELTA, files[DELTA]),
        json.dumps(meta),
    ]
    with subprocess.Popen(
        [str(x) for x in args], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        try:
            stats = json.loads(child.stdout.readline())
            if not stats["online"]:
                raise ValueError("Reader not available")

            def ask(record):
                child.stdin.write(json.dumps(record).encode() + b"\n")
                child.stdin.flush()
                raw = child.stdout.readline()
                if not raw:
                    raise RuntimeError("Reader process exited")
                return json.loads(raw)

            yield stats, ask
            child.stdin.close()
            if child.wait(timeout=60):
                raise RuntimeError(f"Reader failed {child.returncode}")
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=30)
