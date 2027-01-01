"""Run the add-on and original table in the same browser engine used for delivery."""

from contextlib import contextmanager
import json
import subprocess

from equisymbol.open_reading import bundle as first
from equisymbol.script_twins import bundle
from . import study as s
from .study import old

RUNTIME = "run.cjs"
SOURCES = [s.R / "driver.py", s.R / "node.cjs"]


@contextmanager
def session(export, updated):
    base = old.read("export", s.EXPORTED)
    args = [
        "node",
        "--experimental-global-webcrypto",
        s.R / "node.cjs",
        old.file(base, first.MODEL),
        s.file(export, RUNTIME),
        json.dumps(base["model"]),
        s.file(export, bundle.DELTA),
        json.dumps(export["model"]),
        "new" if updated else "old",
    ]
    with subprocess.Popen(
        [str(x) for x in args], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        try:
            stats = json.loads(proc.stdout.readline())
            assert stats["online"]

            def ask(payload):
                proc.stdin.write(json.dumps(payload).encode() + b"\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("Unexpected worker exit")
                return json.loads(line)

            yield stats, ask
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise RuntimeError(f"Worker failed {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
