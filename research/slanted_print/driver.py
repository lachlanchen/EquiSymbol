"""Assemble the actual browser code. The known-angle arm alone reads a shift."""

from base64 import b64encode
from contextlib import contextmanager
import json
import subprocess
import tempfile
from pathlib import Path
import zlib

from equisymbol.slanted_print import bundle as app
from equisymbol.open_reading import bundle
from . import study as s
from .study import old, c

SOURCES = [s.R / "node.cjs", s.R / "driver.py"]


def payload(im, oracle=None):
    assert im.mode in ("L", "RGB")
    fields = dict(
        width=im.width,
        height=im.height,
        n=len(im.getbands()),
        data=b64encode(zlib.compress(im.tobytes(), 1)).decode("ascii"),
    )
    if oracle is not None:
        assert isinstance(oracle, int)
        fields["oracle"] = oracle
    return fields


def build(arm):
    if arm == "plain":
        body = app.base().encode()
    elif arm in ("profile", "auto"):
        body = app.js()
    elif arm == "known":
        body = app.one(
            app.js().decode(),
            "const tilt=alignRows(raw);",
            "const tilt={d:image.oracle};",
        ).encode()
    else:
        raise ValueError(arm)
    tail = b"\nmodule.exports={openReader}"
    if arm == "profile":
        tail = b"\nmodule.exports={profile:(image)=>alignRows(paperScanner(null,null).plane(image))}"
    return body, tail


@contextmanager
def session(arm):
    base = old.read("export", s.EXPORTED)
    path = old.file(base, bundle.MODEL) if arm != "profile" else "profiles"
    js, tail = build(arm)
    with tempfile.TemporaryDirectory(prefix="read-", dir=s.W) as tmp:
        code = Path(tmp) / "worker.cjs"
        code.write_bytes(js + tail + b";\n")
        args = [
            "node",
            "--experimental-global-webcrypto",
            s.R / "node.cjs",
            path,
            code,
            json.dumps(base["model"]),
        ]
        with subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as child:
            try:
                info = json.loads(child.stdout.readline())
                assert info["ready"]
                info.update(
                    arm=arm, worker=c.digest(js), driver=c.digest(js + tail + b";\n")
                )

                def ask(record):
                    child.stdin.write(
                        json.dumps(record, separators=(",", ":")).encode() + b"\n"
                    )
                    child.stdin.flush()
                    raw = child.stdout.readline()
                    if not raw:
                        raise RuntimeError(f"{arm} reader stopped")
                    return json.loads(raw)

                yield info, ask
                child.stdin.close()
                if child.wait(timeout=90):
                    raise RuntimeError(f"{arm} reader failed")
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=30)
