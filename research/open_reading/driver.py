"""A single Node process executes the same browser worker on original pixels."""

from base64 import b64encode
from contextlib import contextmanager
from io import BytesIO
import subprocess
import json
import zlib

from PIL import Image
from . import study as s
from .study import c
from equisymbol.open_reading import bundle

ENGINE = "node-runtime.cjs"
SOURCES = [s.R / "node.cjs", s.R / "driver.py"]


def picture(png):
    with Image.open(BytesIO(png)) as image:
        assert image.mode == "L" and image.format == "PNG" and not image.info
        return dict(
            kind="image",
            width=image.width,
            height=image.height,
            gray=b64encode(zlib.compress(image.tobytes(), 1)).decode(),
        )


@contextmanager
def session(files, model):
    args = ["node", "--experimental-global-webcrypto", s.R / "node.cjs"]
    for name in (bundle.MODEL, ENGINE):
        args.append(c.check(s.W / name, files[name]))
    args.append(json.dumps(model))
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


def run(js):
    """Only expose the statically built entry point to the qualification driver."""
    if b"function openReader" not in js:
        raise ValueError("Invalid worker")
    return js + b"\nmodule.exports={openReader};\n"
