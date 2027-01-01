"""Run one copy of the trained picture reader from Python, with no network."""

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from tools import read_glyphs as parent
from . import bundle


class Reader(parent.Reader):
    """Use the browser's full camera, answer intervals and support values.

    page and question are each a PIL image, text, file path, token sequence,
    EQG or EQR. Return both layers. The score never removes the proposed answer.
    """

    def __init__(
        self, update=None, *, release=parent.RELEASE, model_dir=parent.ROOT / "docs"
    ):
        super().__init__(release=release, model_dir=model_dir)
        if update is None:
            from .installation import installed

            update = installed()
        self.model_info, self.spec, self.rotate, self.expected, self.floor = update
        self.patch = self.spec["sha"]

    def __enter__(self):
        if self.child is not None:
            raise RuntimeError("Reader is already open")
        node = shutil.which("node")
        if node is None:
            raise RuntimeError("Use Node 22 or later")
        spec = json.loads(self.release.read_bytes())["spec"]
        if (
            spec["sha"] != self.spec["base"]
            or spec["file"] != "read-" + spec["sha"][:16] + ".eqm"
        ):
            raise ValueError("Incorrect common model")
        base = self.directory / spec["file"]
        if base.stat().st_size != spec["size"]:
            raise ValueError("Incomplete common model")
        code = bundle.editor(self.model_info, self.spec, self.rotate)
        if sha256(code).hexdigest() != self.expected:
            raise ValueError("Incomplete reader source")
        self.model = spec["sha"]
        with ExitStack() as stack:
            path = Path(stack.enter_context(TemporaryDirectory())) / "reader.cjs"
            path.write_bytes(code + b"\n" + bundle.local())
            child = subprocess.Popen(
                [
                    node,
                    str(path),
                    str(base),
                    json.dumps({k: spec[k] for k in ("size", "sha", "raw")}),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            stack.callback(self._close, child)
            line = child.stdout.readline()
            if not line or json.loads(line) != {"ready": True}:
                raise RuntimeError("Cannot start the reader")
            self.child = child
            self.owner = stack.pop_all()
        return self

    def read(self, page, question=None):
        ans = super().read(page, question)
        rec = ans.record
        rec.update(update=self.patch, automatic_tilt=self.rotate)
        if question is not None:
            raw = rec["support"]
            rec["support_cut"] = self.floor
            rec["accepted"] = None if self.floor is None else raw >= self.floor
        return ans
