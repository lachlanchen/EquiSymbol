"""Headless runner for cached and fresh physical pages."""

from base64 import b64decode
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess
import time

from tools.read_glyphs import prepare
from . import study as s
from .study import c

CLIENT = s.R / "hands.cjs"


def program(doc):
    # JSON evidence sorts object keys. Rebuild the original constructor's
    # insertion order to recover exactly the bytes signed by the exporter.
    fields = ("sha", "size", "tape", "labels", "letters")
    if set(doc["writer"]) != set(fields):
        raise ValueError("Unexpected writer specification")
    original = {k: doc["writer"][k] for k in fields}
    return s.scripts({**doc, "writer": original})


class Session:
    def __init__(self, doc, *, enable_probe=False):
        self.doc = doc
        self.enable_probe = enable_probe
        self.owner = None

    def __enter__(self):
        start = time.perf_counter()
        doc = self.doc
        with ExitStack() as stack:
            assert self.owner is None
            code = program(doc)
            path = Path(stack.enter_context(TemporaryDirectory())) / "writer.cjs"
            path.write_bytes(code + b"\n" + CLIENT.read_bytes())
            node = c.check(shutil.which("node"), doc["runtime"]["node"]["sha"])
            child = subprocess.Popen(
                [
                    node,
                    path,
                    s.base(doc),
                    json.dumps(s.spec(doc)),
                    s.file(doc, s.PACKAGE),
                    "probe" if self.enable_probe else "ordinary",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            stack.callback(child.stdout.close)
            stack.callback(self.stop, child)
            self.child = child
            self.init = self.receive()
            self.init["cold_s"] = time.perf_counter() - start
            self.owner = stack.pop_all()
        return self

    def stop(self, child):
        child.stdin.close()
        try:
            code = child.wait(timeout=12)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=10)
            raise
        if code:
            raise RuntimeError("Writer exited with code " + str(code))

    def __exit__(self, *_):
        self.owner.close()
        self.owner = None

    def receive(self):
        line = self.child.stdout.readline()
        if not line:
            raise RuntimeError("The worker did not return a response")
        return json.loads(line)

    def call(self, record):
        self.child.stdin.write(
            json.dumps(record, separators=(",", ":")).encode() + b"\n"
        )
        self.child.stdin.flush()
        return self.receive()

    def ask(self, page, *, edit=None, many=False):
        start = time.perf_counter()
        req = dict(page=prepare(page), many=many)
        if edit:
            assert self.enable_probe
            req["edit"] = prepare(edit)
        response = self.call(req)
        for key in ("source", "output"):
            if response.get(key) is not None:
                response[key] = b64decode(response[key], validate=True)
        response["total_s"] = time.perf_counter() - start
        return response

    def probe(self, ids, prefix):
        assert self.enable_probe
        return self.call(dict(probe=True, ids=ids, prefix=prefix))
