"""Read with the public WebAssembly model from Python. Pillow and Node suffice.

Import Reader to ask many questions in one process. Pass a string for text,
a Path for a file, bytes for EQR/EQG, an image object or a list of token IDs.
The output retains the photographed glyphs, including any the model cannot name.
"""

from __future__ import annotations

import argparse
from base64 import b64encode, b64decode
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zlib

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "equisymbol" / "open_reading"
RELEASE = ROOT / "evidence" / "stream-v1" / "open-reading" / "site.json"
ENGINE = [CODE.parent / "portable_lines" / "page.js"] + [
    CODE / (x + ".js") for x in ("join", "packets", "kernels", "session", "open")
]


def encode(data):
    return b64encode(data).decode("ascii")


def prepare(value):
    if isinstance(value, Path):
        if value.stat().st_size > 16 << 20:
            raise ValueError("Choose a file up to 16 MiB")
        ext = value.suffix.lower()
        if ext in (".eqr", ".eqg"):
            return dict(kind=ext[1:], data=encode(value.read_bytes()))
        if ext == ".txt":
            return prepare(value.read_text("utf-8"))
        if ext == ".json":
            seq = json.loads(value.read_text("utf-8"))
            if not isinstance(seq, list):
                raise ValueError("Expected a JSON array of token IDs")
            return prepare(seq)
        with Image.open(value) as photo:
            return prepare(photo)
    if isinstance(value, bytes):
        if not 0 < len(value) <= 16 << 20:
            raise ValueError("Invalid stream length")
        return dict(
            kind="eqr" if value[:8] == b"eqread01" else "eqg", data=encode(value)
        )
    if isinstance(value, Image.Image):
        w, h = value.size
        if w * h > 16_000_000 or min(w, h) < 2 or max(w, h) > 16384:
            raise ValueError("Use up to 16 megapixels")
        image = ImageOps.exif_transpose(value).convert("RGBA")
        return dict(
            kind="image",
            width=image.width,
            height=image.height,
            z=encode(zlib.compress(image.tobytes(), 1)),
        )
    if isinstance(value, str):
        if len(value) > 81920:
            raise ValueError("Use a shorter piece of text")
        return dict(kind="text", text=value)
    if isinstance(value, (tuple, list)):
        if not 0 < len(value) <= 16384 or not all(
            isinstance(i, int) and not isinstance(i, bool) and 0 <= i < 1 << 24
            for i in value
        ):
            raise ValueError("Expected nonnegative integer IDs")
        return dict(kind="tokens", ids=value)
    raise TypeError("Supply text, Path, EQR/EQG bytes, PIL image or token IDs")


@dataclass
class Layer:
    payload: bytes
    picture: Image.Image | None
    description: dict

    @classmethod
    def load(cls, info):
        data = info.copy()
        blob = b64decode(data.pop("eqg"), validate=True)
        buf = zlib.decompress(b64decode(data.pop("z"), validate=True))
        width, height = data["width"], data["height"]
        picture = None
        if max(width, height) <= 16384 and width * height <= 16_000_000:
            picture = Image.new("RGBA", (width, height), "#ffffff00")
        seen = 0
        for (w, h), (left, top) in zip(data["tiles"], data["positions"], strict=True):
            size = w * h * 4
            if picture is not None:
                mark = Image.frombytes("RGBA", (w, h), buf[seen : seen + size])
                picture.paste(mark, (left, top))
            seen += size
        if seen != len(buf):
            raise ValueError("Mismatch between glyph widths and pixels")
        return cls(blob, picture, data)


@dataclass
class Reading:
    text: str
    eqr: bytes
    original: Layer
    proposed: Layer
    record: dict

    def save(self, directory):
        """Create a new private output folder. Never overwrite original material."""
        path = Path(directory)
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, layer in (("original", self.original), ("reading", self.proposed)):
            (path / (name + ".eqg")).write_bytes(layer.payload)
            if layer.picture is not None:
                layer.picture.save(path / (name + ".png"))
        (path / "reading.eqr").write_bytes(self.eqr)
        ids = self.proposed.description["ids"]
        if ids is not None:
            (path / "ids.json").write_text(json.dumps(ids) + "\n", encoding="utf-8")
        (path / "record.json").write_text(
            json.dumps(self.record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


class Reader:
    """One local reader. Use in a with block and submit requests serially."""

    def __init__(self, *, release=RELEASE, model_dir=ROOT / "docs"):
        self.release = Path(release)
        self.directory = Path(model_dir)
        self.child = None

    def __enter__(self):
        if self.child is not None:
            raise RuntimeError("Reader is already open")
        node = shutil.which("node")
        if node is None:
            raise RuntimeError("Install Node 22 or later")
        stage = json.loads(self.release.read_bytes())
        spec = stage["spec"]
        path = self.directory / spec["file"]
        if (
            spec["file"] != "read-" + spec["sha"][:16] + ".eqm"
            or path.stat().st_size != spec["size"]
        ):
            raise ValueError("Invalid release file")
        code = b"\n".join(p.read_bytes() for p in ENGINE)
        if sha256(code).hexdigest() != stage["engine"]:
            raise ValueError(
                "Use the inference source at the same revision as the weights"
            )
        self.model = spec["sha"]
        with ExitStack() as stack:
            runtime = Path(stack.enter_context(TemporaryDirectory())) / "local.cjs"
            runtime.write_bytes(code + b"\n" + (CODE / "local.cjs").read_bytes())
            child = subprocess.Popen(
                [
                    node,
                    str(runtime),
                    str(path),
                    json.dumps({k: spec[k] for k in ("size", "sha", "raw")}),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
            )
            stack.callback(self._close, child)
            line = child.stdout.readline()
            if not line or json.loads(line) != {"ready": True}:
                raise RuntimeError("Unable to start the local model")
            self.child = child
            self.owner = stack.pop_all()
        return self

    @staticmethod
    def _close(child):
        try:
            child.stdin.close()
            child.wait(3)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            child.kill()
            child.wait()
        finally:
            child.stdout.close()

    def __exit__(self, *_):
        self.child = None
        self.owner.close()

    def read(self, page, question=None):
        if self.child is None:
            raise RuntimeError("Open the reader in a with block")
        obj = dict(
            page=prepare(page), question=None if question is None else prepare(question)
        )
        self.child.stdin.write(
            json.dumps(obj, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        )
        self.child.stdin.flush()
        raw = self.child.stdout.readline()
        if not raw:
            raise RuntimeError("Local model process stopped")
        doc = json.loads(raw)
        if "error" in doc:
            raise ValueError(doc["error"])
        blob = b64decode(doc.pop("eqr"), validate=True)
        doc["model"] = self.model
        doc["eqr_sha256"] = sha256(blob).hexdigest()
        a, b = Layer.load(doc["original"]), Layer.load(doc["proposed"])
        doc["original"], doc["proposed"] = a.description, b.description
        return Reading(doc["text"], blob, a, b, doc)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read a page or select an answer. All inference stays local."
    )
    p = parser.add_mutually_exclusive_group(required=True)
    p.add_argument(
        "--page", type=Path, help="PNG, JPEG, EQG, EQR, text file or JSON IDs"
    )
    p.add_argument("--text", help="Type the passage directly")
    q = parser.add_mutually_exclusive_group()
    q.add_argument("--ask", help="Type a question about the passage")
    q.add_argument(
        "--question", type=Path, help="Question from an image or saved strip"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New folder for the pixels, EQR and reading",
    )
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            raise FileExistsError("Choose a new output folder")
        with Reader() as reader:
            result = reader.read(
                args.page if args.page is not None else args.text,
                args.question if args.question is not None else args.ask,
            )
            result.save(args.out)
        print(result.text)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
