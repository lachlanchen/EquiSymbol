"""Install a trusted EquiSymbol reader. Requires an external SHA-256, NumPy, CPU Torch
and the runtime dependencies used by the full Book desk.

The bundle includes executable application code. Use a published digest from a
trusted source, never a checksum supplied by an unknown copy of a bundle.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import lzma
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

MAGIC = b"EQBOOK1\n"
MAX = 160 * 1024**2
TABLE = ".local/stream-v1/visual-language/optical.bin"


def digest(blob):
    return sha256(blob).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError("Invalid or incompatible " + label)


def local(name):
    require(
        isinstance(name, str)
        and bool(name)
        and not name.startswith(("/", "~"))
        and "\\" not in name
        and ":" not in name
        and all(p not in ("", ".", "..") for p in name.split("/")),
        "file name",
    )
    return Path(name)


def tensor_body(data, plan):
    if not plan:
        return data
    body = bytearray()
    start = 0
    for mode, n, total in plan:
        require(0 <= start < start + n <= len(data) and 0 < total <= MAX - len(body), "segment length")
        frame = memoryview(data)[start : start + n]
        start += n
        if mode == "raw":
            part = frame
        elif mode == "planes":
            require(n % 4 == 0, "float lanes")
            part = np.frombuffer(frame, np.uint8).reshape(4, -1).T.tobytes()
        elif mode in ("half", "brain"):
            require(n % 2 == 0, "half lanes")
            code = np.frombuffer(frame, np.uint8).reshape(2, -1).T.copy()
            if mode == "half":
                part = code.view("<f2").astype("<f4").tobytes()
            else:
                part = (code.view("<u2").astype("<u4") << 16).tobytes()
        elif mode == "rows":
            rows, cols = struct.unpack_from("<II", frame)
            require(
                rows * cols * 4 == total and len(frame) == 8 + 4 * rows + 2 * rows * cols,
                "fixed point rows",
            )
            scales = np.frombuffer(frame, dtype="<f4", count=rows, offset=8)
            q = np.frombuffer(frame, dtype="u1", offset=8 + 4 * rows).reshape(2, -1).T.copy().view("<i2")
            part = (q.reshape(rows, cols) * scales[:, None]).astype("<f4").tobytes()
        else:
            raise ValueError("Unknown tensor transform")
        require(len(part) == total, "expanded size")
        body.extend(part)
    require(start == len(data), "trailing data")
    return bytes(body)


def unpack(blob, root):
    require(blob.startswith(MAGIC) and len(blob) <= MAX, "signature")
    offset = len(MAGIC)
    n = struct.unpack_from("<I", blob, offset)[0]
    offset += 4
    require(0 < n < 2**20, "index size")
    meta = json.loads(blob[offset : offset + n])
    offset += n
    require(0 < len(meta["entries"]) < 4096, "file count")
    used = set()
    size = 0
    for name, length, checksum, plan in meta["entries"]:
        path = local(name)
        require(
            name not in used and name != TABLE and length > 0 and length <= len(blob) - offset, "record"
        )
        used.add(name)
        decoder = lzma.LZMADecompressor(memlimit=128 << 20)
        part = decoder.decompress(memoryview(blob)[offset : offset + length], max_length=MAX)
        require(decoder.eof and not decoder.unused_data, "compressed block")
        offset += length
        raw = tensor_body(part, plan)
        size += len(raw)
        require(size <= MAX and digest(raw) == checksum, "decoded " + name)
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as output:
            output.write(raw)
    require(offset == len(blob) and "inventory.json" in used, "end of file")
    index = json.loads((root / "inventory.json").read_bytes())
    require(set(index["members"]) | {"inventory.json"} == used | {TABLE}, "inventory")
    return digest((root / "inventory.json").read_bytes()), index["members"][TABLE]


BOOT = r"""
import hashlib,json,os,pathlib,sys
from pathlib import Path
root=Path.cwd().resolve()
sys.dont_write_bytecode=True
sys.path.insert(0,str(root))
def offline(event,args):
    if event=="socket.connect" and isinstance(args[1],tuple): raise RuntimeError("Offline only")
sys.addaudithook(offline)
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from equisymbol import visual_cache as cache
from radial.stream_unlabelled_reader import camera
from installation import verify
for name, obj in tuple(sys.modules.items()):
    if name.split(".")[0] in {"equisymbol","radial","installation"}:
        Path(obj.__file__).resolve().relative_to(root)
table=Path(sys.argv[1])
info=json.loads(Path("inventory.json").read_bytes())["members"][str(table)]
glyphs=cache.references()
eye=camera(device="cpu")
with torch.inference_mode():
    payload = cache.encode(glyphs,cache.optical(eye,glyphs))
if len(payload)!=info["bytes"] or hashlib.sha256(payload).hexdigest()!=info["sha256"]:
    raise RuntimeError("The local CPU did not reproduce the reference camera. Original package required.")
table.parent.mkdir(parents=True,exist_ok=True)
with table.open("xb") as output: output.write(payload)
verify(root,sys.argv[2])
if torch.cuda.is_initialized(): raise RuntimeError("Unexpected CUDA initialization")
"""


def install(bundle, expected, path):
    target = Path(path).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    require(0 < Path(bundle).stat().st_size <= MAX, "archive length")
    data = Path(bundle).read_bytes()
    require(expected and digest(data) == expected, "external distribution digest")
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as scratch:
        root = Path(scratch) / "book"
        root.mkdir()
        index, table = unpack(data, root)
        env = dict(
            os.environ,
            PYTHONPATH="",
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        subprocess.run(
            [sys.executable, "-B", "-c", BOOT, TABLE, index], cwd=root, env=env, check=True, timeout=300
        )
        require(digest((root / TABLE).read_bytes()) == table["sha256"], "optical directions")
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        root.rename(target)
    return index


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    cli.add_argument(
        "--sha256", required=True, help="Trusted SHA-256 of the complete local distribution"
    )
    cli.add_argument("--dest", type=Path, required=True, help="A new directory")
    args = cli.parse_args()
    print(install(args.bundle, args.sha256, args.dest))
