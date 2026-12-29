"""A private optical directory for one local PDF. No PDF text or page images.

Consume one page at a time. A file contains stable 32-bit posting lists and one
rendered RGB digest per page. Reopen a selected page and repeat its optical pass.
A checksum detects a damaged file, not malicious replacement. Only open trusted
local indexes, the same as for the PDF itself.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np
from . import index as ix

MAGIC = b"EQBOOK\x00\x01"
META_LIMIT = 512 << 10
DATA_LIMIT = 4 * (ix.MAX_PAGES + ix.WIDTH + 1 + ix.MAX_CURSOR * ix.K)


@dataclass(frozen=True)
class Directory:
    index: ix.Index
    identities: tuple
    clipped: int
    original_bytes: int


def observe(reader, frames):
    ids = []
    clipped = size = 0

    def serial():
        nonlocal clipped, size
        for frame in frames:
            page = reader.page(frame)
            ids.append(page.key)
            v = page.view
            clipped += int(v.before_limit > len(v.marks))
            size += v.boxes.nbytes + v.marks.nbytes
            yield v.marks

    posting = ix.Index.build(serial())
    return Directory(posting, tuple(ids), clipped, size)


def store(path, data, *, book, reader):
    """Publish a complete index atomically. Never replace any existing file."""
    target = Path(path)
    meta = json.dumps(
        dict(
            reader=reader,
            book=book,
            digests=data.identities,
            clipped=data.clipped,
            original_bytes=data.original_bytes,
        ),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    if len(meta) > META_LIMIT or data.index.nbytes > DATA_LIMIT:
        raise ValueError("Book index is too large")
    digest = sha256()
    with NamedTemporaryFile(mode="wb", dir=target.parent, prefix=".eqbook-") as stream:
        for part in (
            MAGIC,
            struct.pack("<I", len(meta)),
            meta,
            data.index.end,
            data.index.offsets,
            data.index.codes,
        ):
            blob = memoryview(part).cast("B")
            digest.update(blob)
            stream.write(blob)
        stream.write(digest.digest())
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, target)
    return digest.hexdigest()


def read(path, *, book, reader):
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise ValueError("Use an ordinary local book index")
    with target.open("rb") as f:
        head = f.read(len(MAGIC) + 4)
        if len(head) != len(MAGIC) + 4 or not head.startswith(MAGIC):
            raise ValueError("Unknown book index")
        n = struct.unpack("<I", head[-4:])[0]
        size = os.fstat(f.fileno()).st_size - n - len(head) - 32
        if not 1 <= n <= META_LIMIT or not 0 < size <= DATA_LIMIT or size % 4:
            raise ValueError("Unexpected book index length")
        raw = f.read(n)
        body = f.read(size)
        digest = sha256(head)
        digest.update(raw)
        digest.update(body)
        if len(body) != size or f.read(33) != digest.digest():
            raise ValueError("Damaged book index")
    meta = json.loads(raw)
    if (
        not isinstance(meta, dict)
        or meta.get("reader") != reader
        or meta.get("book") != book
    ):
        raise ValueError("The index was built for a different model or PDF")
    ids = meta.get("digests")
    clip = meta.get("clipped")
    space = meta.get("original_bytes")
    if not (
        isinstance(ids, list)
        and 1 <= len(ids) <= ix.MAX_PAGES
        and all(
            isinstance(t, str) and len(t) == 64 and len(bytes.fromhex(t)) == 32
            for t in ids
        )
        and isinstance(clip, int)
        and not isinstance(clip, bool)
        and 0 <= clip <= len(ids)
        and isinstance(space, int)
        and not isinstance(space, bool)
        and 0 <= space <= ix.MAX_CURSOR * 128
    ):
        raise ValueError("Bad book index metadata")
    words = np.frombuffer(body, "<u4")
    i = len(ids)
    j = i + ix.WIDTH + 1
    posting = ix.Index(words[:i], words[i:j], words[j:])
    return Directory(posting, tuple(ids), clip, space), digest.hexdigest()
