"""Optional image retrieval alongside the writer on a single card.

The on-disk index stores page observations only. It cannot accept or return
requests. The encoder's weight storage belongs to the host. Its accelerator
tensors live for one forward pass. No off-site service reads a prompt or page.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import perf_counter
import json
import os

import numpy as np

from . import embedding, index, library, pages, postings, routes, shelf

REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
PIN = "598759756c83f84362db7811d6e94a211a632e99d42e754349ccb5c0ba51b009"
RELEASE = library.ROOT / "evidence/stream-v1/reading-shelf/vectors.json"
ENCODER = library.ROOT / ".local/stream-v1/reading-shelf" / REVISION
DIRECTORY = library.ROOT / ".local/stream-v1/reading-room-encoder/index"
HEADER = b"EQPAGEV1"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for x in iter(lambda: f.read(2**20), b""):
            h.update(x)
    return h.hexdigest()


def checkpoint(root=ENCODER):
    """Resolve only the checkpoint already used for the page measurements."""
    data = RELEASE.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("Expected the measured encoder")
    receipt = json.loads(data)
    files = receipt["assets"]
    root = Path(root)
    if (
        root.is_symlink()
        or {f.name for f in root.iterdir()} != set(files)
        or len(files) != 11
        or receipt["revision"] != REVISION
    ):
        raise ValueError("Different page encoder directory")
    for file, key in files.items():
        p = root / file
        if not p.is_file() or p.is_symlink() or digest(p) != key:
            raise ValueError("Invalid page encoder file " + file)
    return root


def bytes_key(x):
    if not isinstance(x, str) or len(x) != 64 or x != x.lower():
        raise ValueError("Expected a SHA-256 digest")
    value = bytes.fromhex(x)
    if len(value) != 32:
        raise ValueError("Incomplete digest")
    return value


def header(pdf, rgb):
    if not 1 <= len(rgb) <= 16_384:
        raise ValueError("Unexpected directory size")
    return b"".join(
        (
            HEADER,
            bytes_key(PIN),
            bytes_key(pdf),
            len(rgb).to_bytes(4, "big"),
            *(bytes_key(x) for x in rgb),
        )
    )


def index_name(folder, pdf, rgb):
    return Path(folder) / (sha256(header(pdf, rgb)).hexdigest() + ".eqpages")


def read(path, pdf, rgb):
    path = Path(path)
    prefix = header(pdf, rgb)
    size = len(prefix) + len(rgb) * 4 * embedding.WIDTH + 32
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError("Unexpected page vector file")
    raw = path.read_bytes()
    if (
        len(raw) != size
        or not raw.startswith(prefix)
        or sha256(raw[:-32]).digest() != raw[-32:]
    ):
        raise ValueError("Different document, page order or vector bytes")
    vectors = np.frombuffer(
        raw, dtype="<f4", count=len(rgb) * embedding.WIDTH, offset=len(prefix)
    )
    return routes.Frames(tuple(rgb), vectors.reshape(len(rgb), embedding.WIDTH))


def save(folder, pdf, frames):
    """Publish a private immutable index, with an exact replay if it exists."""
    path = index_name(folder, pdf, frames.identities)
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    if (
        path.parent.is_symlink()
        or path.parent.stat().st_uid != os.getuid()
        or path.parent.stat().st_mode & 0o077
    ):
        raise ValueError("Use a private directory for page vectors")
    if not path.exists():
        blob = (
            header(pdf, frames.identities)
            + frames.vectors.astype("<f4", copy=False).tobytes()
        )
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                stream.write(blob)
                stream.write(sha256(blob).digest())
                stream.flush()
                os.fsync(stream.fileno())
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink(missing_ok=True)
    if not np.array_equal(read(path, pdf, frames.identities).vectors, frames.vectors):
        raise ValueError("A different index already exists for this volume")
    return path


def source(volume):
    if not isinstance(volume.data, bytes):
        raise ValueError("Use a PDF for this encoder")
    return sha256(volume.data).hexdigest()


def build(volume, encoder):
    """Index each leaf exactly as rendered by the optical reader."""
    vecs = []
    for j, key in enumerate(volume.identities):
        page = library.reopen(volume.data, j)
        if pages.identity(page) != key:
            raise ValueError("Page changed")
        vector, _ = encoder.encode(page, query=False)
        vecs.append(vector)
    return routes.Frames(tuple(volume.identities), np.stack(vecs))


def restore(volume, encoder, folder=DIRECTORY):
    pdf = source(volume)
    path = index_name(folder, pdf, volume.identities)
    if not path.exists():
        save(folder, pdf, build(volume, encoder))
    return read(path, pdf, volume.identities)


class _Loan:
    def __init__(self, host, device):
        self.host = host
        self.device = device
        self.config = host.config
        self.last = None
        self._single = Lock()

    def __call__(self, **arguments):
        import torch

        if (
            torch.is_grad_enabled()
            or self.host.training
            or arguments.get("use_cache") is not False
        ):
            raise RuntimeError("The page encoder is inference only")
        with self._single:
            state = dict(self.host.named_parameters())
            state.update(self.host.named_buffers())
            if not all(
                x.device.type == "cpu" and not x.requires_grad for x in state.values()
            ):
                raise RuntimeError("Expected immutable host storage")
            t = perf_counter()
            size = sum(v.numel() * v.element_size() for v in state.values())
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            try:
                with torch.inference_mode():
                    active = {k: x.to(self.device) for k, x in state.items()}
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    self.last = dict(bytes=size, stage_s=perf_counter() - t)
                    return torch.func.functional_call(
                        self.host, active, (), arguments, strict=False
                    )
            finally:
                if hasattr(self.host, "rope_deltas"):
                    self.host.rope_deltas = None
                if any(x.device.type != "cpu" for x in self.host.parameters()):
                    raise RuntimeError("A parameter escaped the query")


class Transient(embedding.Encoder):
    """Use the same model, input preparation, and precision as the serial run."""

    def __init__(self, root=ENCODER, *, device="cuda:0"):
        import torch

        super().__init__(checkpoint(root), device="cpu")
        self.device = torch.device(device)
        self.model = _Loan(self.model, self.device)

    def encode(self, media, *, query=False):
        import torch

        start = perf_counter()
        try:
            vec, cost = super().encode(media, query=query)
        finally:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
        return vec, dict(cost, **self.model.last, full_s=perf_counter() - start)


class Books(postings.Books):
    """A new query is encoded once. No precomputed question is consulted."""

    def __init__(self, items, *, encoder=None, folder=DIRECTORY):
        super().__init__(items)
        self.encoder = Transient() if encoder is None else encoder
        blocks = [restore(v, self.encoder, folder) for v in self.volumes]
        self.frames = routes.Frames(
            tuple(key for v in self.volumes for key in v.identities),
            np.concatenate([b.vectors for b in blocks]),
        )
        self.frames.check(key for block in blocks for key in block.identities)

    def search(self, reader, question, *, book=None):
        mode = "joint_typed" if isinstance(question, str) else "picture"
        return self.select(reader, question, book=book, method=mode)[0]

    def select(self, reader, question, *, book=None, method):
        if reader.stamp != self.stamp or method not in (
            "joint_typed",
            "picture",
            "joint_picture",
            "typed",
        ):
            raise ValueError("Invalid page request")
        if book is not None and book not in self.names:
            raise ValueError("Unknown book")
        start = perf_counter()
        query = reader.question(question)
        if method.endswith("typed"):
            if not isinstance(question, str):
                raise ValueError("A typed query needs the original text")
            data = question
        else:
            data = query.picture
        vec, cost = self.encoder.encode(data, query=True)
        all_scores = self.frames.scores(vec)
        local = self.directory
        dense = all_scores
        if book is not None:
            j = self.names.index(book)
            start_at = 0 if not j else int(self.directory.ends[j - 1])
            local = self.volumes[j].index
            dense = all_scores[start_at : int(self.directory.ends[j])]
        work = dict(matches=0)
        result = dense
        if method.startswith("joint_"):
            first = self.volumes[0]
            native, _, work = library.find(
                postings.Merged(local), query.view.marks, first.models, first.method
            )
            result = shelf.fused(native, dense)
        order = index.rank(result)
        work.update(method=method, encoder=cost)
        return shelf.Search(
            self, book, query.key, result, order, perf_counter() - start, work
        ), vec
