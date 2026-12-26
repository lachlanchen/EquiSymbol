"""Find the page from the printed question. Let one visual reader answer from it.

Use local documents you trust. For PDFs the only operation on their
contents is page rendering. Search has no access to words or metadata.
"""

from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import torch

from radial.stream_folio import png
from . import ilm_reader
from .visual_dialogue import exchange, ink, page_search as p, prompt

# The digest is set only from the terminal training record.
WEIGHT = "2dd648658d59e78611243b04893e4225ba455b63fa8e0cdd6a9d1eee5e228ba8"
PATH = p.MODEL / "alphabet.safetensors"
TYPES = {".png", ".jpg", ".jpeg", ".webp", ".eqg"}
MAX_PAGES = 8192


def hashfile(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def frames(files):
    fields = []
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Use local still images or EQG streams")
        fields.append((path.name, hashfile(path)))
    if not 1 <= len(fields) <= MAX_PAGES:
        raise ValueError("Expected between 1 and 8192 pages")
    return fields


class Leaves:
    """A finite sequence of page images. All external page numbers start at 1."""

    def __init__(self, entries):
        self.entries = entries
        self.identity = digest(entries)

    def __len__(self):
        return len(self.entries)

    def label(self, i):
        return self.entries[i][0]

    def read(self, i):
        raise NotImplementedError


class Folder(Leaves):
    def __init__(self, path):
        self.files = sorted(x for x in path.iterdir() if x.suffix.lower() in TYPES)
        super().__init__(frames(self.files))

    def read(self, i):
        f = self.files[i]
        if f.suffix.lower() == ".eqg":
            packet = exchange.read("glyphs", f)
            if packet.corrections:
                raise ValueError("A source stream needed repair")
            return ink.snapshot(packet.ink).convert("RGB")
        return ink.photo(exchange.read("image", f)).convert("RGB")


class PDF(Leaves):
    def __init__(self, doc, source_hash):
        if not 1 <= len(doc) <= MAX_PAGES:
            raise ValueError("Expected between 1 and 8192 pages")
        self.doc = doc
        settings = (source_hash, version("pypdfium2"), "render-144dpi-max2400-v1")
        super().__init__([(f"p. {i+1}", settings) for i in range(len(doc))])

    def read(self, i):
        page = self.doc.get_page(i)
        try:
            w, h = page.get_size()
            if not all(isfinite(x) and x > 0 for x in (w, h)):
                raise ValueError("Invalid page dimensions")
            bitmap = page.render(scale=min(2.0, 2400 / max(w, h)))
            try:
                return bitmap.to_pil().convert("RGB").copy()
            finally:
                bitmap.close()
        finally:
            page.close()


@contextmanager
def volume(value):
    f = Path(value).expanduser()
    if f.is_dir():
        yield Folder(f)
    elif f.is_file() and f.suffix.lower() == ".pdf":
        import pypdfium2 as pdf

        pin = hashfile(f)
        doc = pdf.PdfDocument(f)
        try:
            yield PDF(doc, pin)
        finally:
            doc.close()
    else:
        raise ValueError("Give a local PDF or a folder of pictures")


@dataclass(frozen=True)
class Page:
    rgb: str
    size: tuple[int, int]
    grid: tuple[int, int]
    codes: torch.Tensor

    @property
    def meta(self):
        return {"rgb": self.rgb, "size": list(self.size), "grid": list(self.grid)}


def pixels(address, grid, size):
    """Outward-rounded half-open rectangle in original pixel coordinates."""
    x, y = size
    h, w = grid
    if not 0 <= address < w * h:
        raise IndexError("Out of range patch")
    i, j = divmod(address, w)
    return [
        (j * x) // w,
        (i * y) // h,
        ((j + 1) * x + w - 1) // w,
        ((i + 1) * y + h - 1) // h,
    ]


def store(target, binding, pages):
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "index"
        folder.mkdir(mode=0o700)
        file = folder / "pages.bin"
        with file.open("xb") as f:
            for row in pages:
                f.write(row.codes.cpu().numpy().tobytes())
        head = dict(
            binding=binding,
            pages=[entry.meta for entry in pages],
            binary=hashfile(file),
        )
        head["metadata_sha256"] = digest(head)
        (folder / "pages.json").write_text(
            json.dumps(head, sort_keys=True, indent=2) + "\n"
        )
        folder.rename(target)


def recover(folder, binding, n, device):
    head = json.loads(exchange.raw(Path(folder) / "pages.json", 12 << 20))
    if head.pop("metadata_sha256", None) != digest(head):
        raise ValueError("Damaged page boundaries")
    if head["binding"] != binding or len(head["pages"]) != n or not 1 <= n <= MAX_PAGES:
        raise ValueError("This index belongs to another reader or document")
    data = exchange.raw(Path(folder) / "pages.bin", p.BOOK * n * 8)
    if len(data) % 8 or sha256(data).hexdigest() != head["binary"]:
        raise ValueError("Damaged page codes")
    codes = (
        torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(-1, 8).to(device)
    )
    off = 0
    result = []
    for row in head["pages"]:
        h, w = row["grid"]
        a, b = row["size"]
        if (
            not all(isinstance(u, int) and u > 0 for u in (w, h, a, b))
            or w * h > p.BOOK
        ):
            raise ValueError("Unusable page grid")
        result.append(Page(row["rgb"], (a, b), (h, w), codes[off : off + h * w]))
        off += h * w
    if off != len(codes):
        raise ValueError("Page boundaries changed")
    return result


def _hidden(base, image, limit):
    plane = prompt.Plane.prepare(base.proc, image, limit)
    (x,) = p.visual(base.net.model, [plane])
    t, h, w = plane.grid
    if t != 1 or h % 2 or w % 2 or len(x) * 4 != h * w or not 1 <= len(x) <= limit:
        raise ValueError("Invalid merge grid")
    return x, (h // 2, w // 2)


class VolumeReader:
    """Keep an image index and issue many unrelated questions on the same book."""

    @torch.inference_mode()
    def __init__(self, reader, leaves, *, index=None, expected=None):
        self.app = reader
        self.leaves = leaves
        expected = expected or WEIGHT
        if expected is None:
            raise RuntimeError("This checkout lacks a final page-search model")
        payload = PATH.read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError("Wrong visual search model")
        with reader._gate.turn():
            base = reader._gate.base
            self.net = p.Alphabet.restore(payload, base.net.device)
            self.binding = dict(
                version=1,
                book=leaves.identity,
                weight=expected,
                revision=reader.about["revision"],
                backbone=reader.about["source"],
                vision=hashfile(Path(p.__file__)),
                display=hashfile(Path(__file__)),
                transformers=version("transformers"),
            )
            self.reused = index is not None and Path(index).is_dir()
            if self.reused:
                self.pages = recover(index, self.binding, len(leaves), base.net.device)
            else:
                self.pages = []
                for i in range(len(leaves)):
                    image = leaves.read(i)
                    h, grid = _hidden(base, image, p.BOOK)
                    codes = self.net.encode(h)
                    self.pages.append(
                        Page(ink.visual_hash(image), image.size, grid, codes)
                    )
                if index is not None:
                    store(index, self.binding, self.pages)

    @torch.inference_mode()
    def select(self, question):
        t = perf_counter()
        with self.app._gate.turn():
            base = self.app._gate.base
            img = base.compose(question).picture().convert("RGB")
            x, grid = _hidden(base, img, p.REQUEST)
            q = self.net(x)
            ranking = p.solve(q, [a.codes for a in self.pages])
        pick = ranking.winner
        entry = self.pages[pick]
        image = self.leaves.read(pick)
        if entry.rgb != ink.visual_hash(image) or entry.size != image.size:
            raise ValueError("Selected page has changed")
        n = len(q)
        meta = dict(
            selected=pick + 1,
            source=self.leaves.label(pick),
            tie=ranking.scores.count(max(ranking.scores)) > 1,
            address=self.binding,
            documents=len(self.pages),
            cached=self.reused,
            bytes=sum(row.codes.nbytes for row in self.pages),
            parameters=self.net.W.numel(),
            question=dict(
                rgb=ink.visual_hash(img), size=list(img.size), grid=list(grid)
            ),
            entry=entry.meta,
            scores=list(ranking.scores),
            scale=n * p.SCALE,
            order=[i + 1 for i in ranking.order],
            matches=[
                dict(
                    question=pixels(i, grid, img.size),
                    page=pixels(k, entry.grid, entry.size),
                )
                for i, k in enumerate(ranking.path)
            ],
            search_s=perf_counter() - t,
        )
        return meta, {"source.png": png(image), "search.png": png(img)}

    def ask(self, question, *, arm="ink", limit=192):
        meta, files = self.select(question)
        info, answer = ilm_reader.issue(
            self.app,
            question,
            page=files["source.png"],
            mode="ask",
            arm=arm,
            limit=limit,
            sight=True,
        )
        if set(files) & answer.keys():
            raise ValueError("Conflicting output files")
        files.update(answer)
        about = dict(info["system"])
        components = dict(about["components"], page_search=meta["parameters"])
        about.update(components=components, parameters=sum(components.values()))
        info.update(
            system=about,
            operation="volume",
            retrieval=meta,
            files={k: sha256(v).hexdigest() for k, v in files.items()},
        )
        return info, files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--ask", help="Question, or a file if --kind is supplied")
    task.add_argument(
        "--serve", action="store_true", help="Open the local reader with this book"
    )
    parser.add_argument("--port", type=int, help="Loopback port for the local reader")
    parser.add_argument(
        "--compiled",
        action="store_true",
        help="Reuse the shared writing workspace in the browser",
    )
    parser.add_argument(
        "--kind",
        choices=("text", "image", "tokens", "glyphs", "layout"),
        default="text",
    )
    parser.add_argument("--out", type=Path, help="Fresh output directory")
    parser.add_argument("--index", type=Path, help="Create or reuse private page codes")
    parser.add_argument(
        "--arm", default="ink", choices=("original", "ink", "plane", "gain")
    )
    parser.add_argument("--limit", type=int, default=192)
    parser.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    parser.add_argument("--folder", type=Path)
    a = parser.parse_args(argv)
    if a.serve:
        if a.out is not None or a.kind != "text" or a.arm != "ink" or a.limit != 192:
            parser.error("Choose inputs and writers in the browser")
        if a.port is not None and not 0 <= a.port < 65536:
            parser.error("Use a valid port")
    elif (
        a.compiled
        or a.port is not None
        or a.out is None
        or a.out.exists()
        or a.out == a.index
        or not 1 <= a.limit <= 512
    ):
        parser.error(
            "Choose 1 to 512 decisions and a fresh destination distinct from the index"
        )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    q = None if a.serve else exchange.read(a.kind, a.ask)
    with volume(a.book) as leaves, ilm_reader.opened(
        a.device, a.folder, columns="off"
    ) as app:
        tick = perf_counter()
        search = VolumeReader(app, leaves, index=a.index)
        elapsed = perf_counter() - tick
        if a.serve:
            from .volume_room import serve

            return serve(app, search, 8198 if a.port is None else a.port, a.compiled)
        info, files = search.ask(q, arm=a.arm, limit=a.limit)
        info["retrieval"]["index_s"] = elapsed
        exchange.save(a.out, info, files)
        pick = info["retrieval"]
        print(
            json.dumps(
                dict(
                    page=pick["selected"],
                    source=pick["source"],
                    cached=pick["cached"],
                    index_s=elapsed,
                    search_s=pick["search_s"],
                    text=info.get("text"),
                    stop=info["stop"],
                    answer=str(a.out / "answer.png"),
                ),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
