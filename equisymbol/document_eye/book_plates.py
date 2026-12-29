"""Serve optical column retrieval with re-openable pages and the original ink.

The release contains decisions and fitted weights. The two documents and their
optical index remain private. This module has no dependency on reviewed pages,
questions, boxes or any text extracted from the books.
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import gzip
import json

from . import books, history, library, pages, plate_index, runtime


EDITIONS = ("evolution-2", "evolution-supplement")
RELEASE = library.ROOT / "evidence/stream-v1/book-history"
PRIVATE = library.ROOT / ".local/stream-v1/book-history"
WEIGHTS = Path("models/glyph-stream/book-history")
FORMAT = "EquiSymbol/BookHistory/1"


def _bytes(path, digest):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing original {path.name}")
    data = path.read_bytes()
    if not digest or pages.sha(data) != digest:
        raise ValueError(f"Unverified {path.name}")
    return data


def plan(pin, preview=False):
    def read(stage, digest):
        record = json.loads(_bytes(RELEASE / (stage + ".json"), digest))
        if record.get("stage") != stage:
            raise ValueError(f"Not a {stage} record")
        return record

    audit = read("recount", pin)
    if audit["verified"] is not True:
        raise ValueError("Unverified history release")
    report = read("result", audit["result"])
    choice = report["decision"]
    tag = choice["course"]
    if choice["experimental_only"]:
        if not preview:
            raise ValueError("Unqualified history reader. Research preview only.")
        tag = "pair"
    if tag not in ("pair", "single", "parent"):
        raise ValueError("Unknown pointer")
    seal = read("seal", report["seal"])
    emit = read("emit", seal["emit"])
    index = read("directory", emit["directory"])
    fit = read("fit", emit["fit"])
    if index["review"] != emit["review"] or set(index["pdf"]) != set(EDITIONS):
        raise ValueError("Unmatched book editions")
    return tag, choice, index, fit


def _documents(items, pdfs):
    available = {item.original: item for item in items}
    result = {}
    notices = {}
    for code in EDITIONS:
        key = pdfs[code]
        source = available.get(key)
        if not source or source.pdf.is_symlink() or books.checksum(source.pdf) != key:
            raise ValueError(f"Missing or changed source for {code}")
        with plate_index.opened(source.pdf) as doc:
            notices[code] = dict(
                id=code,
                name=source.name,
                count=len(doc),
                original=key,
            )
        result[code] = source.pdf
    return result, notices


@dataclass(frozen=True)
class Look:
    question: bytes
    request: dict
    selection: dict
    edition: str | None


class Desk:
    def __init__(self, reader, catalog, camera, sources, details, decision):
        self.reader = reader
        self.catalog = catalog
        self.camera = camera
        self.sources = sources
        self.details = details
        self.decision = decision

    @classmethod
    def load(cls, pin, *, items=None, preview=False):
        tag, choice, index, fit = plan(pin, preview)
        paths, editions = _documents(
            books.personal() if items is None else items, index["pdf"]
        )

        def get(name):
            return _bytes(PRIVATE / name, index["files"][name])

        data = json.loads(gzip.decompress(get("index.json.gz")))
        if (
            data["format"] != plate_index.SPEC
            or data["hashes"] != index["pdf"]
            or index["index"] != index["files"]["index.json.gz"]
        ):
            raise ValueError("Unknown visual directory")
        catalog = plate_index.Catalog(data["pages"], data["names"])
        if (
            catalog.books != set(editions)
            or any(
                (k, i) not in catalog.by_id
                for k, info in editions.items()
                for i in range(1, info["count"] + 1)
            )
            or len(catalog.by_id) != sum(x["count"] for x in editions.values())
        ):
            raise ValueError("Directory does not cover both PDFs")

        alphabet = plate_index.names.Alphabet.load(BytesIO(get("alphabet.npz")))
        if tag == "parent":
            model = history.gaze.Reader.load(pin=history.BASE_PIN).net
        else:
            spec = fit["models"][tag]
            path = WEIGHTS / (tag + ".safetensors")
            if spec["path"] != str(path):
                raise ValueError("Unexpected pointer path")
            model = history.Focus.load(library.ROOT / path, spec["state"])
        return cls(
            history.Pointer(model, alphabet),
            catalog,
            plate_index.camera(),
            paths,
            editions,
            dict(
                model=tag,
                role=choice["role"],
                review=pin,
                preview=choice["experimental_only"],
            ),
        )

    def locate(self, question, edition=None):
        if edition is not None and (
            not isinstance(edition, str) or edition not in self.details
        ):
            raise ValueError("Select a listed edition or both")
        picture = history.picture(question)
        request = self.reader.read(question)
        if history.ink.visual_hash(picture) != request["rgb"]:
            raise ValueError("Question changed")
        return Look(
            history.png(picture), request, self.catalog.rank(request, edition), edition
        )

    def issue(self, view):
        if view.selection != self.catalog.rank(view.request, view.edition):
            raise ValueError("Page selection changed")
        files = {"question.png": view.question}
        citation = None
        if view.selection["status"] == "ready":
            pic, out = self.catalog.issue(
                self.camera, self.sources, view.request, view.selection
            )
            record = out.record
            files.update(out.files)
            files["original.png"] = history.png(pic)
            choice = view.selection["answer"]
            citation = dict(
                **self.details[choice["edition"]],
                number=choice["page"],
                book=self.details[choice["edition"]]["name"],
                rgb=pages.identity(pic),
            )
        else:
            record = dict(
                format=FORMAT,
                request=view.request,
                selection=view.selection,
                boxes=[],
                source=None,
            )
        record.update(
            mode="plates",
            citation=citation,
            scope=view.edition,
            release=self.decision,
            sha256={key: pages.sha(blob) for key, blob in files.items()},
        )
        return runtime.Envelope(record, files)

    def __call__(self, question, edition=None):
        return self.issue(self.locate(question, edition))
