"""Use a learned strip of question ink to open one page, then write from the page."""

from hashlib import sha256
from pathlib import Path
import json

from radial.ilm.tokens import ROOT, lexicon
from radial.ilm.library import Collection, Entry, Library, Reference, Visit
from radial.ilm.records import Media
from radial.ilm.paper import BookInput
from radial.ilm.workbench import ILM

HERE = ROOT / "models" / "glyph-stream" / "access"
POINTER = "54c9ff488ea7886f187a990b276652d4357b42192db8f94ec487662b0ac4d17e"
DATABASE = "d165b387117109033e8dcb1bb377d1e95a0411c1e81798d67808c5d69732d2b4"
TILES = "3c9270e18dd66b0e4b41e0b7f4c75b562f4ae7052133ac51eaa37006f5b9c804"
__all__ = ["Collection", "Entry", "Library", "Reference", "Visit", "Dictionary", "collection", "library"]


class Dictionary:
    """Local read-only index used in the illustrated experiment. No network."""

    def __init__(self, folder):
        from radial.stream_shelf import Shelf

        self.folder = Path(folder)
        self.shelf = Shelf(
            self.folder / "fit.db", sha256=DATABASE, tiles=self.folder / "fit.bits", tile_hash=TILES
        )
        self.closed = False

    def __enter__(self):
        if self.closed:
            raise ValueError("This dictionary is closed")
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if not self.closed:
            self.shelf.close()
            self.closed = True

    def __call__(self, title):
        from io import BytesIO
        from PIL import Image
        from radial.stream_edition import portfolio
        from radial.stream_folio import Glyph
        from radial.stream_dialogue_page import article, printed

        if self.closed:
            raise ValueError("This dictionary is closed")
        joint = lexicon()
        chars = tuple(joint.known(c) for c in title.cells)
        if not chars or None in chars:
            return None
        record = self.shelf.lookup("".join(chars))
        if record is None:
            return None
        originals = []
        items = portfolio(record)
        for item in items:
            with Image.open(BytesIO(self.shelf.picture(item))) as im:
                originals.append(Glyph.from_image(im))
        if not originals:
            originals.append(printed(record.head, joint.alphabet.spelling))
        sheet = (
            article(record, items).render(joint.alphabet.spelling, originals.__getitem__).strip_labels()
        )
        return Entry(sheet, sha256(record.text().encode()).hexdigest())


def collection(file, *, layer=None):
    """Read one JSON list of title/page records. Relative media paths stay under its folder.

    The title and page accept text, glyphs, visual streams, token arrays,
    page images and lists of those parts. Keys are the resulting pixels.
    """
    path = Path(file).resolve(strict=True)
    if not path.is_file() or path.stat().st_size > 4 << 20:
        raise ValueError("Use a collection manifest up to 4 MiB")
    data = json.loads(path.read_bytes())
    if not isinstance(data, list) or not 1 <= len(data) <= 4096:
        raise ValueError("A collection has one to 4096 title and page pairs")
    decoder = Media(layer or BookInput(press="trained"), root=path.parent)

    def pages():
        total = 0
        for row in data:
            if not isinstance(row, dict) or set(row) != {"title", "page"}:
                raise ValueError("Each item needs only title and page")
            title = decoder.field(row["title"]).visual
            if not 1 <= len(title) <= 96:
                raise ValueError("Index a strip of one to 96 glyphs")
            body = decoder.field(row["page"]).visual
            total += len(body) + len(title)
            if total > 262144:
                raise ValueError("Use a callable collection for larger archives")
            yield title, body

    return Collection(pages())


def library(pages, *, folder=None, model=None, device="cpu", layer=None, emission=None):
    """Return the visual pointer with a read-only collection and optional visual pen.

    Pass either a callable or a JSON path. With no writer folder or custom ILM
    the small default model provides the pen. Use .select or .visit for reading.
    """
    if emission is not None and (
        folder is None or not isinstance(emission, tuple) or len(emission) != 2
    ):
        raise ValueError("Provide a (weights path, SHA-256) pair and the visual writer")
    if model is not None and (folder is not None or layer is not None):
        raise ValueError("A supplied ILM already defines the input and output layers")
    if model is None:
        layer = layer or BookInput(press="trained")
        if folder is None:
            model = ILM(layer=layer)
        else:
            from .feedback import feedback

            model = feedback(folder, device=device, layer=layer)
            if emission is not None:
                from radial.ilm.second_ink import SecondInk

                model.pen = SecondInk.load(model.pen, *emission)
    if not callable(pages):
        pages = collection(pages, layer=model.input)
    return Library.load(HERE / "subject.safetensors", POINTER, pages, device=device, model=model)
