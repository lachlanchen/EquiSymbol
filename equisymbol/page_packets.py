"""Input formats and evidence packets shared by the page readers."""

from hashlib import sha256
import json
from pathlib import Path

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png
from .document_eye import notice, placed, runtime
from .visual_dialogue import print_run
from .visible_reply import Carrier


def blob(path):
    p = Path(path)
    if not p.is_file() or p.stat().st_size > notice.leaf.MAXIMUM:
        raise ValueError("Expected a local, regular file within the size limit")
    with p.open("rb") as f:
        data = f.read(notice.leaf.MAXIMUM + 1)
    if len(data) > notice.leaf.MAXIMUM:
        raise ValueError("Split the file")
    if data.startswith(placed.MAGIC):
        return placed.unpack(data)
    if p.suffix.lower() == ".txt":
        return data.decode("utf-8-sig")
    if p.suffix.lower() == ".json":
        values = json.loads(data)
        if not isinstance(values, list) or not all(
            isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in values
        ):
            raise ValueError("Use a JSON array of nonnegative vocabulary addresses")
        return values
    return data


def value(raw, size):
    if isinstance(raw, bytes) and raw.startswith(placed.MAGIC):
        raw = placed.unpack(raw)
    if isinstance(raw, Folio):
        if not 0 < len(raw) <= size:
            raise ValueError("Supply a shorter strip")
        return "glyphs", raw.strip_labels()
    if isinstance(raw, list) and (
        not 0 < len(raw) <= 4 * size
        or any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in raw)
    ):
        raise ValueError("Invalid token list")
    if isinstance(raw, str):
        raw = "".join(" " if c.isspace() else c for c in raw)
    return notice.value(raw, size + 1)


def digest(data):
    return sha256(data).hexdigest()


def packet(name, files, strip, *, photo=None, boxes=None):
    if not 0 < len(strip) <= 4096:
        raise ValueError("Use a nonempty stream within the page budget")
    if (photo is None) != (boxes is None):
        raise ArithmeticError("The original page and positions belong together")
    c = Carrier.make(lexicon(), strip)
    if c.corrections or c.ink != strip:
        raise ArithmeticError("The output glyphs changed")
    if photo is None:
        photo, boxes = print_run.proof(strip)
    data = png(photo)
    runtime.verify(c.payload, data, boxes, strip)
    files[name + ".png"] = data
    files[name + ".eqg"] = c.payload
    return dict(
        marks=len(strip),
        boxes=[list(map(int, z)) for z in boxes],
        packet=digest(c.payload),
        png=digest(data),
        unidentified=len(c.unidentified),
        text=None if c.unidentified else "".join(c.characters),
        addresses=None if c.unidentified else list(c.addresses),
    )


def material(root, files):
    for name, payload in files.items():
        path = root / name
        if path.parent != root:
            raise ValueError("Unexpected output name")
        with path.open("xb") as h:
            h.write(payload)
