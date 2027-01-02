"""Expand the set of visual writing actions without renumbering an old action."""

from copy import copy
import gzip
from hashlib import sha256
from io import BytesIO
import json
from struct import unpack_from

from radial.ilm.tokens import lexicon
from equisymbol.coherent_reading import installation
from equisymbol.ink_translation.addresses import pixels
from equisymbol.answer_runs.tape import (
    Tape,
    BARRIER,
    MAX_WIDTH,
    TOKEN,
    DIRECTORY,
    checked,
)

# Plain byte BPE can contain partial characters. Only complete literal strings
# qualify as visual outputs. Never decode a partial character to a substitute.
BYTE = (*range(33), *range(127, 161), 173)


def ordinary(label):
    return bytes(n if n < 256 else BYTE[n - 256] for n in map(ord, label)).decode(
        "utf-8"
    )


def shapes(compressed):
    with gzip.GzipFile(fileobj=BytesIO(compressed)) as fp:
        width = unpack_from("<I", fp.read(24), 8)[0]
        return json.loads(fp.read(width))


def inventory():
    blob, meta, *_ = installation.installed()
    old = installation.ROOT / "evidence/stream-v1/open-reading/site.json"
    spec = json.loads(old.read_bytes())["spec"]
    if (
        spec["sha"] != meta["base"]
        or spec["file"] != "read-" + meta["base"][:16] + ".eqm"
    ):
        raise ValueError("Unexpected initial visual table")
    initial = shapes(
        installation.checked(installation.ROOT / "docs" / spec["file"], meta["base"])
    )["alphabet"]
    forms = shapes(blob)["forms"]
    if len(initial) != 8287 or len(forms) != 1834:
        raise ValueError("Unexpected joint reader")
    return initial[:95] + initial[96:], forms


def palette(surface, shared, fresh, codec):
    merged = copy(surface)
    merged.names = list(surface.names)
    merged.picture = list(surface.picture)
    merged.destination = dict(surface.destination)
    merged.inverse = dict(surface.inverse)
    if (
        len(shared) != len(surface.destination)
        or set(shared) != surface.destination.keys()
    ):
        raise ValueError("Different shared glyph inventory")
    for name in [*shared, *fresh]:
        if not isinstance(name, str) or len(name) != 1:
            raise ValueError("An address should name one cell")
        shape = codec.alphabet.spelling.cell(name).anonymous()
        key = pixels(shape)
        if codec.known(shape) != name:
            raise ValueError("Cell cannot be reread")
        if name in surface.destination:
            if name in fresh or surface.inverse.get(key) != surface.destination[name]:
                raise ValueError("Original mark address changed")
        else:
            if name in merged.destination or key in merged.inverse:
                raise ValueError("Duplicate shape")
            address = len(merged.names)
            merged.destination[name] = merged.inverse[key] = address
            merged.picture.append(shape)
            merged.names.append(name)
    return merged


def extra(ink, origin, encoding, tokenizer):
    singles = set()
    additions = []
    for word, key in sorted(
        encoding["model"]["vocab"].items(), key=lambda item: item[1]
    ):
        try:
            raw = ordinary(word)
            if not 0 < len(raw) <= MAX_WIDTH:
                continue
            letters = tuple(ink.destination[x] for x in raw)
        except (UnicodeError, KeyError):
            continue
        if max(letters) < origin:
            continue
        additions.append((letters, (key,)))
        if len(letters) == 1:
            singles.add(letters[0])
    for key in range(origin, len(ink.names)):
        if key in singles:
            continue
        one = tokenizer.encode(ink.names[key], add_special_tokens=False).ids
        if len(one) < 2:
            raise ValueError("A single-piece address is missing")
        additions.append(((key,), tuple(one)))
    return additions


def add(abc, rows):
    """Put extra actions immediately before the input-only rows."""
    q = copy(abc)
    start = abc.count
    n = len(rows)
    if n == 0 or start != len(abc.paths) or len(abc.seeds) != abc.width:
        raise ValueError("Invalid table boundary")

    def shift(a):
        return tuple(k + n if k >= start else k for k in a)

    q.paths = abc.paths + tuple(v[0] for v in rows)
    q.seeds = abc.seeds[:start] + tuple(v[1] for v in rows) + abc.seeds[start:]
    q.indices = {p: i for i, p in enumerate(q.paths)}
    q.count = len(q.paths)
    q.width = len(q.seeds)
    if len(q.indices) != q.count or q.width != abc.width + n:
        raise ValueError("A surface occurs twice")
    q.prefix = shift(abc.prefix)
    q.suffix = shift(abc.suffix)
    q.lookup = shift(abc.lookup)
    return q


def expand(old):
    shared, fresh = inventory()
    ink = palette(old.ink, shared, fresh, lexicon())
    enc = checked(DIRECTORY / "tokenizer.json", TOKEN)
    first = len(old.ink.names)
    rows = extra(ink, first, enc, old.bpe)
    table = add(old.abc, rows)
    new = Tape(table, ink, enc)
    if any((k,) not in table.indices for k in range(first, len(ink.names))):
        raise ValueError("Missing a single shape")
    if new.prefix != tuple(
        k if k < old.abc.count else k + len(rows) for k in old.prefix
    ):
        raise ValueError("The prompt changed")
    return new


def changed(marks, original):
    n = len(original.ink.names)
    return any(k >= n for k in marks)


def confirm(before, after, origin):
    return tuple(BARRIER if k >= origin else k for k in after) == before


def manifest(old, new):
    rows = [
        (p, w)
        for p, w in zip(
            new.abc.paths[old.abc.count :],
            new.abc.seeds[old.abc.count : new.abc.count],
            strict=True,
        )
    ]
    letters = [
        (s, pixels(x)[:2], pixels(x)[2].hex())
        for s, x in zip(new.ink.names[2:], new.ink.picture[2:], strict=True)
    ]

    def digest(v):
        return sha256(
            json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()

    return dict(
        first_address=len(old.ink.names),
        marks=len(letters),
        forms=len(letters) - len(old.ink.destination),
        tiles=digest(letters),
        original=old.abc.count,
        offered=new.abc.count,
        extra=len(rows),
        constructed=sum(len(w) > 1 for _, w in rows),
        singles=sum(len(p) == 1 for p, _ in rows),
        additions=digest(rows),
        table=new.abc.width,
    )
