"""Build a long stream with a detachable mapping to the user's original material."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .stream_folio import Folio, Glyph, LIMIT
from .stream_scroll import Address, EXTENT


@dataclass(frozen=True)
class Document:
    cells: tuple[Glyph, ...]
    index: tuple[dict, ...]
    readings: tuple[str | None, ...]

    def __post_init__(self):
        if not 0 < len(self.cells) <= EXTENT or len(self.cells) != len(self.readings):
            raise ValueError("Need a reading or explicit absence per source glyph")
        left = 0
        for ref in self.index:
            right = ref["stop"]
            if left != ref["start"] or not left < right <= len(self.cells):
                raise ValueError("Unexpected source position")
            part = Folio(self.cells[left:right])
            if part.strip_labels() != part or part.fingerprint != ref["visual"]:
                raise ValueError("Changed source")
            if ref["kind"] == "text":
                if any(v is None for v in self.readings[left:right]):
                    raise ValueError("Missing source text")
            elif any(v is not None for v in self.readings[left:right]):
                raise ValueError("Unverified source reading")
            left = right
        if left != len(self.cells):
            raise ValueError("Omitted source region")

    @property
    def fingerprint(self):
        h = sha256(b"folio/1")
        for g in self.cells:
            h.update(bytes.fromhex(g.digest))
        return h.hexdigest()

    def locate(self, answer):
        key, errors = Address.receive(answer.packet)
        if any(errors) or key.left != answer.left or key.cells(self.cells) != answer.visual:
            raise ValueError("Answer, address and source must agree")
        out = []
        for i, ref in enumerate(self.index):
            for j in range(max(key.left, ref["start"]), min(key.right, ref["stop"])):
                s = j - ref["start"]
                row = dict(position=j, part=i, cell=s)
                if ref["kind"] == "text":
                    row["scalars"] = ref["offsets"][s : s + 2]
                    if "pieces" in ref:
                        row["pieces"] = ref["pieces"][s]
                if ref["kind"] == "image":
                    row.update(box=ref["boxes"][s], optical=ref["origins"][s])
                out.append(row)
        if len(out) != key.length:
            raise ValueError("Address mismatch")
        return out

    def interpret(self, answer, *, partner=False):
        from .stream_token_marks import vocabulary, partner_bytes

        self.locate(answer)
        labels = self.readings[answer.left : answer.right]
        text = "".join(labels) if None not in labels else None
        result = dict(
            cells=labels, text=text, native_ids=None if text is None else vocabulary().encode(text)
        )
        if partner:
            result["qwen_ids"] = None if text is None else partner_bytes().encode(text)
        return result


def ranges(value):
    """Preserve all characters. Prefer paragraph breaks over other whitespace."""
    at = 0
    while at < len(value):
        end = min(at + LIMIT, len(value))
        if end < len(value):
            stop = value.rfind("\n", at, end)
            if stop < at:
                stop = value.rfind(" ", at, end)
            if stop < at:
                raise ValueError(
                    "Supply separate shaped parts for a run over 16368 scalars with no break"
                )
            end = stop + 1
        yield at, end
        at = end


def assemble(layer, parts):
    from .stream_token_marks import build, token_file

    if not parts or len(parts) > 256:
        raise ValueError("Supply 1 to 256 source parts")
    cells = []
    labels = []
    catalog = []
    area = 0
    budget = 64 << 20

    def add(page, info, names):
        nonlocal area
        area += sum(g.width * g.height for g in page.cells)
        if not len(page) or area > 256_000_000 or len(cells) + len(page) > EXTENT:
            raise ValueError("Use nonempty sources with up to 262144 cells and 256 megapixels in total")
        catalog.append(
            dict(info, start=len(cells), stop=len(cells) + len(page), visual=page.fingerprint)
        )
        cells.extend(page.cells)
        labels.extend(names)

    for original, (kind, content) in enumerate(parts):
        if kind != "--text":
            budget -= Path(content).stat().st_size
            if budget < 0:
                raise ValueError("Use up to 64 MiB of input files")
        if kind == "--file":
            with Path(content).open("rb") as f:
                raw = f.read((2 << 20) + 1)
            if len(raw) > 2 << 20:
                raise ValueError("Text file exceeds 2 MiB")
            kind, content = "--text", raw.decode("utf8")
        if kind in ("--text", "--tokens", "--bytes", "--qwen"):
            mapping = None if kind == "--text" else token_file(kind, content)
            text = content if mapping is None else mapping.text
            if not text or len(text) > 2 << 20:
                raise ValueError("Use 1 to 2097152 scalars per field")
            for base, end in ranges(text):
                visible = layer.shaper(text[base:end])
                offsets = tuple(x + base for x in visible.offsets)
                data = dict(kind="text", original=original, offsets=offsets)
                if mapping is not None:
                    if base or end != len(text):
                        raise ValueError("Use a smaller token segment")
                    data.update(
                        tokenizer=mapping.kind,
                        boundaries=mapping.boundary,
                        pieces=mapping.coordinates(offsets),
                        bytes_sha256=mapping.digest,
                    )
                add(visible.cells, data, [text[a:b] for a, b in zip(offsets, offsets[1:])])
        else:
            msg = build(layer, [(kind, content)])
            (info,) = msg.index
            add(msg.visual, dict(info, original=original), msg.readings)
    return Document(tuple(cells), tuple(catalog), tuple(labels))
