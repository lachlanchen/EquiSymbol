"""Cut temporary names out of a visible message, preserving their exact ink."""

from dataclasses import dataclass
from radial.stream_folio import Folio
from equisymbol.ink_translation import addresses as a
from equisymbol.paired_stream import PairedStrip
from equisymbol.following_ink.runs import Run, ALPHABET
from equisymbol.following_ink.runtime import align
from . import symbols as sym


def plain(ink, text):
    text = a.printed(text)
    if (
        not text
        or not text.isprintable()
        or not text.isascii()
        or len(text) > a.MAX_SOURCE
    ):
        raise ValueError("Choose 1 to 240 English marks or supply a glyph packet")
    v = Folio(tuple(ink.mark(b - 30) for b in text.encode("ascii")))
    return PairedStrip(v, v)


def encode(english, text, spans):
    """Emit one input and no ordinary pointer address for each bound occurrence."""
    if not text or len(text) > a.MAX_SOURCE:
        raise ValueError("Use a single message of up to 240 marks")
    keys = list(english.prefix)
    letters = bytearray()
    addresses = []

    def segment(s):
        if not s:
            return
        raw = s.encode("ascii")
        part = english.encode(raw)
        delta = (len(keys) - len(english.prefix)) << 12
        keys.extend(part.keys[len(english.prefix) : -len(english.suffix)])
        addresses.extend(x + delta for x in part.addresses)
        letters.extend(raw)

    i = 0
    for item in spans:
        segment(text[i : item.start])
        addresses.append(0)
        keys.append(english.size + item.local)
        letters.append(a.LOST)
        i = item.end
    segment(text[i:])
    keys.extend(english.suffix)
    return Run(tuple(keys), bytes(letters), tuple(addresses))


def labels(ink, target, inv):
    by_name = {
        item[1]: ALPHABET + j for j, item in enumerate(inv) if item[0] == "field"
    }
    out = []
    last = 0
    for start, end, value in sym.fields(target):
        if value in by_name:
            out.extend(ink.chinese(target[last:start]))
            out.append(by_name[value])
            last = end
    out.extend(ink.chinese(target[last:]))
    return tuple(out) + (a.STOP,)


def feedback(n, k):
    if k >= ALPHABET:
        return n + (k - ALPHABET)
    return k


@dataclass(frozen=True)
class Message:
    run: Run
    objects: tuple[PairedStrip, ...]
    locations: tuple
    occurrence: tuple

    @classmethod
    def read(cls, ink, english, packet):
        if not isinstance(packet, PairedStrip):
            packet = PairedStrip.loads(packet)
        raw, origin = align(ink, packet.reading)
        text = raw.decode("ascii").replace(chr(a.LOST), sym.OPAQUE)
        originals = packet.original.cells
        shapes = [originals[origin[i]] for i, v in enumerate(raw) if v == a.LOST]
        spans, first, inventory = sym.localize(text, shapes)
        if (
            not raw
            or len(raw) > a.MAX_SOURCE
            or not any(v not in (a.SPACE, a.LOST) for v in raw)
        ):
            raise ValueError("Expected readable English and at most 240 marks")
        run = encode(english, text, spans)
        addresses = tuple((origin[v.start], origin[v.end - 1] + 1) for v in first)
        objects = tuple(packet.select(*span) for span in addresses)
        if len(set(objects)) != len(inventory):
            raise ValueError("Ambiguous temporary names")
        return cls(run, objects, addresses, tuple(s.local for s in spans))

    def recover(self, ink, original, reading):
        if not original or len(original) != len(reading):
            raise ValueError("Expected a complete pair of strips")
        # A bound name has priority only when both visible layers agree.
        for rank, token in enumerate(self.objects):
            if token.original.cells == original and token.reading.cells == reading:
                return ALPHABET + rank
        if len(reading) == 1 and original == reading:
            try:
                return ink.address(reading[0])
            except KeyError:
                pass
        raise ValueError("Output is neither an ordinary mark nor a bound shape")

    def emit(self, ink, action):
        if action >= ALPHABET:
            entry = self.objects[action - ALPHABET]
            return entry.original.cells, entry.reading.cells
        single = (ink.mark(action),)
        return single, single

    def reopen(self, ink, packet, lengths):
        if not lengths and packet is None:
            return ()
        pkt = PairedStrip.loads(packet)
        if any(
            not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in lengths
        ) or sum(lengths) != len(pkt):
            raise ValueError("A decision boundary does not fit the answer")
        result = []
        i = 0
        for n in lengths:
            result.append(
                self.recover(
                    ink, pkt.original.cells[i : i + n], pkt.reading.cells[i : i + n]
                )
            )
            i += n
        return tuple(result)
