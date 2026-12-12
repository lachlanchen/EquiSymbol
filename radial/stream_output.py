"""Executable visual boundary common to small and assisted generation.

The wire keeps generated IDs as well as a byte-faithful action surface. A
late projection may merge UTF-8 fragments or resolve a model-chosen image.
"""
from __future__ import annotations

from dataclasses import dataclass

from radial.stream_factor_code import PublicWire, VisualChannel
from radial.stream_folio import Folio
from radial.stream_weave import Bank, Drawing, weave


@dataclass(frozen=True)
class Surface:
    actions: tuple[int,...]
    stops: tuple[tuple[int,int],...]
    stop: str
    tiles: Folio
    ends: tuple[int,...]
    visible: Folio
    raw: bytes
    drawing: Drawing
    sent: PublicWire
    destination: PublicWire|None

    @property
    def valid_utf8(self):
        try:
            self.raw.decode()
        except UnicodeError:
            return False
        return True

    @property
    def text(self):
        """Literal model surface, including handles. Incomplete bytes lack a text projection."""
        return self.raw.decode(errors='strict') if self.valid_utf8 else None

    @property
    def reading(self):
        return self.drawing.projection

    def receipt(self):
        return dict(actions=self.actions,stop=self.stop,controls=self.stops,valid_utf8=self.valid_utf8,
                    utf8_hex=self.raw.hex(),generated_text=self.text,
                    visual_actions=self.tiles.fingerprint,ends=self.ends,
                    rejoined=self.visible.fingerprint,wire=self.sent.summary(),
                    projection=self.drawing.receipt(),
                    destination=None if self.destination is None else dict(
                        ids=self.destination.addresses,**self.destination.summary()))


def output(channel:VisualChannel, ids, stop, *, bank:Bank|None=None,
           destination:VisualChannel|None=None, entries=None):
    """Read addresses back from the emitted tiles instead of trusting their labels.

    Only a complete byte sequence can be retokenized. Preserve individual visual
    marks even when generation breaks off between consecutive UTF-8 pieces.
    """
    origin=channel.alphabet
    count=len(origin.words)
    bound=count+origin.roles if entries is None else entries
    seq=tuple(ids)
    if any(type(i)!=int or not 0<=i<bound for i in seq):
        raise ValueError('Invalid generated symbol')
    stops=tuple((p,i) for p,i in enumerate(seq) if i>=count)
    cells=[]
    ends=[]
    relayed=[]
    for i in seq:
        if i>=count:
            continue
        action=origin.action(i)
        relayed.append(origin.address(action))
        cells.extend(action.cells)
        ends.append(len(cells))
    actual=Folio(tuple(cells))
    wire=channel.relay(relayed)
    if wire.addresses!=tuple(i for i in seq if i<count):
        raise RuntimeError('Visual rendering changed an action')
    byte_string=origin.spelling.bytes(actual)
    visible=origin.spelling.render(byte_string)
    if origin.spelling.bytes(visible)!=byte_string:
        raise RuntimeError('Joining adjacent byte fragments changed the content')
    try:
        string=byte_string.decode('utf-8')
    except UnicodeError:
        # No U+FFFD repair. Unfinished bytes remain explicit double-rail marks.
        converted=None
        drawing=Drawing(visible.project(),visible,(),(bank or Bank.empty()).items.fingerprint,b'',())
    else:
        converted=(destination or channel).input(visible)
        drawing=weave(string,origin.spelling,bank)
    return Surface(seq,stops,stop,actual,tuple(ends),visible,byte_string,drawing,wire,converted)


def through_prefix(row,channel):
    """Transport all public symbols. Internal roles are kept outside the channel."""
    seq=tuple(row)
    limit=len(channel.alphabet.words)
    # The input is already framed. A role has a separate visible spelling in
    # the small model and must remain an internal address.
    units=[channel.alphabet.feedback(i) for i in seq]
    recovered=iter(channel.relay(i for i in units if i<limit).addresses)
    done=tuple(next(recovered) if i<limit else i for i in units)
    if done!=seq:
        raise RuntimeError('Corrupt input')
    return done


class Feedback:
    """Mixin for compact, packed and explicit-field native decoders."""
    channel:VisualChannel

    def hidden(self,ids,cache):
        restored=ids.new_tensor([through_prefix(row,self.channel) for row in ids.tolist()])
        return super().hidden(restored,cache)
