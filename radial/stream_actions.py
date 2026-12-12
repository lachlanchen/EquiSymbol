"""A visible, invertible action boundary for two different byte vocabularies.

An action is a short string of glyphs, not necessarily one Unicode scalar.
An incomplete UTF-8 suffix/prefix remains visible as byte marks until it
can be joined to its neighbours. A non-alphabet image remains a Glyph.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from radial.stream_codec import LIMIT,V
from radial.stream_folio import Folio,Glyph
from radial.stream_raster import _HEX,NotASheet,Tiles,pack,unescape


class Unmapped(ValueError):
    """The pixels do not have a canonical byte spelling."""


def mark(value:int,role=False):
    """Grey double rail for an incomplete byte, black closed rail for a control."""
    if type(value)!=int or not (0<=value<256):
        raise ValueError('A mark holds one byte')
    tile=np.full((32,32),255,dtype='u1')
    tile[1:31,0:2]=tile[1:31,-2:]=0 if role else 170
    tile[11:21,8:14]=_HEX[value>>4]
    tile[11:21,18:24]=_HEX[value&15]
    if role:
        tile[1:3]=tile[-3:-1]=0
    return tile


def _gray(tile):
    return Glyph.from_image(Image.fromarray(tile))


def _part(tile):
    if tile.width!=32 or tile.height!=32:
        raise Unmapped('This cell has no byte spelling')
    # RGBA equality is exact. Do not accept alpha masks or tint a label grey.
    data=tile.pixels()
    if (not np.all(data[:,:,3]==255) or not np.array_equal(data[:,:,0],data[:,:,1])
            or not np.array_equal(data[:,:,0],data[:,:,2])):
        raise Unmapped('Colored or transparent glyph')
    return data[:,:,0]


@dataclass(frozen=True)
class Transcode:
    origin:tuple[int,...]       # actual emitted addresses
    tiles:Folio                 # per-action visual evidence
    ends:tuple[int,...]         # exclusive ends preserving the segmentation
    final:Folio                 # rejoined visible reading
    text:str
    destination:tuple[int,...]  # ordinary content only


class Spellings:
    """Close the alphabet under byte fragments without giving them character names."""
    def __init__(self,tiles:Tiles):
        self.tiles=tiles
        self.byte={_gray(mark(i)).rgba:i for i in range(128,256)}
        self.role={_gray(mark(i,True)).rgba:i for i in range(V-LIMIT)}
        # Cache by the actual pixel bytes, independently of labels, boxes and confidence.
        self.cell=lru_cache(maxsize=4096)(self._cell)
        self.read=lru_cache(maxsize=4096)(self._read)

    def _cell(self,c):
        n=ord(c)
        if 0xdc80<=n<=0xdcff:
            return _gray(mark(n-0xdc00))
        return Glyph.from_image(Image.fromarray(self.tiles.tile(c)),text=c,method='symbol')

    def render(self,data:bytes):
        if not isinstance(data,bytes):
            raise TypeError('Expected bytes')
        return Folio(tuple(self.cell(c) for c in data.decode('utf-8','surrogateescape')))

    def _read(self,rgba:bytes):
        if rgba in self.byte:
            return bytes([self.byte[rgba]])
        if rgba in self.role:
            raise Unmapped('A control is not a content symbol')
        tile=_part(Glyph(32,32,rgba))
        try:
            key=pack(tile).tobytes()
            if key in self.tiles.reverse:
                c=self.tiles.reverse[key]
                if c is None:
                    raise Unmapped('Padding has no byte projection')
            else:
                c=unescape(tile)
                if c in self.tiles.table:
                    raise Unmapped('Noncanonical alternative spelling')
        except NotASheet as e:
            raise Unmapped('Unlisted image. Preserve it visually.') from e
        return c.encode()

    def bytes(self,cells:Folio):
        if not isinstance(cells,Folio) or any((c.width,c.height)!=(32,32) for c in cells.cells):
            raise Unmapped('Needs a canonical surface')
        return b''.join(self.read(c.rgba) for c in cells.cells)


class Alphabet:
    def __init__(self,spelling:Spellings,words,encode,*,roles=0):
        self.spelling=spelling
        self.words=tuple(words)
        self.lookup={b:i for i,b in enumerate(self.words)}
        if (not self.words or len(self.lookup)!=len(self.words)
                or any(not isinstance(b,bytes) or not b for b in self.words)
                or roles not in (0,V-LIMIT)):
            raise ValueError('Expected distinct, nonempty byte actions')
        self.roles=roles
        self._encode=encode
        self.action=lru_cache(maxsize=2048,typed=True)(self._action)

    @classmethod
    def native(cls,spelling,codec):
        if len(codec.vocabulary)!=LIMIT:
            raise ValueError('Unexpected native vocabulary size')
        return cls(spelling,codec.vocabulary,codec.encode,roles=V-LIMIT)

    @classmethod
    def qwen(cls,spelling,root=None):
        """Use Qwen's actual BPE merges without added-token or NFC rewriting."""
        from radial.stream_visual_slots import ASSETS,ROOT,PIN
        from tokenizers import Tokenizer
        path=Path(root or ROOT)/'tokenizer.json'
        card=ASSETS.read_bytes()
        if hashlib.sha256(card).hexdigest()!=PIN:
            raise ValueError('Unexpected tokenizer release')
        expected=next(v for v in json.loads(card)['base']['files'] if v['file']==path.name)
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected['sha256']:
            raise ValueError('Wrong tokenizer')
        spec=json.loads(data)
        table=spec['model']['vocab']
        if len(table)!=151643 or set(table.values())!=set(range(len(table))):
            raise ValueError('Unexpected Qwen actions')
        # GPT byte alphabet. Printable byte values are their own codepoints,
        # the others are assigned consecutive characters starting at U+0100.
        visible=set(range(33,127))|set(range(161,173))|set(range(174,256))
        inverse={chr(n):n for n in visible}
        inverse.update({chr(256+i):b for i,b in enumerate(sorted(set(range(256))-visible))})
        words=tuple(bytes(inverse[c] for c in w) for w in sorted(table,key=table.get))
        spec.update(added_tokens=[],normalizer=None)
        bpe=Tokenizer.from_str(json.dumps(spec,ensure_ascii=False))
        return cls(spelling,words,lambda s:bpe.encode(s,add_special_tokens=False).ids)

    def _action(self,i):
        if type(i)!=int or not 0<=i<len(self.words)+self.roles:
            raise ValueError('Unknown model action')
        if i<len(self.words):
            return self.spelling.render(self.words[i])
        return Folio((_gray(mark(i-len(self.words),True)),))

    def address(self,action,*,internal=False):
        """Recover an action *from its image*, without retokenizing neighbouring words."""
        if not isinstance(action,Folio):
            raise TypeError('Expected a glyph stream')
        if internal and self.roles and len(action)==1:
            cell=action.cells[0]
            code=self.spelling.role.get(cell.rgba)
            if code is not None and cell.width==cell.height==32:
                return len(self.words)+code
        key=self.spelling.bytes(action)
        match=self.lookup.get(key)
        if match is None or tuple(c.rgba for c in self.action(match).cells)!=tuple(
                c.rgba for c in action.cells):
            raise Unmapped('Invalid action or noncanonical subdivision')
        return match

    def feedback(self,i):
        """Model-internal action feedback. No externally supplied role is accepted."""
        return self.address(self.action(i),internal=True)

    def encode(self,text):
        data=text.encode('utf-8',errors='strict')
        ids=tuple(self._encode(text))
        if (any(type(i)!=int or not 0<=i<len(self.words) for i in ids) or
                b''.join(self.words[i] for i in ids)!=data):
            raise ValueError('A destination tokenizer changed the content')
        return ids

    def transcode(self,ids,destination=None):
        """Preserve action images even when the second tokenizer changes boundaries."""
        seq=tuple(ids)
        raw=bytearray()
        cells=[]
        ends=[]
        for i in seq:
            unit=self.action(i)
            got=self.address(unit)
            raw.extend(self.words[got])
            cells.extend(unit.cells)
            if len(cells)>LIMIT:
                raise ValueError('Split the answer into shorter runs')
            ends.append(len(cells))
        display=self.spelling.render(bytes(raw))
        text=self.spelling.bytes(display).decode('utf-8',errors='strict')
        return Transcode(seq,Folio(tuple(cells)),tuple(ends),display,text,
                         (destination or self).encode(text))
