"""Mix generated visual spellings and unencoded image addresses in one answer.

Source rectangles remain in a local bank, outside the fixed symbol vocabulary.
A model may name a position or a range, or return an ordinary surface. A name
has no effect unless its address is in this particular bank. No fuzzy repair.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import re

from PIL import Image

from radial.stream_actions import Spellings
from radial.stream_folio import Folio,Glyph,png,PIXELS,size_ok
from radial.stream_codec import LIMIT
from radial.stream_symbols import CAP


@dataclass(frozen=True)
class Credit:
    origin:str
    item:int
    label:str=''
    source:str=''
    url:str=''


@dataclass(frozen=True)
class Bank:
    items:Folio
    credits:tuple[Credit,...]

    def __post_init__(self):
        if len(self.credits)!=len(self.items):
            raise ValueError('Need one provenance record per source glyph')

    @classmethod
    def empty(cls):
        return cls(Folio(()),())

    def extend(self,items,credits):
        return Bank(Folio((*self.items.cells,*items.cells)),(*self.credits,*credits))

    def include(self,folio,indices=None):
        """Make a local copy address. The position, not its name, is authoritative."""
        ids=tuple(range(len(folio))) if indices is None else tuple(indices)
        return self.extend(folio.take(ids),(Credit('input',i) for i in ids))

    def page(self,record,shelf):
        if record is None or shelf.tiles is None:
            return self
        cells=[]
        metadata=[]
        for j,item in enumerate(record.pictures):
            encoded=shelf.picture(item)
            with Image.open(BytesIO(encoded)) as im:
                cells.append(Glyph.from_image(im,method='reference'))
            link=item.get('link')
            url=link if isinstance(link,str) else ''
            metadata.append(Credit('record',j,str(item['stage']),str(item['source']),url))
        return self.extend(Folio(tuple(cells)),metadata)


@dataclass(frozen=True)
class Insert:
    position:int        # in the final visual stream
    address:int         # zero-based, private to this source
    begin:int           # range of the model's visible handle
    end:int
    credit:Credit
    fingerprint:str


@dataclass(frozen=True)
class Drawing:
    emitted:str
    surface:Folio
    inserted:tuple[Insert,...]
    bank:str
    words:bytes
    unbound:tuple[str,...]

    @property
    def projection(self):
        return self.surface.project()

    def receipt(self):
        from dataclasses import asdict
        return dict(raw=self.emitted,reading=self.projection,images=list(map(asdict,self.inserted)),
                    bank=self.bank,addresses_sha256=hashlib.sha256(self.words).hexdigest(),
                    cells=len(self.surface),fingerprint=self.surface.fingerprint,
                    unresolved=self.unbound)

    def render(self,*,width=44,size=36):
        """A reading copy with line wraps. Use surface.pages() for exact transfer."""
        if type(size)!=int or type(width)!=int or not 8<=size<=128 or not 1<=width<=256:
            raise ValueError('Invalid display dimensions')
        x=y=high=0
        order=[]
        for c in self.surface.cells:
            if c.text=='\n':
                y+=1
                x=0
                continue
            if x==width:
                x=0
                y+=1
            order.append((x,y,c))
            x+=1
            high=max(x,high)
        w=max(1,high)*size
        h=(y+1)*size
        if not size_ok(w,h):
            raise ValueError('Use the lossless pages for long answers')
        page=Image.new('RGB',(w,h),'white')
        for x,y,cell in order:
            page.paste(cell.visual(size),(x*size,y*size))
        return png(page)


# Delimiters are ordinary text emitted by the language model. The caller
# must explicitly select address interpretation for a generated reply.
HANDLE=re.compile(r'\[G([1-9][0-9]{0,4})(?:-G([1-9][0-9]{0,4}))?\]')


def weave(text,spelling:Spellings,bank=None):
    """Resolve generated handles through actual balanced address words.

    In plain text mode (bank=None) even a literal handle remains text.
    Each selected image occupies one output cell regardless of its width.
    """
    if not isinstance(text,str) or len(text)>LIMIT:
        raise ValueError('Expected bounded, exact Unicode')
    text.encode()
    available=bank or Bank.empty()
    ids=[]
    ranges=[]
    bad=[]
    pixels=0
    if bank is not None:
        for match in HANDLE.finditer(text):
            first=int(match[1])-1
            last=int(match[2] or match[1])-1
            if (not 0<=first<=last<len(available.items) or
                    last-first+1>CAP-len(ids)):
                bad.append(match[0])
                continue
            next_ids=range(first,last+1)
            amount=sum(available.items.cells[i].width*available.items.cells[i].height
                       for i in next_ids)
            if amount+pixels>2*PIXELS:
                bad.append(match[0])
                continue
            pixels+=amount
            ids.extend(next_ids)
            ranges.append((match.start(),match.end(),len(ids)))
    name,words=available.items.pointers(ids)
    restored,distances=available.items.dereference(name,words)
    if any(distances):
        raise RuntimeError('Corruption on local visual channel')
    offset=0
    now=0
    cells=[]
    records=[]
    for i,j,n in ranges:
        cells.extend(spelling.render(text[offset:i].encode()).cells)
        while now<n:
            g=restored.cells[now].anonymous()
            records.append(Insert(len(cells),ids[now],i,j,available.credits[ids[now]],g.digest))
            cells.append(g)
            now+=1
        offset=j
    cells.extend(spelling.render(text[offset:].encode()).cells)
    return Drawing(text,Folio(tuple(cells)),tuple(records),name,words,tuple(bad))
