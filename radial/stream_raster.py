"""Reversible, human-visible glyph sheets for the intermediate text surface.

The optional transport is deterministic. Photographs and scans have a
separate trainable image path. No PNG text field or external address stream
is necessary to read a sheet.
"""
from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE=32
COLUMNS=32
MAX_CELLS=16384
MAX_DIM=8192
MODE='ink-grid-32/1'
HOME=Path(__file__).resolve().parent.parent/'models/glyph-stream/tiles'


class NotASheet(ValueError):
    """The image is not an exact unaltered glyph stream."""


def _glyph(rows):
    return np.array([[0 if (r&(4>>x)) else 255 for x in range(3)] for r in rows],dtype='u1')


# Visible 3x5 hex type, doubled in both axes for unrepresented characters.
_HEX=np.array([_glyph(rows).repeat(2,axis=0).repeat(2,axis=1) for rows in (
    (7,5,5,5,7),(2,6,2,2,7),(7,1,7,4,7),(7,1,7,1,7),
    (5,5,7,1,1),(7,4,7,1,7),(7,4,7,5,7),(7,1,2,2,2),
    (7,5,7,5,7),(7,5,7,1,7),(2,5,7,5,5),(6,5,6,5,6),
    (7,4,4,4,7),(6,5,5,5,6),(7,4,7,4,7),(7,4,7,4,4))])
_REVERSE={b.tobytes():i for i,b in enumerate(_HEX)}
_BOXES=tuple((slice(y,y+10),slice(x,x+6)) for y in (5,17) for x in (5,13,21))
_FRAME=np.full((SIZE,SIZE),255,dtype='u1')
_FRAME[[1,-2],1:-1]=85
_FRAME[1:-1,[1,-2]]=85


def escape(c):
    n=ord(c)
    if 0xd800<=n<=0xdfff:
        raise ValueError('Surrogates are not Unicode scalar values')
    out=_FRAME.copy()
    for i,box in enumerate(_BOXES):
        out[box]=_HEX[(n>>(20-4*i))&15]
    return out


def unescape(tile):
    if tile.shape!=(SIZE,SIZE) or tile[1,1]!=85:
        raise NotASheet('Unknown glyph')
    n=0
    for box in _BOXES:
        d=_REVERSE.get(tile[box].tobytes())
        if d is None:
            raise NotASheet('Damaged code point')
        n=(n<<4)|d
    if n>0x10ffff or 0xd800<=n<=0xdfff or not np.array_equal(tile,escape(chr(n))):
        raise NotASheet('Noncanonical code point')
    return chr(n)


def special():
    space=np.full((SIZE,SIZE),255,dtype='u1')
    pad=space.copy()
    for i in range(5):
        pad[14+i:16+i,14+i:16+i]=170
        pad[14+i:16+i,17-i:19-i]=170
    newline=space.copy()
    newline[8:21,24:26]=85
    newline[19:21,7:26]=85
    for i in range(7):
        newline[19-i:21-i,6+i:8+i]=85
        newline[19+i:21+i,6+i:8+i]=85
    return {None:pad,' ':space,'\n':newline}


def pack(raw):
    """Pack four greys per byte. Reject data that would undergo quantization."""
    if raw.dtype!=np.uint8 or raw.shape[-2:]!=(SIZE,SIZE) or np.any(raw%85):
        raise NotASheet('Expected 32 × 32 cells at four exact grey levels')
    v=(raw//85).reshape(raw.shape[:-1]+(SIZE//4,4))
    return (v[...,0]<<6)|(v[...,1]<<4)|(v[...,2]<<2)|v[...,3]


def unpack(raw):
    x=np.asarray(raw,dtype=np.uint8)
    if x.shape[-2:]!=(SIZE,SIZE//4):
        raise ValueError('Unexpected packed glyph size')
    b=np.array((6,4,2,0),dtype=np.uint8)
    return (((x[...,None]>>b)&3)*85).reshape(x.shape[:-1]+(SIZE,))


@dataclass(frozen=True)
class Sheet:
    png:bytes
    columns:int
    rows:int
    length:int
    escapes:int

    def payload(self):
        return dict(format=MODE,columns=self.columns,rows=self.rows,length=self.length,
                    escapes=self.escapes,sha256=hashlib.sha256(self.png).hexdigest())


def raster(image):
    """Accept an actual pixel plane without palette rounding or alpha loss."""
    if not isinstance(image,Image.Image):
        raise TypeError('Expected a decoded image')
    if (image.width%SIZE or image.height%SIZE or not image.width or not image.height
            or max(image.size)>MAX_DIM or image.width*image.height>MAX_CELLS*SIZE**2):
        raise NotASheet('Unexpected grid size')
    if image.mode not in ('L','RGB','RGBA') or 'transparency' in image.info:
        raise NotASheet('Expected opaque grey cells')
    data=np.asarray(image)
    if data.ndim==3:
        if data.shape[2]==4 and np.any(data[:,:,3]!=255):
            raise NotASheet('Transparency in a glyph')
        if not np.array_equal(data[:,:,0],data[:,:,1]) or not np.array_equal(data[:,:,1],data[:,:,2]):
            raise NotASheet('Expected grey ink')
        data=data[:,:,0]
    return data


class Tiles:
    def __init__(self,alphabet,raw):
        if len(set(alphabet))!=len(alphabet) or any(c in alphabet for c in ('\n',' ')):
            raise ValueError('Duplicate or reserved character')
        if len(raw)!=len(alphabet)*SIZE**2//4:
            raise ValueError('Unexpected palette size')
        self.table={c:pack(t).tobytes() for c,t in special().items()}
        step=SIZE**2//4
        # All canonical escapes have this top-left grey pixel, absent from
        # ordinary tiles with a clear two-pixel border.
        for i,c in enumerate(alphabet):
            b=raw[i*step:(i+1)*step]
            if b[SIZE//4]!=255:
                raise ValueError('Ordinary cell intersects the escape frame')
            self.table[c]=b
        self.reverse={tile:c for c,tile in self.table.items()}
        if len(self.table)!=len(self.reverse):
            raise ValueError('One bitmap has more than one reading')

    @classmethod
    def load(cls,folder=HOME,*,expected=None):
        path=Path(folder)
        raw=(path/'manifest.json').read_bytes()
        if expected is not None and hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError('Wrong tile manifest')
        card=json.loads(raw)
        if card['format']!=MODE:
            raise ValueError('Unknown sheet format')
        data=(path/'palette.bin').read_bytes()
        if hashlib.sha256(data).hexdigest()!=card['sha256']:
            raise ValueError('Wrong palette fingerprint')
        return cls(card['alphabet'],data)

    def tile(self,c):
        if not isinstance(c,str) or len(c)!=1:
            raise TypeError('Expected one scalar')
        if c not in self.table:
            return escape(c)
        data=np.frombuffer(self.table[c],np.uint8).reshape(SIZE,SIZE//4)
        return unpack(data)

    def render(self,text,columns=COLUMNS):
        if not isinstance(text,str):
            raise TypeError('Expected Unicode')
        if type(columns)!=int or not 1<=columns<=MAX_DIM//SIZE:
            raise ValueError('Invalid grid width')
        cols=min(columns,max(1,len(text)))
        rows=max(1,(len(text)+cols-1)//cols)
        if rows*cols>MAX_CELLS or rows*SIZE>MAX_DIM:
            raise ValueError('Glyph grid is too large')
        cells=np.empty((rows*cols,SIZE,SIZE//4),dtype=np.uint8)
        escapes=0
        for i in range(rows*cols):
            c=text[i] if i<len(text) else None
            b=self.table.get(c)
            if b is None:
                escapes+=1
                cells[i]=pack(escape(c))
            else:
                cells[i]=np.frombuffer(b,np.uint8).reshape(SIZE,SIZE//4)
        sheet=unpack(cells).reshape(rows,cols,SIZE,SIZE).transpose(0,2,1,3)
        img=Image.fromarray(sheet.reshape(rows*SIZE,cols*SIZE))
        png=BytesIO()
        img.save(png,format='PNG',compress_level=4)
        return Sheet(png.getvalue(),cols,rows,len(text),escapes)

    def read(self,image,*,explicit=True):
        if isinstance(image,(bytes,bytearray)):
            if len(image)>24*1024*1024:
                raise NotASheet('Too many bytes')
            with Image.open(BytesIO(image)) as pic:
                return self.read(pic,explicit=explicit)
        gray=raster(image)
        rows,cols=gray.shape[0]//SIZE,gray.shape[1]//SIZE
        grid=gray.reshape(rows,SIZE,cols,SIZE).transpose(0,2,1,3)
        n=rows*cols
        code=pack(grid).reshape(n,-1)
        ended=False
        text=[]
        for i in range(n):
            b=code[i].tobytes()
            if b in self.reverse:
                c=self.reverse[b]
                if c is None:
                    ended=True
                    continue
            else:
                c=unescape(grid[i//cols,i%cols])
                if c in self.table:
                    raise NotASheet('A palette glyph must use its normal form')
            if ended:
                raise NotASheet('Interior padding is not valid')
            text.append(c)
        if (not text and n>1) or (text and n-len(text)>=cols):
            raise NotASheet('Unexpected trailing row')
        value=''.join(text)
        if not explicit and not value.strip():
            raise NotASheet('A blank surface needs explicit import')
        return value
