"""An ordered image stream whose atoms need no permanent character numbers.

A frame contains visible geometric ticks and unmodified RGBA rectangles.
There is no transcript, lookup ID, text chunk, shape hash or embedded sidecar.
The normalized model view is distinct from the lossless return path.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import math
import struct

import numpy as np
from PIL import Image

from radial.stream_codec import LIMIT
from radial.stream_symbols import encode,decode,CAP

PAPER=(255,255,255,255)
EDGE=(196,212,202,255)
JOINT=(89,118,103,255)
TAG=np.array([[JOINT,EDGE,PAPER,JOINT],[EDGE,JOINT,EDGE,PAPER]],dtype='u1')
PIXELS=32_000_000
SIDE=16384
MAX_BYTES=PIXELS*5


class NotFolio(ValueError):
    """The image does not follow the open-cell frame convention."""


def png(image):
    out=BytesIO()
    image.save(out,format='PNG',compress_level=4)
    return out.getvalue()


def size_ok(w,h):
    return min(w,h)>0 and max(w,h)<=SIDE and w*h<=PIXELS


@dataclass(frozen=True,slots=True)
class Glyph:
    """Source pixels with optional, removable readings and locations.

    A reading can be a hypothesis. It is never consulted by the image encoder.
    Coordinates refer to the rectified source plane if present.
    """
    width:int
    height:int
    rgba:bytes
    box:tuple[int,int,int,int]|None=None
    line:int=0
    text:str|None=None
    suggested:str|None=None
    confidence:float|None=None
    method:str='visual'

    def __post_init__(self):
        if (type(self.width)!=int or type(self.height)!=int
                or not size_ok(self.width,self.height) or not isinstance(self.rgba,bytes)
                or len(self.rgba)!=self.width*self.height*4):
            raise ValueError('Malformed glyph rectangle')
        for s in (self.text,self.suggested):
            if s is not None and (not isinstance(s,str) or len(s)!=1 or 0xD800<=ord(s)<=0xDFFF):
                raise ValueError('A reading is one scalar or absent')
        if self.confidence is not None and not (0<=self.confidence<=1):
            raise ValueError('Invalid confidence')
        if self.box is not None:
            x,y,r,b=self.box
            if min(x,y)<0 or r-x!=self.width or b-y!=self.height:
                raise ValueError('Glyph size and location disagree')

    @classmethod
    def from_image(cls,image,**kw):
        if not isinstance(image,Image.Image) or not size_ok(*image.size):
            raise ValueError('Expected a bounded image')
        return cls(image.width,image.height,image.convert('RGBA').tobytes(),**kw)

    def pixels(self):
        return np.frombuffer(self.rgba,dtype=np.uint8).reshape(self.height,self.width,4)

    def original(self):
        return Image.frombytes('RGBA',(self.width,self.height),self.rgba)

    @property
    def digest(self):
        return hashlib.sha256(struct.pack('<II',self.width,self.height)+self.rgba).hexdigest()

    def visual(self,side=32):
        """Aspect-preserving model view. The carrier still keeps all source pixels."""
        if type(side)!=int or not 1<=side<=512:
            raise ValueError('Invalid view size')
        img=self.original()
        back=Image.new('RGB',img.size,'white')
        back.paste(img,mask=img.getchannel('A'))
        if back.size==(side,side):
            return back
        scale=side/max(img.size)
        width=max(1,round(scale*self.width))
        height=max(1,round(scale*self.height))
        out=Image.new('RGB',(side,side),'white')
        out.paste(back.resize((width,height),Image.Resampling.LANCZOS),
                  ((side-width)//2,(side-height)//2))
        return out

    def anonymous(self):
        return Glyph(self.width,self.height,self.rgba)


def _frame(cells,columns,sx=None,sy=None):
    if type(columns)!=int or not 1<=columns<=256 or not cells or len(cells)>LIMIT:
        raise ValueError('Expected 1 to 256 columns and a nonempty glyph bank')
    cols=min(columns,len(cells))
    rows=(len(cells)+cols-1)//cols
    dx=max(c.width for c in cells)+4 if sx is None else sx
    dy=max(c.height for c in cells)+4 if sy is None else sy
    w=5+cols*dx
    h=5+rows*dy
    if not size_ok(w,h):
        raise ValueError('Glyph frame too large. Split into pages.')
    a=np.full((h,w,4),255,dtype=np.uint8)
    a[:2,:4]=TAG
    a[0,4::dx]=JOINT
    a[4::dy,0]=JOINT
    for i,c in enumerate(cells):
        x,y=4+(i%cols)*dx,4+(i//cols)*dy
        # A ruler along each edge encodes only the physical size of the crop.
        a[y,x]=JOINT
        a[y,x+2:x+2+c.width]=EDGE
        a[y+2:y+2+c.height,x]=EDGE
        a[y+2:y+2+c.height,x+2:x+2+c.width]=c.pixels()
    return a


def _ruler(line):
    steps=np.flatnonzero(np.all(line[4:]==JOINT,axis=1))+4
    if (not 2<=len(steps) or steps[0]!=4 or steps[-1]!=len(line)-1 or
            steps[1]<9 or np.any(np.diff(steps)!=steps[1]-4)):
        raise NotFolio('Broken edge ruler')
    return int(steps[1]-4),len(steps)-1


def _measure(line):
    valid=np.all(line==EDGE,axis=1)
    n=int(valid.sum())
    if not n or not valid[:n].all():
        raise NotFolio('Missing or broken crop length')
    return n


def _raster(image):
    if isinstance(image,(bytes,bytearray)):
        if len(image)>MAX_BYTES:
            raise NotFolio('Oversized page')
        with Image.open(BytesIO(image)) as pic:
            return _raster(pic)
    if not isinstance(image,Image.Image) or not size_ok(*image.size) or image.width<10 or image.height<10:
        raise NotFolio('Wrong frame size')
    if image.mode not in ('RGB','RGBA') or not np.array_equal(
            np.asarray(image.crop((0,0,4,2)).convert('RGBA')),TAG):
        raise NotFolio('No geometric frame')
    return np.asarray(image.convert('RGBA'))


@dataclass(frozen=True,slots=True)
class Folio:
    cells:tuple[Glyph,...]

    def __post_init__(self):
        if (not isinstance(self.cells,tuple) or len(self.cells)>LIMIT
                or any(not isinstance(c,Glyph) for c in self.cells)):
            raise ValueError('Expected a bounded tuple of visual cells')

    def __len__(self):
        return len(self.cells)

    @classmethod
    def typed(cls,text,tiles):
        if not isinstance(text,str) or len(text)>LIMIT:
            raise ValueError('Text is too long for one folio')
        cells=[]
        line=0
        for c in text:
            img=Image.fromarray(tiles.tile(c))
            cells.append(Glyph.from_image(img,line=line,text=c,method='typed'))
            line+=int(c=='\n')
        return cls(tuple(cells))

    @property
    def fingerprint(self):
        h=hashlib.sha256(b'folio/1')
        for c in self.cells:
            h.update(bytes.fromhex(c.digest))
        return h.hexdigest()

    def strip_labels(self):
        return Folio(tuple(c.anonymous() for c in self.cells))

    def project(self,missing='\ufffc',*,suggestions=False):
        """A display string. Object replacement leaves the cell visible in the image."""
        return ''.join(c.text if c.text is not None else
            (c.suggested if suggestions and c.suggested is not None else missing)
            for c in self.cells)

    def take(self,indices):
        ids=tuple(indices)
        if len(ids)>LIMIT or any(type(i)!=int or not 0<=i<len(self) for i in ids):
            raise ValueError('Invalid glyph address')
        if sum(self.cells[i].width*self.cells[i].height for i in ids)>PIXELS*2:
            raise ValueError('Too many source pixels')
        return Folio(tuple(self.cells[i] for i in ids))

    def pointers(self,indices):
        """Balanced addresses in a local, authenticated visual bank."""
        chosen=tuple(indices)
        if len(chosen)>CAP:
            raise ValueError('Too many pointers')
        self.take(chosen)
        return self.fingerprint,encode(chosen)

    def dereference(self,bank,words):
        if bank!=self.fingerprint:
            raise ValueError('Wrong local visual bank')
        got=decode(words)
        return self.take(got.ids),got.changes

    def framed(self,columns=16):
        return png(Image.fromarray(_frame(self.cells,columns)))

    def pages(self,columns=16,limit=1024):
        """Yield original-resolution pages while bounding waste from uneven sizes."""
        if type(columns)!=int or not 1<=columns<=256 or type(limit)!=int or not 1<=limit<=LIMIT:
            raise ValueError('Invalid page limits')
        start=0
        while start<len(self):
            w=h=area=0
            end=start
            while end<min(len(self),start+limit):
                c=self.cells[end]
                n=end-start+1
                area+=c.width*c.height
                w=max(w,c.width+4)
                h=max(h,c.height+4)
                x=5+min(columns,n)*w
                y=5+math.ceil(n/columns)*h
                if not size_ok(x,y) or (n>1 and x*y>max(256**2,6*area)):
                    break
                end+=1
            if end==start:
                raise ValueError('Individual glyph too large for framing')
            yield self.take(range(start,end)).framed(columns)
            start=end

    @classmethod
    def read(cls,image,tiles=None):
        """Recover exact RGBA rectangles without any model, metadata or labels."""
        a=_raster(image)
        dx,nx=_ruler(a[0])
        dy,ny=_ruler(a[:,0])
        if nx>256 or nx*ny>LIMIT+nx-1:
            raise NotFolio('Unexpected cell dimensions')
        out=[]
        complete=False
        for i in range(nx*ny):
            x,y=4+(i%nx)*dx,4+(i//nx)*dy
            if not np.array_equal(a[y,x],JOINT):
                complete=True
                continue
            if complete or len(out)>=LIMIT:
                raise NotFolio('Cells after end')
            w=_measure(a[y,x+2:x+dx-2])
            h=_measure(a[y+2:y+dy-2,x])
            region=a[y+2:y+2+h,x+2:x+2+w]
            c=None
            if tiles is not None and (w,h)==(32,32):
                from radial.stream_raster import NotASheet
                try:
                    c=tiles.read(Image.fromarray(region),explicit=True) or None
                except NotASheet:
                    pass
            out.append(Glyph(w,h,region.tobytes(),text=c,method='exact' if c is not None else 'visual'))
        if not out or len(out)<nx or len(out)<=(ny-1)*nx:
            raise NotFolio('Invalid trailing spaces')
        # Reject arbitrary ink outside the stated rectangles, including the
        # edges. The representation is canonical at a given column count.
        obj=cls(tuple(out))
        if max(c.width for c in out)+4!=dx or max(c.height for c in out)+4!=dy:
            raise NotFolio('Unexpected frame padding')
        if not np.array_equal(_frame(obj.cells,nx),a):
            raise NotFolio('Unexpected data outside the glyphs')
        return obj

    @classmethod
    def join(cls,pages,tiles=None):
        cells=[]
        total=0
        for page in pages:
            cur=cls.read(page,tiles)
            total+=sum(c.width*c.height for c in cur.cells)
            if total>PIXELS*2 or len(cells)+len(cur)>LIMIT:
                raise NotFolio('Too many glyphs')
            cells.extend(cur.cells)
        return cls(tuple(cells))

    def canvas(self,columns=16,side=32):
        """One normalized visual slot per cell in row-major order, with white padding."""
        if not self.cells or type(columns)!=int or type(side)!=int or not 1<=columns<=256 or not 1<=side<=512:
            raise ValueError('Invalid optical canvas')
        cols=min(columns,len(self))
        rows=math.ceil(len(self)/cols)
        if not size_ok(cols*side,rows*side):
            raise ValueError('Oversized canvas')
        img=Image.new('RGB',(cols*side,rows*side),'white')
        for i,c in enumerate(self.cells):
            img.paste(c.visual(side),((i%cols)*side,(i//cols)*side))
        return img
