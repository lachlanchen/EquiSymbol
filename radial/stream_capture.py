"""Recover a sequence of original rasters inside the camera path.

Letters from CTC provide positional hypotheses. The visual carrier is the
actual crop, including when the proposed reading is absent or mistaken.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np
from PIL import Image,ImageOps

from radial.glyph_pixels import ink_field
from radial.stream_codec import LIMIT
from radial.stream_folio import Folio,Glyph,NotFolio,size_ok
from radial.stream_raster import Tiles,NotASheet
from radial.stream_vision import image_from,Stream


def upright(image,view):
    """Apply the camera's orientation to a distinct, unthresholded image plane."""
    picture=ImageOps.exif_transpose(image)
    if not size_ok(*picture.size):
        raise ValueError('Expect a bounded page')
    raw=np.asarray(picture.convert('RGBA'))
    if abs(view.deskew)>0:
        h,w=raw.shape[:2]
        affine=cv2.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),-float(view.deskew),1.)
        raw=cv2.warpAffine(raw,affine,(w,h),flags=cv2.INTER_CUBIC,
                            borderValue=(255,255,255,255))
    return Image.fromarray(np.ascontiguousarray(np.rot90(raw,-view.orientation.turns)))


def bound(a,b,limit):
    lo=max(0,min(math.floor(a),limit-1))
    return lo,min(limit,max(lo+1,math.ceil(b)))


def clipped(box,width,height):
    a,b,c,d=box
    x,r=bound(a,c,width)
    y,s=bound(b,d,height)
    return (x,y,r,s)


def boundaries(width,centres,profile=None):
    """Choose disjoint one-dimensional intervals, with a one-pixel minimum.

    A separating valley can lie far from the midpoint of differently sized
    letters. The integrated ink across the cut discourages cutting stems.
    Each interior divider stays between its two adjacent emission centres.
    """
    n=len(centres)
    if width<n or n==0:
        raise ValueError('Insufficient horizontal pixels')
    if profile is not None and len(profile)!=width:
        raise ValueError('Unexpected projection')
    if n==1:
        return [0,width]
    c=np.clip(np.asarray(centres,dtype=float),0,width)
    if not np.isfinite(c).all() or np.any(c[:-1]>c[1:]):
        raise ValueError('Nonmonotone emission centres')
    if profile is not None:
        a=np.asarray(profile,dtype=float)
        level=max(float(a.max()),1.)
        # The gap between columns p-1 and p has a high cost if both carry ink.
        edge=np.zeros(width+1)
        edge[1:-1]=(.75*np.minimum(a[:-1],a[1:])+.125*(a[:-1]+a[1:]))/level
        if width>4:
            edge[2:-2]+=.04*(a[:-3]+a[3:])/level
    out=[0]
    for i,(u,v) in enumerate(zip(c[:-1],c[1:]),1):
        start=out[-1]+1
        end=width-(n-i)
        mid=(u+v)*.5
        p=round(mid)
        if profile is not None and v-u>=2:
            r=max(.5,(v-u)*.46)
            a=max(start,math.ceil(mid-r))
            b=min(end,math.floor(mid+r))
            if a<=b:
                xs=np.arange(a,b+1)
                cost=edge[a:b+1]+.11*((xs-mid)/r)**2
                p=int(xs[cost.argmin()])
        out.append(min(end,max(start,p)))
    return out+[width]


def line_boxes(row,shape,ink=None):
    height,width=shape
    vertical=row.direction=='vertical'
    a,b,r,s=clipped(row.box,width,height)
    start,end=(b,s) if vertical else (a,r)
    if not row.positions or len(row.text)!=len(row.positions) or end-start<len(row.text):
        return None
    centres=[.5*(x+y)-start for x,y,_ in row.positions]
    profile=None
    if ink is not None:
        region=ink[b:s,a:r]
        profile=(region**1.6).sum(1 if vertical else 0)
    try:
        edges=boundaries(end-start,centres,profile)
    except ValueError:
        return None
    if vertical:
        return [(a,b+i,r,b+j) for i,j in zip(edges,edges[1:])]
    return [(a+i,b,a+j,s) for i,j in zip(edges,edges[1:])]


def _crop(picture,box,*,line,method,suggestion=None,p=None):
    if p is not None:
        p=min(1.,max(0.,float(p))) if math.isfinite(p) else None
    return Glyph.from_image(picture.crop(box),box=tuple(map(int,box)),line=line,
                            suggested=suggestion,confidence=p,method=method)


@dataclass(frozen=True)
class Capture:
    """The source image and rectified plane remain available alongside the cells.

    For an unlabelled stream the optional text view uses U+FFFC at missing
    positions. That string is never used to reconstruct the original ink.
    """
    view:Stream
    folio:Folio
    kind:str
    original:Image.Image|None=None
    plane:Image.Image|None=None
    covered:int=0
    foreground:int=0

    @property
    def fraction(self):
        return self.covered/self.foreground if self.foreground else None

    def missing(self):
        """Actual ink outside the cell boxes. Zero alpha where already accounted for."""
        if self.plane is None:
            return None
        part=np.array(self.plane.convert('RGBA'))
        for g in self.folio.cells:
            if g.box is not None:
                a,b,r,s=g.box
                part[b:s,a:r,3]=0
        return Image.fromarray(part)

    def verify(self):
        if self.plane is None:
            return
        for c in self.folio.cells:
            if c.box is not None and c.rgba!=self.plane.crop(c.box).convert('RGBA').tobytes():
                raise ValueError('Predicted glyph differs from its source rectangle')


def _separator(view,rows,tiles):
    """Restore only layout breaks already present in the camera's stream."""
    offsets=[]
    offset=0
    for row in rows:
        if (offset and view.text[offset:offset+1] in (' ','\n')
                and view.text.startswith(row.text,offset+1)):
            offsets.append(view.text[offset])
            offset+=1
        else:
            offsets.append('')
        if not view.text.startswith(row.text,offset):
            return ['']*len(rows)
        offset+=len(row.text)
    return offsets if offset==len(view.text) else ['']*len(rows)


def cut(picture,view,tiles,*,rule='ink'):
    """No language dictionary, external OCR call or required user crop."""
    if rule not in ('ink','midpoint'):
        raise ValueError('Unknown partition rule')
    work=upright(picture,view)
    w,h=work.size
    ink=ink_field(work) if min(w,h)>1 else np.zeros((h,w),np.float32)
    visible=ink>.38
    n=int(visible.sum())
    taken=0
    cells=[]
    signs=tuple(getattr(view,'signs',()) or ())
    if getattr(view,'sign',None) is not None:
        signs=(view.sign,)
    if signs:
        for rec in signs:
            box=clipped(rec.box,w,h)
            cell=_crop(work,box,line=0,method='sign',suggestion=rec.prediction,p=rec.score)
            cells.append(cell)
    else:
        sep=_separator(view,view.rows,tiles)
        for line,row in enumerate(view.rows):
            if sep[line]:
                cells.append(Glyph.from_image(Image.fromarray(tiles.tile(sep[line])),
                            line=line,method='layout',text=sep[line]))
            boxes=line_boxes(row,(h,w),ink if rule=='ink' else None)
            if boxes is None:
                cells.append(_crop(work,clipped(row.box,w,h),line=line,method='region'))
            else:
                for k,box in enumerate(boxes):
                    cells.append(_crop(work,box,line=line,method=rule,
                        suggestion=row.text[k],p=row.positions[k][2]))
            taken+=sum(c.width*c.height for c in cells[-len(boxes):]) if boxes else (
                        cells[-1].width*cells[-1].height)
            if taken>64_000_000 or len(cells)>LIMIT:
                raise ValueError('Image produces too many overlapping or individual cells')
    if not cells and n:
        # Never discard unfamiliar ink just because the text branch abstains.
        x,y,u,v=cv2.boundingRect(visible.astype('u1'))
        cells.append(_crop(work,(x,y,x+u,y+v),line=0,method='region'))
    for c in cells:
        if c.box is not None:
            x,y,r,s=c.box
            visible[y:s,x:r]=False
    return Capture(view,Folio(tuple(cells)),'camera',picture,work,n-int(visible.sum()),n)


def sense(cell,tiles):
    """Read only actual pixels. Ignore supplied text or confidence in a Folio."""
    if cell.width==32 and cell.height==32:
        try:
            return tiles.read(cell.original(),explicit=True) or None
        except NotASheet:
            pass
    return None


def physical(folio,tiles):
    """Remove untrusted labels and restore only exact canonical shapes."""
    cells=[]
    for item in folio.cells:
        s=sense(item,tiles)
        cells.append(Glyph(item.width,item.height,item.rgba,text=s,method='exact' if s else 'visual'))
    return Folio(tuple(cells))


class CaptureLayer:
    """One entry point. Optional detector can accept a photo before transcription."""
    def __init__(self,assistant,*,rule='ink',detector=None):
        self.model=assistant
        self.tiles=assistant.tiles
        self.rule=rule
        self.detector=detector
        if self.tiles is None or rule not in ('ink','midpoint'):
            raise ValueError('A tile palette and a valid partition rule are required')

    def _from_cells(self,folio):
        view=self.model.camera.reader.emit(folio.project(),source='folio')
        return Capture(view,folio,'folio')

    def __call__(self,value):
        if isinstance(value,Folio):
            return self._from_cells(physical(value,self.tiles))
        if isinstance(value,(Image.Image,np.ndarray,bytes,bytearray)):
            im=image_from(value)
            if not size_ok(*im.size):
                raise ValueError('Page exceeds the visual carrier size')
            try:
                folio=Folio.read(im,self.tiles)
            except NotFolio:
                pass
            else:
                return self._from_cells(folio)
            try:
                text=self.tiles.read(im,explicit=False)
            except NotASheet:
                if self.detector is not None:
                    found=self.detector(im)
                    if found is not None:
                        return found
                if min(im.size)<2:
                    cell=Glyph.from_image(im,box=(0,0,*im.size),method='region')
                    view=self.model.camera.reader.emit('\ufffc',source='image')
                    return Capture(view,Folio((cell,)),'camera',im,im)
                return cut(im,self.model.camera(im),self.tiles,rule=self.rule)
            value={'sheet':im}
        view=self.model.inspect(value)
        if len(view.text)>LIMIT:
            raise ValueError('Split long input into folios')
        cells=Folio.typed(view.text,self.tiles)
        return Capture(view,cells,view.source)
