"""Recover the ink field before the learned layout and recognition layers."""
from pathlib import Path

import cv2
import numpy as np
import torch

from radial.glyph_isolation import CheckedSign
from radial.glyph_page import joined_text
from radial.glyph_pixels import ink_field
from radial.glyph_script import ScriptReader
from radial.glyph_sheet import SheetReader
from radial.stream_input import Input,DEFAULT
from radial.stream_reader import SignStream
from radial.stream_vision import Row,Stream,image_from


def plane(ink):
    """Estimate a slowly varying background from the bright part of each tile.

    Return None on nearly flat paper, or on patches without agreement over
    the whole image. Coefficients use centered unit coordinates, x then y.
    """
    h,w=ink.shape
    if min(h,w)<16 or max(h,w)>10*min(h,w):
        return None
    # Work in the native grey range, keeping a bounded sample for large scans.
    r=max(1,round(max(h,w)/400))
    view=ink[r//2::r,r//2::r]
    # Equal-size tiles so dark interiors never have larger regression weight.
    y,x=view.shape
    a,b=y//8,x//8
    if min(a,b)<2:
        return None
    dy,dx=(y-8*a)//2,(x-8*b)//2
    tiles=view[dy:dy+8*a,dx:dx+8*b].reshape(8,a,8,b).transpose(0,2,1,3).reshape(64,-1)
    k=int(.20*tiles.shape[1])
    p=np.partition(tiles,k,axis=1)[:,k]
    if np.count_nonzero(p>.035)<12:
        return None
    # One-sided contamination by dark strokes is common. Trim large residuals.
    Y,X=np.mgrid[0:8,0:8]
    u=(r//2+r*(dx+(X+.5)*b-.5)+.5)*2/w-1
    v=(r//2+r*(dy+(Y+.5)*a-.5)+.5)*2/h-1
    A=np.stack((u.ravel(),v.ravel(),np.ones(64)),axis=1)
    ok=p<min(.61,float(np.partition(p,43)[43])+.075)
    for n in range(4):
        if ok.sum()<36:
            return None
        coef,_,rank,_=np.linalg.lstsq(A[ok],p[ok],rcond=None)
        if rank<3:
            return None
        resid=A@coef-p
        ok=np.abs(resid)<(.037 if n else .069)
    gx,gy,bias=coef
    slope=abs(gx)+abs(gy)
    if slope<.039 or slope>.45 or not -.11<bias-slope<.42 or bias+slope>.67:
        return None
    if ok.sum()<42 or np.median(np.abs(resid))>.024:
        return None
    return float(gx),float(gy),float(bias)


def level(ink):
    """Undo an estimated illumination gradient without handling individual characters."""
    q=plane(ink)
    if q is None:
        return ink
    gx,gy,bias=q
    h,w=ink.shape
    x=(np.arange(w,dtype=np.float32)+.5)*(2./w)-1.
    y=(np.arange(h,dtype=np.float32)+.5)*(2./h)-1.
    corrected=ink-(gx*x)[None,:]
    corrected-=(gy*y+bias+.025)[:,None]
    # Normalize the available contrast after subtracting the paper, never below
    # a quarter-scale excursion. Avoid allocating another copy of the full sheet.
    sample=corrected.ravel()[::max(1,corrected.size//100000)]
    contrast=float(np.percentile(sample,99.9))
    if contrast<.25:
        return ink
    corrected*=1./contrast
    return np.clip(corrected,0.,1.,out=corrected)


class FieldReader(SheetReader):
    """The same learned path accepts an automatically corrected internal field."""
    def transform(self,pixels):
        return level(pixels)

    @torch.inference_mode()
    def from_field(self,pixels):
        if self.training:
            raise RuntimeError('Set eval mode before reading images')
        sign=self.sign(pixels) if self.sign is not None else None
        if sign is not None:
            x,_,z,_=sign.box
            row=Row(sign.prediction,sign.box,sign.score,((x,z,sign.score),),sum(sign.category_scores[:-2]),'sign')
            q=self.codec.project(row.text)
            return SignStream(q.text,q.ids,q.spans,(row,),'image',self.codec.sha,sign=sign)
        rows,angle,slant=self.optical(pixels)
        return self.emit(joined_text(rows),'image',rows,angle,slant)

    @torch.inference_mode()
    def forward(self,value):
        if isinstance(value,(str,dict,Stream)):
            return super().forward(value)
        return self.from_field(self.transform(ink_field(image_from(value))))


class Camera(Input):
    reader_class=FieldReader

    @classmethod
    def load(cls,root=DEFAULT,device='cpu',*,private=None):
        reader=cls.reader_class.load(Path(root),device,private=private)
        if private is not None:
            checked=CheckedSign.load(private,reader.sign)
            reader.sign=ScriptReader.load(private,checked)
        return cls(reader).eval()
