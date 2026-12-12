"""Observe dense print at its own resolution before choosing the reading direction."""
import cv2
import numpy as np
import torch

from radial.glyph_orientation import identify,pool_views
from radial.glyph_columns import straighten,vertical_regions
from radial.glyph_pixels import read_strips
from radial.stream_vision import infer_regions,line_record
from radial.stream_reader import GlyphReader,adaptive
from radial.stream_input import Input


def detailed(ink):
    """Small images already have a scale-preserving path."""
    return min(ink.shape)>=768 and max(ink.shape)>=1100


def sheet_patches(ink,scales=(104.,160.),count=10):
    # Choose a spatial sample from the rough cumulative ink distribution.
    # Use a decimated mask to keep memory bounded even on large photos.
    step=max(1,round(max(ink.shape)/800))
    y,x=np.nonzero(ink[::step,::step]>.32)
    if len(x)<100:
        return []
    if ink.shape[1]>ink.shape[0]:
        order=np.argsort(x,kind='stable')
        y,x=y[order],x[order]
    ids=np.minimum(len(x)-1,((np.arange(count)+.5)*(len(x)/count)).astype(int))
    # Estimate points in page coordinates, then take the samples from
    # native ink. Resampling the whole page here can erase individual strokes.
    windows=[]
    for side in scales:
        for k in ids:
            affine=np.array([[side/128,0,x[k]*step-side/2],
                             [0,side/128,y[k]*step-side/2]],np.float32)
            a=cv2.warpAffine(ink,affine,(128,128),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            if (a>.25).sum()>=60:
                windows.append(a)
    return windows


class SheetReader(GlyphReader):
    @torch.inference_mode()
    def direction(self,ink):
        if self.compass is not None and detailed(ink):
            crops=sheet_patches(ink)
            if len(crops)>=4:
                return identify(pool_views(self.compass,crops))
        return adaptive(self.compass,ink,self.quick)

    def optical(self,ink):
        angle=self.direction(ink)
        correction=0.
        regions=[]
        if angle.turns:
            ink=np.ascontiguousarray(np.rot90(ink,-angle.turns))
        if angle.vertical:
            field,correction=straighten(ink,vertical=True)
            regions=vertical_regions(field)
        if not regions:
            correction=0.
            regions=infer_regions(self.layout,ink)
        output=read_strips(self.line,self.alphabet,regions)
        rows=tuple(line_record(r,x) for r,x in zip(regions,output,strict=True) if x['text'])
        return rows,angle,correction


class SheetInput(Input):
    @classmethod
    def load(cls,root,device='cpu',*,private=None):
        return cls(SheetReader.load(root,device,private=private)).eval()
