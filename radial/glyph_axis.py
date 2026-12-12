"""Use parallel-baseline evidence before interpreting drawings as isolated signs."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from radial.glyph_orientation import identify,centered_patches,pool_views
from radial.glyph_prefix import JointReader,JointCamera
from radial.glyph_pixels import read_strips
from radial.glyph_columns import vertical_regions
from radial.stream_vision import infer_regions,line_record
from radial.glyph_page import joined_text
from radial.glyph_roll import projection,rotate,crop,move


def rotation(net,band):
    if net.compass is None:
        return None
    patches=centered_patches(band)
    if len(patches)<2:
        return None
    votes=pool_views(net.compass,patches).copy()
    h,w=band.shape
    if max(h,w)>=2.2*min(h,w):
        along=int(h>w)
        votes[0,along::2]+=2.5
        votes[1,1-along::2]+=2.5
    return identify(votes,threshold=0.)


def proposal(net,pixels,angle):
    flat=rotate(pixels,angle)
    field,_,_=crop(flat)
    if max(field.shape)<1.85*min(field.shape):
        return None
    orient=rotation(net,field)
    if orient is None:
        return None
    # Compact groups with separate drawings have their own learned veto.
    # Earlier roll proposals for such groups need strong alternate evidence.
    if orient.turns==0 and max(field.shape)<3.25*min(field.shape):
        return None
    upright=np.rot90(flat,-orient.turns)
    field,x,y=crop(upright)
    field=np.ascontiguousarray(field)
    regions=vertical_regions(field) if orient.vertical else []
    if not regions:
        regions=infer_regions(net.layout,field)
    rows=tuple(move(line_record(r,t),x,y) for r,t in
             zip(regions,read_strips(net.line,net.alphabet,regions),strict=True) if t['text'])
    if not rows or sum(len(r.text) for r in rows)<2:
        return None
    return net.emit(joined_text(rows),'image',rows,orient,angle)


class AxialReader(JointReader):
    @torch.inference_mode()
    def from_field(self,pixels):
        if self.training:
            raise RuntimeError('Set the recognizer to eval() first')
        angle=projection(pixels)
        if angle is not None:
            seen=proposal(self,pixels,angle)
            if seen is not None:
                return seen
        return super().from_field(pixels)


class AxialCamera(JointCamera):
    reader_class=AxialReader
