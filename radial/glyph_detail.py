"""Raise only the density of the small-print layout observation."""
import math

import cv2
import numpy as np
import torch

from radial.glyph_aperture import ShortReader
from radial.glyph_form import LocalReader,extent,medium,suppress
from radial.glyph_layout import recover
from radial.glyph_light import Camera
from radial.glyph_page import band_map
from radial.glyph_pixels import read_strips,whole_line
from radial.stream_vision import line_record,infer_regions


def factor(ink,height):
    if height is None or not medium(ink):
        return 1.
    return max(1.,min(15./height,1.7,math.sqrt(1900000/ink.size)))


def zoom(layout,field,height):
    scale=factor(field,height)
    if scale<1.10:
        return infer_regions(layout,field)
    pixels=cv2.resize(field,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    np.clip(pixels,0.,1.,out=pixels)
    # Preserve stride-16 alignment across tiles. Recover rectangles from the
    # original observations, without a second interpolation of the ink.
    pred=band_map(layout,pixels)
    rows=recover(field,pred,scale)
    if len(rows)>1024:
        raise ValueError('More than 1024 detected regions')
    return rows or [whole_line(field)]


class DetailReader(LocalReader):
    def observed_rows(self,field,regions,height):
        outputs=read_strips(self.line,self.alphabet,regions)
        return tuple(line_record(r,a) for r,a in zip(regions,outputs,strict=True) if a['text'])

    @torch.inference_mode()
    def optical(self,ink):
        if not medium(ink):
            return super().optical(ink)
        h=extent(ink)
        if h is None:
            return super().optical(ink)
        cleaned=suppress(ink,h)
        angle=self.direction(cleaned)
        if angle.vertical:
            return super().optical(cleaned)
        if angle.turns:
            cleaned=np.ascontiguousarray(np.rot90(cleaned,-angle.turns))
        height=extent(cleaned)
        regions=zoom(self.layout,cleaned,height)
        return self.observed_rows(cleaned,regions,height),angle,0.


class DetailCamera(Camera):
    reader_class=DetailReader
