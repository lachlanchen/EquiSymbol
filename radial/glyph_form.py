"""Small print on a ruled sheet. Estimate local scale before reading direction."""
import cv2
import numpy as np
import torch

from radial.glyph_aperture import ShortReader
from radial.glyph_light import Camera
from radial.glyph_orientation import identify,pool_views
from radial.glyph_sheet import detailed,sheet_patches


def medium(ink):
    h,w=ink.shape
    return min(h,w)>=320 and max(h,w)>=480 and not detailed(ink) and h*w<=3000000


def extent(ink):
    """Estimate the taller side of typical connected letters in native pixels."""
    hard=(ink>.38).astype('uint8')
    if cv2.countNonZero(hard)<100:
        return None
    # Work on the same bounded grid under quarter turns. Thin ruling usually
    # belongs to much larger components, dots to much smaller ones.
    stats=cv2.connectedComponentsWithStats(hard,8)[2][1:,2:]
    lo,hi=stats[:,:2].min(1),stats[:,:2].max(1)
    sample=hi[(lo>=2)&(hi>=5)&(hi<=48)&(hi<=lo*6)&(stats[:,2]>=8)]
    if len(sample)<24:
        return None
    return float(np.clip(np.median(sample),5.,19.))


def suppress(ink,height):
    """Subtract continuous thin rules, preserving transverse stroke crossings."""
    k=max(17,2*round(1.85*height)+1)
    erasable=[]
    for image in (ink,ink.T):
        rule=cv2.morphologyEx(image,cv2.MORPH_OPEN,np.ones((1,k),np.uint8))
        crossing=cv2.morphologyEx(image,cv2.MORPH_OPEN,np.ones((5,1),np.uint8))
        possible=np.maximum(rule-crossing,0.)
        # Thin antialiasing immediately above a printed rule belongs to that rule.
        erasable.append(cv2.dilate(possible,np.ones((3,1),np.uint8)))
    remove=np.maximum(erasable[0],erasable[1].T)
    if float(remove.max())<.18:
        return ink
    return np.maximum(ink-remove,0.)


class LocalReader(ShortReader):
    @torch.inference_mode()
    def direction(self,ink):
        if medium(ink) and self.compass is not None:
            h=extent(ink)
            if h is not None:
                scales=(max(54.,h*8),min(218.,h*13))
                patches=sheet_patches(ink,scales=scales)
                if len(patches)>=4:
                    return identify(pool_views(self.compass,patches))
        return super().direction(ink)


class RuledReader(LocalReader):
    def optical(self,ink):
        if medium(ink):
            h=extent(ink)
            if h is not None:
                ink=suppress(ink,h)
        return super().optical(ink)


class LocalCamera(Camera):
    reader_class=LocalReader


class RuledCamera(Camera):
    reader_class=RuledReader
