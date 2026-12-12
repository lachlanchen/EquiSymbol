import cv2
import numpy as np
import pytest

from radial.glyph_columns import straighten,vertical_regions
from radial.glyph_page import joined_text


def test_column_order_and_upright_ink():
    x=np.zeros((252,165),np.float32)
    # Top-heavy, asymmetric marks with short center strokes.
    for i,mid in enumerate([128,82,36]):
        for j in range(5+i):
            top=12+32*j
            x[top:top+5,mid-12:mid+12]=1
            x[top:top+24,mid-12:mid-8]=1
            x[top+11:top+14,mid-6:mid+4]=1
    regions=vertical_regions(x)
    assert len(regions)==3
    assert [r.left for r in regions]==[116,70,24]
    assert all(s.ink.shape[1]<t.ink.shape[1] for s,t in zip(regions,regions[1:]))
    assert all(r.ink[:16].sum()>r.ink[16:].sum() for r in regions)
    assert all(r.direction=="vertical" for r in regions)


def test_tilted_projection():
    x=np.zeros((614,192),np.float32)
    x[16:590,30:43]=1
    x[14:533,90:102]=1
    assert straighten(x,True)[1]==0.
    tilted=cv2.warpAffine(x,cv2.getRotationMatrix2D((96,307),-4.,1.),(192,614))
    adjusted,correction=straighten(tilted,True)
    assert abs(correction+4)<.15
    assert np.linalg.norm(adjusted-x)<.2*np.linalg.norm(x)
