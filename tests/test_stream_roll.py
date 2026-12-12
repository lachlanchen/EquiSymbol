"""Coordinate and evidence checks for camera roll before historical input."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from radial.glyph_roll import projection,rotate,move
from radial.glyph_steady import supported
from radial.stream_vision import Row


def rule_field(theta):
    field=np.zeros((132,420),dtype='f')
    cv2.putText(field,'Price per unit   512',(16,74),cv2.FONT_HERSHEY_SIMPLEX,1.2,1.,2)
    c=((field.shape[1]-1)/2,(field.shape[0]-1)/2)
    return cv2.warpAffine(field,cv2.getRotationMatrix2D(c,theta,1.),(420,132))


@pytest.mark.parametrize('angle',[-11.,-7.,4.,10.])
def test_rotation_and_inverse(angle):
    original=rule_field(angle)
    for i in range(4):
        img=np.rot90(original,i).copy()
        estimated=projection(img)
        assert estimated is not None and abs(estimated-angle)<1.
        final=np.rot90(rotate(img,estimated),-i)
        _,_,_,h=cv2.boundingRect((final>.5).astype(np.uint8))
        assert h<=43 and final.shape==original.shape


def test_skips_and_support():
    assert projection(np.zeros((128,400),'f')) is None
    assert projection(np.ones((100,100),'f')) is None
    assert projection(rule_field(0)) is None
    obs=lambda values:SimpleNamespace(rows=(SimpleNamespace(positions=[(i,i+1,p)
                                        for i,p in enumerate(values)]),))
    assert not supported(obs([1.,1.]))
    assert supported(obs([.91,.94,.9]))
    assert not supported(obs([.91,.54,.9]))


def test_positions_in_parent_frame():
    a=Row('x',(0.,0.,5.,8.),1.,((1.,3.,.8),),1.,'horizontal')
    b=move(a,23,47)
    assert b.box==(23.,47.,28.,55.) and b.positions==((24.,26.,.8),)
    c=Row('y',(0.,0.,5.,8.),1.,((1.,3.,.8),),1.,'vertical')
    assert move(c,23,47).positions==((48.,50.,.8),)
