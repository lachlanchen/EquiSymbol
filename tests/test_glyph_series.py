from types import SimpleNamespace
import numpy as np
from radial.glyph_series import positions,crops,observed
from radial.glyph_sign import Reading
from research.stream_series import score, iou


def test_drawing_partition_and_vertical_positions():
    # Leave an internal gap wider than the smallest inter-character gap.
    ink=np.zeros((42,132),np.float32)
    for a in (3,48,93):
        ink[3:40,a:a+12]=1
        ink[3:40,a+19:a+35]=1
    for vertical in (False, True):
        mask=ink.T if vertical else ink
        boxes,groups=crops(mask)
        selected=[ids for axis,ids,_ in groups if axis==vertical and len(ids)==3]
        assert selected
        rects=[list(boxes)[i] for i in selected[0]]
        expect=[(a,3,a+35,40) for a in (3,48,93)]
        assert rects==[(y,x,t,z) if vertical else (x,y,z,t) for x,y,z,t in expect]
        assert iou(rects[0],rects[0])==1
        assert iou(rects[0],rects[1])==0
    assert not list(positions(np.ones((25,50))))
    assert not list(positions(np.zeros((29,56))))
    assert not list(positions(np.ones((4000,4800))))


def test_payload_retains_glyph_locations_and_stops():
    readings=[Reading('示','seal',.9,('示','三'),(.9,.05),(1.,),(3,j,17,j+15)) for j in (2,25)]
    projected=SimpleNamespace(ids=(1,2),spans=((0,1),(1,2)))
    output=observed(SimpleNamespace(sha='test',project=lambda text:projected),tuple(readings),True)
    assert output.text=='示示'
    assert output.rows[0].positions==((2,17,.9),(25,40,.9))
    assert output.rows[0].box==(3,2,17,40)
    row={'boxes':[r.box for r in readings],'actual':output.payload(),'order':'v',
         'target':'示示','baseline':{'text':'示'}}
    scores=score(row,{'actual':{'text':'三'}})
    assert scores['distance']==0 and scores['previous_distance']==1
    assert scores['localized']==1 and scores['exchange']==0
    blank=dict(row,actual={'text':''})
    assert score(blank,row)['localized']==0
