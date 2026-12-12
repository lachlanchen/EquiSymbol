import itertools

import numpy as np
from PIL import Image
import torch
import pytest

from radial.stream_locator import Spot
from research.stream_impressions import Board, Sequence, placement, shift, transformed, make_negative
from research.stream_impression_loss import TrainNetwork, truth_maps, overlap
from research.stream_localization import (record, paired, evaluate, select, pairing, retained,
                                          overlap as box_overlap)


def dummy():
    boxes=[(8,12,30,40),(42,15,86,38),(8,57,39,83)]
    ann=dict(boxes=[dict(label=i+1,box=v) for i,v in enumerate(boxes)],
             views={'a':(2,8,90,96)})
    pix=np.full((109,98),87,dtype='u1')
    for l,t,r,b in boxes:
        pix[t:b,l:r]=200
    return Image.fromarray(pix),ann


def test_edges():
    im,ann=dummy()
    board=Board.packing('a',im,ann,0)
    m,d,a=placement(np.asarray([.5,.5]),[1,1],2,2,0.)
    assert np.allclose(d,0) and np.allclose(a[:,2],.5)
    z=transformed(board,m,d)
    assert (z[0]==[38,52,44,56,0]).all()
    rng=np.random.default_rng(8)
    real=make_negative([np.asarray(im)],rng)
    assert real.shape==(256,256)
    s=Sequence([board],[real],813)
    frame,mask,c=s()
    assert frame.dtype==np.uint8 and c.shape==(16,96,5)
    assert s.positives>=15 and not c[-1].any() and mask[-1].all()
    t=Sequence([board],[real],813)
    t()
    assert s.digest.digest()==t.digest.digest()
    assert frame.min() < frame.max()


def test_targets():
    mask=torch.ones(1,8,8)
    b=torch.tensor([[[6.,6.,8.,8.,0.],[0.]*5]])
    peak,correct,truth,weight=truth_maps(b,mask)
    assert peak[0,9]==1 and weight[0,9]==1
    assert truth[0,9].tolist()==[4.,4.,4.,4.]
    assert torch.allclose(overlap(truth,truth),torch.ones_like(peak))
    assert float(overlap(torch.tensor([2.,4.,2.,4.]),truth[0,9]))==.5


def test_aux():
    inputs=torch.randint(0,256,(2,1,32,32),dtype=torch.uint8)
    mask=torch.ones(2,8,8)
    coords=torch.tensor([[[10.,20.,15.,15.,1.],[0.]*5],[[13.,11.,18.,14.,0.],[0.]*5]])
    vectors=torch.nn.functional.normalize(torch.randn(2,8),dim=-1)
    net=TrainNetwork(width=8).eval()
    for gain in (0.,.33):
        net.zero_grad(set_to_none=True)
        out=net(inputs,mask,coords,vectors,gain)
        assert len(out)==6 and torch.isfinite(out).all()
        out[0].backward()
        assert all(torch.isfinite(t.grad).all() for t in net.parameters())
        assert (sum(float(q.grad.norm()) for q in net.project.parameters())>0)==(gain>0)
    # A change to the teacher cannot change the plain model loss.
    assert net(inputs,mask,coords,vectors,0.)[0]==net(inputs,mask,coords,vectors.flip(0),0.)[0]
    out=net(inputs,mask,coords*0,vectors,.35)
    assert out.isfinite().all() and not out[2:].any()


def test_shift():
    for labels in (np.array([1,1,2,2]), np.array([1,2,2,1,3]), np.arange(100)):
        idx=shift(labels)
        assert (labels!=labels[idx]).all() and np.array_equal(np.sort(idx),np.arange(len(idx)))
    with pytest.raises(ValueError):
        shift([1])


def test_cardinality():
    iou=np.array([[.99,.50],[.51,.499]])
    x,y=pairing(iou)
    assert y.tolist()==[1,0]
    assert len(pairing(iou[:,:0])[0])==len(pairing(iou[:0,:])[0])==0
    a=[(0,0,1,2),(1,0,2,2)]
    m=box_overlap(a,[(0,0,2,2),(1,0,2,2)])
    assert np.allclose(m,[[.5,0],[.5,1]])
    assert retained(np.asarray(a),{'unknown':(1,0,2,2)}).tolist()==[False,True]
    rng=np.random.default_rng(77)
    for i in range(50):
        x=rng.uniform(size=(4,4))
        rows,cols=pairing(x)
        scores=[x[np.arange(4),p] for p in itertools.permutations(range(4))]
        best=max(((v>=.5).sum(),v[v>=.5].sum()) for v in scores)
        assert len(rows)==best[0] and np.isclose(x[rows,cols].sum(),best[1])


def test_protocol():
    im,ann=dummy()
    ref=[('a',ann),('b',ann)]
    hits=[Spot(tuple(z['box']),.71) for z in ann['boxes']]
    other=Spot((90,1,95,4),.8)
    empty=[]
    raw=[record('a',im,hits+[other]),record('b',im,empty)]
    choice=select(ref,raw)
    assert choice['selected']['cut']==.59
    result=evaluate(ref,raw,.6)['0.5']
    assert result['pooled']['matches']==3 and result['pooled']['outside']==1
    assert result['pooled']['f1']==pytest.approx(2/3)
    cmp=paired([result['rows']],[result['control']])
    assert cmp['mean']==0 and cmp['ci']==[-1,1]
    with pytest.raises(ValueError):
        paired([result['rows']],[result['control'][::-1]])
