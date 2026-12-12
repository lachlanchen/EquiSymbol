import numpy as np
import pytest
import torch

from research.stream_atlas_training import (PER,TASKS,UPDATES,VIEWS,schedule,episodes,
    loss,frames,augment,validate,calibrate,learning_rate,choose)
from research.stream_alphabets import organize,validate as verify


def test_episode_schedule():
    counts=tuple(range(13,30))
    starts=np.cumsum(counts)
    rows,rotation=schedule(counts,29)
    assert rows.shape==rotation.shape==(29,2*TASKS*PER)
    assert np.array_equal(rows,schedule(counts,29)[0])
    a,b=rows.reshape(29,2,TASKS,PER).transpose(1,0,2,3)
    assert (a//20==b//20).all() and (a!=b).all()
    assert all(len(set(v))==TASKS*PER for v in (a//20).reshape(29,-1))
    alpha=np.searchsorted(starts,a//20,side='right')
    assert (alpha==alpha[:,:,:1]).all()
    assert all(len(set(v))==TASKS for v in alpha[:,:,0])
    assert (rotation.reshape(29,2,TASKS,-1).std(axis=(1,3))==0).all()
    with pytest.raises(ValueError):
        schedule((4,5,6,7,8,9,10,11),1)


def test_augment():
    x=torch.randint(256,(8,48,48),dtype=torch.uint8)
    g=torch.arange(4).repeat(2)
    a,b=[augment(x,g,frames('cpu'),torch.Generator().manual_seed(6)) for _ in range(2)]
    assert torch.equal(a,b) and 0<=a.min()<=a.max()<=1
    h=torch.eye(8)
    correct,acc=loss(torch.cat([h,h]),per=4)
    wrong,other=loss(torch.cat([h,h.roll(1,0)]),per=4)
    assert correct<wrong and acc==1 and other<acc
    assert learning_rate(256)==.002 and learning_rate(UPDATES)==.00002


def test_calibration():
    scores=np.random.default_rng(4).normal(size=(30,8))
    selection=scores.argmax(1)==0
    data=calibrate(scores.max(1),scores[:,1:].max(1),selection)
    valid=np.unique(np.r_[scores.max(1),scores[:,1:].max(1),1.0001])
    def evaluate(t):
        return (sum(selection & (scores.max(1)>=t))+sum(scores[:,1:].max(1)<t))/60
    expected=max((evaluate(k),k) for k in valid)
    assert expected==(data['balanced'],data['threshold'])
    with pytest.raises(ValueError):
        calibrate([],[],[])


def test_recall_and_cost():
    seq=list(episodes([24,15]))
    assert len(seq)==80
    for i,_,k,q,y in seq:
        assert (q//20==k[y]//20).all() and (q!=k[y]).all()
    representation=torch.eye(39).repeat_interleave(20,0)
    d=validate(representation,seq)
    assert d['accuracy']==1 and d['balanced']==1
    assert d['hits']==d['n']==1400
    stats={k:dict(accuracy=v) for k,v in zip(
           ('small-1','small-4','standard-1','standard-4'),(.87,.91,.914,.902))}
    assert choose(stats)=='small-4'
    stats['standard-4']['accuracy']=.929
    assert choose(stats)=='standard-4'
    stats.pop('small-1')
    with pytest.raises(ValueError):
        choose(stats)
    with pytest.raises(AssertionError):
        organize([])
    with pytest.raises(ValueError):
        verify(b'bad','LICENSE')
