import numpy as np
import pytest
import torch

from radial.stream_codec import START,END,PAD,USER,ASSISTANT
from radial.stream_dialogue import ADDRESS as A,SUPERVISE as S
from research.stream_packs import Material,pack,StreamPacks


def example():
    x=np.array([START,USER,1|A,END,ASSISTANT,4|S,5|S,END|S,12|S,13|S,15|S],np.uint16)
    return Material(x,np.array([0,8]),np.array([7,2],np.uint16),np.array([3,2],np.uint16))


@pytest.mark.parametrize('size',[9,13,80])
def test_pack_mask(size):
    batch=pack(np.array([1,0]),example(),'cpu',width=size,context=7)
    assert batch.ids.tolist()[:9]==[12,13,START,USER,1,END,ASSISTANT,4,5]
    assert batch.targets.tolist()[:9]==[13,15,-100,-100,-100,-100,4,5,END]
    assert torch.all(batch.ids[9:]==PAD)
    assert torch.all(batch.targets[9:]==-100)
    assert batch.weight.sum()==20
    assert batch.available.nonzero().flatten().tolist()==[4]
    assert batch.cumulative[:3].tolist()==[0,2,9]
    assert batch.cumulative[-1]==size
    for start,stop in zip(batch.cumulative,batch.cumulative[1:]):
        assert 0<stop-start<=7
        assert batch.positions[start:stop].tolist()==list(range(stop-start))


def test_ranks_cover_all_examples():
    obj=StreamPacks.__new__(StreamPacks)
    obj.steps=16
    for i in range(obj.steps):
        one=list(obj.selection(i,0,1))
        first=list(obj.selection(i,0,2))
        second=list(obj.selection(i,1,2))
        assert sorted(first+second)==one
        assert not set(first)&set(second)
