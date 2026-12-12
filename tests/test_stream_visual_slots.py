import numpy as np
import pytest
from PIL import Image
import torch

from radial.stream_visual_slots import processor_plane,VisualSlots
from radial.stream_folio import Folio,Glyph


def test_patch_coordinates():
    rng=np.random.default_rng(42)
    samples=[rng.integers(0,256,(y*32,x*32,3),dtype='u1') for y,x in [(3,7),(1,1),(11,2)]]
    patch,grid=processor_plane([Image.fromarray(x) for x in samples])
    assert grid.tolist()==[[1,6,14],[1,2,2],[1,22,4]]
    offset=0
    for sample in samples:
        for y in range(0,len(sample),32):
            for x in range(0,sample.shape[1],32):
                for j in [0,16]:
                    for k in [0,16]:
                        slab=sample[y+j:y+j+16,x+k:x+k+16,:].transpose(2,0,1).astype('f')
                        x2=patch[offset].reshape(3,2,16,16)
                        assert torch.equal(x2[:,0],x2[:,1])
                        assert np.max(abs(x2[:,1].numpy()-(slab/127.5-1)))<2e-7
                        offset+=1
    assert offset==len(patch)


def test_bad_inputs():
    with pytest.raises(ValueError):
        processor_plane([])
    with pytest.raises(ValueError):
        processor_plane([Image.new('RGB',(32,31))])


def test_padding_is_never_a_glyph():
    class Fake(torch.nn.Module):
        class config:
            patch_size=16
            spatial_merge_size=2
            temporal_patch_size=2
            out_hidden_size=1
        def __init__(self):
            super().__init__()
            self.v=torch.nn.Parameter(torch.tensor(0.))
        def forward(self,hidden_states,grid_thw):
            x=hidden_states.reshape(-1,4*1536).mean(1,keepdim=True)
            return x,(x.clone(),)*3
    sys=VisualSlots(Fake()).eval()
    def stream(size,colour):
        return Folio(tuple(Glyph.from_image(Image.new('RGB',(32,32),colour)) for _ in range(size)))
    a,b=sys([stream(11,'black'),stream(3,'white')],columns=9)
    assert a.output.shape==(11,1) and a.output.eq(-1).all()
    assert b.output.shape==(3,1) and b.output.eq(1).all()
    assert all(x.shape==b.output.shape for x in b.deep)
