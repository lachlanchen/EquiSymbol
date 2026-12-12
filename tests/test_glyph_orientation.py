import numpy as np
import torch
from radial.glyph_orientation import Compass,centered_patches,pool_views,identify


def test_rotating_logits_equivariant():
    torch.manual_seed(81)
    net=Compass().eval()
    ink=np.random.default_rng(307).random((108,320),dtype=np.float32)
    patches=centered_patches(ink)
    assert 1<=len(patches)<=14
    base=pool_views(net,patches)
    for k in range(1,4):
        new=pool_views(net,[np.rot90(p,k) for p in patches])
        np.testing.assert_allclose(new,np.roll(base,k,axis=-1),atol=1e-6)


def test_uncertain_orientation_retains_input():
    assert not centered_patches(np.zeros((108,202),np.float32))
    assert identify(np.zeros((2,4))).turns==0
    z=np.zeros((2,4))
    z[1,3]=24
    state=identify(z)
    assert state.turns==3 and state.vertical
    assert state.confidence>.9999 and state.flow>.9999
