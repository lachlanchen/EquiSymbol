from itertools import product

import numpy as np
import torch

from radial.glyph_aperture import compact,mixture
from radial.glyph_line import GlyphLine,LineConfig,collapse


def test_view_laws_match_paths_with_repeated_events_and_different_lengths():
    torch.manual_seed(414)
    net=GlyphLine(LineConfig(groups=2,size=2,rank=3)).eval()
    features=(torch.randn(2,4),torch.randn(2,4,2),torch.randn(2,4,3))
    strings=[(),(0,),(1,2),(0,0),(3,0,2),(1,1,0)]
    lengths=torch.tensor([3,4])
    with torch.inference_mode():
        dense=net.dense(features).double().exp()
        mass=mixture(net,features,lengths,strings).exp()
        blank=mixture(net,features,lengths,[()]).exp()
    assert torch.allclose(blank,mass[:,:1],atol=1e-7)
    for i,n in enumerate((3,4)):
        costs={k:0. for k in strings}
        for seq in product(range(5),repeat=n):
            target=tuple(t[0] for t in collapse(seq,[0.]*n))
            if target in costs:
                costs[target]+=float(dense[i,range(n),list(seq)].prod())
        assert np.allclose(list(costs.values()),mass[i].numpy(),rtol=1e-5,atol=1e-8)


def test_not_a_sheet_or_a_blank():
    for h,w in ((64,64),(400,300),(10,50),(1200,1200)):
        assert not compact(np.zeros((h,w),np.float32))
        field=np.zeros((h,w),np.float32)
        field[h//2:,w//4:w//2]=1.
        field[h//2:h//2+4,w//4:3*w//4]=1.
        assert compact(field)==(h==64)
