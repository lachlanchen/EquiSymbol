import torch
import numpy as np

from radial.glyph_stencil import (Stencil, choose, frozen_features, minimum_frames, printable,
                                  REJECT, WIDTH)
from radial.glyph_line import GlyphLine
from research.stream_stencil_data import clips, group


def test_shapes_and_shared_features():
    net = GlyphLine().eval()
    batch = torch.randn(2,1,32,109)
    with torch.no_grad():
        expected = net.optical_features(batch)
        x = frozen_features(net,batch)
        assert x.shape == (2,28,384)
        z = net.project(x[:,:,:192])
        b,g,q = z.split((1,176,80),-1)
        for a,ref in zip((b.squeeze(-1),g,q),expected):
            torch.testing.assert_close(a,ref)
        assert sum(p.numel() for p in Stencil().parameters()) <= 250000


def test_collapsed_positions():
    assert printable(' A~好') == [1,34,95,REJECT]
    assert minimum_frames(printable('bookkeeper')) == 13
    assert minimum_frames(printable('云山')) == 3
    assert minimum_frames([]) == 0


def test_valid_gradient_and_padding():
    torch.manual_seed(32)
    m = Stencil()
    y = torch.tensor([[1,1,2,0], [REJECT,REJECT,1,REJECT], [7,0,0,0]])
    f = torch.randn(3,9,WIDTH)
    steps = torch.tensor([6,9,2])
    c = m.loss(f,steps,y,torch.tensor([3,4,1]))
    assert c.ndim == 0 and c.isfinite()
    c.backward()
    assert all(p.grad.isfinite().all() for p in m.parameters())
    m.eval()
    p, s = m(f,steps)
    assert torch.allclose(p.exp().sum(-1), torch.ones_like(p[:,:,0]))
    q,t = m(f[:1,:6],steps[:1])
    torch.testing.assert_close(p[0,:6],q[0])
    torch.testing.assert_close(s[0],t[0])


def test_fallback_per_row():
    # The first extra multilingual class (index 95, plus blank) must veto.
    scores = torch.full((5,3,REJECT+1),-10.)
    scores[:,:,2] = 0
    scores[2,1,REJECT] = 2
    scores[3,2,REJECT] = 2
    base = torch.zeros(5,3,dtype=torch.long)
    base[:,0] = 7
    base[1,1] = REJECT
    latents = torch.tensor([8.,8.,8.,8.,-1.])
    ids,lp,use = choose(scores,latents,(base,torch.zeros_like(base).float()),torch.tensor([2]*5))
    assert use.tolist()==[True,False,False,True,False]
    assert ids[:,0].tolist()==[2,7,7,2,7]
    assert ids[1,1] == REJECT


def test_exclusive_lines():
    words = [{'text':'hi','box':[1,0,10,9]}, {'text':'z','box':[12,0,16,10]},
             {'text':'a','box':[3,12,10,22]}, {'text':'b','box':[40,12,46,22]}]
    out = list(clips(group([{'words':words}])))
    assert [r for r in out if r[0]=='line']==[('line','hi z',(1,0,16,10))]
    assert sum(r[0]=='word' for r in out)==4


def test_two_heads_no_second_convolution():
    from radial.glyph_small import paired
    from radial.glyph_line import collapse
    net = GlyphLine().eval()
    m = Stencil().eval()
    rng = np.random.default_rng(22)
    batch = rng.normal(size=(3,1,32,44)).astype(np.float32)
    with torch.inference_mode():
        m.script.weight.zero_()
        m.script.bias.fill_(-8)
        y,active = paired(net,m,list(batch[:,0]))
        assert active == [False]*3
        ids,lp,_ = net.winners(net.optical_features(torch.from_numpy(batch)))
        for a,ix,score in zip(y,ids.tolist(),lp.tolist()):
            b=collapse(ix,score)
            assert [v[:3] for v in a]==[v[:3] for v in b]
            np.testing.assert_allclose([v[-1] for v in a],[v[-1] for v in b],atol=1e-5)


def test_batches_complete():
    import random
    from research.train_stream_stencil import batches
    lengths = np.random.default_rng(61).integers(4,273,size=3277)
    order = batches(lengths, random.Random(81))
    assert (np.sort(np.concatenate(order)) == np.arange(len(lengths))).all()
    assert all(len(g)*max(lengths[g])<=4000 for g in order)
