import torch
from torch.nn import functional as F

from radial.glyph_line import GlyphLine, LineConfig, collapse, small_ctc


def test_ctc_partition_exact_value_and_gradient():
    torch.set_num_threads(1)
    torch.manual_seed(224)
    codes = torch.tensor([[1,5,1,4,2],[2,2,1,0,0],[4,4,4,4,4],[0,2,0,0,0],[0,0,0,0,0]])
    n = torch.tensor([5,3,5,2,0])
    for t in (9, 11, 20):
        x = torch.randn((5,t,19),dtype=torch.float64,requires_grad=True)
        lp = x.log_softmax(-1)
        truth = F.ctc_loss(lp.transpose(0,1), codes+1, torch.full_like(n,t), n, reduction="none")
        rows = torch.cat((torch.zeros_like(codes[:,:1]), codes+1), 1)
        got = small_ctc(lp.gather(2, rows[:,None].expand(-1,t,-1)), codes, n)
        torch.testing.assert_close(got, truth, atol=1e-11, rtol=1e-11)
        a = torch.autograd.grad(truth.sum(),x,retain_graph=True)[0]
        b = torch.autograd.grad(got.sum(),x)[0]
        torch.testing.assert_close(a,b,atol=1e-11,rtol=1e-11)


def test_lookup_and_modes_against_full():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    model = GlyphLine(LineConfig(groups=8,size=8,rank=12))
    ink = torch.rand(3,1,32,76)
    codes = torch.randint(0,64,(3,6))
    lengths = torch.tensor([6,4,3])
    centers = torch.randint(0,19,codes.shape)
    loss = model(ink,codes,lengths,centers,.5)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    for scale in (0, .5, 1, 4):
        features = [f*scale for f in model.optical_features(ink)]
        features[0] = features[0] - 4
        dense = model.dense(features)
        assert dense.shape == (3,19,65)
        torch.testing.assert_close(dense.exp().sum(-1),torch.ones(3,19))
        sel = torch.cat([dense[:,:,:1], dense.gather(2,(codes+1)[:,None].expand(-1,19,-1))],2)
        torch.testing.assert_close(model.selected(features,codes),sel)
        for k in (1,4,7):
            labels, probs, _ = model.winners(features,shortlist=k)
            assert torch.equal(labels,dense.argmax(-1))
            torch.testing.assert_close(probs,dense.amax(-1))


def test_blank_and_repeat():
    assert collapse([1,1,0,1,3,0],[-.4,-.1,-.2,-.1,-1.,0.]) == [[0,0,2,-.1],[0,3,4,-.1],[2,4,5,-1.]]
    assert collapse([0,0],[-.01,-.02]) == []
