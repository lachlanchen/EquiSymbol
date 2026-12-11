import math
import torch

from radial.native_copy import NativeCopyLM
from radial.native_glyph import Config, EOS, codec, prompt_ids


def test_copy_loss_matches_full_mixture_with_repeated_and_absent_tokens():
    torch.manual_seed(4747)
    model=NativeCopyLM(Config(width=32,heads=4,layers=1,rank=8),rank=8)
    ids=torch.tensor([[8,8,9,7,8,9,3,4,7,11,2,2],[10,10,10,2,5,5,7,8,9,1,6,5]])
    labels=torch.full_like(ids,-100)
    labels[0,-3:]=torch.tensor([8,4700,2])
    labels[1,:]=torch.tensor([12,4,3,9,5,2,1,5,14,22,24,2])
    states=model.hidden(ids)
    head=model.copy_head
    first=(labels>=0).long().argmax(-1)
    memory=head.memory(states,ids,first+1)
    actual=head.target_loss(model,states,ids,labels)
    separate=[]
    for t in range(ids.size(1)):
        probs,copied,gate=head.generation(model,states[:,t],memory)
        torch.testing.assert_close(probs.sum(-1),torch.ones(2))
        torch.testing.assert_close(copied.sum(-1),gate)
        torch.testing.assert_close(probs[1],model.distribution(states[1,t]).exp())
        for b in range(2):
            if labels[b,t]>=0:
                separate.append(-probs[b,labels[b,t]].log())
    torch.testing.assert_close(actual,torch.stack(separate).mean())
    actual.backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in head.parameters())
    assert not memory[2][0,first[0]:].any()


def test_cached_copy_generation_and_reported_probabilities_match_direct_prefix():
    torch.manual_seed(2134)
    model=NativeCopyLM(Config(width=32,heads=4,layers=1,rank=8),rank=8).eval()
    tok=codec()
    turns=[("user","In this note the river is called Moss. Which river is named?")]
    ids=torch.tensor([prompt_ids(tok,turns)])
    h=model.hidden(ids)
    memory=model.copy_head.memory(h,ids,torch.tensor([ids.size(1)]))
    p,_,_=model.copy_head.generation(model,h[:,-1],memory)
    reply,_=model.reply(tok,turns,limit=4)
    assert reply["ids"][0]==int(p.argmax())
    from radial.native_decode import generate_cached
    traced,_=generate_cached(model,tok,turns,None,4)
    assert reply["ids"]==traced["ids"]
    for s in traced["symbols"]:
        assert s["token"]==int(p.argmax()) and math.isclose(s["p_group"]*s["p_slot_given_group"],float(p.max()),rel_tol=2e-5)
        assert 0<=s["p_copy_given_token"]<=1
        ids=torch.cat([ids,torch.tensor([[s["token"]]])],dim=1)
        p,_,_=model.copy_head.generation(model,model.hidden(ids)[:,-1],memory)


def test_gate_and_attention_gradients_match_responsibilities():
    logits=torch.tensor([.8,.1,-.4],dtype=torch.float64,requires_grad=True)
    gate_logit=torch.tensor(-.3,dtype=torch.float64,requires_grad=True)
    attn=logits.softmax(0)
    g=gate_logit.sigmoid()
    matches=torch.tensor([1.,0.,1.],dtype=g.dtype)
    copy=(matches*attn).sum()
    mass=(1-g)*.14+g*copy
    (-mass.log()).backward()
    resp=g*copy/mass
    torch.testing.assert_close(gate_logit.grad,g-resp)
    torch.testing.assert_close(logits.grad,resp*(attn-matches*attn/copy))
