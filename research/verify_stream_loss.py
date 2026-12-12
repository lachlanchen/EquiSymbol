"""Exercise the training kernels through Triton's CPU interpreter and direct autograd."""
from pathlib import Path
import os
import runpy
import time

import torch
from torch.nn import functional as F
from radial.stream_codec import V
from research.stream_legend import write,sha,EVIDENCE
from research.stream_address_kernels import categorical,marginal
from research.stream_objective import open_memory,blocked_similarity,weighted
from research.stream_packs import Packed


OUT=EVIDENCE/'chat/gradient.json'
TEST=Path('tests/test_stream_objective.py')


def scalar(seed):
    torch.manual_seed(seed)
    n,c,r,k=256,1024,64,64
    lengths=[3,69,17,151,16]
    assert sum(lengths)==n
    x=torch.randint(0,21,(n,),dtype=torch.int32)
    pos=torch.cat([torch.arange(length,dtype=torch.int32) for length in lengths])
    ids=torch.randint(0,21,(n,))
    have=torch.rand(n)>.46
    have[:3]=False
    ids[:3]=x[:3].long()
    ids[9:18]=-100
    ids[n-10:]=6
    x[n-16:n-12]=6
    have[n-16:n-12]=True
    ids[119:129]=V-2
    cost=(ids>=0).float()
    cost.mul_(.5+torch.rand(n)*3.5)
    b=Packed(x,ids,have,pos,torch.tensor([0,*lengths],dtype=torch.int32).cumsum(0).int(),cost)
    q=torch.randn(n,r,requires_grad=True)
    keys=torch.randn(n,r,requires_grad=True)
    scores=blocked_similarity(q,keys,c,k)
    gate=torch.linspace(-40.,40.,n,requires_grad=True)
    h=torch.randn(n,r,requires_grad=True)
    w=(torch.randn(V,r)*.15).requires_grad_()
    variables=[h,w,q,keys,gate]
    y=categorical(h,w,ids)
    plain=F.cross_entropy(h@w.T,ids,reduction='none')
    prior=marginal(scores,gate,y,b,c,k,r)
    spec=open_memory(scores,gate,plain,b,c,k,r)
    raw_grad=torch.autograd.grad(weighted(prior,y,cost,1.,True),variables,retain_graph=True)
    standard=torch.autograd.grad(weighted(spec,plain,cost,1.,True),variables)
    diffs=[float((g-v).abs().max()) for g,v in zip(raw_grad,standard)]
    assert torch.equal(prior[:3],y[:3]) and torch.equal(prior[9:18],torch.zeros(9))
    assert (raw_grad[-1][0:3]==0).all()
    err=float((prior-spec).detach().abs().max())
    ce=float((y-plain).detach().abs().max())
    assert max([err,ce,*diffs])<3e-5
    return dict(seed=seed,episodes=lengths,scores=len(x)*V,ordinary_cost=ce,marginal_cost=err,
                max_derivative=dict(zip(('h','W','query','key','gate'),diffs)))


def main():
    if os.getenv('TRITON_INTERPRET')!='1' or os.getenv('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('Run only under the CPU interpreter with no visible GPU')
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    t=time.monotonic()
    inputs={str(k):sha(k) for k in [
        TEST,EVIDENCE/'packed-plan.md',Path('research/verify_stream_loss.py'),
        'research/stream_address_kernels.py','research/stream_kernels.py','research/stream_objective.py',
        'radial/stream_language.py','radial/stream_pointer.py','research/stream_packs.py']}
    ops=runpy.run_path(str(TEST))
    double={mode:ops['check_end_to_end'](mode=='address') for mode in ['ordinary','address']}
    ops['test_changing_previous_episode_or_future']()
    ops['test_causal_block_coordinates']()
    runs=[scalar(seed) for seed in (794,795)]
    assert all(sha(k)==v for k,v in inputs.items())
    write(OUT,dict(inputs=inputs,independent=double,interpreter=runs,seconds=time.monotonic()-t))
    print(double,runs,sha(OUT),flush=True)


if __name__=='__main__':
    main()
