"""Fold a training-only least-squares correction into smaller dense layers."""
from dataclasses import replace
import hashlib

import torch
from torch import nn

from radial.stream_language import StreamLM


def array_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class CausalMoments:
    """A separate Gram matrix at the input to each FFN output projection."""
    def __init__(self,model):
        if model.cfg.repeat or model.training or next(model.parameters()).device.type!='cpu':
            raise ValueError('Expect a frozen, untied-depth CPU model')
        self.layers=tuple(block.down for block in model.layers)
        self.gram=[torch.zeros((module.in_features,module.in_features),dtype=torch.float64)
                   for module in self.layers]
        self.observed=[0]*len(self.layers)
        self._handles=[]

    def __enter__(self):
        if self._handles:
            raise RuntimeError('Capture is already active')
        for k,module in enumerate(self.layers):
            self._handles.append(module.register_forward_pre_hook(self.observe(k)))
        return self

    def __exit__(self,*args):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def observe(self,index):
        def collect(module,args):
            x=args[0].detach().view(-1,module.in_features).double()
            self.gram[index].addmm_(x.T,x)
            self.observed[index]+=len(x)
        return collect


def indices(h,w,retain):
    """W is in the nn.Linear [output,channel] convention."""
    if h.ndim!=2 or w.ndim!=2 or h.shape[0]!=h.shape[1] or h.shape[1]!=w.shape[1]:
        raise ValueError('Incompatible Gram matrix and layer')
    if not 0<retain<=w.shape[1] or not h.isfinite().all():
        raise ValueError('Bad channel budget or observations')
    diag=h.diag()
    if (diag<0).any() or diag.sum()<=0:
        raise ValueError('Need nondegenerate calibration data')
    scores=diag*w.double().square().sum(dim=0)
    if not scores.isfinite().all():
        raise ValueError('Nonfinite channel importance')
    order=torch.argsort(scores,descending=True,stable=True)
    return order[:retain].sort().values,order[retain:].sort().values


def solve(h,w,keep,discard,ridge=.01):
    """Return the down-projection adjustment plus a normal-equation check."""
    if ridge<=0 or not len(discard):
        raise ValueError('Fit requires positive damping and at least one omitted channel')
    h=h.double()
    lost=w.T[discard].double()
    residual=float((lost*(h[discard][:,discard]@lost)).sum())
    gram=h[keep][:,keep]
    cross=h[keep][:,discard]@lost
    lam=float(h.diag().mean())*ridge
    gram.diagonal().add_(lam)
    c=torch.cholesky_solve(cross,torch.linalg.cholesky(gram))
    gc=gram@c
    check=float((gc-cross).norm()/cross.norm().clamp_min(1e-25))
    objective=residual+float((c*(gc-2*cross)).sum())
    tol=1e-8*max(1.,residual)
    if not (check<1e-7 and -tol<=objective<=residual+tol):
        raise ArithmeticError('Unstable projection correction')
    stats=dict(regularizer=lam,relative_residual=check,deleted_energy=residual,
               compensated_objective=objective,compensated_energy=objective-lam*float(c.square().sum()))
    return c.T,stats


@torch.no_grad()
def narrow(model,grams,retain,method):
    if method not in ('delete','ridge') or model.cfg.repeat or model.training:
        raise ValueError('Expected an untied evaluation model and a specified correction')
    if retain<1 or retain>model.cfg.hidden or len(grams)!=len(model.layers):
        raise ValueError('Each block needs a valid width and observation matrix')
    state=dict(model.state_dict())
    records=[]
    for i,(block,h) in enumerate(zip(model.layers,grams,strict=True)):
        output=block.down.weight
        keep,omit=indices(h,output,retain)
        name=f'layers.{i}.'
        # Gate and value are stacked along the OUTPUT dimension.
        state[name+'gate_and_value.weight']=block.gate_and_value.weight.index_select(
                  0,torch.cat((keep,keep+model.cfg.hidden)))
        updated=output.index_select(1,keep)
        stats={}
        if method=='ridge' and len(omit):
            c,stats=solve(h,output,keep,omit)
            updated=(updated.double()+c).to(output.dtype)
        state[name+'down.weight']=updated.contiguous()
        records.append(dict(retained=array_hash(keep),gram=array_hash(h),**stats))
    cfg=replace(model.cfg,hidden=retain)
    with torch.random.fork_rng(devices=[]):
        clone=StreamLM(cfg).to(dtype=next(model.parameters()).dtype)
    clone.load_state_dict(state,strict=True)
    return clone.requires_grad_(False).eval(),records
