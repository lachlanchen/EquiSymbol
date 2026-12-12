"""Training kernels. Inference always uses the ordinary full distribution."""
import torch
import triton
import triton.language as tl

from research.stream_kernels import _cross_entropy


class _Rows(torch.autograd.Function):
    """Return per-token negative log probabilities, keeping one low-precision scratch."""
    @staticmethod
    def forward(ctx,h,keys,labels):
        if h.ndim!=2 or keys.ndim!=2 or len(labels)!=len(h) or len(h)*len(keys)>=2**31:
            raise ValueError('Invalid projection')
        width=len(keys)
        scratch=h@keys.t()
        one=torch.ones((),device=h.device,dtype=torch.float32)
        costs=torch.empty(len(h),device=h.device,dtype=torch.float32)
        _cross_entropy[(len(h),)](scratch,labels.contiguous(),costs,one,width,
                triton.next_power_of_2(width),num_warps=16)
        ctx.save_for_backward(h,keys,scratch)
        return costs

    @staticmethod
    def backward(ctx,d):
        h,w,grad=ctx.saved_tensors
        # Each row has its own weight and its own posterior probability
        # of being generated. The token mask has already been applied.
        g=grad*d[:,None].to(grad.dtype)
        return g@w,g.t()@h,None


def categorical(h,keys,labels):
    dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled() else h.dtype
    return _Rows.apply(h.to(dtype),keys.to(dtype),labels)


@triton.jit
def _address_cost(x,g,gen,text,labels,eligible,pos,output,dx,dg,du,
                  CONTEXT:tl.constexpr,CHUNK:tl.constexpr,SCALE:tl.constexpr,N:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,N)
    a=i-i%CHUNK-CONTEXT+j
    y=tl.load(labels+i)
    position=tl.load(pos+i)
    row=i*(CONTEXT+CHUNK)+j
    possible=(a<=i)&(a>=i-position)&(y>=0)
    take=possible & (tl.load(eligible+a,possible,0)!=0)
    same=take & (tl.load(text+a,take,-1)==y)
    # Use separate log normalizers. A matching key can lie far below the
    # maximum and still matter for a symbol with tiny generation probability.
    scores=tl.load(x+row,take,0.).to(tl.float32)*SCALE
    have=tl.max(take.to(tl.int32),axis=0)>0
    hit=tl.max(same.to(tl.int32),axis=0)>0
    big=tl.max(tl.where(take,scores,-float('inf')),axis=0)
    top=tl.max(tl.where(same,scores,-float('inf')),axis=0)
    big=tl.where(have,big,0.)
    top=tl.where(hit,top,0.)
    whole=tl.exp(tl.where(take,scores-big,-float('inf')))
    mass=tl.exp(tl.where(same,scores-top,-float('inf')))
    z=tl.maximum(1.,tl.sum(whole,axis=0))
    zhit=tl.maximum(1.,tl.sum(mass,axis=0))
    prior=tl.load(g+i).to(tl.float32)
    nll=tl.load(gen+i)
    # (exp(-nll)+exp(prior)*a)/(1+exp(prior)).
    route=tl.where(hit,prior+(top-big)+tl.log(zhit)-tl.log(z),-float('inf'))
    largest=tl.maximum(-nll,route)
    logmix=largest+tl.log(tl.exp(-nll-largest)+tl.exp(route-largest))
    post=tl.exp(route-logmix)
    softplus=tl.maximum(prior,0.)+tl.log(1.+tl.exp(-tl.abs(prior)))
    loss=tl.where(have,softplus-logmix,nll)
    tl.store(output+i,tl.where(y==-100,0.,loss))
    tl.store(du+i,tl.where(y==-100,0.,1.-post))
    tl.store(dg+i,tl.where(have,tl.sigmoid(prior)-post,0.))
    ds=post*(whole/z-mass/zhit)*SCALE
    tl.store(dx+row,ds,j<CONTEXT+CHUNK)


class _Address(torch.autograd.Function):
    @staticmethod
    def forward(ctx,scores,gate,cost,batch,context,chunk,rank):
        if not scores.is_contiguous() or scores.shape!=(len(gate),context+chunk):
            raise ValueError('Unexpected memory shape')
        if not all(x.is_contiguous() for x in (batch.ids,batch.targets,batch.available,batch.positions,gate,cost)):
            raise ValueError('Non-contiguous data for fused memory')
        local=torch.empty_like(scores)
        dg=torch.empty_like(cost)
        du=torch.empty_like(cost)
        out=torch.empty_like(cost)
        _address_cost[(len(gate),)](scores,gate,cost,batch.ids,batch.targets,batch.available,
                batch.positions,out,local,dg,du,context,chunk,rank**-.5,triton.next_power_of_2(context+chunk),
                num_warps=4)
        ctx.save_for_backward(local,dg,du)
        return out

    @staticmethod
    def backward(ctx,d):
        x,g,u=ctx.saved_tensors
        return x*d[:,None].to(x.dtype),g*d,u*d,None,None,None,None


def marginal(scores,gate,cost,batch,context,chunk,rank):
    return _Address.apply(scores,gate,cost,batch,context,chunk,rank)
