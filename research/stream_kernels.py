"""Training-only fused primitives. The serialized model uses standard PyTorch operations."""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl


@triton.jit
def _cross_entropy(x, y, losses, count, width:tl.constexpr, block:tl.constexpr):
    i=tl.program_id(0)
    cols=tl.arange(0,block)
    j=tl.load(y+i)
    valid=(j>=0)&(j<width)
    ignore=j==-100
    loc=i*width+cols
    r=tl.load(x+loc,cols<width,-float("inf")).to(tl.float32)
    maximum=tl.max(r,axis=0)
    w=tl.exp(r-maximum)
    z=tl.sum(w,axis=0)
    selected=tl.sum(tl.where(cols==j,r,0.),axis=0)
    den=tl.load(count).to(tl.float32)
    loss=maximum-selected+tl.log(z)
    g=(w/z-tl.where(cols==j,1.,0.))/den
    # x is private scratch from the matrix multiply. No caller-visible logits are mutated.
    tl.store(x+loc,tl.where(valid,g,0.),mask=cols<width)
    tl.store(losses+i,tl.where(ignore,0.,tl.where(valid,loss,float("nan"))))


class _LinearNLL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,w,y,count):
        if h.ndim!=2 or w.ndim!=2 or h.dtype!=w.dtype or h.shape[0]!=y.numel():
            raise ValueError("Shape or type mismatch in categorical loss")
        logits=h@w.t()
        loss=torch.empty(len(h),device=h.device,dtype=torch.float32)
        cols=w.shape[0]
        if cols>32768 or len(h)*cols>=2**31:
            raise ValueError("Matrix is too large for this fused path")
        _cross_entropy[(len(h),)](logits,y.contiguous(),loss,count,cols,
                                triton.next_power_of_2(cols),num_warps=16)
        ctx.save_for_backward(h,w,logits)
        return loss.sum()/count

    @staticmethod
    def backward(ctx,d):
        h,w,grad=ctx.saved_tensors
        # Scale the smaller gradients, so accumulation across devices can weight each minibatch.
        left=grad@w
        right=grad.t()@h
        return left.mul_(d),right.mul_(d),None,None


def linear_nll(h,keys,labels,count=None):
    """Mean loss. With count supplied, sum valid costs and divide by that normalizer."""
    x=h.reshape(-1,h.size(-1))
    y=labels.reshape(-1)
    if count is None:
        count=y.ne(-100).sum().clamp_min(1)
    if not x.is_cuda:
        return F.cross_entropy(F.linear(x,keys).float(),y,ignore_index=-100,reduction="sum")/count
    dtype=torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
    return _LinearNLL.apply(x.to(dtype),keys.to(dtype),y,count)


@triton.jit
def _swiglu(x,y,dy,dx,n,H:tl.constexpr,B:tl.constexpr,BACKWARD:tl.constexpr):
    offs=tl.program_id(0)*B+tl.arange(0,B)
    mask=offs<n
    loc=(offs//H)*(2*H)+offs%H
    a=tl.load(x+loc,mask,0.).to(tl.float32)
    b=tl.load(x+loc+H,mask,0.).to(tl.float32)
    s=tl.sigmoid(a)
    gate=a*s
    if BACKWARD:
        grad=tl.load(dy+offs,mask,0.).to(tl.float32)
        tl.store(dx+loc,grad*b*(s+gate*(1-s)),mask)
        tl.store(dx+loc+H,grad*gate,mask)
    else:
        tl.store(y+offs,gate*b,mask)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        if not x.is_contiguous() or x.shape[-1]%2:
            raise ValueError("Expected contiguous paired gate and value")
        h=x.shape[-1]//2
        n=x.numel()//2
        y=torch.empty((*x.shape[:-1],h),device=x.device,dtype=x.dtype)
        _swiglu[(triton.cdiv(n,1024),)](x,y,None,None,n,h,1024,False)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx,grad):
        (x,)=ctx.saved_tensors
        dx=torch.empty_like(x)
        n=x.numel()//2
        _swiglu[(triton.cdiv(n,1024),)](x,None,grad.contiguous(),dx,n,x.shape[-1]//2,1024,True)
        return dx


@triton.jit
def _rotate(qkv,cs,rotated,n,HEADS:tl.constexpr,ROTATE:tl.constexpr,D:tl.constexpr,
            LENGTH:tl.constexpr,B:tl.constexpr,BACKWARD:tl.constexpr):
    # Load each pair once, rotate all queries and keys, leave values alone.
    offs=tl.program_id(0)*B+tl.arange(0,B)
    mask=offs<n
    i=(offs//D)*(2*D)+offs%D
    angle=(offs//(HEADS*D)%LENGTH)*D+offs%D
    co=tl.load(cs+angle,mask,0.).to(tl.float32)
    si=tl.load(cs+angle+LENGTH*D,mask,0.).to(tl.float32)
    if BACKWARD:
        si=-si
    x=tl.load(qkv+i,mask,0.).to(tl.float32)
    y=tl.load(qkv+i+D,mask,0.).to(tl.float32)
    turn=(offs//D%HEADS)<ROTATE
    tl.store(rotated+i,tl.where(turn,x*co-y*si,x),mask)
    tl.store(rotated+i+D,tl.where(turn,y*co+x*si,y),mask)


class _Rotary(torch.autograd.Function):
    @staticmethod
    def apply_kernel(x,cs,rotate,backward):
        n=x.numel()//2
        y=torch.empty_like(x,memory_format=torch.contiguous_format)
        _rotate[(triton.cdiv(n,1024),)](x.contiguous(),cs,y,n,x.shape[-2],rotate,
                  x.shape[-1]//2,x.shape[1],1024,backward)
        return y

    @staticmethod
    def forward(ctx,x,cs,rotate):
        ctx.save_for_backward(cs)
        ctx.rotate=rotate
        return _Rotary.apply_kernel(x,cs,rotate,False)

    @staticmethod
    def backward(ctx,grad):
        (cs,)=ctx.saved_tensors
        return _Rotary.apply_kernel(grad,cs,ctx.rotate,True),None,None


def fast_states(net,ids,keys,extra=None):
    if ids.shape[1]>net.cfg.context:
        raise ValueError("Excess context")
    if not ids.is_cuda:
        return net.states(ids,keys,extra=extra)
    b,t=ids.shape
    x=F.embedding(ids,keys)
    if extra is not None:
        x=x+extra
    cs=net.cs[:,:t].contiguous()
    for j in net.route:
        layer=net.layers[j]
        qkv=layer.qkv(layer.attention_norm(x)).view(b,t,-1,layer.dim)
        z=_Rotary.apply(qkv,cs,layer.heads+layer.kv)
        q,k,v=z.split((layer.heads,layer.kv,layer.kv),2)
        attn=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                                            is_causal=True,enable_gqa=layer.heads!=layer.kv)
        x=x+layer.output(attn.transpose(1,2).reshape(b,t,net.cfg.width))
        x=x+layer.down(_SwiGLU.apply(layer.gate_and_value(layer.ff_norm(x))))
    return net.out_norm(x)


def objective(net,ids,labels,extra=None,count=None):
    keys=net.dic()
    h=fast_states(net,ids,keys,extra)
    return linear_nll(h,keys,labels,count)
