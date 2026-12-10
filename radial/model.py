"""Finite Radial-ILM v3: normalized hierarchical generator, exact copy,
and context-indexed sparse empirical residual with neural backoff.
No full vocabulary enumeration is required for target likelihood or sampling.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .block import Block

class SparseCounts:
    """Sorted packed (context, target) keys and row index. Counts are retained counts.
    order=1 uses last symbol; order=2 uses last two symbols. -1 denotes no context.
    """
    def __init__(self, n, order, keys, counts):
        self.n, self.order = int(n), int(order)
        self.keys = np.asarray(keys, dtype=np.int64)
        self.counts = np.asarray(counts, dtype=np.int32)
        if len(self.keys)!=len(self.counts) or np.any(self.counts<=0) or np.any(np.diff(self.keys)<=0):
            raise ValueError('Invalid sparse count table')
        self.rows, self.offsets = np.unique(self.keys//self.n,return_index=True)
        self.offsets = np.r_[self.offsets, len(self.keys)].astype(np.int64)
        self.totals = (np.add.reduceat(self.counts.astype(np.int64),self.offsets[:-1])
                       if len(self.rows) else np.empty(0,dtype=np.int64))
    @classmethod
    def fit(cls, docs, n, order, minimum=2):
        chunks=[]
        for d in docs:
            a=np.asarray(d,dtype=np.int64)
            if order==1: chunks.append(a[:-1]*n+a[1:])
            elif order==2: chunks.append((a[:-2]*n+a[1:-1])*n+a[2:])
            else: raise ValueError('order must be one or two')
        keys,ct=np.unique(np.concatenate(chunks),return_counts=True)
        keep=ct>=minimum
        return cls(n,order,keys[keep],ct[keep])
    @staticmethod
    def _lookup(keys, values, query):
        query=np.asarray(query,dtype=np.int64)
        if not len(keys): return np.zeros(query.shape,dtype=np.float32)
        i=np.minimum(np.searchsorted(keys,query),len(keys)-1)
        return np.where(keys[i]==query,values[i],0).astype(np.float32)
    def query(self, ctx, y):
        ctx=np.asarray(ctx,dtype=np.int64); y=np.asarray(y,dtype=np.int64)
        return self._lookup(self.keys,self.counts,ctx*self.n+y),self._lookup(self.rows,self.totals,ctx)
    def row(self, ctx):
        p=int(np.searchsorted(self.rows,ctx))
        if p>=len(self.rows) or self.rows[p]!=ctx: return np.empty(0,np.int64),np.empty(0,np.float64)
        a,b=self.offsets[p:p+2]; return self.keys[a:b]%self.n,self.counts[a:b].astype(np.float64)
    @property
    def nbytes(self): return sum(x.nbytes for x in (self.keys,self.counts,self.rows,self.offsets,self.totals))
    def save(self,path): np.savez_compressed(path,n=self.n,order=self.order,keys=self.keys,counts=self.counts)
    @classmethod
    def load(cls,path):
        with np.load(path) as z: return cls(int(z['n']),int(z['order']),z['keys'],z['counts'])

class Model(nn.Module):
    def __init__(self,n,groups,features,prior,width=48,context=32,layers=2,mode='radial',memory=True,cap=8.,epsilon=1e-4):
        super().__init__(); self.n=n; self.d=width; self.context=context; self.mode=mode; self.use_memory=memory; self.cap=cap; self.eps=epsilon; self.keep=.05
        prior=torch.as_tensor(prior,dtype=torch.float32); prior=prior/prior.sum()
        assert prior.shape==(n,) and (prior>0).all()
        if mode in ('flat','standard','adaptive'):
            self.emb=nn.Embedding(n,width); nn.init.normal_(self.emb.weight,std=.1)
            if mode=='adaptive':
                cuts=[k for k in (256,1024) if k<n]
                if not cuts: raise ValueError('Adaptive baseline requires vocabulary >256')
                self.adaptive=nn.AdaptiveLogSoftmaxWithLoss(width,n,cuts,div_value=2.,head_bias=True)
            else:
                self.bias=nn.Parameter(torch.zeros(n)); self.gain=nn.Parameter(torch.ones(()) if mode=='standard' else torch.zeros(())); self.register_buffer('logprior',prior.log())
        elif mode=='rank':
            self.emb=nn.Embedding(n,8); nn.init.normal_(self.emb.weight,std=.1); self.up=nn.Linear(8,width,bias=False)
            self.bias=nn.Parameter(torch.zeros(n)); self.gain=nn.Parameter(torch.zeros(())); self.register_buffer('logprior',prior.log())
        elif mode=='radial':
            assert sorted(sum([list(g) for g in groups],[]))==list(range(n))
            self.G=len(groups); self.R=max(map(len,groups)); a=torch.empty(n,2,dtype=torch.long); inv=torch.full((self.G,self.R),-1,dtype=torch.long); lp=torch.full((self.G,self.R),-torch.inf); root=torch.empty(self.G)
            for i,g in enumerate(groups):
                ids=torch.tensor(g,dtype=torch.long); a[ids,0]=i; a[ids,1]=torch.arange(len(g)); inv[i,:len(g)]=ids; root[i]=prior[ids].sum(); lp[i,:len(g)]=(prior[ids]/root[i]).log()
            self.register_buffer('address',a); self.register_buffer('inverse',inv); self.register_buffer('root_prior',root.log()); self.register_buffer('slot_prior',lp)
            self.a=nn.Embedding(self.G,width); self.b=nn.Embedding(self.R,width)
            nn.init.normal_(self.a.weight,std=.1); nn.init.normal_(self.b.weight,std=.1)
            self.mod=nn.Linear(width,width,bias=False); self.root_gain=nn.Parameter(torch.zeros(())); self.slot_gain=nn.Parameter(torch.zeros(())); self.root_bias=nn.Parameter(torch.zeros(self.G)); self.slot_bias=nn.Parameter(torch.zeros(self.R))
            f=torch.as_tensor(features,dtype=torch.float32); assert f.shape[0]==n
            self.register_buffer('features',f)
            self.visual=nn.Linear(f.shape[1],width,bias=False) if f.shape[1] else None
        else: raise ValueError(mode)
        self.pos=nn.Embedding(context,width); nn.init.normal_(self.pos.weight,std=.1)
        self.blocks=nn.Sequential(*(Block(width,4) for _ in range(layers))); self.norm=nn.LayerNorm(width)
        self.qcopy=nn.Linear(width,width,bias=False); self.kcopy=nn.Linear(width,width,bias=False); self.copy_gate=nn.Linear(width,1); nn.init.zeros_(self.copy_gate.weight); nn.init.constant_(self.copy_gate.bias,-4.)
        if memory:
            self.tau=nn.Linear(width,2); nn.init.zeros_(self.tau.weight); nn.init.constant_(self.tau.bias,math.log(16.))
    def hidden(self,x,visual_features=None):
        if self.mode=='radial':
            g,r=self.address[x].unbind(-1); z=(self.a(g)+self.b(r))/math.sqrt(2)
            if self.visual is not None:
                f=self.features[x] if visual_features is None else visual_features
                if f.shape!=(*x.shape,self.features.shape[1]): raise ValueError("Visual cells must align with verified IDs")
                z=z+self.visual(f.to(device=z.device,dtype=z.dtype))
        else: z=self.up(self.emb(x)) if self.mode=='rank' else self.emb(x)
        return self.norm(self.blocks(z+self.pos(torch.arange(x.shape[1],device=x.device))))
    def tilt(self,s): return self.cap*torch.tanh(s/self.cap)
    def flat_lp(self,h):
        if self.mode=='adaptive': return self.adaptive.log_prob(h.reshape(-1,self.d)).reshape(*h.shape[:-1],self.n)
        w=self.up(self.emb.weight) if self.mode=='rank' else self.emb.weight
        scores=self.gain*F.linear(h,w)+self.bias
        return (self.logprior+(scores if self.mode=='standard' else self.tilt(scores))).log_softmax(-1)
    def root(self,h): return (self.root_prior+self.tilt(self.root_gain*F.linear(h,self.a.weight)+self.root_bias)).log_softmax(-1)
    def local(self,h,g):
        z=h*(1+torch.tanh(self.mod(self.a(g)))); return (self.slot_prior[g]+self.tilt(self.slot_gain*F.linear(z,self.b.weight)+self.slot_bias)).log_softmax(-1)
    def gen_target(self,h,y):
        if self.mode=='adaptive': return self.adaptive(h.reshape(-1,self.d),y.reshape(-1)).output.reshape(y.shape).exp()
        if self.mode!='radial': return self.flat_lp(h).gather(-1,y[...,None]).squeeze(-1).exp()
        g,r=self.address[y].unbind(-1); return (self.root(h).gather(-1,g[...,None]).squeeze(-1)+self.local(h,g).gather(-1,r[...,None]).squeeze(-1)).exp()
    def gen_all(self,h):
        if self.mode!='radial': return self.flat_lp(h).exp()
        gs=torch.arange(self.G,device=h.device); both=self.root(h)[...,None]+self.local(h[...,None,:],gs); g,r=self.address.unbind(-1); return both[...,g,r].exp()
    def copy(self,h):
        t=h.shape[1]; a=(self.qcopy(h)@self.kcopy(h).transpose(-1,-2)/math.sqrt(self.d)).masked_fill(torch.ones(t,t,device=h.device,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)
        return a,self.copy_gate(h).sigmoid().squeeze(-1)
    def base_target(self,x,y,h):
        q=self.gen_target(h,y); a,c=self.copy(h); return (1-c)*q+c*(a*(x[:,None,:]==y[:,:,None])).sum(-1)
    def base_all(self,x,h):
        q=self.gen_all(h); a,c=self.copy(h); cp=torch.zeros_like(q).scatter_add(-1,x[:,None,:].expand_as(a),a); return (1-c[...,None])*q+c[...,None]*cp
    def weights(self,h,totals,override=None):
        if override is not None: tau=torch.as_tensor(override,dtype=h.dtype,device=h.device)
        else: tau=self.tau(h).clamp(-2.3,6.9).exp()
        return (1-self.keep)*totals/(totals+tau)
    @staticmethod
    def refine(base,empirical,weights):
        # base and empirical targets have the same prefix shape, final axis two orders.
        z=(1-weights[...,0])*base+weights[...,0]*empirical[...,0]
        return (1-weights[...,1])*z+weights[...,1]*empirical[...,1]
    def logp(self,x,y,counts=None,totals=None,override=None,visual_features=None):
        h=self.hidden(x,visual_features); p=self.base_target(x,y,h)
        if self.use_memory or override is not None:
            emp=counts/totals.clamp_min(1); p=self.refine(p,emp,self.weights(h,totals,override))
        return ((1-self.eps)*p+self.eps/self.n).log()
    @torch.no_grad()
    def sample_next(self,x,tables=None,generator=None,override=None):
        if self.use_memory and tables is None: raise ValueError('Memory tables required')
        h=self.hidden(x); z=h[:,-1]; b=len(x)
        if self.mode=='radial':
            g=torch.multinomial(self.root(z).exp(),1,generator=generator).squeeze(-1); r=torch.multinomial(self.local(z,g).exp(),1,generator=generator).squeeze(-1); y=self.inverse[g,r]
        else: y=torch.multinomial(self.flat_lp(z).exp(),1,generator=generator).squeeze(-1)
        a,c=self.copy(h); copied=x.gather(1,torch.multinomial(a[:,-1],1,generator=generator)).squeeze(-1)
        y=torch.where(torch.rand(b,device=x.device,generator=generator)<c[:,-1],copied,y)
        if self.use_memory or override is not None:
            if tables is None: raise ValueError('Memory tables required')
            raw=x.detach().cpu().numpy(); rows=[]; totals=np.zeros((b,2),np.float32)
            for i,s in enumerate(raw):
                row=[tables[0].row(int(s[-1])),tables[1].row(int(s[-2]*self.n+s[-1])) if len(s)>1 else (np.empty(0,np.int64),np.empty(0))]; rows.append(row); totals[i]=[v.sum() for _,v in row]
            w=self.weights(z,torch.as_tensor(totals,device=x.device),override)
            for order in range(2):
                choose=torch.rand(b,device=x.device,generator=generator)<w[:,order]
                for i in choose.nonzero().flatten().tolist():
                    ids,ct=rows[i][order]; k=int(torch.multinomial(torch.as_tensor(ct,device=x.device),1,generator=generator)); y[i]=int(ids[k])
        return torch.where(torch.rand(b,device=x.device,generator=generator)<self.eps,torch.randint(self.n,(b,),device=x.device,generator=generator),y)
    @torch.no_grad()
    def generate(self,x,steps,tables=None,generator=None):
        for _ in range(steps): x=torch.cat((x,self.sample_next(x[:,-self.context:],tables,generator)[:,None]),1)
        return x
