"""Single-GPU isolated-sign learning. Historical, printed and multiple glyphs share one encoder."""
import hashlib
import math
from pathlib import Path
import time

import cv2
import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from radial.glyph_sign import Sign,center,PRINT,GROUP,H
from research.stream_heritage import TARGET,TEMP,PUBLIC,roster,read,sha,write,BANK,EVIDENCE
from research.stream_runtime import job,atomic_state

N=32768
B=448
SEED=71940
MODEL=TARGET/'sign.safetensors'
FIT=PUBLIC/'fit.json'
DERIVED=TARGET/'printed.npz'


def preprocess():
    """Canonicalize real type. Training never opens the independent control fonts."""
    cv2.setNumThreads(1)
    report=read(TEMP)
    start=time.perf_counter()
    assert sha(TARGET/'alphabet.json')==report['files']['alphabet.json']
    for key,digest in read(EVIDENCE/'legend.json')['files'].items():
        assert sha(BANK/key)==digest
    symbols=read(BANK/'alphabet.json')['alphabet']
    sign={c:i for i,c in enumerate(read(TARGET/'alphabet.json'))}
    atlas=np.memmap(BANK/'atlas.bin','u1',mode='r').reshape(-1,H,H)
    address=np.load(BANK/'index.npy')[0]
    # Some positions share a literal shape. Such cases are useful for print
    # detection, but not for resolving a character with a conflicting reading.
    labels=np.full(len(atlas),-100,np.int32)
    heads={}
    for i,word in enumerate(symbols):
        for j in set(address[:,i].tolist()):
            heads[j]=word if heads.get(j,word)==word else ''
    for j,c in heads.items():
        labels[j]=sign.get(c,-100)
    cache=np.empty_like(atlas,subok=False)
    count=0
    for i in range(len(atlas)):
        item=center(atlas[i].astype(np.float32)/255.)
        if item is not None:
            cache[count]=item[0]
            labels[count]=labels[i]
            count+=1
    np.savez(DERIVED,ink=cache[:count],labels=labels[:count])
    meta=dict(source=sha(TEMP),implementation=sha(__file__),records=int(count),
        supervised=int((labels[:count]>=0).sum()),characters=int(len(set(labels[:count]) - {-100})),
        output=sha(DERIVED),seconds=time.perf_counter()-start)
    write(PUBLIC/'printed.json',meta)
    print(meta,flush=True)


def authenticate():
    info=read(TEMP)
    registered=read(PUBLIC/'printed.json')
    assert registered['source']==sha(TEMP)
    assert registered['implementation']==sha(__file__)
    assert registered['output']==sha(DERIVED)
    assert all(sha(TARGET/x)==h for x,h in info['files'].items() if x.startswith('fit.') or x=='alphabet.json')
    return {str(p):sha(p) for p in [TEMP,PUBLIC/'printed.json',EVIDENCE/'heritage-plan.md',
                   Path('research/stream_heritage.py'),Path('research/stream_runtime.py'),
                   Path('research/train_stream_sign.py'),Path('radial/glyph_sign.py'),Path('radial/glyph_line.py')]}


def permutations(labels,printed,length=N,b=B):
    """Five eighths shuffled epochs and one eighth with sublinear frequency."""
    n=len(labels)
    rng=np.random.default_rng(SEED+45)
    m=b//8
    first=5*m*length
    others=rng.integers(printed,size=(length,m*3),dtype=np.int32)
    # The two panels supplying multiple-character negatives both use print.
    # Fractional exposure of any historical example is limited by counts.
    weights=np.bincount(labels)[labels]**(-.5)
    rare=rng.choice(n,size=(length,m),p=weights/weights.sum()).astype(np.int32)
    base=np.empty(first,np.int32)
    for i in range(0,len(base),n):
        base[i:i+n]=rng.permutation(n)[:min(first-i,n)]
    return np.concatenate([base.reshape(length,5*m),rare,others],axis=1)


def mesh(device):
    v=(torch.arange(H,device=device)+.5)*2/H-1
    y,x=torch.meshgrid(v,v,indexing='ij')
    return torch.stack((x.flatten(),y.flatten(),torch.ones_like(x.flatten())),dim=0)


class Draw:
    def __init__(self,device):
        rows=list(roster('fit'))
        lab=np.array([[r['label'],r['stage']] for r in rows])
        assert lab[:,0].min()>=0
        vision=np.load(DERIVED)
        self.paper=torch.from_numpy(vision['ink']).to(device)
        self.letter=torch.from_numpy(vision['labels']).long().to(device)
        self.glyphs=torch.from_numpy(np.fromfile(TARGET/'fit.u8',np.uint8).reshape(-1,H,H)).to(device)
        assert len(self.glyphs)==len(lab)
        self.gtruth=torch.from_numpy(lab).long().to(device)
        self.device=device
        self.grid=mesh(device)
        plan=permutations(lab[:,0],len(self.paper))
        self.digest=hashlib.sha256(plan.tobytes()).hexdigest()
        self.address=torch.from_numpy(plan).to(device)
        self.subset=torch.tensor([PRINT,GROUP],device=device).repeat_interleave(B//8)
        self.ignore=torch.full((B//8,),-100,device=device)

    def draw(self,i):
        index=self.address[i-1].long()
        m=B//8
        hist=index[:6*m]
        printed=index[6*m:]
        ink=self.glyphs[hist]
        a,b,c=self.paper[printed].split(m)
        negatives=torch.cat((b,c),dim=-1)
        half=F.avg_pool2d(negatives[:,None].float(),(2,2)).squeeze(1)
        line=F.pad(half,(0,0,H//4,H//4))
        line=torch.where(torch.rand((m,1,1),device=self.device)>.5,line,line.transpose(1,2))
        ink=torch.cat([ink,a,line]).view(-1,1,H,H).float()/255.
        labels=self.gtruth[hist]
        chars=torch.cat([labels[:,0],self.letter[printed[:m]],self.ignore])
        kinds=torch.cat([labels[:,1],self.subset])
        return jitter(ink,self.grid),chars,kinds


def jitter(ink,grid):
    n=len(ink)
    p=torch.rand(13,n,device=ink.device)
    q=p*2-1
    strength=p[0].sqrt()
    s=1+q[1]*.17*strength
    angle=q[2]*strength*.21
    a=s*angle.cos()
    r=s*angle.sin()
    theta=torch.stack([a+q[3]*.095*strength,r+q[4]*.09*strength,q[5]*.11*strength,
                -r+q[6]*.09*strength,a+q[7]*.095*strength,q[8]*.11*strength],1)
    coords=(theta.view(n,2,3)@grid).transpose(1,2).reshape(n,H,H,2)
    z=F.grid_sample(ink,coords,align_corners=False,mode='bilinear')
    thick=(p[9]-.60).clamp_min(0).view(n,1,1,1)*1.8
    z=z+thick*(F.max_pool2d(z,3,1,1)-z)
    z=z*(1+p[10].view(n,1,1,1)*.30)+q[11].view(n,1,1,1)*.065
    z=(z+torch.randn_like(z)*.043).clamp_(0,1)
    return torch.where(p[12].view(n,1,1,1)>.14,z,ink)


def lr(i):
    return .0024*min(i/768,.52+.48*math.cos(max(i-768,0)*math.pi/(N-768)))


def train(owner):
    if FIT.exists() or owner.world!=1:
        raise ValueError('Only one initial owner is supported')
    start=time.perf_counter()
    pins=authenticate()
    torch.manual_seed(SEED)
    device=owner.device
    torch.backends.cudnn.allow_tf32=True
    reader=Draw(device)
    model=Sign(read(TEMP)['tokens']).to(device,memory_format=torch.channels_last)
    params=sum(w.numel() for w in model.parameters())
    assert params<3500000
    opt=torch.optim.AdamW(model.parameters(),lr=lr(1),betas=(.9,.96),fused=True,weight_decay=.025)
    checkpoint=TARGET/'train.pt'
    step=0
    elapsed=0.
    history=[]
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert saved['pins']==pins and saved['order']==reader.digest
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        torch.cuda.set_rng_state(saved['rng'])
        step=saved['step']
        elapsed=saved['elapsed']
        history=saved['history']
        del saved
    ready=time.perf_counter()
    print('prepared',params,step,ready-start,flush=True)
    last=step
    totals=torch.zeros(4,device=device)
    for i in range(step+1,N+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=lr(i)
        x,y,k=reader.draw(i)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            label,stage=model(x)
            meaning=F.cross_entropy(label,y)
            period=F.cross_entropy(stage,k)
            loss=meaning+.35*period
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
        opt.step()
        with torch.no_grad():
            h=6*B//8
            totals+=torch.stack([meaning,period,grad,(label[:h].argmax(1)==y[:h]).float().mean()])
        if i%256==0 or i in (8,32,128):
            a,b,c,d=(totals/(i-last)).tolist()
            if not math.isfinite(a+b+c):
                raise RuntimeError('Nonfinite gradient or loss')
            duration=time.perf_counter()-ready+elapsed
            history.append(dict(step=i,lr=lr(i),class_nll=a,kind_nll=b,grad=c,train_top1=d,seconds=duration))
            print(i,round(a,4),round(b,4),round(c,4),round(d,4),round(i*B/duration),flush=True)
            write(TARGET/'curve.json',history)
            if i%4096==0 and i<N:
                atomic_state(checkpoint,dict(model=model.state_dict(),optimizer=opt.state_dict(),
                    step=i,elapsed=duration,history=history,rng=torch.cuda.get_rng_state(),pins=pins,order=reader.digest))
            totals.zero_()
            last=i
    save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(MODEL))
    report=dict(pins=pins,params=params,seed=SEED,batch=B,updates=N,draw_order=reader.digest,
                weights=sha(MODEL),bytes=MODEL.stat().st_size,history=history,
                historical_exposures=N*B*6//8,printed_single=N*B//8,printed_multiple=N*B//8,
                device=owner.usage(),seconds=time.perf_counter()-start+elapsed)
    write(FIT,report)
    print('closed',report['weights'],sha(FIT),flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--prepare']:
        preprocess()
    else:
        with job(fraction=.607) as active:
            train(active)
