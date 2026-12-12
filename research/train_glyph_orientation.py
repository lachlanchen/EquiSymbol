"""Learn orientation and script flow from random windows of typeset material."""
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.glyph_orientation import Compass
from research.stream_runtime import job,atomic_state
from research.stream_type import Typesetter
from research.stream_legend import ROOT,EVIDENCE,CJK,H,sha,write

RUN=ROOT/"orientation"
B=72
N=12000


@torch.no_grad()
def sample(t,b=B,side=128):
    d=t.device
    def rnd(low,high,*size):
        shape=size or (b,1,1)
        return (high-low)*torch.rand(shape,device=d)+low
    def pick(k,*size):
        return torch.randint(k,size or (b,1,1),device=d)
    vert=pick(100)<30
    # Independent class and glyph choices for the entire patch:
    # Latin and Han in horizontal lines; upright Han in either flow.
    use_cjk=vert | (pick(100)<36)
    one=pick(100)<22
    k=8
    M=12
    s=side*.5
    # Scaled and skewed coordinates in the canonical orientation.
    tilt=rnd(-.085,.085)
    turns=pick(4)
    theta=turns*math.pi*.5+tilt
    x=torch.arange(side,device=d).view(1,1,-1)+.5-s
    y=torch.arange(side,device=d).view(1,-1,1)+.5-s
    u=x*theta.cos()-y*theta.sin()
    v=x*theta.sin()+y*theta.cos()
    across=torch.where(vert,v,u)
    along=torch.where(vert,u,v)
    pitch=rnd(14,53)
    height=pitch*torch.where(vert,rnd(.58,.82),rnd(.54,.83))
    advance=height*rnd(1.0,1.18)
    # An independent start in each line avoids learning a fixed margin.
    shift=rnd(-.46,.46)*pitch
    row=torch.floor((along+shift)/pitch+.5).long().add_(k//2)
    within=(along+shift-(row-k//2)*pitch)/height
    present=(row>=0)&(row<k)&(~one|(row==k//2))
    row=row.clamp(0,k-1)
    batch=torch.arange(b,device=d)[:,None,None]
    start=rnd(-.8,.8,b,k)
    extent=torch.where(pick(4,b,k)==0,rnd(1.,6.,b,k),rnd(6.,12.,b,k))
    axis=across/advance+M*.5+start[batch,row]
    # Render Han from real atlas glyphs with no spatial rotation between letters.
    col=axis.floor().long()
    ok=(col>=0)&(col<M)&((axis-M*.5).abs()<extent[batch,row]*.5)
    text=t.zh[pick(len(t.zh)-k*M)+torch.arange(k*M,device=d).view(1,k,M)]
    code=torch.where(text<768,pick(20992,b,k,M)+768,text).long()
    f=pick(len(CJK))
    ids=t.entries[f,code]
    glyph=ids[batch,row,col.clamp(0,M-1)]
    # Within-cell offsets are swapped, keeping characters upright on vertical lines.
    phase=(axis-col-.5)*advance/height
    gx=torch.where(vert,within,phase)*36+18
    gy=torch.where(vert,phase,within)*36+23
    valid=(gx>=-.5)&(gx<36.5)&(gy>=0)&(gy<44)&present&ok
    # Bilinear sampling of the training atlas, transposed for the typesetter.
    gx=gx.clamp(0,H-1.01)
    gy=gy.clamp(0,H-1.01)
    xi,yi=gx.long(),gy.long()
    a,beta=gx-xi,gy-yi
    def read(i,j):
        return t.atlas[glyph*H+xi+i,yi+j].float()
    cjk=((read(0,0)*(1-a)+read(1,0)*a)*(1-beta)+
         (read(0,1)*(1-a)+read(1,1)*a)*beta)/255.*valid
    # Proportional strings retain their original word intervals.
    m=14
    begins=pick(len(t.en)-m,b*k,1)
    latin=t.en[begins+torch.arange(m,device=d)].long()
    symbols=pick(93,b*k,m)+1
    digits=pick(10,b*k,m)+16
    latin=torch.where(pick(9,b*k,1)==0,symbols,latin)
    latin=torch.where(pick(7,b*k,1)==0,digits,latin)
    latin=torch.where(latin.ge(768),symbols,latin)
    n=(pick(7,b*k)+8)
    face=pick(len(t.entries)-len(CJK),b,1).expand(b,k).reshape(b*k,1)+len(CJK)
    rows,_=t.compose(latin,n,face,strength=.3)
    dx=u*19/height+133+start[batch,row]*34
    dy=within*20+16
    grid=torch.stack((dx*(2./rows.shape[-1])-1,(dy+32*row)*(2./(32*k))-1),-1)
    english=F.grid_sample(rows.reshape(b,1,k*32,-1),grid,align_corners=False)[:,0]
    english=english*(dy>=0)*(dy<32)*present
    ink=torch.where(use_cjk,cjk,english)
    blur=F.avg_pool2d(ink,3,1,1)
    ink+=rnd(-.58,.87)*(blur-ink)
    stroke=F.max_pool2d(ink,3,1,1)
    ink+=rnd(-.28,.38)*(stroke-ink)
    rules=((u-rnd(-side,side)).abs()<rnd(-1.2,1.5))|((v-rnd(-side,side)).abs()<rnd(-1.2,1.5))
    ink=ink+rnd(.2,.9)*rules
    valid=(ink>.30).sum((1,2))>100
    ink=ink*rnd(.6,1.2)+rnd(-.04,.09)+torch.randn_like(ink)*rnd(.0,.09)
    target=(turns+vert*4).flatten()
    return ink[:,None].clamp_(0,1).contiguous(memory_format=torch.channels_last),target,valid


def train(owner):
    if (RUN/"fit.json").exists():
        raise FileExistsError("Completed")
    RUN.mkdir(parents=True,exist_ok=True)
    pins={s:sha(s) for s in ("research/train_glyph_orientation.py","radial/glyph_orientation.py",
        "radial/glyph_line.py","research/stream_runtime.py","research/stream_type.py",
        "evidence/stream-v1/legend.json","evidence/stream-v1/line-data.json",
        "evidence/stream-v1/pages.json","evidence/stream-v1/orientation-plan.md")}
    start=time.perf_counter()
    t=Typesetter(owner.device)
    torch.manual_seed(218198)
    net=Compass().to(device=owner.device,memory_format=torch.channels_last)
    params=sum(p.numel() for p in net.parameters())
    assert params<250000 and owner.world==1
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    report=[]
    initial=0
    previous_s=0.
    resume=RUN/"resume.pt"
    if resume.exists():
        state=torch.load(resume,weights_only=True,map_location="cpu")
        assert state["pins"]==pins
        opt.load_state_dict(state["opt"])
        net.load_state_dict(state["model"])
        initial,previous_s,report=state["step"],state["seconds"],state["report"]
        torch.cuda.set_rng_state(state["rng"])
    last=initial
    total=torch.zeros(5,device=t.device)
    for i in range(initial+1,N+1):
        opt.param_groups[0]["lr"]=.0025*min(i/280,.52+.48*math.cos(max(0,i-280)*math.pi/(N-280)))
        x,y,valid=sample(t)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=net(x).float()
            loss=(F.cross_entropy(pred,y,reduction="none")*valid).sum()/valid.sum().clamp_min(1)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        guess=pred.detach().argmax(-1)
        total+=torch.stack((loss.detach(),norm,valid.sum(),((guess==y)&valid).sum(),
                            ((guess%4==y%4)&valid).sum()))
        if i in (40,120) or i%500==0:
            loss_sum,g,count,hit,angles=total.tolist()
            if not math.isfinite(loss_sum+g):
                raise ValueError("Orientation gradient divergence")
            seconds=time.perf_counter()-start+previous_s
            point=dict(step=i,loss=loss_sum/(i-last),grad=g/(i-last),crops=int(count),
                       joint=hit/count,angle=angles/count,seconds=seconds)
            print(point,flush=True)
            report.append(point)
            if i%3000==0 and i<N:
                atomic_state(resume,dict(pins=pins,step=i,model=net.state_dict(),opt=opt.state_dict(),
                                        seconds=seconds,report=report,rng=torch.cuda.get_rng_state()))
            total.zero_()
            last=i
    out=RUN/"model.safetensors"
    save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(out))
    record=dict(bindings=pins,params=params,step=N,batch=B,drawn=N*B,patches=sum(p["crops"] for p in report),
                weights=sha(out),seconds=time.perf_counter()-start+previous_s,devices=owner.usage(),report=report)
    write(RUN/"fit.json",record)
    write(EVIDENCE/"orientation-fit.json",record)
    print("closed",sha(EVIDENCE/"orientation-fit.json"))


if __name__=="__main__":
    with job(fraction=.44) as run:
        train(run)
