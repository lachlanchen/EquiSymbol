"""Train fold-isolated positional selectors and export one full-data version."""
from collections import Counter,defaultdict
import hashlib
import os
import resource
import time

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from radial.stream_codec import StreamCodec
from radial.stream_focus import N_FEATURES,STEP,Locator,describe
from radial.stream_structure import Structure,geometry
from research.stream_focus_data import corpus,REPORT,read,sha,write,ASSETS
from research.stream_layout_panel import BASE,FILES,PLAN,SOURCE
from research.train_stream_focus import verified,Point,tensors


PIN='d2058ab3c273d5ae536d4c42c1adfc1272ba9afb39ecd4609c5aeb49accd337b'
FIT=BASE/'training.json'
WEIGHTS=ASSETS/'structure.safetensors'
SEED=24621
EPOCHS=10


def inputs():
    assert sha(SOURCE)==PIN and all(sha(f)==h for f,h in read(SOURCE)['inputs'].items())
    return {**verified(),**{str(p):sha(p) for p in (
        SOURCE,PLAN,'radial/stream_structure.py','research/train_stream_structure.py',
        'tests/test_stream_structure.py')}}


def components(docs):
    """Stable union by source ID. A shared question suffices even across titles."""
    parents={r['id']:r['id'] for r in docs}
    assert len(parents)==len(docs)
    def root(x):
        while x!=parents[x]:
            parents[x]=parents[parents[x]]
            x=parents[x]
        return x
    used={}
    for row in docs:
        for k in ('group','qhash','page'):
            a=root(row['id'])
            b=root(used.setdefault((k,row[k]),a))
            parents[max(a,b)]=min(a,b)
    identity=[root(row['id']) for row in docs]
    assignment=[int(hashlib.sha256(bytes.fromhex(i)).hexdigest(),16)%4 for i in identity]
    assert set(assignment)<=set(range(4))
    return identity,assignment


def prepare(codec):
    rows=list(corpus('fit'))
    group,fold=components(rows)
    digest=hashlib.sha256()
    pages={}
    points=[]
    summary=defaultdict(dict)
    for i,r in enumerate(rows):
        surface=pages.get(r['page'])
        if surface is None:
            surface=codec.project(r['text'])
            if r['lang']=='en':
                pages[r['page']]=surface
        assert surface.text==r['text'] and len(surface.ids)==r['n']
        old=describe(surface,r['question'])
        x=geometry(surface,old,r['question'])
        y=(r['start']+r['stop']-1)//2
        assert r['answer']==r['text'][r['start']:r['stop']]
        index=next(j for j,(a,b) in enumerate(surface.spans) if a<=y<b)//STEP
        points.append(Point(torch.from_numpy(x),index,r['lang']))
        digest.update(bytes.fromhex(r['id']+group[i])+bytes([fold[i]]))
        digest.update(x.tobytes()+index.to_bytes(4,'little'))
        if (i+1)%1000==0:
            print('features',i+1,flush=True)
    for lang in ('en','zh'):
        for k in range(4):
            keys=[group[i] for i,r in enumerate(rows) if r['lang']==lang and fold[i]==k]
            summary[lang][str(k)]=dict(rows=len(keys),components=len(set(keys)))
    return points,fold,summary,digest.hexdigest()


def train(cls,points,target):
    torch.manual_seed(SEED)
    net=cls()
    width=len(net.mean)
    assert sum(t.numel() for t in net.parameters())<20000
    with torch.no_grad():
        sigma,mu=torch.std_mean(torch.cat([s.x[:,:width] for s in points]),dim=0,correction=0)
        net.mean.copy_(mu)
        net.scale.copy_(sigma.clamp_min(.0001))
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    g=torch.Generator().manual_seed(SEED)
    losses=[]
    for epoch in range(EPOCHS):
        total=0.
        for ids in torch.randperm(len(points),generator=g).split(32):
            x,y,mask=tensors([points[i] for i in ids.tolist()])
            optim.zero_grad(set_to_none=True)
            pred=net(x[...,:width]).masked_fill(~mask,-torch.inf)
            loss=F.cross_entropy(pred,y)
            total+=len(y)*float(loss.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            optim.step()
        losses.append(total/len(points))
    tmp=target.with_suffix('.partial')
    net.eval()
    save_file(net.state_dict(),str(tmp))
    compare=cls.load(tmp,sha(tmp))
    with torch.no_grad():
        for p in points[:3]:
            assert torch.equal(net(p.x[:,:width]),compare(p.x[:,:width]))
    if target.exists() and sha(target)!=sha(tmp):
        raise FileExistsError(target)
    tmp.replace(target)
    return dict(sha256=sha(target),bytes=target.stat().st_size,parameters=sum(p.numel() for p in net.parameters()),
                n=len(points),features=width,losses=losses)


def main():
    if FIT.exists():
        raise FileExistsError(FIT)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    deps=inputs()
    points,fold,groups,h=prepare(StreamCodec.load(ASSETS/'bytes.json'))
    boundary=time.monotonic()
    out={}
    for k in range(4):
        subset=[p for i,p in enumerate(points) if fold[i]!=k]
        for label,cls in (('original',Locator),('structure',Structure)):
            path=FILES/f'{label}-{k}.safetensors'
            out[path.name]=train(cls,subset,path)
            print(path.name,round(out[path.name]['losses'][-1],6),round(time.monotonic()-start,2),flush=True)
    out[WEIGHTS.name]=train(Structure,points,WEIGHTS)
    assert deps==inputs()
    # Check the original input ledger again after the optimizer has stopped.
    assert sha(FILES.parent/'fit.jsonl.gz')==read(REPORT)['packed']['fit']
    write(FIT,dict(inputs=deps,seed=SEED,epochs=EPOCHS,folds=groups,features=h,exports=out,
           run=os.getenv('INVOCATION_ID'),feature_seconds=boundary-start,train_seconds=time.monotonic()-boundary,
           peak_kib=resource.getrusage(0).ru_maxrss))
    print(sha(FIT),groups,out[WEIGHTS.name]['parameters'],flush=True)


if __name__=='__main__':
    main()
