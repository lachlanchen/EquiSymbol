"""Audit the paired shape intervention from saved token losses and terminal CPU weights."""
from pathlib import Path
import hashlib
import re

import numpy as np
from safetensors.torch import load_file
import torch

from research.stream_legend import read,write,sha,ASSETS
from research.stream_shape import SETS,DOC,PUB,FOLDER
from radial.stream_codec import LIMIT,V,StreamCodec
from radial.stream_language import StreamLM,LanguageConfig

STEPS,L,B=1536,1024,64
ARMS=('plain','shape','permuted')
SEEDS=(157,619)


def positions(seed):
    rng=np.random.default_rng(seed+36439)
    total=STEPS*B
    rows=rng.permutation(total)
    addresses=np.empty((total,2),np.int64)
    k=0
    contents=[]
    for c,g in enumerate(SETS):
        src=np.memmap(DOC/g/'fit.u16',dtype='<i2',mode='r')
        contents.append(src)
        n=(2,3,3)[c]*total//8
        starts=L*rng.permutation((len(src)-1)//L)[:n]
        assert len(starts)==n and len(set(starts))==n
        addresses[rows[k:k+n]]=np.column_stack((np.full(n,c),starts))
        k+=n
    assert k==total
    h=hashlib.sha256()
    for c,y in addresses.tolist():
        h.update(contents[c][y:y+L+1])
    return dict(blocks=hashlib.sha256(addresses.tobytes()).hexdigest(),symbols=h.hexdigest())


def interval(loss,positions,draws,masks):
    count=np.bincount(positions)
    sums=np.bincount(positions,weights=loss)
    mean=sums[draws].sum(1)/count[draws].sum(1)
    return dict(delta=float(loss.mean()),paired95=np.quantile(mean,[.025,.975]).tolist(),
                by_mask={k:[int(mask.sum()),float(loss[mask].mean())] for k,mask in masks.items() if mask.any()})


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    run=read(PUB/'result.json')
    assert run['updates']==STEPS and run['length']==L and run['batch']==B
    assert len(run['records'])==6 and all(sha(k)==v for k,v in run['pins'].items())
    atlas=np.load(FOLDER/'atlas.npz')
    table=StreamCodec.load(ASSETS/'bytes.json')
    is_han=np.zeros(V,bool)
    for t,x in enumerate(table.vocabulary):
        try:
            u=x.decode()
        except UnicodeDecodeError:
            continue
        is_han[t]=bool(re.fullmatch(r'[\u3400-\u9fff]',u))
    assert np.array_equal(is_han,atlas['han'])
    rare=atlas['order'].argsort()>=4096
    perm=atlas['control']
    assert np.array_equal(np.sort(perm),np.arange(V))
    for f in (rare,is_han,atlas['covered']):
        assert np.array_equal(f,f[perm])
    assert (atlas['shape'][~atlas['covered']]==0).all()
    orders={s:positions(s) for s in SEEDS}
    rec={(r['arm'],r['seed']):r for r in run['records']}
    assert set(rec)=={(a,s) for a in ARMS for s in SEEDS}
    models={}
    for k,item in rec.items():
        assert item['order']==orders[k[1]]
        assert item['steps']==STEPS and item['fold_equal'] and item['logits']==V*L
        state=FOLDER/('%d-%s'%(k[1],k[0]))/'model.safetensors'
        assert sha(state)==item['weights']
        model=StreamLM(LanguageConfig(**run['shape']))
        model.load_state_dict(load_file(str(state)))
        assert np.array_equal(model.dic.unpack.numpy().argsort(),atlas['order'])
        assert item['exported']==model.parameters_by_part()
        assert item['parameters']-item['exported']['total']==(0 if k[0]=='plain' else 128*(640+320))
        models[k]=model.eval()
    result={}
    tested,drift=0,0.
    for split in ('dev','test'):
        sources={}
        for i,g in enumerate(SETS):
            x=np.fromfile(DOC/g/(split+'.u16'),dtype='<u2').astype(np.int64)
            index=np.fromfile(DOC/g/(split+'.idx'),dtype=[('p','<u8'),('key','V16'),('n','<u4')])
            n=(len(x)-1)//L*L
            y=x[1:n+1]
            positions_doc=np.searchsorted(index['p'],np.arange(1,n+1),side='right')-1
            count=int(positions_doc[-1]+1)
            rng=np.random.default_rng(730101+i)
            draws=rng.integers(count,size=(10000,count),dtype=np.int32)
            scores={}
            for k,item in rec.items():
                path=FOLDER/('%d-%s'%(k[1],k[0]))/(g+'-'+split+'.npy')
                info=item[split]['sets'][g]
                assert sha(path)==info['sha'] and info['n']==n
                loss,hit,flags=np.load(path)
                assert np.array_equal(flags,is_han[y]) and int(hit.sum())==info['hit'] and int(flags.sum())==info['han']
                loss=loss.astype(np.float64)
                assert abs(loss.mean()-info['loss'])<1e-10
                for j,m in enumerate((flags>0,flags==0)):
                    if m.any():
                        assert abs(loss[m].mean()-info['per_stratum'][j])<1e-10
                scores[k]=loss
                # Rotate the sampled block among sources to cover beginning, middle and end.
                start=[0,n//L//2*L,n-L][i]
                logits=models[k](torch.from_numpy(x[start:start+L])[None])[0].double()
                ll=torch.logsumexp(logits,-1)-logits[torch.arange(L),y[start:start+L]]
                error=float(np.max(abs(ll.numpy()-loss[start:start+L])))
                assert error<.001
                drift=max(drift,error)
                tested+=L
                del logits,ll
            compares={}
            by_mask={'rare':rare[y],'common':~rare[y],'han':is_han[y],'other':~is_han[y]}
            for a,b in (('shape','plain'),('shape','permuted'),('permuted','plain')):
                delta=0
                info={}
                for s in SEEDS:
                    d=scores[a,s]-scores[b,s]
                    delta=delta+d/2
                    info[str(s)]=interval(d,positions_doc,draws,by_mask)
                info['mean']=interval(delta,positions_doc,draws,by_mask)
                compares[a+'-'+b]=info
            sources[g]=dict(comparisons=compares,documents=count,targets=n)
        agg={a:[sum(rec[a,s][split]['sets'][g]['loss'] for g in SETS)/len(SETS) for s in SEEDS] for a in ARMS}
        assert all(agg[a][i]==rec[a,s][split]['loss'] for a in ARMS for i,s in enumerate(SEEDS))
        result[split]=dict(sources=sources,means=agg)
    d=result['dev']['means']
    ok=all(x<y and x<z for x,y,z in zip(d['shape'],d['plain'],d['permuted']))
    gain=sum(np.array(d['plain'])-d['shape'])/2
    selected='shape' if ok and gain>=.003 else 'plain'
    choice=read(PUB/'decision.json')
    assert choice['dev']==d and choice['select']==selected and run['decision']==sha(PUB/'decision.json')
    assert choice['weights']==[r['weights'] for r in run['records']]
    full=dict(source=sha(PUB/'result.json'),checker=sha(__file__),selected=selected,
               replayed_positions=tested,max_loss_error=drift,orders=orders,results=result)
    write(PUB/'check.json',full)
    print(selected,tested,drift,sha(PUB/'check.json'))


if __name__=='__main__':
    verify()
