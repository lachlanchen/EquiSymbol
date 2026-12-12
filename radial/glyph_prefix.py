"""CTC prefix search for the printable readout with optional compact letter scores."""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from radial.glyph_line import collapse
from radial.glyph_pixels import stripe
from radial.glyph_stencil import REJECT,choose,frozen_features
from radial.glyph_small import SmallCamera,SmallReader
from radial.glyph_series import SeriesReader
from radial.stream_vision import line_record

# CTC columns are offset by one from the 95 printable ASCII cells.
CODES=tuple((j-65+1 if 65<=j<=90 else j-97+1 if 97<=j<=122 else 0) for j in range(31,127))
ONE=tuple(bytes([i]) for i in range(96))


def load_prior(path,expected):
    buf=Path(path).read_bytes()
    if hashlib.sha256(buf).hexdigest()!=expected or len(buf)!=27**4:
        raise ValueError('Unexpected letter table')
    return np.frombuffer(buf,np.int8).reshape(27**3,27)


def search(raw,prior=None,width=8,symbols=6,cut=9.):
    """Sum retained paths for each CTC prefix, and keep its best alignment for display.

    A path is either blank-ended or ink-ended. Entries contain the two
    sums, the two maxima, their immutable traces, and the spelling history.
    A shared rescaling avoids underflow on long lines.
    """
    if raw.ndim!=2 or not 1<=raw.shape[1]<=REJECT or not width or not len(raw):
        raise ValueError('Missing printable frame evidence')
    # Choose a small set of allowed transitions once per frame.
    order=np.argsort(-raw[:,1:],kind='stable',axis=1)[:,:symbols]+1
    top=raw.max(1)
    scores=np.exp(raw.astype('f8')-top[:,None]).tolist()
    orders=order.tolist()
    logs=raw.tolist()
    layer={b'':[1.,0.,1.,0.,None,None,0]}
    offset=0.
    cutoff=math.exp(-cut)
    for t,(p,indices) in enumerate(zip(scores,orders)):
        options=[c for c in indices if p[c]>=cutoff]
        step={}
        for key,state in layer.items():
            z,a,best_z,best_a,trace_z,trace_a,q=state
            same=key[-1] if key else -1
            prob=z+a
            best,trace=(best_z,trace_z) if best_z>=best_a else (best_a,trace_a)
            current=step.get(key)
            if current is None:
                current=[0.,0.,0.,0.,None,None,q]
                step[key]=current
            current[0]=prob*p[0]
            current[2]=best*p[0]
            current[4]=trace
            for c in options:
                value=p[c]
                # Nonblank repetition does not append a symbol.
                if c==same:
                    if a:
                        current[1]+=a*value
                        if best_a*value>current[3]:
                            current[3]=best_a*value
                            _,begin,_,score,link=trace_a
                            current[5]=(c,begin,t+1,max(logs[t][c],score),link)
                    if not z:
                        continue
                    incoming,maximum,history=z,best_z,trace_z
                else:
                    incoming,maximum,history=prob,best,trace
                if not incoming:
                    continue
                k=CODES[c]
                if prior is not None and (q or k):
                    value*=math.exp(float(prior[q,k])*(.30/31.))
                newkey=key+ONE[c]
                dest=step.get(newkey)
                if dest is None:
                    dest=[0.,0.,0.,0.,None,None,((q*27+k)%19683) if k else 0]
                    step[newkey]=dest
                dest[1]+=incoming*value
                if maximum*value>dest[3]:
                    dest[3]=maximum*value
                    dest[5]=(c,t,t+1,logs[t][c],history)
        candidates=sorted(step.items(),key=lambda item: (-(item[1][0]+item[1][1]),item[0]))[:width]
        scale=candidates[0][1][0]+candidates[0][1][1]
        if not scale>0:
            raise ValueError('No finite path through the line')
        peak=max(max(v[2],v[3]) for _,v in candidates)
        offset+=math.log(scale)+float(top[t])
        layer={}
        for key,v in candidates:
            if not (v[0]+v[1]):
                continue
            v[0]/=scale
            v[1]/=scale
            v[2]/=peak
            v[3]/=peak
            layer[key]=v
    def finish(item):
        _,v=item
        score=math.log(v[0]+v[1])
        if prior is not None and v[6]:
            score+=float(prior[v[6],0])*(.30/31.)
        return score
    result=min(layer.items(),key=lambda item:(-finish(item),item[0]))
    codes,v=result
    cursor=v[4] if v[2]>=v[3] else v[5]
    out=[]
    while cursor:
        c,start,end,lp,cursor=cursor
        out.append([c-1,start,end,float(lp)])
    out.reverse()
    if len(out)!=len(codes):
        raise ArithmeticError('Incomplete alignment')
    return out,offset+finish(result)


def decisions(net,patches):
    """Expose the incumbent scores before reducing the frame paths."""
    steps=[(p.shape[1]+3)//4 for p in patches]
    x=np.zeros((len(steps),1,32,max(steps)*4),dtype=np.float32)
    for i,p in enumerate(patches):
        x[i,0,:,:p.shape[1]]=p
    fields=frozen_features(net.line,torch.from_numpy(x).to(next(net.line.parameters()).device))
    logits=net.line.project(fields[:,:,:192])
    gate,groups,q=logits.split((1,net.line.cfg.groups,net.line.cfg.rank),-1)
    ids,lp,_=net.line.winners((gate.squeeze(-1),groups,q))
    lengths=torch.tensor(steps)
    candidate,script=net.stencil(fields,lengths)
    y,value,used=choose(candidate,script,(ids,lp),lengths)
    table=candidate.float().cpu().numpy()
    for sym,prob,n,act,p in zip(y.tolist(),value.tolist(),steps,used.tolist(),table,strict=True):
        yield collapse(sym[:n],prob[:n]),(p[:n,:REJECT] if act else None)


def records(net,regions,mode,prior=None):
    if mode=='spelling' and prior is None:
        raise ValueError('Missing letter table')
    patches=[stripe(r) for r in regions]
    order=sorted(range(len(patches)),key=lambda i:patches[i].shape[1])
    out=[None]*len(regions)
    while order:
        n=min(24,max(1,8192//patches[order[min(23,len(order)-1)]].shape[1]))
        group,order=order[:n],order[n:]
        observed=decisions(net,[patches[i] for i in group])
        for i,(greedy,table) in zip(group,observed,strict=True):
            current=greedy
            if table is not None and mode!='greedy':
                current,_=search(table,prior if mode=='spelling' else None)
            text=''.join(net.alphabet[c] for c,*_ in current)
            out[i]=dict(text=text,events=current,width=patches[i].shape[1])
    return tuple(line_record(r,a) for r,a in zip(regions,out,strict=True) if a['text'])


class PreferPrefix:
    def observed_rows(self,field,regions,height):
        return records(self,regions,self.mode,self.prior)


class BeamReader(PreferPrefix,SmallReader):
    pass


class JointReader(PreferPrefix,SeriesReader):
    pass


class BeamCamera(SmallCamera):
    reader_class=BeamReader

    @classmethod
    def load(cls,*a,mode,prior=None,prior_sha=None,**kw):
        if mode not in ('spelling','beam','greedy'):
            raise ValueError('Invalid prefix control')
        net=super().load(*a,**kw)
        net.reader.mode=mode
        net.reader.prior=load_prior(prior,prior_sha) if mode=='spelling' else None
        return net


class JointCamera(BeamCamera):
    reader_class=JointReader
