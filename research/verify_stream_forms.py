"""Read source scans, independent sparse matching, field-local ordering and confidence intervals."""
from collections import Counter,defaultdict
from hashlib import sha256
from io import BytesIO
import gzip
import itertools
import math
import os
import time
import unicodedata
from zipfile import ZipFile

import numpy as np
import orjson
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from radial.stream_codec import StreamCodec
from research.stream_forms import ZIP,SHA,PUBLIC,STASH
from research.stream_legend import ASSETS,EVIDENCE,read,write,sha


REPORT=EVIDENCE/'optics/forms-audit.json'
BINDINGS={'camera':'8fb0cebb4ae175a7a1ca68def6ffb888b86dcd966d11dc81d1ab5199cee85b9e',
          'forms':'e6de5713cb4815afc9343b1ae56882951310fc3d31956fc77396d03f8471cff3'}


def terms(value):
    return [''.join(group) for printable,group in itertools.groupby(
            unicodedata.normalize('NFKC',value).casefold(),key=str.isalnum) if printable]


def convert(box,shape,quarter,angle):
    x,y,r,b=box
    h,w=shape
    for _ in range(quarter):
        x,y,r,b=h-b,x,h-y,r
        h,w=w,h
    if not angle:
        return x,y,r,b
    theta=math.radians(angle)
    c,s=math.cos(theta),math.sin(theta)
    middle=w/2,h/2
    a=[(u-middle[0],v-middle[1]) for u in (x,r) for v in (y,b)]
    u=[c*i-s*j+middle[0] for i,j in a]
    v=[s*i+c*j+middle[1] for i,j in a]
    return min(u),min(v),max(u),max(v)


def count(source,frame,wrong):
    shape=frame['shape']
    targets=[]
    by_field=defaultdict(list)
    for k,field in enumerate(source):
        for w in field['words']:
            box=convert(w['box'],shape,frame['orientation']['turns'],frame['deskew'])
            for word in terms(w['text']):
                by_field[k].append(len(targets))
                targets.append((word,box))
    observed=[(word,row['box']) for row in frame['rows'] for word in terms(row['text'])]
    edges=np.zeros((len(targets),len(observed)),dtype='?')
    for i,(w,(x,y,u,v)) in enumerate(targets):
        for j,(g,(x2,y2,u2,v2)) in enumerate(observed):
            if w==g and min(u,u2)>max(x,x2) and min(v,v2)>max(y,y2):
                edges[i,j]=True
    m=maximum_bipartite_matching(csr_matrix(edges),perm_type='column')
    mutual=edges&(edges.sum(1)==1)[:,None]&(edges.sum(0)==1)[None,:]
    lookup={int(i):int(j) for i,j in zip(*mutual.nonzero())}
    pairs=correct=0
    fields=Counter()
    for ids in by_field.values():
        indexes=[lookup[i] for i in ids if i in lookup]
        for a,b in itertools.combinations(indexes,2):
            correct+=int(a<b)
            pairs+=1
        # Stronger check. Every normalized token of the annotated field has
        # exactly one compatible edge in each direction and they are ordered.
        complete=len(indexes)==len(ids) and sorted(indexes)==indexes
        fields.update(fields=1,unique_ordered=int(complete),tokens=len(ids),
                      multi=int(len(ids)>1),multi_ordered=int(len(ids)>1 and complete))
    ref=Counter(w for w,_ in targets)
    def measure(text):
        counts=Counter(terms(text))
        matches=sum(min(counts[t],v) for t,v in ref.items())
        return matches,sum(counts.values()),2*matches/max(1,sum(counts.values())+len(targets))
    hit,pred,f=measure(frame['text'])
    matched=int((m>=0).sum())
    return dict(expected=len(targets),emitted=pred,hits=hit,spatial=matched,
                order_pairs=pairs,order_ok=correct,f1=f,wrong=measure(wrong)[2],
                spatial_recall=matched/max(1,len(targets))),fields


def check_interval(values,entry):
    a=np.array(values)
    b=np.random.Generator(np.random.PCG64(20261212)).choice(a,(10000,len(a))).mean(1)
    np.testing.assert_allclose(np.r_[a.mean(),np.percentile(b,[2.5,97.5])],
                               np.r_[entry['mean'],entry['interval']],rtol=0,atol=1e-13)


def run():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    start=time.monotonic()
    assert sha(ZIP)==SHA
    codec=StreamCodec.load(ASSETS/'bytes.json')
    tables={}
    summary={}
    with ZipFile(ZIP) as z:
        prefix='dataset/testing_data/'
        files=sorted(n for n in z.namelist() if n.startswith(prefix+'images/') and n.endswith('.png'))
        assert len(files)==50
        for role,digest in BINDINGS.items():
            name='steady' if role=='forms' else 'camera'
            arm='testing-'+name
            side=REPORT.with_name(role+'.json')
            assert sha(side)==digest
            doc=PUBLIC/(arm+'.json')
            assert read(side)['results']==sha(doc)
            card=read(doc)
            raw=STASH/(arm+'.jsonl.gz')
            scores=doc.with_suffix('.jsonl.gz')
            assert sha(raw)==card['raw'] and sha(scores)==card['ledger']
            with gzip.open(raw) as f,gzip.open(scores) as g:
                frames=list(map(orjson.loads,f))
                published=list(map(orjson.loads,g))
            counts=Counter()
            measure=[]
            for path,frame,other,gold in zip(files,frames,frames[1:]+frames[:1],published,strict=True):
                pic=z.read(path)
                assert sha256(pic).hexdigest()==frame['png']==gold['png']
                assert gold['donor']==other['png']!=frame['png']
                with Image.open(BytesIO(pic)) as image:
                    assert [image.height,image.width]==frame['shape']
                source=orjson.loads(z.read(path.replace('/images/','/annotations/')[:-4]+'.json'))['form']
                assert codec.decode(frame['ids'])==frame['text']
                assert list(map(ord,frame['text']))==frame['codepoints']
                row,fields=count(source,frame,other['text'])
                for k,v in row.items():
                    assert abs(v-gold[k])<=1e-14,(name,files.index(path),k,v,gold[k])
                measure.append(row)
                counts.update(fields)
            totals=card['metrics']['total']
            for k in ('hits','expected','emitted','order_ok','order_pairs','spatial'):
                assert totals[k]==sum(x[k] for x in measure)
            check_interval([v['f1'] for v in measure],card['metrics']['f1'])
            check_interval([v['f1']-v['wrong'] for v in measure],card['metrics']['f1_over_wrong'])
            summary[name]=dict(raw=card['raw'],scores=card['ledger'],conditions=counts)
            tables[name]=measure
    for k in ('f1','spatial_recall'):
        check_interval([a[k]-b[k] for a,b in zip(tables['steady'],tables['camera'])],
                        card['comparison'][k])
    write(REPORT,dict(inputs=BINDINGS,archive=SHA,scans=50,records=100,intervals=6,
                      additional=summary,code=sha(__file__),seconds=time.monotonic()-start,
                      run=os.getenv('INVOCATION_ID')))
    print(summary,sha(REPORT),flush=True)


if __name__=='__main__':
    run()
