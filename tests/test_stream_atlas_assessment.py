from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from radial.stream_atlas import StrokeEncoder,Reader
from research.emit_stream_atlas import run,Store,ALL,cloud,mhd
from research.grade_stream_atlas import (correspondence,Readback,verify_page,original,
                                          summarize,metrics,edit,count_page)
from research.stream_hand_layout import layout,MODES
from research.train_stream_hand_page import Splitter


def files(side):
    return [f'all_runs/run01/{side}/image{i:02}.png' for i in range(20)]


def test_mhd_and_mapping():
    a=np.full((12,21),255,dtype='u1')
    a[2:4,3:5]=0
    b=np.roll(a,(1,7),axis=(0,1))
    assert mhd(cloud(a),cloud(b))==0.
    assert mhd(cloud(a),np.array([[0.,0.]]))==pytest.approx(.5**.5)
    source={k:files(k) for k in ('training','test')}
    rows=[f'test/image{i:02}.png training/image{19-i:02}.png' for i in range(20)]
    data='\r\n'.join(rows[::-1]).encode()
    assert correspondence('run01',source,data)==list(range(20))[::-1]
    with pytest.raises(ValueError):
        correspondence('run01',source,data.replace(b'00.png',b'01.png'))


def test_two_failures_count_once():
    truth=[1,0,2,3]
    example={'keys':dict(matches=[0,1,-1],exact=False),
             'query':dict(matches=[0,-1,2,3,1],exact=False),
             'decision':dict(used=[1,2,2,0,0]),'empty':False}
    h=count_page(example,truth)
    assert h['hits']==2 and h['query_ink']==4 and h['key_ink']==2
    assert h['edits']==edit([1,-1,-1,0,0],truth)==4
    assert edit([],truth)==len(truth)


def test_unlabelled_trial_roundtrip():
    torch.manual_seed(110)
    model=Reader(StrokeEncoder('small').eval(),1,.5)
    page=[]
    for i in range(20):
        x=np.full((105,105),255,dtype='u1')
        x[10:81,13:18]=0
        x[3*i+10:3*i+15,17:81]=0
        page.append(x)
    case={'training':list(zip(files('training'),page)),
          'test':list(zip(files('test'),page[::-1]))}
    models={k:model for k in ALL}
    geometry={'threshold':Splitter(.15),'deployed':Splitter(.05)}
    buffer=BytesIO()
    with ZipFile(buffer,'w') as z:
        store=Store(z)
        h=run('run01',case,store,np.random.default_rng(28),models,geometry,ALL[0])
    item=json.loads(json.dumps(h))
    rng=np.random.default_rng(28)
    with ZipFile(buffer) as z:
        archive=Readback(z)
        original(item,case,archive,ALL[0],.5)
        for mode in MODES:
            ks=layout(rng,page,mode)
            query=layout(rng,page[::-1],mode)
            for entry in item['pages'][mode].values():
                verify_page(entry,ks,query,archive)
        assert archive.taken==store.seen
    r=metrics(item,list(range(20))[::-1],ALL[0],.5)
    assert r['hits'][ALL[0]]==20
    assert r['pages']['compact']['threshold']['hits']<20
    assert r['pages']['compact']['deployed']['hits']==20
    assert r['pages']['spaced']['deployed']['shifted_hits']==0
    joined=summarize([r]*20,ALL[0])
    assert joined['gain_vs_mhd']['ci95']==[0,0]
    assert not joined['recommend']['reference']
    item['models'][ALL[0]]['scores'][0][0]=20
    with ZipFile(buffer) as z,pytest.raises(ValueError):
        original(item,case,Readback(z),ALL[0],.5)
