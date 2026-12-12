from dataclasses import asdict
from http.client import HTTPConnection
import json
import threading

import pytest
import torch

from radial.ink_model import EquiSymbol
from radial.stream_codec import V
from radial.stream_input import Input
from radial.stream_language import StreamLM,LanguageConfig
from radial.stream_studio import LoopbackServer,Studio,bounded_prefix,unpack_value


@pytest.fixture(scope='module')
def app():
    torch.set_num_threads(1)
    torch.manual_seed(10)
    cfg=LanguageConfig(depth=1,width=32,hidden=48,heads=4,kv=2,tail=8192,tail_rank=16,context=80)
    model=EquiSymbol(Input.load(),StreamLM(cfg,torch.randperm(V))).eval()
    return Studio(model,dict(bindings={'weights':'sha'},language=dict(file='weights',config=asdict(cfg)),
                       camera='print',weights_step=121,mode='continuation',level='test',parameters=0))


@pytest.fixture(scope='module')
def http(app):
    with LoopbackServer(0,app) as service:
        worker=threading.Thread(target=service.serve_forever,daemon=True)
        worker.start()
        try:
            def request(path,body=None,**headers):
                with_body=body is not None
                if with_body:
                    headers.setdefault('Content-Type','application/json')
                con=HTTPConnection('127.0.0.1',service.server_port,timeout=8)
                try:
                    con.request('POST' if with_body else 'GET',path,
                                json.dumps(body) if with_body else None,headers)
                    r=con.getresponse()
                    return r.status,r.headers,r.read()
                finally:
                    con.close()
            yield request
        finally:
            service.shutdown()
            worker.join(timeout=5)


def test_local_only(http):
    for page in ('/','/studio.js','/studio.css','/mark.svg','/prefix/2'):
        code,headers,body=http(page)
        assert code==200 and body
        assert "frame-ancestors 'none'" in headers['Content-Security-Policy']
    assert http('/../models/')[0]==404
    assert http('/api/model',Host='unrelated.example')[0]==403
    assert http('/api/read',{'text':'你好'},Origin='https://example.org')[0]==403
    assert http('/api/model',**{'Sec-Fetch-Site':'cross-site'})[0]==403
    assert http('/api/read',{'text':'你好'},**{'Content-Type':'text/plain'})[0]==415
    assert http('/api/model')[0]==200


def test_validate_and_lock(http,app):
    for bad in ({'text':'a','stream':{}},{'stream':{'role':'source'}},
                {'image':'?'},{'image':4},[],{'text':'a'*131073}):
        with pytest.raises(ValueError):
            unpack_value(bad)
    assert http('/api/read',{'stream':{'ids':[V-1]}})[0]==400
    assert http('/api/read',{'stream':{'alphabet':'unknown','ids':[100]}})[0]==400
    with app.busy:
        assert http('/api/read',{'text':'q'})[0]==409
    for key,value in (('limit',0),('limit',True),('temperature',5000),('mode','dialogue')):
        record=http('/api/run',dict(input={'text':'x'},**{key:value}))[2]
        assert json.loads(record)['event']=='error'


def test_whole_unicode_window(http,app):
    model=app.model
    s=model.inspect('hand in hand, 中文😊\n'*31)
    result=bounded_prefix(model,s,7)
    assert s.text.endswith(result.text) and 60<=len(result.ids)<=73
    reply=http('/api/run',{'input':{'text':s.text},'limit':7})[2]
    end=json.loads(reply.splitlines()[-1])
    assert end['event']=='reply'
    assert end['received']==len(s.ids) and end['seen']==len(result.ids)


def test_full_path(http):
    word={'text':'木 · write'}
    x=json.loads(http('/api/read',word)[2])['stream']
    codes=json.loads(http('/api/symbols',word)[2])
    baseline=None
    for v in [word,{'stream':codes},{'stream':{'ids':x['ids']}},{'stream':{'codepoints':x['codepoints']}}]:
        payload=http('/api/run',dict(input=v,limit=12))
        assert payload[0]==200 and 'ndjson' in payload[1]['Content-Type']
        events=list(map(json.loads,payload[2].splitlines()))
        y=events[-1]
        assert y['event']=='reply' and y['received']==len(x['ids']) and not y['reference']
        assert y['emission']['text']==y['stream']['text'] and y['emission']['valid_utf8']
        assert y['emission']['ids']==[step['token'] for step in y['emission']['trace']]
        assert (events[-2]['text'] if len(events)>1 else '')==y['emission']['text']
        if baseline is None:
            baseline=y['emission']
        else:
            assert y['emission']==baseline
