"""Replay saved browser downloads using a fresh, non-HTTP model process."""
import base64
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from radial.stream_engine import load, bounded_prefix
from research.stream_heritage import TARGET,original,roster


PRIVATE=Path('.local/stream-v1/studio')
ROOT=PRIVATE/'pixels'
EVIDENCE=Path('evidence/stream-v1/pixels')
CARD=EVIDENCE.parent/'preview'/'camera.json'
LONG="a 木🥁\n"*201+" 考古學"
MIXED="Mountain 山 😁\nBed, 月\t🌊𠀋🍁"


def digest(b):
    return sha256(b).hexdigest()


def png(data):
    return np.array(Image.open(io.BytesIO(data)).convert('L'))


def native_inputs(agent):
    yield 'cjk-source', (CARD.parent/'prefix-4.png').read_bytes()
    yield 'cjk-raw', (CARD.parent/'prefix-4.png').read_bytes()
    yield 'cjk-swap', (ROOT/'after.png').read_bytes()
    yield 'cjk-typed','楷字的演变经历了'
    yield 'cjk-loop',(ROOT/'reply.png').read_bytes()
    yield 'multi',(ROOT/'unicode.png').read_bytes()
    yield 'blank-stop',(ROOT/'unicode.png').read_bytes()
    yield 'multi-second',(ROOT/'second.png').read_bytes()
    yield 'long',LONG
    # First available image per original collection, with no label filter.
    visited=set()
    with (TARGET/'dev.bits').open('rb') as fp:
        for r in roster("dev"):
            tag=r['source']
            if tag in visited:
                continue
            visited.add(tag)
            encoded=(ROOT/(tag+'.png')).read_bytes()
            assert np.array_equal(np.array(original(fp,r)),png(encoded))
            yield tag,encoded
    assert visited=={'hanziyuan','evobc','obimd'}
    yield 'shelf-first',agent.shelf.picture(agent.shelf.lookup('山').pictures[0])


@torch.inference_mode()
def verify():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    bundle,card=load(CARD)
    assert card['weights_step']==8192 and card['mode']=='continuation'
    weights=card['bindings'][card['language']['file']]
    notes={}
    by_name={}
    status={}
    for name,value in native_inputs(bundle):
        raw=(ROOT/(name+'.json')).read_bytes()
        d=json.loads(raw)
        out=d['output']
        assert out['model']==weights
        assert not d['history'] and not d['question'] and not out['reference']
        seen=bundle.inspect(value)
        actual=seen.payload()
        for key in ('text','codepoints','ids','spans','source','alphabet'):
            assert json.loads(json.dumps(actual[key]))==d['input'][key]
        prefix=bounded_prefix(bundle,seen,32)
        assert out['seen']==len(prefix.ids) and out['received']==len(seen.ids)
        assert out['wire']==(name!='cjk-raw')
        answer=bundle.continue_text(prefix,limit=32,wire=out['wire'])
        assert out['prefix']==list(answer.prefix) and out['available']==list(answer.available)
        assert json.loads(json.dumps(asdict(answer.reply)))==out['emission']
        assert answer.sheet.png==base64.b64decode(out['sheet']['png'],validate=True)
        assert answer.sheet.payload()['sha256']==out['sheet']['sha256']
        assert list(answer.output.ids)==out['stream']['ids']
        assert bundle.inspect({'sheet':answer.sheet.png}).ids==answer.output.ids
        if isinstance(value,bytes):
            promoted=bundle.continue_text(bounded_prefix(bundle,bundle.inspect(seen.text),32),
                                           limit=32,wire=out['wire'])
            assert promoted.reply==answer.reply
        by_name[name]=d
        row=dict(source=seen.source,input=digest(value if isinstance(value,bytes) else value.encode()),
                 ids=digest(np.asarray(seen.ids,dtype='<u2').tobytes()),seen=out['seen'],
                 received=out['received'],stop=answer.reply.stop,tokens=len(answer.reply.ids),
                 output=out['sheet']['sha256'],wire=out['wire'],download=digest(raw),
                 seconds=out['seconds'])
        notes[name]=row
        if name in ('obimd','evobc','hanziyuan'):
            gold=next(r for r in roster("dev") if r['source']==name)
            y=actual['sign']
            assert y['prediction']==d['input']['sign']['prediction']
            assert y['candidates']==tuple(d['input']['sign']['candidates'])
            status[name]=dict(gold=gold['c'],original=gold['sha'],first=seen.text,
                              candidates=y['candidates'],stage=y['category'],correct=seen.text==gold['c'])
        print(name,out['seen'],answer.reply.stop)
    bundle.shelf.close()
    def view(name):
        return by_name[name]['input']
    def result(name):
        return by_name[name]['output']
    assert view('multi')['text']==MIXED
    assert view('multi-second')['text']==LONG[512:]
    assert view('cjk-source')['text']=='汉字的演变经历了'
    assert view('cjk-swap')['text']==view('cjk-typed')['text']=='楷字的演变经历了'
    assert result('cjk-swap')['emission']==result('cjk-typed')['emission']
    assert result('cjk-swap')['emission']!=result('cjk-source')['emission']
    loop=result('cjk-typed')
    assert notes['cjk-loop']['input']==loop['sheet']['sha256']
    assert view('cjk-loop')['ids']==loop['stream']['ids']
    assert view('shelf-first')['text']=='山'
    before=(ROOT/'before.png').read_bytes()
    after=(ROOT/'after.png').read_bytes()
    assert bundle.visualize(view('cjk-source')['text']).png==before
    assert np.array_equal(png(bundle.visualize(view('cjk-swap')['text']).png),png(after))
    diff=png(before)!=png(after)
    assert diff.shape==(32,256) and not diff[:,32:].any() and diff.any()
    EVIDENCE.mkdir(exist_ok=True)
    for name in ('before.png','after.png','reply.png'):
        (EVIDENCE/name).write_bytes((ROOT/name).read_bytes())
    for name in ('grid-kai','cjk-grid-reply'):
        (EVIDENCE/(name+'.png')).write_bytes((PRIVATE/(name+'.png')).read_bytes())
    out=dict(weights=weights,card=digest(CARD.read_bytes()),captured_ui=['0bfb609','d358d58'],
        changed_first=int(diff.sum()),changed_elsewhere=int(diff[:,32:].sum()),historical=status,
        cases=notes,images={x.name:digest(x.read_bytes()) for x in sorted(EVIDENCE.glob('*.png'))})
    (EVIDENCE/'check.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    verify()
