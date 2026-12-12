"""Independent exact-address and provenance check against the original fit partitions."""
from collections import Counter
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
import orjson
from PIL import Image

from radial.stream_codec import StreamCodec
from research.stream_shelf import SHELF,PRINT,PUBLIC,LIB,INVENTORY,scan,reader,ASSETS,read,write,sha


def canon(x):
    return unicodedata.normalize('NFKC',' '.join(x.split())).casefold()


def account():
    start=time.monotonic()
    path=PUBLIC/'check.json'
    if path.exists():
        raise FileExistsError(path)
    fit=PUBLIC/'fit.json'
    receipt=read(fit)
    assert all(sha(f)==h for f,h in receipt['inputs'].items())
    raw=LIB/'fit.jsonl.gz'
    assert sha(raw)==receipt['original']
    source={}
    with gzip.open(raw) as f:
        for line in f:
            item=orjson.loads(line)
            code=bytes.fromhex(item['id'])
            assert code not in source
            source[code]=line
    assert len(source)==receipt['counts']['total']
    inv=read(INVENTORY)['files']
    assert sha(PRINT/'fit.jsonl')==inv['fit.jsonl']
    assert sha(PRINT/'fit.bits')==inv['fit.bits']==receipt['tiles']
    stages=('oracle','bronze','spring_autumn','warring_states','seal','clerical','liushutong')
    first={}
    with (PRINT/'fit.jsonl').open('rb') as f:
        for p in map(orjson.loads,f):
            if p['stage']>=0:
                h=canon(p['c'])
                first.setdefault(h,{}).setdefault(stages[p['stage']],p)
    counts=Counter()
    by=Counter()
    pics=Counter()
    speeds=[]
    max_width=0
    codec=StreamCodec.load(ASSETS/'bytes.json')
    with reader() as db,(PRINT/'fit.bits').open('rb') as rawtiles:
        for n,(title,page) in enumerate(scan(SHELF/'fit.db')):
            assert title==canon(page.head)
            if n%41==0:
                t=time.perf_counter_ns()
                row=db.lookup(page.head)
                speeds.append(time.perf_counter_ns()-t)
                assert page==row
                assert db.lookup(page.head,'missing') is None
            labels=[page.head]
            for i,s in enumerate(page.sections,1):
                b=orjson.loads(source.pop(bytes.fromhex(s['id'])))
                assert b['group']==page.group
                assert canon(b['head'])==title and b['head']==s['head']
                assert b['source']==s['source'] and b['loc']==s['location']
                labels.append('['+str(i)+'] '+s['title'])
                counts['sections']+=1
                by[b['source']]+=1
                for k,v in s['facts'].items():
                    text=b['fields'][k]
                    if k=='original meaning':
                        text=re.sub(r'^(\s*/?Meaning\b)\s*','',text,flags=re.I)
                    if k in s['abridged']:
                        assert v.endswith('…') and text.startswith(v[:-1])
                        counts['truncated']+=1
                    else:
                        assert v==text
                    labels.append(k+' '+v)
                    counts['facts']+=1
            visible='\n'.join(labels)
            assert page.text()==visible
            tokens=codec.encode(visible)
            if n%29==0:
                assert codec.decode(tokens)==visible
            max_width=max(max_width,len(tokens))
            available=first.get(title,{})
            assert len(available)==len(page.pictures)
            assert [p['stage'] for p in page.pictures]==[key for key in stages if key in available]
            for picture in page.pictures:
                linked=available[picture['stage']]
                assert all(linked[k]==picture[k] for k in ('link','source','c','size','offset','sha'))
                data=db.picture(picture)
                with Image.open(BytesIO(data)) as raster:
                    side=raster.width
                    assert side==raster.height and side in (32,64)
                    packed=np.packbits((np.asarray(raster.convert('L'))==0).ravel()).tobytes()
                    assert hashlib.sha256(packed).hexdigest()==linked['sha']
                    rawtiles.seek(linked['offset'])
                    assert rawtiles.read(linked['size'])==packed
                pics[linked['source']]+=1
            counts.update(dict(pages=1,tokens=len(tokens),pictures=len(page.pictures),
                             pictured_heads=int(bool(page.pictures))))
            if n%100000==99999:
                print('verified',n+1,round(time.monotonic()-start,2),flush=True)
    assert max_width<=560 and by==receipt['source_sections'] and pics==receipt['images']
    assert all(v==receipt['counts'][k] for k,v in counts.items())
    write(path,dict(fit=sha(fit),code=sha(Path(__file__)),counts=counts,by_source=by,
          pictures=pics,max_tokens=max_width,query_sample='Every 41st title in binary key order, starting at zero',
          lookups=len(speeds),lookup_median_us=float(np.median(speeds)/1000),
          lookup_p95_us=float(np.quantile(speeds,.95)/1000),seconds=time.monotonic()-start))
    print('passed',sha(path),dict(counts),len(speeds),round(np.median(speeds)/1000,2))


if __name__=='__main__':
    account()
