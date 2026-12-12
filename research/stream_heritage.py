"""Restricted historical signs. All individual images and source records stay local."""
from collections import Counter,defaultdict
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import string
import time

import cv2
from fontTools.ttLib import TTFont
import numpy as np
import orjson
from PIL import Image,ImageDraw,ImageFont
import pyarrow.parquet as pq
import torch

from radial.glyph_sign import center,outline,CATEGORIES,H,PRINT,GROUP
from radial.stream_codec import StreamCodec
from research.stream_legend import ROOT,EVIDENCE,ETYM,BANK,ASSETS,FONTROOT,read,write,sha
from research.stream_library import HISTORIC,PROJECT,Families,OBIMD,jsonl,key
from research.stream_optical_panel import FACES

TARGET=ROOT/'heritage'
PUBLIC=EVIDENCE/'heritage'
CACHE=PROJECT/'artifacts/cache/v34_historic_glyph_rasters_32.pt'
SOURCE=ETYM/'glyphs'
PARTS=('fit','dev','test')
TEMP=PUBLIC/'inventory.json'


def hashed(data):
    return hashlib.sha256(data).hexdigest()


def split_of(code):
    k=int.from_bytes(hashlib.sha256(b'equi-history-v1\0'+code).digest()[:8],'big')%20
    return 'dev' if k==0 else 'test' if k==1 else 'fit'


def authorized(pins,steps):
    manifest=read(HISTORIC/'report.json')
    assert sha(CACHE)==manifest['raster_cache']['cache_sha256']
    pins['32x32']=sha(CACHE)
    pins['hanziyuan']=sha(HISTORIC/'train.json')
    pixels=torch.load(CACHE,weights_only=True,map_location='cpu')['pixels']
    for r in read(HISTORIC/'train.json'):
        for g in r['glyphs']:
            i=g['raster_index']
            code=np.packbits(pixels[i].numpy().reshape(-1)).tobytes()
            assert hashed(code)==g['raster_sha256']
            # This cache uses one for white. Both parquet sources use one for black.
            ink=bytes(v^255 for v in code)
            yield 'hanziyuan',g['stage'],r['char'],[r['entry_id'],g['label'],i,g['sha256']],ink
    del pixels
    manifest=read(ETYM/'MANIFEST.json')['files']
    pins['obimd']=sha(OBIMD)
    eligible={(r['piece'],int(r['group'])) for r in jsonl(OBIMD)}
    for path in [SOURCE/'obimd_oracle.parquet',*sorted(SOURCE.glob('evobc_*.parquet'))]:
        digest=sha(path)
        assert digest==manifest['glyphs/'+path.name]['sha256']
        pins[path.name]=digest
        tag=path.stem.split('_')[0]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024,use_threads=False):
            for r in batch.to_pylist():
                if tag=='obimd' and (r['piece'],int(r['group'])) not in eligible:
                    steps['obimd-outside-training-groups']+=1
                    continue
                assert len(r['bits'])==512
                yield tag,r['stage'],r['char'],[r['glyph_id'],r['source']],r['bits']


def unpack(data):
    n=32 if len(data)==128 else 64
    return np.unpackbits(np.frombuffer(data,dtype=np.uint8)).reshape(n,n)


def printable(alphabet,face):
    with TTFont(face,fontNumber=0,lazy=True) as ff:
        available=set(ff.getBestCmap())
    return [c for c in alphabet if ord(c) in available]


def printed(part,face,codes,labelbank):
    rng=np.random.default_rng(731892+PARTS.index(part))
    alpha=string.ascii_letters+string.digits
    chars=sorted([c for c in codes if '\u4e00'<=c<='\u9fff'])
    first=printable(chars,face[1])
    rng.shuffle(first)
    han=first[:1024]
    assert len(han)==1024
    for i in range(2):
        font=ImageFont.truetype(str(face[i]),44,index=0)
        names=list(alpha) if i==0 else han
        rows=list(names)
        for _ in range(256):
            n=2 if rng.random()<.7 else 3
            rows.append(''.join(rng.choice(names,n)))
        for text in rows:
            x,y,a,b=font.getbbox(text)
            im=Image.new('L',(a-x+20,b-y+20),255)
            ImageDraw.Draw(im).text((10-x,10-y),text,font=font,fill=0)
            buffer=BytesIO()
            im.save(buffer,format='PNG')
            path=TARGET/(part+'-type')/(hashed(buffer.getvalue())+'.png')
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(buffer.getvalue())
            yield dict(value=text,stage=PRINT if len(text)==1 else GROUP,label=labelbank.get(text,-1),
                       png=path.stem,font=face[i].name)


def build():
    cv2.setNumThreads(1)
    start=time.perf_counter()
    if TEMP.exists():
        raise FileExistsError(TEMP)
    TARGET.mkdir(exist_ok=True)
    pins={str(p):sha(p) for p in (Path(__file__),Path('radial/glyph_sign.py'),Path('research/stream_library.py'),
          EVIDENCE/'heritage-plan.md',EVIDENCE/'legend.json',EVIDENCE/'documents/library.json',
          EVIDENCE/'vocabulary.json',Path('research/stream_optical_panel.py'))}
    families=Families()
    families.protect()
    eligibility={}
    steps=Counter()
    originals=Counter()
    known={}
    ambiguous=set()
    mixed=set()
    store=TARGET/'work-records.bin'
    with store.open('wb') as raw:
        for tag,stage,c,link,packed in authorized(pins,steps):
            originals[tag]+=1
            if not c or len(c)!=1 or c in ('?','？','□','\ufffd') or not c.isalpha():
                steps['missing-or-unidentified']+=1
                continue
            if c not in eligibility:
                eligibility[c]=families.assign(c)[0]=='fit' and key(c) not in families.banned
            if not eligibility[c]:
                steps['protected-head']+=1
                continue
            classno=CATEGORIES.index(stage)
            ink=unpack(packed)
            item=center(ink)
            if item is None:
                steps['empty']+=1
                continue
            tile,_=item
            code=outline(tile)
            k=hashlib.blake2b(code,digest_size=16).digest()
            if k in known:
                a=known[k]
                assert a[5]==code
                if c!=a[0]:
                    ambiguous.add(k)
                if classno!=a[1]:
                    mixed.add(k)
                steps['repeat']+=1
                continue
            pointer=raw.tell()
            raw.write(packed)
            known[k]=(c,classno,tag,link,pointer,code,len(packed),split_of(code))
            if len(known)%50000==0:
                print('shapes',len(known),dict(originals),flush=True)
    print('retained-group-count',len(known),len(ambiguous),len(mixed),flush=True)
    labelset={r[0] for k,r in known.items() if k not in ambiguous and r[-1]=='fit'}
    bank=read(BANK/'alphabet.json')['alphabet']
    codec=StreamCodec.load(ASSETS/'bytes.json')
    for x in codec.vocabulary:
        ch=x.decode(errors='ignore')
        if len(ch)==1 and '\u4e00'<=ch<='\u9fff' and ch in bank:
            labelset.add(ch)
    labelset.update(string.digits+string.ascii_letters)
    labels=sorted(labelset)
    labelbank={c:k for k,c in enumerate(labels)}
    write(TARGET/'alphabet.json',labels)
    counts=defaultdict(Counter)
    types=defaultdict(set)
    s_cnt=defaultdict(Counter)
    historic=Counter()
    outs={}
    with ExitStack() as stack:
        work=stack.enter_context(store.open('rb'))
        for part in PARTS:
            outs[part]=[stack.enter_context((TARGET/(part+'.'+ext)).open('wb')) for ext in ('jsonl','u8','bits','code')]
        last=0
        for k,row in known.items():
            if k in ambiguous:
                steps['ambiguous']+=1
                continue
            c,stage,tag,link,pointer,code,length,part=row
            work.seek(pointer)
            src=work.read(length)
            canvas=center(unpack(src))[0]
            assert outline(canvas)==code
            meta,images,bits,keys=outs[part]
            stage=-100 if k in mixed else stage
            item=dict(c=c,label=labelbank.get(c,-100),stage=stage,source=tag,link=link,
                      shape=k.hex(),sha=hashed(src),offset=bits.tell(),size=length)
            meta.write(orjson.dumps(item,option=orjson.OPT_APPEND_NEWLINE))
            bits.write(src)
            images.write(canvas)
            keys.write(code)
            counts[part][tag]+=1
            s_cnt[part]['mixed' if stage<0 else CATEGORIES[stage]]+=1
            types[part].add(c)
            if part=='fit':
                historic[c]+=1
    store.unlink()
    participation=defaultdict(Counter)
    for part in ('dev','test'):
        with (TARGET/(part+'.jsonl')).open('rb') as f:
            for line in f:
                r=orjson.loads(line)
                participation[part]['seen' if r['c'] in historic else 'unseen']+=1
        faces=[FONTROOT/q for q in FACES[part]]
        pins.update({str(f.name):sha(f) for f in faces})
        panel=list(printed(part,faces,bank,labelbank))
        write(TARGET/(part+'-type.json'),panel)
    pins['lookup']=sha(BANK/'index.npy')
    pins['prints']=sha(BANK/'atlas.bin')
    assert pins['lookup']==read(EVIDENCE/'legend.json')['files']['index.npy']
    assert pins['prints']==read(EVIDENCE/'legend.json')['files']['atlas.bin']
    checked={p.name:sha(p) for p in sorted(TARGET.iterdir()) if p.is_file()}
    stats={part:dict(images=sum(counts[part].values()),sources=counts[part],
                     stages=s_cnt[part],characters=len(types[part]),historical_support=participation[part])
                     for part in PARTS}
    report=dict(inputs=pins,files=checked,raw=originals,removed=steps,
       shared_stage_conflicts=len(mixed-ambiguous),tokens=len(labels),counts=stats,
       print_panel={p:len(read(TARGET/(p+'-type.json'))) for p in ('dev','test')},
       elapsed=time.perf_counter()-start)
    write(TEMP,report)
    print('verified',sha(TEMP),stats,len(labels),flush=True)


def roster(part):
    with (TARGET/(part+'.jsonl')).open('rb') as f:
        for line in f:
            yield orjson.loads(line)


def original(fp,r):
    fp.seek(r['offset'])
    b=fp.read(r['size'])
    if hashed(b)!=r['sha']:
        raise ValueError('Damaged glyph')
    return Image.fromarray((1-unpack(b))*255)


if __name__=='__main__':
    build()
