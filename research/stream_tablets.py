"""Small research-only CDLI source reader, distinct input and evaluation paths."""
from __future__ import annotations
from ast import literal_eval
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.request

from PIL import Image

ROOT=Path('.local/stream-v1/clay')
PUBLIC=Path('evidence/stream-v1/clay')
SOURCES=PUBLIC/'sources.json'
DATA=ROOT/'compvis'
REVISION='77d8e034861012fa55ba2a1d1a748b3b94ef9a37'
NAME=re.compile('P[0-9]{6}')
URL='https://cdli.earth/dl/photo/{}.jpg'
MAX_BYTES=32*1024**2
MAX_PIXELS=32_000_000
SPLITS=('train','test')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rank(n):
    return sha(('equisymbol-clay-v1/'+n).encode('ascii'))


def load(path):
    return json.loads(path.read_text())


def dump(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)


def names():
    return {s:DATA/f'annotations/bbox_annotations_{s}_full.csv' for s in SPLITS}


def read_csv(f):
    with f.open(newline='') as stream:
        yield from csv.DictReader(stream)


def paths():
    state=subprocess.check_output(['git','rev-parse','HEAD'],cwd=DATA,text=True).strip()
    if state!=REVISION or subprocess.check_output(['git','diff','--name-only','HEAD'],cwd=DATA):
        raise ValueError('Wrong annotation release')
    result={}
    for s,f in names().items():
        result[s]=sorted({a['tablet_CDLI'] for a in read_csv(f)
            if NAME.fullmatch(a['tablet_CDLI']) and 1<=int(a['train_label'])<=240})
    if set(result['train']) & set(result['test']):
        raise ValueError('Shared tablet')
    return result


def photo(n):
    if not NAME.fullmatch(n):
        raise ValueError(n)
    return ROOT/'photos'/f'{n}.jpg'


def opened(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.format!='JPEG' or not 0<im.width*im.height<=MAX_PIXELS:
            raise ValueError('Unsupported source format or size')
        return im.convert('RGB')


def retrieve():
    plan=paths()
    start=time.monotonic()
    (ROOT/'photos').mkdir(exist_ok=True)
    for s in SPLITS:
        for n in plan[s]:
            out=photo(n)
            if out.exists():
                opened(out.read_bytes())
                continue
            req=urllib.request.Request(URL.format(n),headers={'User-Agent':
                'EquiSymbol/1.0 (noncommercial glyph localization research; github.com/lachlanchen/EquiSymbol)'})
            for attempt in range(2):
                time.sleep(1+attempt*6)
                try:
                    with urllib.request.urlopen(req,timeout=25) as response:
                        data=response.read(MAX_BYTES+1)
                    if len(data)>MAX_BYTES:
                        raise ValueError('File too large')
                    pic=opened(data)
                    temp=out.with_suffix('.part')
                    temp.write_bytes(data)
                    temp.replace(out)
                    print(s,n,pic.size,len(data),round(time.monotonic()-start,2),flush=True)
                    break
                except (OSError,ValueError) as ex:
                    print(n,type(ex).__name__,str(ex)[:90],flush=True)
                    if isinstance(ex,urllib.error.HTTPError):
                        if ex.code in [401,403,429]:
                            raise
                        if ex.code==404:
                            break


def bounds(record):
    coords=list(literal_eval(record['bbox']))
    x,y,r,b=coords
    if not (r>x and b>y):
        raise ValueError('Empty annotation')
    return coords


def labels():
    """Only preparation and post-prediction scoring need annotation access."""
    files=list(names().values())
    segments={}
    for c in ('train','test','saa05','saa06','saa09'):
        f=DATA/f'segments/tablet_segments_{c}.csv'
        files.append(f)
        for entry in read_csv(f):
            key=(entry['collection'],entry['tablet_CDLI'],entry['segm_idx'])
            if not NAME.fullmatch(entry['tablet_CDLI']):
                continue
            segments[key]=entry
    assignment=paths()
    out={}
    totals={}
    for s,file in names().items():
        counts=Counter()
        for i,r in enumerate(read_csv(file)):
            counts['boxes_in_file']+=1
            if not 1<=int(r['train_label'])<=240:
                continue
            name=r['tablet_CDLI']
            counts['positive']+=1
            if name not in assignment[s]:
                counts['without_P_number']+=1
                continue
            key=r['collection'],name,r['segm_idx']
            box=bounds(r)
            # Some training signs are annotated on the original composite
            # with no segment (-1). Retain only that rectangle as labelled.
            if key[-1]=='-1' and s=='train':
                counts['unassigned']+=1
                key=key[:2]+(f'unassigned-{i}',)
                area=box
            else:
                area=bounds(segments[key])
            row=out.setdefault(name,dict(official_split=s,views={},boxes=[]))
            segment=f"{key[0]}/{key[2]}"
            row['views'][segment]=area
            row['boxes'].append(dict(index=i,box=box,view=segment,label=int(r['train_label'])))
            counts['numbered']+=1
        totals[s]=dict(counts)
    return out,totals,{str(f.relative_to(DATA)):sha(f.read_bytes()) for f in files}


def prepare():
    if SOURCES.exists():
        raise FileExistsError('Source list already sealed')
    tables,counts,pins=labels()
    audit=[]
    unique={}
    for n,item in sorted(tables.items(),key=lambda v:(v[1]['official_split']=='test',v[0])):
        views=list(item['views'].values())
        boxes=[b['box'] for b in item['boxes']]
        d=dict(name=n,official=item['official_split'],signs=len(boxes),views=len(views),
               rank=rank(n),eligible=False)
        audit.append(d)
        if not photo(n).exists():
            d['reason']='unavailable'
            continue
        data=photo(n).read_bytes()
        im=opened(data)
        w,h=im.size
        pixel=sha(im.tobytes())
        d.update(shape=im.size,bytes=len(data),file=sha(data),pixel=pixel)
        if pixel in unique:
            d.update(reason='duplicate',other=unique[pixel])
            continue
        unique[pixel]=n
        if any(x<0 or y<0 or r>w or b>h for x,y,r,b in views+boxes):
            d.update(reason='out_of_frame',required=[max(r for x,y,r,b in views+boxes),
                                                       max(b for x,y,r,b in views+boxes)])
            continue
        bad=0
        for box in item['boxes']:
            x,y,r,b=box['box']
            a,c,g,f=item['views'][box['view']]
            if not (2*a<=x+r<=2*g and 2*c<=y+b<=2*f):
                bad+=1
        d['centres_outside_view']=bad
        d['eligible']=True
    usable=[d for d in audit if d['eligible']]
    dev=sorted((d for d in usable if d['official']=='train'),key=lambda v:v['rank'])[:7]
    for record in usable:
        record['split']='dev' if record in dev else 'fit' if record['official']=='train' else 'test'
    stats={}
    for s in ('fit','dev','test'):
        v=[r for r in usable if r['split']==s]
        stats[s]=dict(tablets=len(v),signs=sum(d['signs'] for d in v),views=sum(d['views'] for d in v))
    result=dict(revision=REVISION,url=URL,terms='https://cdli.earth/terms-of-use',
        plan=sha((PUBLIC.parent/'open-glyph-plan.md').read_bytes()),files=pins,
        counts=counts,selected=stats,qualified=stats['test']['tablets']>=16,tablets=audit)
    print(stats)
    print([(d['name'],d['reason']) for d in audit if not d['eligible']])
    for s in ('fit','dev','test'):
        members={r['name']:tables[r['name']] for r in usable if r['split']==s}
        path=ROOT/f'{s}.annotations.json'
        dump(path,members)
        result['selected'][s]['annotation_sha']=sha(path.read_bytes())
    dump(SOURCES,result)
    print(sha(SOURCES.read_bytes()))


def source(split,expected):
    packet=SOURCES.read_bytes()
    if sha(packet)!=expected:
        raise ValueError('Unexpected source receipt')
    return [v for v in json.loads(packet)['tablets'] if v.get('split')==split]


def pictures(split,expected):
    for row in source(split,expected):
        data=photo(row['name']).read_bytes()
        if sha(data)!=row['file']:
            raise ValueError('Source changed')
        yield row['name'],opened(data)


def training(split,expected):
    if split not in ('fit','dev'):
        raise ValueError('Training accepts only fit or development')
    rows=source(split,expected)
    raw=(ROOT/f'{split}.annotations.json').read_bytes()
    if sha(raw)!=load(SOURCES)['selected'][split]['annotation_sha']:
        raise ValueError('Annotation changed')
    annotations=json.loads(raw)
    assert len(rows)==len(annotations)
    for n,image in pictures(split,expected):
        yield n,image,annotations[n]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('retrieve','prepare'))
    {'retrieve':retrieve,'prepare':prepare}[parser.parse_args().command]()
