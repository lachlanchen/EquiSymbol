"""Pinned Omniglot inputs. The standard answer keys are outside these loaders."""
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import hashlib
import json
import os
import re
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import requests

from research.stream_legend import EVIDENCE,ROOT,read,sha,write

COMMIT='057f034baf2ecb8530bc5710e5a23584d2a519cc'
MAIN='https://raw.githubusercontent.com/brendenlake/omniglot/'+COMMIT+'/'
TRAIN='python/images_background.zip'
CHALLENGE='python/one-shot-classification/all_runs.zip'
BLOBS={
    TRAIN:'71fd167eb6fdd312049395fbd247147a4b234231',
    CHALLENGE:'3c49ffe2485e59b4852feb28ca9a12315d6a4ca4',
    'LICENSE':'e618d39a356e1a5c4ace3cb6dab24d1ef1903732',
    'python/one-shot-classification/demo_classification.py':'9b6f8df83f0cb6ce2e2903335c5a5514bc4f5ad5'
}
ATLAS=ROOT/'atlas'
OUT=EVIDENCE/'atlas'
SOURCES=OUT/'sources.json'
PROTOCOL=OUT/'source-plan.md'


def path(filename):
    if filename not in BLOBS:
        raise ValueError('Unexpected data file')
    return ATLAS/Path(filename).name


def identity(data):
    return hashlib.sha256(data).hexdigest()


def validate(content,key):
    header=b'blob '+str(len(content)).encode()+b'\0'
    if hashlib.sha1(header+content).hexdigest()!=BLOBS[key]:
        raise ValueError('Wrong Git object for '+key)


def download(filename):
    dest=path(filename)
    url=MAIN+filename
    if not dest.is_file():
        r=requests.get(url,timeout=(10,120))
        r.raise_for_status()
        validate(r.content,filename)
        tmp=dest.with_suffix('.writing')
        tmp.write_bytes(r.content)
        tmp.replace(dest)
    data=dest.read_bytes()
    validate(data,filename)
    return dict(url=url,bytes=len(data),git=BLOBS[filename],sha256=identity(data))


def registered(bind,filename):
    if not bind or sha(SOURCES)!=bind:
        raise ValueError('Expected external source digest')
    h=read(SOURCES)
    if h['code']!=sha(Path(__file__)) or h['plan']!=sha(PROTOCOL):
        raise ValueError('Altered source loader')
    data=path(filename).read_bytes()
    validate(data,filename)
    if identity(data)!=h['files'][filename]['sha256']:
        raise ValueError('Altered original data')
    return h


def inventory():
    by_alpha=defaultdict(lambda:defaultdict(list))
    with ZipFile(path(TRAIN)) as z:
        for f in sorted(z.namelist()):
            if not f.startswith('images_background/') or not f.endswith('.png'):
                continue
            root,name,g,k=f.split('/')
            if not (re.fullmatch(r'character[0-9]+',g) and
                    re.fullmatch(r'[0-9]+_[0-9]+\.png',k)):
                raise ValueError('Unexpected background filename')
            by_alpha[name][g].append(f)
    assert len(by_alpha)==30 and sum(map(len,by_alpha.values()))==964
    assert all(len(a)==20 for s in by_alpha.values() for a in s.values())
    return by_alpha


def raster(encoded):
    with Image.open(BytesIO(encoded)) as im:
        if im.format!='PNG' or im.size!=(105,105):
            raise ValueError('Unexpected source dimensions')
        out=np.asarray(im.convert('L'))
    if not ((out==0)|(out==255)).all() or out.min()==out.max():
        raise ValueError('Blank or nonbinary source')
    return out


def rank(name):
    return identity(('atlas-dev-v1/'+name).encode())


def background(bind,part):
    if part not in ('fit','dev'):
        raise ValueError('Background only')
    h=registered(bind,TRAIN)
    entries=inventory()
    with ZipFile(path(TRAIN)) as z:
        for a in sorted(entries,key=rank):
            if h['background'][a]['part']!=part:
                continue
            for key,names in sorted(entries[a].items()):
                yield a,key,np.stack([raster(z.read(n)) for n in names])


def organize(names):
    runs=defaultdict(lambda:defaultdict(list))
    for name in sorted(names):
        match=re.search(r'(?:^|/)(run[0-9]{2})/(training|test)/[^/]*\.png$',name)
        if match and '__MACOSX' not in name and not Path(name).name.startswith('.'):
            runs[match[1]][match[2]].append(name)
    assert len(runs)==20 and all(len(runs[f'run{i:02}'][k])==20
       for i in range(1,21) for k in ['training','test'])
    return runs


def challenge(bind):
    """One reference gallery and 20 independent query images per run, no answers."""
    registered(bind,CHALLENGE)
    with ZipFile(path(CHALLENGE)) as z:
        for run,groups in sorted(organize(z.namelist()).items()):
            yield run,{name:[(f,raster(z.read(f))) for f in files] for name,files in groups.items()}


def main():
    if SOURCES.exists():
        raise FileExistsError(SOURCES)
    clock=time.monotonic()
    ATLAS.mkdir(parents=True,exist_ok=True)
    files={n:download(n) for n in BLOBS}
    summary=inventory()
    ranks=sorted(summary,key=rank)
    unique=defaultdict(set)
    counts=Counter()
    manifest={}
    with ZipFile(path(TRAIN)) as z:
        for i,a in enumerate(ranks):
            part='dev' if i<5 else 'fit'
            data=summary[a]
            indices=hashlib.sha256()
            for key,files_ in sorted(data.items()):
                for name in files_:
                    ink=raster(z.read(name))
                    token=identity(ink.tobytes())
                    indices.update(bytes.fromhex(token))
                    unique[part].add(token)
                    counts[part]+=1
            manifest[a]=dict(part=part,key=rank(a),characters=len(data),ordered=indices.hexdigest())
    with ZipFile(path(CHALLENGE)) as z:
        names=z.namelist()
        print('test paths only',len(names),names[:6])
        runs=organize(names)
    assert sum(counts.values())==19280
    info=dict(code=sha(Path(__file__)),plan=sha(PROTOCOL),repo=COMMIT,files=files,
              background=manifest,images=counts,unique={k:len(v) for k,v in unique.items()},
              cross=len(unique['fit']&unique['dev']),runs=len(runs),
              test_member_names=identity(json.dumps(names,separators=(',',':')).encode()),
              seconds=time.monotonic()-clock,invocation=os.environ.get('INVOCATION_ID'))
    write(SOURCES,info)
    print('verified',counts,info['unique'],info['cross'],sha(SOURCES))


if __name__=='__main__':
    main()
