"""Pin additional training addresses for bilingual dialogue and instruction following."""
import concurrent.futures
from pathlib import Path
import os
import requests

from research.stream_legend import EVIDENCE,ROOT,sha,write,read
from research.stream_corpora import SOURCES,DOWNLOAD,get_file


PLAN=EVIDENCE/'chat-data-plan.md'
RECORD=EVIDENCE/'chat'/'sources.json'
SPECS=dict(
   instructions=(SOURCES['instructions'][0],SOURCES['instructions'][1],
       [f'data/smol-magpie-ultra/train-{i:05d}-of-00006.parquet' for i in (4,5)]+
       [f'data/{d}/train-00000-of-00001.parquet' for d in
        ('everyday-conversations','smol-rewrite','metamathqa-50k')]),
   coig=('BAAI/COIG','9f25758ec94f82762fb9c09a5c60e908cfb83632',
         ['exam_instructions.jsonl','translated_instructions.jsonl']),
   belle=('BelleGroup/multiturn_chat_0.8M','dc32eb8955e10ae1cd4189a50a566ef8f8254a65',
          ['multiturn_chat_0.8M.json']))


def entries():
    for k,(repo,rev,files) in SPECS.items():
        r=requests.get(f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true",timeout=45)
        r.raise_for_status()
        meta=r.json()
        assert meta['sha']==rev and not meta['gated']
        index={s['rfilename']:s for s in meta['siblings']}
        for name in files:
            row=index[name]
            yield dict(key=k,repo=repo,sha=rev,name=name,size=row['size'],sha256=row['lfs']['sha256'])


def acquire():
    if RECORD.exists():
        raise FileExistsError(RECORD)
    plan=list(entries())
    print('training files',len(plan),sum(s['size'] for s in plan),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        paths=list(pool.map(get_file,plan))
    for path,row in zip(paths,plan,strict=True):
        assert path.stat().st_size==row['size'] and sha(path)==row['sha256']
    write(RECORD,dict(plan=sha(PLAN),code=sha(__file__),supplement=plan,
                      previous=sha(EVIDENCE/'corpus-sources.json')))
    print('verified',sha(RECORD))


if __name__=='__main__':
    acquire()
