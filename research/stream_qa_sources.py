"""Pin supervised training partitions without requesting any exam responses."""
import concurrent.futures
from pathlib import Path
import requests

from research.stream_corpora import DOWNLOAD, get_file
from research.stream_legend import EVIDENCE, read, write, sha

PLAN = EVIDENCE/'chat-skills-plan.md'
MANIFEST = EVIDENCE/'chat/qa-sources.json'
ASSIGN = {
    'arithmetic':('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866',['main']),
    'science':('allenai/ai2_arc','210d026faf9955653af8916fad021475a3f00453',['ARC-Easy','ARC-Challenge']),
    'boolean':('google/boolq','35b264d03638db9f4ce671b711558bf7ff0f80d5',['data']),
    'continuation':('Rowan/hellaswag','218ec52e09a7e7462a5400043bb9a69a41d06b76',['data']),
    'everyday':('allenai/sciq','2c94ad3e1aafab77146f384e23536f97a4849815',['data']),
    'book':('allenai/openbookqa','388097ea7776314e93a529163e0fea805b8a6454',['main']),
    'chinese':('clue/clue','28178267a609dd08bdc703dd6c931dfc2c2f4431',['c3'])
}


def index(task):
    repo,rev,folders = ASSIGN[task]
    r = requests.get(f'https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true',timeout=40)
    r.raise_for_status()
    obj = r.json()
    assert obj['sha']==rev and not obj.get('gated')
    by_name = {row['rfilename']:row for row in obj['siblings']}
    entries = []
    for folder in folders:
        name = folder+'/train-00000-of-00001.parquet'
        m = by_name[name]
        entries.append(dict(key='supervised/'+task,repo=repo,sha=rev,name=name,
                            license=obj.get('cardData',{}).get('license'),
                            size=m['size'],sha256=m['lfs']['sha256']))
    return entries


def fetch():
    if MANIFEST.exists():
        raise FileExistsError(MANIFEST)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        entries = sum(pool.map(index,ASSIGN),[])
        jobs = list(pool.map(get_file,entries))
    for row, path in zip(entries,jobs,strict=True):
        assert path.stat().st_size==row['size'] and sha(path)==row['sha256']
    write(MANIFEST,dict(inputs={str(p):sha(p) for p in (PLAN, Path(__file__), 'research/stream_corpora.py')},
                        files=entries))
    print('closed',len(entries),sum(k['size'] for k in entries),sha(MANIFEST))


def files():
    data = read(MANIFEST)
    for p,h in data['inputs'].items():
        assert sha(p)==h
    for row in data['files']:
        path = DOWNLOAD/row['key']/row['name']
        assert sha(path)==row['sha256'] and path.name.startswith('train-')
        yield row['key'].split('/')[-1],path


if __name__=='__main__':
    fetch()
