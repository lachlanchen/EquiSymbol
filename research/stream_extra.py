"""Additional, non-overlapping shards of mathematics, Chinese and general education."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import pyarrow.parquet as pq

from research.stream_corpora import SOURCES,DOWNLOAD,catalog,get_file
from research.stream_legend import EVIDENCE,sha,write,read
from research import stream_documents as base
from research.stream_filter import FastReject
from radial.stream_codec import StreamCodec

EXTRA={
    'finemath':('HuggingFaceTB/finemath','e92b25a616738fe95dc186b64dfb19f9c8525594',
                [f'finemath-4plus/train-{i:05d}-of-00064.parquet' for i in (0,14,41)]),
    'more-wiki': (*SOURCES['wiki'][:2],
                  [f'20231101.en/train-{i:05d}-of-00041.parquet' for i in (4,27)]),
    'more-csg': (*SOURCES['csg'][:2],
                 [f'4_5/{i:06d}.parquet' for i in range(128,256)]),
    'textbooks':(*SOURCES['education'][:2],['cosmopedia-v2/train-00008-of-00104.parquet']),
}
PLAN=DOWNLOAD/'extra.json'
DONE=EVIDENCE/'extra-sources.json'


def download():
    if DONE.exists():
        raise FileExistsError(DONE)
    SOURCES.update(EXTRA)
    entries=[f for key in EXTRA for f in catalog(key)]
    previous=read(EVIDENCE/'corpus-sources.json')['shards']
    assert not set(s['sha256'] for s in previous)&set(s['sha256'] for s in entries)
    cost=sum(e['size'] for e in entries)
    if PLAN.exists() and read(PLAN)!=entries:
        raise ValueError('Changed pinned list')
    write(PLAN,entries)
    print('sources',len(entries),cost,flush=True)
    with ThreadPoolExecutor(max_workers=3) as exe:
        for r,p in zip(entries,exe.map(get_file,entries),strict=True):
            assert sha(p)==r['sha256']
    write(DONE,dict(source=sha(Path(__file__)),shards=entries,total_bytes=cost))


def documents(group,sources,removed):
    specs=[s for s in read(PLAN) if s['key']==group]
    if not specs or [f['name'] for f in specs]!=EXTRA[group][2]:
        raise ValueError(group)
    for spec in specs:
        path=DOWNLOAD/group/spec['name']
        assert sha(path)==spec['sha256']
        sources[spec['name']]=spec['sha256']
        for batch in pq.ParquetFile(path).iter_batches(768,columns=['text'],use_threads=False):
            for text in batch.column(0).to_pylist():
                if text:
                    yield text
                else:
                    removed['empty']+=1


def pack(groups):
    expected=read(PLAN)
    if DONE.exists():
        assert read(DONE)['shards']==expected
    # Keep the original document filter and the document split unchanged. Only
    # the source iterator differs. Each reading unit checks the manifest again.
    base.documents=documents
    guard=FastReject()
    codec=StreamCodec.load(base.DEST)
    assert codec.sha==read(EVIDENCE/'vocabulary.json')['sha256']
    for g in groups:
        assert g in EXTRA
        base.rows(g,codec,guard)


if __name__=='__main__':
    if sys.argv[1]=='get':
        download()
    else:
        pack(sys.argv[1:] or list(EXTRA))
