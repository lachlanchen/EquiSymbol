"""Teach picture turns on the same translation families and actual training ink."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
from pathlib import Path
import time

import numpy as np
import orjson

from radial.stream_codec import END, ASSISTANT, USER, START
from research.stream_held import norm
from research.stream_legend import ROOT, EVIDENCE, ASSETS, read, sha, write
from research.stream_qa_sources import PLAN
from research.stream_turns import (Corpus, Turn, key, LOCAL, PUBLIC, read_index,read_tokens,
                                   ADDRESS, SUPERVISE, ID_MASK, split_group)

SHARED = PUBLIC/'parallel.json'
OPTICAL = PUBLIC/'train-image-observations.json'
RAW = LOCAL/'observations.jsonl.gz'
READ = ('Can you read this?', 'Transcribe the writing.', 'What does the image say?',
        'Please type the text in the picture.', 'Read the image.', 'What is written here?',
        'Copy this text exactly.', 'Read this.', 'Show me the words in this photo.',
        '把图中文字写出来。', '图里写了什么？', '这张图上的字是什么？','请转录图片中的文字。',
        '识别文字','请读图。','可以读一下图片上的字吗？','图上写的是什么？','请打出原文。')
TASKS={
   'en': ('Translate this picture into English.', 'What does this say in English?',
          '翻译成英文。', '用英语怎么说？', '翻译图片里的内容，译成英语。', 'English translation please.',
          'Translate the text here into English.', '用英文告诉我图里的意思。'),
   'zh': ('Translate into Chinese.', '用中文翻译一下。', 'How do you say this in Chinese?',
          '请将图片的内容译成中文。','翻译成中文。','图片中这句话的中文意思是什么？',
          'Please translate the text into Chinese.','把这句话用汉语说一遍。')}


def ask(source,answer,lang,seed,mode):
    turns=[Turn('image',source)]
    if mode!='translate':
        turns.extend((Turn('user',READ[seed[1]%len(READ)]),Turn('assistant',source)))
    if mode!='transcribe':
        turns.extend((Turn('user',TASKS[lang][seed[2]%len(TASKS[lang])]),Turn('assistant',answer)))
    return turns


def answer(codec,row,tokens):
    n,offset,labels=map(int,(row['n'],row['offset'],row['loss']))
    seq=tokens[offset:offset+n]
    assert seq[0]==START and seq[1]==USER and seq[-1]==END|SUPERVISE
    assert seq[n-labels-1]==ASSISTANT and seq[n-labels-2]==END
    assert np.all(seq[n-labels:] & SUPERVISE)
    return codec.decode((seq[n-labels:-1]&ID_MASK).tolist())


def pairs(codec,corpus,part,folder):
    idx=read_index(folder,part)
    tokens=read_tokens(folder,part)
    assert len(idx)%2==0
    assert (idx[::2]['family']==idx[1::2]['family']).all()
    for origin in range(0,len(idx),2):
        a,b=idx[origin:origin+2]
        seed=a['family'].tobytes()
        if seed[4]>=27:
            continue
        en,zh=answer(codec,a,tokens),answer(codec,b,tokens)
        family=key(norm(en))+key(norm(zh))
        if seed!=key(family) or split_group(seed)!=part:
            raise ValueError('Pair grouping or order differs')
        yield family,seed,en,zh


def observe():
    """One fixed training-only sample before any character error calculation."""
    import cv2
    import torch
    from PIL import Image
    from radial.glyph_detail import DetailCamera,medium
    from research.stream_reprint import DIR
    from research.evaluate_stream_sign import TARGET
    from rapidfuzz.distance.Levenshtein import distance

    if OPTICAL.exists() or RAW.exists():
        raise FileExistsError(OPTICAL)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    started=time.monotonic()
    camera=DetailCamera.load(private=TARGET)
    card=EVIDENCE/'type-data.json'
    spec=read(card)
    assert all(sha(DIR/p)==v for p,v in spec['files'].items())
    labels=np.load(DIR/'labels.npy')
    images=np.memmap(DIR/'pixels.bin',mode='r',dtype=np.uint8,shape=(spec['n'],*spec['shape']))
    seed=917704
    rng=np.random.default_rng(seed)
    selected=np.sort(rng.choice(len(labels),9216,replace=False))
    counts={'original':Counter(),'padded':Counter(),'degraded':Counter()}
    inputs=[card,PLAN,Path(__file__),ASSETS/'vision.json',EVIDENCE/'aperture/dev.json',
            EVIDENCE/'forms/detail-choice.json','radial/glyph_aperture.py','radial/glyph_detail.py']
    with gzip.GzipFile(filename=str(RAW),mode='wb',mtime=0) as f:
        for j,i in enumerate(selected.tolist()):
            w,n=map(int,labels[i,:2])
            truth=''.join(camera.reader.alphabet[x] for x in labels[i,2:2+n])
            mode=list(counts)[j%3]
            pix=images[i,:,:w]
            if mode=='degraded':
                h=int(rng.integers(12,25))
                pix=cv2.resize(pix,(max(6,round(w*h/32)),h),interpolation=cv2.INTER_AREA)
                if rng.integers(2):
                    pix=np.clip((pix.astype('float32')-105)*2.1+118,0,255).astype('uint8')
            if mode!='original':
                pix=np.pad(pix,[(int(rng.integers(2,17)),int(rng.integers(2,18))),
                               (int(rng.integers(4,24)),int(rng.integers(4,24)))])
            assert not medium(pix)
            raw=Image.fromarray(255-pix)
            stream=camera(raw)
            proposal=stream.text
            counts[mode].update(n=1,exact=int(proposal==truth),blank=int(not proposal.strip()),
                                characters=len(truth),edits=distance(truth,proposal))
            record=dict(row=i,mode=mode,pixels=hashlib.sha256(raw.tobytes()).hexdigest(),
                        size=raw.size,target=truth,read=proposal)
            f.write(orjson.dumps(record)+b'\n')
            if (j+1)%512==0:
                print('read',j+1,round(time.monotonic()-started,1),flush=True)
    assert all(sha(DIR/p)==v for p,v in spec['files'].items())
    write(OPTICAL,dict(inputs={str(p):sha(p) for p in inputs},results=counts,seed=seed,
                       sample=len(selected),raw=sha(RAW),seconds=time.monotonic()-started))
    print('sealed',sha(OPTICAL),counts)


def transducer():
    assert read(OPTICAL)['raw']==sha(RAW)
    data=Corpus('transducer',[PLAN,OPTICAL,Path(__file__),RAW])
    writer=data.group('original-ink')
    i=0
    with gzip.open(RAW,'rb') as f:
        for line in f:
            row=orjson.loads(line)
            i+=1
            prompt=READ[key(row['pixels'])[2]%len(READ)]
            if not row['read'].strip():
                data.counts['empty']+=1
                continue
            kind='exact' if row['read']==row['target'] else 'imperfect'
            k=writer.add(row['pixels'],('line-training',row['row']),
                         [Turn('image',row['read']),Turn('user',prompt),Turn('assistant',row['target'])])
            data.counts['admitted/'+kind]+=int(k)
    assert i==read(OPTICAL)['sample']
    data.close()


def parallel():
    stems=read(SHARED)
    base=LOCAL/'parallel'
    checks=[base/f for f in stems['files']]
    assert all(sha(base/f)==h for f,h in stems['files'].items())
    data=Corpus('pictures',[PLAN,SHARED,Path(__file__),*checks])
    for source in stems['groups']:
        writer=data.group('read-'+source)
        for part in ('fit','dev'):
            for raw,r,en,zh in pairs(data.codec,source,part,base/source):
                mode='translate' if r[4]<17 else 'transcribe' if r[4]<24 else 'both'
                data.counts[source+'/'+part+'/pairs']+=1
                for k,(lang,x,y) in enumerate((('en',zh,en),('zh',en,zh))):
                    turns=ask(x,y,lang,r[5+k*3:],mode)
                    if writer.add((source,r.hex(),k),raw,turns):
                        data.counts[part+'/'+mode+'/'+lang]+=1
        data.finish(writer.name)
    data.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['parallel','observe','transducer'])
    args=p.parse_args()
    dict(observe=observe,parallel=parallel,transducer=transducer)[args.stage]()
