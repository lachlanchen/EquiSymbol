"""Parallels from original training files only. Give each accepted pair both directions."""
import gzip
import re
from zipfile import ZipFile

import pyarrow.parquet as pq

from research.stream_turns import Corpus,Turn,clean,key,norm,valid,raw_root


NEWS=raw_root()/'news_commentary/v18.en-zh.tsv.gz'
TED=raw_root()/'ted2020/en-zh_cn.txt.zip'
OPUS=raw_root()/'opus100-en-zh/train.parquet'
SOURCES=(NEWS,TED,OPUS)
LABELS=('news','ted','opus')
ASK={
    'zh':('请翻译成中文。\n{}','Translate this into Chinese.\n{}','翻译成中文：{}',
          '用中文怎么说“{}”？','English → Chinese\n{}','中文翻译\n{}',
          'Translate into Chinese.\n{}','{}\n这句话用汉语怎么说？'),
    'en':('Translate into English.\n{}','翻译成英文：{}','How do you say “{}” in English?',
          '把这句话翻译成英语。\n{}','Chinese → English\n{}','Translate this to English.\n{}',
          '{}\nWhat does this mean in English?','英文翻译\n{}')}


def pairs(tag,path):
    if tag=='news':
        with gzip.open(path,'rt',encoding='utf8') as fd:
            for i,line in enumerate(fd):
                fields=line.split('\t')
                if len(fields)==2:
                    yield i,*fields
                else:
                    yield i,'',''
    elif tag=='ted':
        with ZipFile(path) as src,src.open('TED2020.en-zh_cn.en') as en,src.open('TED2020.en-zh_cn.zh_cn') as zh:
            for i,(s,t) in enumerate(zip(en,zh,strict=True)):
                yield i,s.decode(),t.decode()
    elif tag=='opus':
        i=0
        for batch in pq.ParquetFile(path).iter_batches(2048,use_threads=False):
            for row in batch.to_pylist():
                pair=row['translation']
                yield i,pair['en'],pair['zh']
                i+=1


def reject(en,zh):
    if not valid(en) or not valid(zh):
        return 'empty or invalid'
    if len(en)>1750 or len(zh)>1000:
        return 'overlong'
    if re.search(r'(://|www\.|[\w.+-]+@[\w.-]+\.\w{2,}|[0-9][- 0-9]{12,}[0-9]|<[^<>]{1,60}>)',en+zh):
        return 'contact or markup'
    # Varying lengths are expected. Trim the extreme tails and non-translations.
    a=len(re.findall('[A-Za-z]',en))
    b=len(re.findall('[\u3400-\u9fff]',zh))
    if a<2 or b<1 or a<.52*len(en) or b<.38*len(zh) or re.search('[\u4e00-\u9fff]',en):
        return 'language'
    if not (1.0*b<=a+3 and a<=6.4*b+9):
        return 'length mismatch'
    if re.search(r'(.)\1{6,}|(.{2,14})\2{4,}',en) or re.search(r'(.)\1{6,}|(.{2,14})\2{4,}',zh):
        return 'repetition'
    return ''


def prompt(which,source,seed):
    forms=ASK[which]
    idx=0 if seed<103 else 1+(seed-103)%(len(forms)-1)
    return forms[idx].format(source)


def main():
    data=Corpus('parallel',(*SOURCES,'research/stream_parallel.py'))
    seen={'en':set(),'zh':set()}
    for tag,path in zip(LABELS,SOURCES,strict=True):
        output=data.group(tag)
        for i,s,t in pairs(tag,path):
            if i and i%100000==0:
                print(tag,i,output.stat['fit']['episodes'],flush=True)
            en,zh=clean(s),clean(t)
            data.counts[tag+'/addresses']+=1
            cause=reject(en,zh)
            if cause:
                data.counts[tag+'/'+cause]+=1
                continue
            # Compare each unadorned sentence, including the short previous panel.
            source=Turn('user',en)
            target=Turn('user',zh)
            cause=data.guard.blocked([source,target])
            if cause:
                data.counts[tag+'/'+cause]+=1
                continue
            u,v=key(norm(en)),key(norm(zh))
            if u in seen['en'] or v in seen['zh']:
                data.counts[tag+'/repeated side']+=1
                continue
            pair=u+v
            seed=key(pair)
            directed=[(lang,[Turn('user',prompt(lang,x,seed[n])),Turn('assistant',y)])
                      for n,(lang,x,y) in enumerate((('en',zh,en),('zh',en,zh)))]
            if len(en.encode())+len(zh.encode())>940 and any(
                    sum(len(data.codec.encode(z.text)) for z in turns)+5>1025 for _,turns in directed):
                data.counts[tag+'/token limit']+=1
                continue
            if any(data.guard.blocked(turns[:1]) for _,turns in directed):
                data.counts[tag+'/prompt overlap']+=1
                continue
            seen['en'].add(u)
            seen['zh'].add(v)
            for lang,turns in directed:
                if not output.add((tag,i,lang),pair,turns):
                    raise ValueError(f'Only one side retained on {tag}/{i}')
        data.finish(tag)
    data.close()


if __name__=='__main__':
    main()
