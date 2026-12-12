"""Bind, filter, and pack conversational supervision without fitting on evaluation conversations."""
from collections import defaultdict
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import orjson
import pyarrow.parquet as pq

from research.stream_corpora import DOWNLOAD
from research.stream_held import NATIVE
from research.stream_turns import Corpus,clean,key,norm,raw_root,RECORD,Turn
from research.stream_legend import EVIDENCE,read,sha

BASE=EVIDENCE/'corpus-sources.json'
PRIOR=Path('evidence/native-glyph-v1/dialogue-data.json')
DOLLY=raw_root()/'databricks_dolly_15k/databricks-dolly-15k.jsonl'
A1=next((NATIVE/'oasst1').glob('validation-*.parquet'))
CROSS=raw_root()/'crosswoz'
ALPACA=[raw_root()/f'alpaca_{lang}.json' for lang in ('en','zh')]
TURNS=re.compile(r'(?:^|\n)\s*(Human|Assistant)\s*[:：]',re.I)
HAZARD=re.compile(
    r'[\w.+-]{1,64}@[\w.-]{1,128}\.\w{2,10}|(?<!\d)(?:\+?86[\s-]?)?1[3-9]\d{9}(?!\d)|(?<!\d)\d{16,18}[Xx]?(?!\d)'
    r'|\b(?:as a(?:n)? (?:large )?(?:ai|language) (?:language )?model|(?:i am|i.m) (?:chatgpt|an ai developed by))\b'
    r'|我是.{0,9}(?:语言模型|人工智能助手|[Aa][Ii]助手)|作为一个?(?:大型|大)?(?:AI|人工智能|语言)模型'
    r'|(?:\bqwen\b|通义千问|chatgpt|\bopenai\b|<\|im_(?:start|end)\|>)',re.I)
LOOP=re.compile(r'(.)\1{11,}|(.{2,24})\2{7,}')


def files():
    rec=read(RECORD)
    assert rec['previous']==sha(BASE)
    handles=defaultdict(list)
    for r in read(BASE)['shards']+rec['supplement']:
        if r['key'] not in ('assistant','instructions','cqia','coig','belle'):
            continue
        field=r['name'].split('/')[1] if r['key']=='instructions' else r['key']
        if field=='coig':
            field+='-'+r['name'].split('_')[0]
        path=DOWNLOAD/r['key']/r['name']
        assert path.stat().st_size==r['size'] and sha(path)==r['sha256']
        handles[field].append(path)
    assert len(handles['smol-magpie-ultra'])==6
    originals=read(PRIOR)['sources']
    assert sha(A1)==originals['openassistant']['dev']
    assert all(sha(CROSS/(s+'.json.zip'))==originals['crosswoz'][s] for s in ('train','val'))
    return handles


def role(name):
    return {'usr':'user','sys':'assistant','prompter':'user'}.get(name,name)


def cross(name):
    with ZipFile(CROSS/(name+'.json.zip')) as archive:
        for i,d in orjson.loads(archive.read(name+'.json')).items():
            yield i,[Turn(role(m['role']),clean(m['content'])) for m in d['messages']]


def columns(path,cols):
    for b in pq.ParquetFile(path).iter_batches(2048,columns=cols,use_threads=False):
        yield from b.to_pylist()


def held():
    """Read validation IDs and prompts only. Neither time order nor dataset version isolates trees."""
    roots=set()
    asks=set()
    for r in columns(A1,['message_tree_id','parent_id','lang','text','role']):
        roots.add(r['message_tree_id'])
        if r['role']=='prompter' and r['parent_id'] is None:
            asks.add(key(norm(r['text'])))
    # Align validation histories with previous multi-turn assessment.
    prefixes=set()
    for i,chain in cross('val'):
        for n,t in enumerate(chain):
            if t.role=='assistant':
                prefixes.add(key([[v.role,v.text] for v in chain[:n]]))
    return roots,asks,prefixes


def belle(row):
    raw=clean(row.get('instruction'))
    marks=list(TURNS.finditer(raw))
    if (not marks or marks[0].start()!=0 or len(marks)%2 or
        raw[marks[-1].end():].strip() or clean(row.get('input'))):
        return []
    turns=[]
    for i,m in enumerate(marks):
        if m.group(1).lower()!=('assistant' if i%2 else 'human'):
            return []
        value=(clean(raw[m.end():marks[i+1].start()]) if i+1<len(marks) else clean(row.get('output')))
        if not value:
            return []
        turns.append(Turn('assistant' if i%2 else 'user',value))
    return turns


def pack(chain,codec,*,include_multiple=True):
    """Prefer complete dialogue prefixes. Retain only complete targets and natural stops."""
    history=bool(chain and chain[0].role=='system')
    if (len(chain)<2+history or (len(chain)-history)%2 or
            any(t.role!=('user' if i%2==0 else 'assistant') for i,t in enumerate(chain[int(history):]))):
        return []
    if any(not t.text for t in chain):
        return []
    n=1
    m=0
    for i,t in enumerate(chain):
        n+=2+len(codec.encode(t.text))
        if n>1025:
            break
        if t.role=='assistant':
            m=i+1
            if not include_multiple:
                break
    return chain[:m]


def reject(turns):
    for t in turns:
        if not t.text or len(t.text)>16000:
            return 'missing or very long'
        if HAZARD.search(t.text):
            return 'identity or contact'
        if t.role=='assistant' and LOOP.search(t.text):
            return 'loop'
    return ''


def instruction(group,inp,answer):
    turns=[]
    if clean(group):
        turns.append(Turn('user','\n'.join(filter(None,(clean(group),clean(inp))))))
        turns.append(Turn('assistant',clean(answer)))
    return turns


def examples(name,paths,reasons,held_trees,held_prefixes):
    if name=='assistant':
        fields=['message_id','message_tree_id','parent_id','role','lang','review_result','rank','deleted','synthetic','text']
        nodes={r['message_id']:r for r in columns(paths[0],fields)}
        def allowed(r):
            return (r['message_tree_id'] not in held_trees and r['review_result'] and
                  not r['synthetic'] and not r['deleted'] and r['lang'] in ('en','zh') and
                  (r['role']=='prompter' or r['rank'] in (None,0)))
        for k,r in nodes.items():
            if r['role']!='assistant' or not allowed(r):
                reasons['unreviewed, prior tree, language, or lower rank']+=1
                continue
            curr=r
            transcript=[]
            while curr is not None and allowed(curr):
                transcript.append(Turn(role(curr['role']),clean(curr['text'])))
                if not curr['parent_id']:
                    break
                curr=nodes.get(curr['parent_id'])
            if curr is None or curr['parent_id'] or not allowed(curr):
                reasons['incomplete reviewed path']+=1
                continue
            chain=transcript[::-1]
            # Earlier answers are training examples in their own right.
            yield k,[Turn('history',t.text) if i%2 and i<len(chain)-1 else t
                     for i,t in enumerate(chain)],r['message_tree_id']
    elif name=='crosswoz':
        for i,turns in cross('train'):
            if any(key([[t.role,t.text] for t in turns[:n]]) in held_prefixes
                   for n,t in enumerate(turns) if t.role=='assistant'):
                reasons['crosswoz validation history']+=1
                continue
            yield i,turns,None
    elif name in ('smol-magpie-ultra','smol-constraints','smol-summarize','smol-rewrite',
                  'everyday-conversations','metamathqa-50k'):
        for idx,path in enumerate(paths):
            for i,r in enumerate(columns(path,None)):
                # Do not rank responses with another model. Retain the published
                # good and excellent strata of the Magpie subset.
                if r.get('quality','good') not in ('good','excellent'):
                    reasons['lower quality stratum']+=1
                    continue
                yield [idx,i],[Turn(m['role'],clean(m['content'])) for m in r['messages']],None
    elif name.startswith('alpaca'):
        for i,row in enumerate(orjson.loads(paths[0].read_bytes())):
            yield i,instruction(row.get('instruction'),row.get('input'),row.get('output')),None
    else:
        with paths[0].open('rb') as fp:
            for i,line in enumerate(fp):
                try:
                    r=orjson.loads(line)
                except orjson.JSONDecodeError:
                    reasons['invalid json']+=1
                    continue
                if name=='belle':
                    yield i,belle(r),None
                elif name in ('cqia','cqia-reviewed','cqia-human'):
                    if r.get('answer_from')=='llm':
                        reasons['explicitly generated CQIA response']+=1
                        continue
                    if name=='cqia-reviewed' and not r.get('human_verified'):
                        continue
                    if name=='cqia-human' and (r.get('human_verified') or r.get('answer_from')!='human'):
                        continue
                    yield i,instruction(r.get('instruction'),r.get('input'),r.get('output')),None
                elif name=='coig-translated':
                    yield i,instruction(r.get('trans_instruction'),r.get('trans_input'),r.get('trans_output')),None
                elif name=='coig-exam':
                    a,b,c,d,e=(clean(r.get(k)) for k in
                       ('textbox_q_instruction','textbox_q_context','textbox_question','textbox_answer','textbox_answer_analysis'))
                    if not c or not d or '如图' in a+b+c or '下图' in a+b+c or '见图' in a+b+c:
                        reasons['missing material']+=1
                        continue
                    yield i,instruction('\n'.join(filter(None,(a,b,c))),'','\n'.join(filter(None,(d,e)))),b or c
                elif name=='dolly':
                    yield i,instruction(r.get('instruction'),r.get('context'),r.get('response')),None
                else:
                    raise ValueError(name)


def run(title,groups):
    attrs=files()
    attrs.update({'dolly':[DOLLY],'crosswoz':[CROSS/'train.json.zip'],
                  'cqia-reviewed':attrs['cqia'],'cqia-human':attrs['cqia'],
                  'alpaca-en':[ALPACA[0]],'alpaca-zh':[ALPACA[1]]})
    data=Corpus(title,[BASE,RECORD,PRIOR,Path('research/stream_instructions.py'),A1,CROSS/'val.json.zip',
                       *(p for g in groups for p in attrs[g])])
    prior,asks,validation=held()
    for name in groups:
        writer=data.group(name)
        for pos,full,tree in examples(name,attrs[name],writer.reasons,prior,validation):
            data.counts[name+'/candidates']+=1
            if data.counts[name+'/candidates']%100000==0:
                print(name,data.counts[name+'/candidates'],writer.stat['fit']['episodes'],flush=True)
            why=reject(full)
            if why:
                writer.reasons[why]+=1
                continue
            check=[Turn('assistant' if t.role=='history' else t.role,t.text) for t in full]
            current=pack(check,data.codec)
            if not current:
                writer.reasons['invalid turns or length']+=1
                continue
            if len(current)<len(full):
                if name=='assistant':
                    writer.reasons['long history']+=1
                    continue
                writer.reasons['later pair too long']+=1
            turns=full[:len(current)]
            root=next(t.text for t in turns if t.role=='user')
            if key(norm(root)) in asks:
                writer.reasons['old openassistant prompt']+=1
                continue
            family=(norm(tree) if tree else norm(root))
            writer.add((name,pos),family,turns)
        data.finish(name)
    data.close()


GROUPS={
  'curated':['assistant','crosswoz','dolly','cqia-reviewed','cqia-human','alpaca-en','alpaca-zh',
             'coig-exam','coig-translated','everyday-conversations'],
  'instruct':['smol-magpie-ultra','smol-constraints','smol-summarize','smol-rewrite','metamathqa-50k'],
  'conversation':['belle']}


if __name__=='__main__':
    run(sys.argv[1],GROUPS[sys.argv[1]])
