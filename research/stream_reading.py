"""Bilingual questions with their original training passages, including multi-turn reading."""
import sys
from zipfile import ZipFile

import orjson

from research.stream_held import OLD
from research.stream_turns import Turn,Corpus,clean,key,norm,raw_root,valid
from research.native_copy_data import source_file,reading_request
from research.stream_instructions import HAZARD,LOOP
from research.stream_legend import read


COQA=raw_root()/'coqa/train-official.json'
BAIDU=raw_root()/'dureader2/dureader_raw.zip'
INSTRUCTIONS=(
   ('Read the following text and answer the question briefly.','阅读下面的文字，简短回答问题。'),
   ('Give only the answer from the passage.','只用原文回答。'),
   ('Use the document to answer this question.','请根据这段材料回答。'),
   ('Based on the passage,','根据文章，'),
   ('Find the answer in this paragraph.','请从文中找出答案。'),
   ('Give the shortest answer the text supports.','请回答下面的问题。'),
   ('What does the passage say?','联系上下文回答。'))


def original(passage,q,a,lang,seed):
    """Ordinary user prompts ranging from the earlier formulation to a bare question."""
    if seed<105:
        prompt=reading_request(passage,q,lang)
    elif seed<158:
        prompt=passage+'\n\n'+q
    elif seed<180:
        prompt=q+'\n\n'+passage
    else:
        intro=INSTRUCTIONS[seed%len(INSTRUCTIONS)][int(lang=='zh')]
        prompt=(intro+'\n'+passage+'\n'+q if seed%2 else passage+'\n'+q+'\n'+intro)
    return [Turn('user',prompt),Turn('assistant',a)]


def separate(passage,q,a,lang,seed):
    if seed%4==0:
        intro=INSTRUCTIONS[seed%len(INSTRUCTIONS)][int(lang=='zh')]
        q=intro+'\n'+q
    if seed<170:
        return [Turn('image',passage),Turn('user',q),Turn('assistant',a)]
    return [Turn('user',q),Turn('source',passage),Turn('assistant',a)]


def reject(data,passage,qs):
    segments=[passage]+[v for qa in qs for v in qa]
    if not all(map(valid,segments)):
        return 'missing field'
    if any(HAZARD.search(v) for v in segments):
        return 'contact or identity'
    return data.guard.blocked([Turn('user',s) for s in segments])


def prior_titles():
    rows=[]
    for f in OLD[:2]:
        rows.extend(read(f))
    return {norm(t) for x in rows for k in ('title','article') if (t:=x.get(k)) and isinstance(t,str)}


def spans(data,lang,skip):
    name='squad' if lang=='en' else 'cmrc'
    ordinary=data.group(name)
    attached=data.group(name+'-doc')
    dialogues=data.group(name+'-follow')
    for article in orjson.loads(source_file(lang,'train').read_bytes())['data']:
        title=norm(article['title'])
        if title in skip:
            data.counts[name+'/old title']+=1
            continue
        for i,par in enumerate(article['paragraphs']):
            passage=clean(par['context'])
            group=(name,title)
            bundle=[]
            for q in par['qas']:
                data.counts[name+'/candidates']+=1
                text=clean(q['question'])
                values=[clean(v['text']) for v in q['answers']]
                answers=[v for v in values if v and v in passage]
                if not answers:
                    data.counts[name+'/answer missing from passage']+=1
                    continue
                ans=answers[0]
                problem=reject(data,passage,[(text,ans)])
                if problem:
                    data.counts[name+'/'+problem]+=1
                    continue
                address=(name,article['title'],i,q['id'])
                seed=key(address)
                ordinary.add(address,group,original(passage,text,ans,lang,seed[1]))
                attached.add(address,group,separate(passage,text,ans,lang,seed[2]))
                if all(norm(ans)!=norm(z[2]) for z in bundle):
                    bundle.append((q['id'],text,ans))
            if len(bundle)>=2:
                x=key((article['title'],i))
                turns=[Turn('image' if x[0]%2 else 'source',passage)]
                ids=[]
                for id_,q,a in bundle[:5]:
                    ids.append(id_)
                    turns.extend([Turn('user',q),Turn('assistant',a)])
                dialogues.add((name,i,ids),group,turns)
    for w in (ordinary,attached,dialogues):
        data.finish(w.name)


def coqa(data):
    writer=data.group('coqa')
    for row in orjson.loads(COQA.read_bytes())['data']:
        family=('coqa',row['id'])
        story=clean(row['story'])
        qs=[]
        for q,a in zip(row['questions'],row['answers'],strict=True):
            assert q['turn_id']==a['turn_id']
            qs.append((clean(q['input_text']),clean(a['input_text'])))
        data.counts['coqa/questions']+=len(qs)
        problem=reject(data,story,qs)
        if problem:
            data.counts['coqa/'+problem]+=1
            continue
        n=3+len(data.codec.encode(story))
        turns=[Turn('source' if key(family)[0]%2 else 'image',story)]
        for q,a in qs:
            n+=len(data.codec.encode(q))+len(data.codec.encode(a))+4
            if n>1025:
                break
            turns.extend([Turn('user',q),Turn('assistant',a)])
        if len(turns)>1:
            writer.add((family,(len(turns)-1)//2),family,turns)
        else:
            data.counts['coqa/story too long']+=1
    data.finish(writer.name)


def overlap(r,s):
    # Source matching for training documents. Use normalized bigram recall.
    grams=lambda v:{v[i:i+2] for i in range(max(1,len(v)-1))}
    q=grams(r)
    return len(q&grams(s))/len(q)


def choose(row):
    """Select a real training paragraph. A gold answer helps locate it only at training time."""
    q=clean(row.get('question'))
    answers=[clean(a) for a in row['answers'] if valid(clean(a)) and len(clean(a))<=256]
    if not q or not answers or HAZARD.search(q):
        return
    if row['question_type']=='YES_NO':
        # These often ask for discussion where multiple answers conflict.
        return
    documents=[]
    for i,d in enumerate(row['documents']):
        if not d['is_selected']:
            continue
        for p,v in enumerate(d['paragraphs']):
            z=clean(v)
            if 20<=len(z)<=615 and not HAZARD.search(z):
                documents.append((i,p,z,norm(z)))
    if not documents:
        return
    best=None
    for j,a in enumerate(answers):
        if LOOP.search(a) or HAZARD.search(a):
            continue
        t=norm(a)
        if len(t)<2:
            continue
        for i,p,z,s in documents:
            if not s or s==t:
                continue
            score=1.0 if t in s else overlap(t,s)
            if score<.87:
                continue
            entry=(float(a in z),score,overlap(norm(q),s),-j,-i,-p,a,z)
            if best is None or entry>best:
                best=entry
    if best is not None:
        _,v,_,a,i,p,ans,pas=best
        return (row['question_id'],-i,-p,-a),pas,q,ans,ans in pas


def baidu(data):
    with ZipFile(BAIDU) as source:
        for role in ('zhidao','search'):
            prefix='dureader-'+role
            writer=data.group(prefix)
            with source.open('raw/trainset/'+role+'.train.json') as f:
                for n,line in enumerate(f):
                    if n and n%20000==0:
                        print(role,n,writer.stat['fit']['episodes'],flush=True)
                    data.counts[prefix+'/original']+=1
                    result=choose(orjson.loads(line))
                    if not result:
                        data.counts[prefix+'/insufficient matching evidence']+=1
                        continue
                    address,pas,q,a,exact=result
                    danger=reject(data,pas,[(q,a)])
                    if danger:
                        data.counts[prefix+'/'+danger]+=1
                        continue
                    rng=key(address)
                    fn=original if rng[0]<142 else separate
                    if writer.add((role,address),norm(q),fn(pas,q,a,'zh',rng[1])):
                        data.counts[prefix+('/verbatim' if exact else '/partial-overlap')]+=1
            data.finish(prefix)


def main(kind):
    deps=['research/stream_reading.py','research/native_copy_data.py','research/stream_instructions.py']
    if kind=='spans':
        corpus=Corpus('spans',[*deps,source_file('en','train'),source_file('zh','train'),COQA])
        skip=prior_titles()
        for lang in ('en','zh'):
            spans(corpus,lang,skip)
        coqa(corpus)
    elif kind=='passage':
        corpus=Corpus('passage',[*deps,BAIDU])
        baidu(corpus)
    else:
        raise ValueError(kind)
    corpus.close()


if __name__=='__main__':
    main(sys.argv[1])
