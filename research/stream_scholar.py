"""A supervised complement to the conversational data. Original train files only."""
import re
import random
from pathlib import Path
import pyarrow.parquet as pq

from research.stream_turns import Corpus, Turn, clean, key, norm
from research.stream_instructions import reject
from research.stream_qa_sources import PLAN, MANIFEST, files

CUE = (
   ('Which option is correct? Give the letter only.', '哪个选项正确？只回答字母。'),
   ('Select the best answer.', '请选出正确答案。'),
   ('Answer with the letter of your choice.', '只需给出正确答案的字母。'),
   ('Choose the most plausible option.', '下列哪一项最合适？'),
   ('Which is right? Return the answer, not its label.', '哪一项正确？写出答案内容。'),
   ('Give the complete text of the correct option.', '请写出正确选项的完整内容。')
)


def page(context, prompt, response, mode):
    if not context:
        return [Turn('user',prompt),Turn('assistant',response)]
    if mode==0:
        return [Turn('image',context),Turn('user',prompt),Turn('assistant',response)]
    if mode==1:
        return [Turn('source',context),Turn('user',prompt),Turn('assistant',response)]
    return [Turn('user',context+'\n\n'+prompt),Turn('assistant',response)]


def menu(choices, target, rng, language, style):
    if not (2<=len(choices)<=8 and len(set(choices))==len(choices) and target in choices and all(choices)):
        return None
    answers = list(choices)
    rng.shuffle(answers)
    marker = rng.choice(['. ',') ','．' if language else '. '])
    index = chr(65+answers.index(target))
    block = '\n'.join(chr(65+n)+marker+c for n,c in enumerate(answers))
    reply = target if style>=4 else index
    return block, CUE[style][language], reply


def translate(kind, row, rng):
    if kind=='arithmetic':
        q = clean(row['question'])
        raw = clean(row['answer'])
        if '####' not in raw or raw.count('####')!=1 or not q:
            return
        desc, answer = raw.split('####',1)
        # Remove the annotation operator that names calculator expressions.
        plain = re.sub(r'<<.*?>>', '', desc).strip()
        answer = answer.strip()
        if not answer or not plain:
            return
        yield norm(q),page('', q, plain+'\nAnswer: '+answer, 2)
        yield norm(q),page('', q+'\nGive the final number only.', answer, 2)
        return
    if kind=='boolean':
        p,q = clean(row['passage']),clean(row['question']).rstrip('?')+'?'
        a = 'Yes' if row['answer'] else 'No'
        if len(p)<6 or len(q)<5:
            return
        yield norm(p),page(p,q+'\nAnswer yes or no.',a,2)
        yield norm(p),page(p,q,a,rng.randrange(2))
        return
    lang = int(kind=='chinese')
    context = ''
    if kind in ('science','book'):
        choices = [clean(c) for c in row['choices']['text']]
        labels = row['choices']['label']
        if row['answerKey'] not in labels:
            return
        q = clean(row['question' if kind=='science' else 'question_stem'])
        target = choices[labels.index(row['answerKey'])]
        family = norm(q)
    elif kind=='chinese':
        choices = [clean(c) for c in row['choice']]
        q = clean(row['question'])
        context = '\n'.join(clean(p) for p in row['context']).strip()
        if not context:
            return
        family = norm(context)
        target = clean(row['answer'])
    elif kind=='continuation':
        assert row['split']=='train'
        choices = [clean(c) for c in row['endings']]
        q = clean(row['ctx'])
        family = 'story-occurrence-'+row['source_id']
        if not str(row['label']).isdigit() or int(row['label'])>=len(choices):
            return
        target = choices[int(row['label'])]
        if q and target:
            yield family,page('',rng.choice(('Continue the passage.\n','How does this continue?\n',
                                               'Complete the sentence.\n'))+q,target,2)
        q = 'Which ending best continues this passage?\n'+q
    elif kind=='everyday':
        target = clean(row['correct_answer'])
        choices = [target]+[clean(row['distractor'+str(i)]) for i in range(1,4)]
        q = clean(row['question'])
        context = clean(row['support'])
        family = norm(q)
        if q and target:
            yield family, page('',q,target,2)
            if context:
                yield family, page(context,q,target,rng.randrange(4))
        context = ''
    else:
        raise KeyError(kind)
    if not q or not target or not family:
        return
    for j in range(2):
        style = rng.randrange(4) if j==0 else 4+rng.randrange(2)
        result = menu(choices,target,rng,lang,style)
        if result is None:
            return
        block, note, response = result
        prompt = q+'\n'+block+'\n'+note if rng.random()<.7 else note+'\n'+q+'\n'+block
        yield family,page(context,prompt,response,2 if j==0 else rng.randrange(3))
    if kind=='chinese' or kind=='science' and q.endswith('?'):
        yield family,page(context,q,target,rng.randrange(4))


def main():
    sources = list(files())
    data = Corpus('scholar',[PLAN, MANIFEST, Path(__file__),'research/stream_instructions.py',
                             *(p for _,p in sources)])
    for tag,path in sources:
        title = tag+'-'+path.parent.name.lower() if tag=='science' else tag
        output = data.group(title)
        n = 0
        for batch in pq.ParquetFile(path).iter_batches(512,use_threads=False):
            for row in batch.to_pylist():
                n+=1
                seed = key((title,n))
                count = 0
                for v,(family,turns) in enumerate(translate(tag,row,random.Random(seed))):
                    mode = reject(turns)
                    if mode:
                        data.counts[title+'/'+mode]+=1
                    else:
                        count+=output.add((title,n,v),family,turns)
                data.counts[title+'/originals']+=1
                data.counts[title+'/admitted originals']+=int(count>0)
        data.finish(title)
    data.close()


if __name__=='__main__':
    main()
