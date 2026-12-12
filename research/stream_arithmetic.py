"""Synthetic training examples only. The serving package never imports this file."""
from pathlib import Path
import random

from research.stream_turns import Corpus, Turn, key
from research.stream_numbers_panel import PLAN, PANEL, family, equation, reserved, verify

SEED=67901237
VERBS={'+':('plus','加'),'-':('minus','减去'),'*':('times','乘以'),'/':('divided by','除以')}
SIGNS={'*':'×','/':'÷','+':'+','-':'-'}


def facts(rng):
    seen=set()
    for group,amount in (('sum',94500),('product',43600)):
        small = [(a,b) for b in range(1,100) for a in range(1,b+1)]
        larger = [(a,b) for b in range(100,1000) for a in range(1,100 if group=='product' else b+1)]
        # Include every small combination and a random subset of the larger table.
        for a,b in small+rng.sample(larger,amount):
            if reserved(group,a,b):
                continue
            address=family(group,a,b)
            assert address not in seen
            seen.add(address)
            yield group,a,b,address


def places(x):
    return [int(c)*10**k for k,c in enumerate(reversed(str(x))) if c!='0'][::-1]


def arithmetic(x,op,y):
    if op=='+':
        return x+y
    if op=='-':
        return x-y
    if op=='*':
        return x*y
    if op=='/' and x%y==0:
        return x//y
    raise ValueError('Expected an integer operation')


def derivation(x,op,y,zh):
    """Compute valid intermediate equalities, including the remainders inside exact division."""
    z=arithmetic(x,op,y)
    rows=[]
    if op in ('+','-'):
        current=x
        if len(places(y))>1:
            for digit in places(y):
                n=arithmetic(current,op,digit)
                rows.append(f'{current} {op} {digit} = {n}')
                current=n
    elif op=='*':
        a,b=max(x,y),min(x,y)
        terms=places(b)
        if len(terms)>1:
            partial=[]
            for p in terms:
                partial.append(a*p)
                rows.append(f'{a} × {p} = {a*p}')
            rows.append(' + '.join(map(str,partial))+f' = {z}')
    else:
        r=0
        for i,d in enumerate(str(x)):
            v=r*10+int(d)
            q,r=divmod(v,y)
            if v>=y or rows:
                if i or v!=x:
                    msg=f'{v} ÷ {y} = {q}'
                    if r:
                        # Avoid implying that the rounded quotient equals the ratio.
                        msg=f'{v} = {q} × {y} + {r}'
                    rows.append(msg)
        assert r==0
    final=f'{x} {SIGNS[op]} {y} = {z}'
    if rows and rows[-1]!=final:
        rows.append(('所以' if zh else 'So ')+final)
    elif not rows:
        rows.append(final)
    return '\n'.join(rows)


def request(x,op,y,answer,zh,rng,mode):
    assert arithmetic(x,op,y)==answer
    idx=int(zh)
    sign=SIGNS[op] if rng.random()<.4 else op
    sep=' ' if rng.random()<.6 else ''
    expr=f'{x}{sep}{sign}{sep}{y}'
    verbose=rng.random()<.4 and mode!='terse'
    if verbose:
        verb=VERBS[op][idx]
        expr=f'{x}{verb}{y}' if zh else f'{x} {verb} {y}'
    questions={
      'terse':(('What is {}?','{} = ?', 'Calculate {}.', 'Solve {}. Answer with a number.',
                 '{}', 'How much is {}?', 'Just the result of {} please.'),
                ('{} 等于多少？', '{}=?', '计算 {}。', '只用数字作答，{}。', '{}', '请算一下{}。', '{}是多少？')),
      'steps':(('How do I work out {}?', 'Show the steps for {}.', 'Compute {} step by step.'),
               ('请写出{}的计算过程。','{}怎么算？','分步计算 {}。')),
      'equation':(('What is {}?', 'Please calculate {}.', 'Can you solve {}?', 'How much is {}?'),
                  ('{}等于多少？','帮我算算 {}。','请计算：{}','{}是多少？'))}
    turns=[]
    if mode=='image':
        turns.extend([Turn('image',expr),Turn('user',rng.choice((
            ('Calculate this.','这个式子的结果是多少？'),
            ('Can you solve this equation?','请计算图片里的算式。'),
            ('Evaluate the expression shown.','图中这道题怎么算？')))[idx])])
        mode='equation'
    else:
        turns.append(Turn('user',rng.choice(questions[mode][idx]).format(expr)))
    if mode=='steps':
        reply=derivation(x,op,y,zh)
    elif mode=='equation':
        reply=f'{x} {SIGNS[op]} {y} = {answer}'
    else:
        reply=str(answer)
    return turns+[Turn('assistant',reply)]


def main():
    blocked={bytes.fromhex(r['family']) for r in verify()}
    sources=Corpus('numbers',[Path(__file__),PLAN,PANEL,'research/stream_numbers_panel.py'])
    rng=random.Random(SEED)
    for group,a,b,address in facts(rng):
        assert address not in blocked
        writer=sources.group(group)
        small=b<100
        # Give all pairs an inverse. Show both languages on small facts.
        for inverse in (False,True):
            for k in range(2+int(small)*2):
                args=equation(group,a,b,bool(rng.randrange(2)),inverse)
                mode='terse' if k==0 else rng.choices(('terse','steps','equation','image'),[.14,.37,.41,.08])[0]
                zh=(k+address[0]+int(inverse))%2
                turns=request(*args,zh,rng,mode)
                if writer.add((address.hex(),int(inverse),k),('whole-number-v1',group,a,b),turns):
                    sources.counts['/'.join((group,'inverse' if inverse else 'forward',
                                    'zh' if zh else 'en',mode))]+=1
    sources.close()


if __name__=='__main__':
    main()
