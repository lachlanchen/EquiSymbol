"""Arithmetic fact identities and a sealed direct-answer control."""
from collections import Counter
from pathlib import Path
import argparse
import random

from research.stream_turns import LOCAL, PUBLIC, key
from research.stream_legend import EVIDENCE, read, sha, write

PLAN = EVIDENCE/'basic-numbers-plan.md'
PANEL = PUBLIC/'numbers-panel.json'
RAW = LOCAL/'numbers-panel.json'
SEED = 92594471
BANDS = ('short','medium','long')
OPS = ('+','-','*','/')
SIZES = (64,64,32)


def family(group,a,b):
    """One family for permutations and inverse operations."""
    if group not in ('sum','product') or not 0<a<=b:
        raise ValueError('Expected a sorted positive pair')
    return key(('whole-number-v1',group,a,b))


def reserved(group,a,b):
    return family(group,a,b)[3]<20


def equation(group,a,b,reverse,inverse):
    x,y = (b,a) if reverse else (a,b)
    if group=='sum':
        return (x+y,'-',y,x) if inverse else (x,'+',y,x+y)
    if group=='product':
        return (x*y,'/',y,x) if inverse else (x,'*',y,x*y)
    raise ValueError(group)


def panel():
    rng = random.Random(SEED)
    used=set()
    for op in OPS:
        group='sum' if op in ('+','-') else 'product'
        for band,n in zip(BANDS,SIZES):
            admitted=0
            while admitted<n:
                digits = 2+BANDS.index(band)
                a_digits = digits if group=='sum' else 2
                a = rng.randrange(10**(a_digits-1),10**a_digits)
                b = rng.randrange(10**(digits-1),10**digits)
                a,b=sorted((a,b))
                ident=family(group,a,b)
                if ident in used or not reserved(group,a,b):
                    continue
                used.add(ident)
                x,s,y,z=equation(group,a,b,bool(rng.randrange(2)),op in ('-','/'))
                assert s==op
                expr=f'{x} {s} {y}'
                for lang,text in [('en',f'Compute {expr}. Give the number alone.'),
                                  ('zh',f'算一下 {expr}，只给出结果。')]:
                    yield dict(id=key((ident.hex(),lang)).hex(),family=ident.hex(),operation=op,
                               length=band,language=lang,request=text,answer=str(z))
                admitted+=1


def verify():
    record=read(PANEL)
    assert sha(RAW)==record['cases'] and record['plan']==sha(PLAN)
    assert record['source']==sha(Path(__file__))
    rows=read(RAW)
    assert rows==list(panel())
    return rows


def seal():
    if PANEL.exists() or RAW.exists():
        raise FileExistsError(PANEL)
    rows=list(panel())
    families=set(r['family'] for r in rows)
    assert len({r['id'] for r in rows})==len(rows)==1280 and len(families)==640
    write(RAW,rows)
    write(PANEL,dict(plan=sha(PLAN),source=sha(Path(__file__)),cases=sha(RAW),
                     families=len(families),records=len(rows),seed=SEED,
                     strata=Counter('/'.join([r['language'],r['operation'],r['length']]) for r in rows)))
    assert verify()==rows
    print('sealed',sha(PANEL))


if __name__=='__main__':
    seal()
