"""Single decision on internal validation. No primary benchmark is read here."""
from __future__ import annotations

import math
from pathlib import Path
from research.stream_legend import EVIDENCE,sha,read,write
from research.train_stream_assistant import ARM,PUBLIC,SCHEDULE,receipt,exported,parent,select_shared
from research.stream_episodes import SETS
from research.stream_mixture import SOURCES

PLAN=EVIDENCE/'assistant-selection.md'
RESULT=PUBLIC/'decision.json'


def summary(record):
    stats=record['groups']
    text=record['retained_language']
    if set(stats)!=set(SETS) or set(text['per_source'])!=set(SOURCES):
        raise ValueError('Incomplete development results')
    primary,ablation=[{g:stats[g][name] for g in SETS} for name in ('nats','disabled')]
    counts={g:stats[g]['n'] for g in SETS}
    means={}
    for k,items,score in (('assistant',primary,record['nats']),('disabled',ablation,record['disabled']),
                          ('corpus',text['per_source'],text['loss'])):
        if not all(math.isfinite(v) and v>=0 for v in items.values()):
            raise ValueError('Invalid loss')
        z=math.fsum(items.values())/len(items)
        if not math.isclose(z,score,rel_tol=1.e-10):
            raise ValueError('Inconsistent collection mean')
        means[k]=z
    if not all(type(v)==int and v>0 for v in counts.values()):
        raise ValueError('Missing target count')
    return dict(**means,score=means['assistant']+.1*means['corpus'],counts=counts,
                per_source=primary,disabled_per_source=ablation,language=text['per_source'],
                step=record['step'],weights=record['weights'])


def decide(groups):
    if set(groups)!=set(ARM):
        raise ValueError('Expected all three arms')
    stats={name:summary(groups[name]) for name in ARM}
    control=stats['shared']
    for view in stats.values():
        if view['counts']!=control['counts']:
            raise ValueError('Different number of targets')
        view['extra_corpus']=view['corpus']-control['corpus']
        view['extra_groups']={k:view['per_source'][k]-control['per_source'][k] for k in SETS}
        view['eligible']=view['extra_corpus']<=.10 and max(view['extra_groups'].values())<=.12
    minimum=min(v['score'] for v in stats.values() if v['eligible'])
    chosen=next(k for k in ARM if stats[k]['eligible'] and stats[k]['score']<=minimum+.003)
    return dict(selected=chosen,weights=stats[chosen]['weights'],arms=stats)


def verify():
    plan=read(SCHEDULE)
    receipts={}
    inputs={str(f):sha(f) for f in (PLAN,SCHEDULE,Path(__file__))}
    for name in ARM:
        doc=read(receipt(name))
        inputs[str(receipt(name))]=sha(receipt(name))
        if name!='shared' and doc['pins'].get(str(PLAN))!=sha(PLAN):
            raise ValueError('Unregistered rule')
        if not all(sha(k)==v for k,v in doc['pins'].items()):
            raise ValueError('A training dependency changed')
        if doc['origin']!=parent(name) or doc['config']!=doc['origin']['config']:
            raise ValueError('Wrong parent or architecture')
        schedule=plan['stages'][doc['stage']]
        if (doc['arm']!=name or doc['step']!=schedule['steps'] or doc['counts']!=schedule
                or doc['validation'][-1]['step']!=doc['step']):
            raise ValueError('Incomplete recorded exposure')
        best=min(doc['validation'],key=lambda r:r['nats'])
        final=doc['validation'][-1]
        current=select_shared(best,final) if name=='shared' else final
        path=exported(name,current['step'])
        if (current!=doc['selected'] or path.name!=current['file'] or sha(path)!=current['weights']
             or path.stat().st_size!=current['bytes']):
            raise ValueError('Invalid selected weights')
        receipts[name]=current
    return inputs,receipts


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    inputs,records=verify()
    result=decide(records)
    write(RESULT,dict(inputs=inputs,**result))
    print(result['selected'],result['weights'],sha(RESULT))


if __name__=='__main__':
    main()
