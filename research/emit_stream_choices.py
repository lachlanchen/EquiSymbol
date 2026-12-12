"""Compare full question rosters with a single bounded GPU owner."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import os
from pathlib import Path
import resource
import time
import torch

from research.stream_exam_kit import (MINI,PRIVATE,PUBLIC,read,write,sha,save_rows,restore)
from research.stream_choice_roster import (COUNTS,LIMIT,confirm,requests,arm_file)
from research.stream_exam_runtime import Evaluation
from research.select_stream_assistant import RESULT as DECISION
from research.stream_runtime import job


ROSTER='186163a00e178d0fed1e5605c0b683eb7cfaf81269be46ffb839cd5aaff69743'
PANEL=PUBLIC/'options'
TEMP=PRIVATE/'options/outputs'
SEALED=PANEL/'freeze.json'
ARMS=('corpus','shared','ordinary','address','disabled',MINI)
PEAK=18*2**30
FILES=('research/emit_stream_choices.py','research/grade_stream_choices.py',
       'research/stream_exam_runtime.py','research/stream_choice_roster.py',
       'research/stream_exam_kit.py','research/check_stream_exam_runtime.py',
       'radial/stream_batch.py','radial/stream_pointer.py','radial/stream_decoding.py',
       'radial/stream_language.py','tests/test_stream_choices.py')


def plan():
    # FP32 weights and projections, no TF32. Short answers get no restrictions.
    if any(sha(k)!=v for k,v in read(PUBLIC/'runtime.json')['pins'].items()):
        raise ValueError('Unexpected local evaluation code')
    return {str(f):sha(f) for f in (*FILES,PUBLIC/'runtime.json')}


def outcome(arm,key):
    return TEMP/(arm+'-'+key+'.jsonl.gz')


def record(arm,key):
    return PANEL/(arm+'-'+key+'.json')


def specification(arm,selected):
    return dict(plain=arm in ('corpus',MINI,selected),
                letter=arm!='corpus',rotated=arm in (selected,MINI))


def paths(arm,key):
    return outcome(arm,key),record(arm,key)


def process(system,rows,spec):
    engine=Evaluation(system)
    results=[dict(collection=x['collection'],index=x['index']) for x in rows]
    stats={}
    every={}
    start=time.monotonic()
    if spec['plain']:
        vals=engine.plain(rows)
        for obs,h in zip(results,vals,strict=True):
            obs['nats']=h
        every['plain']=time.monotonic()-start
    for j,kind in enumerate(('letter','rotated')):
        if not spec[kind]:
            continue
        t=time.monotonic()
        generated=engine.free([p['prompts'][j] for p in rows],LIMIT)
        for obs,h in zip(results,generated,strict=True):
            obs[kind]=h
        every[kind]=time.monotonic()-t
    indices=sorted({0,len(rows)//2,len(rows)-1})
    checks=[]
    for k in indices:
        p=rows[k]
        single=dict(index=k)
        if spec['plain']:
            alt=[engine.single_cost(p['base'],opt) for opt in p['parts']]
            single['nats']=alt
            single['max_drift']=max(abs(a-b) for a,b in zip(alt,results[k]['nats']))
        for j,kind in enumerate(('letter','rotated')):
            if spec[kind]:
                alt=engine.single(p['prompts'][j],LIMIT)
                single[kind]=dict(same=alt==results[k][kind]['ids'],ids=alt)
        checks.append(single)
    return results,checks,every


def signature(header,arm,key,chosen,external):
    source=MINI if arm==MINI else 'native'
    return dict(collection=key,model=arm,protocol=specification(arm,chosen),
                data=header['sizes'][key][source]['sha256'],n=COUNTS[key],
                roster=ROSTER,decision=external)


def verify(entry,common,bound,info):
    if (entry['request']!=common or entry['sources']!=bound or entry['system']!=info or
            sha(outcome(common['model'],common['collection']))!=entry['rows'] or
            entry['device_peak']>PEAK):
        raise ValueError('Mismatched partial result')


def arm(owner,name,chosen,decision,header,code):
    data=MINI if name==MINI else 'native'
    system=restore(name,decision,owner.device)
    meta=system.census()
    outputs={}
    for key in COUNTS:
        common=signature(header,name,key,chosen,decision)
        out,receipt=paths(name,key)
        if not receipt.exists():
            if out.exists():
                raise FileExistsError('Unreceipted records')
            raw=requests(header,data,key)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            values,checks,times=process(system,raw,common['protocol'])
            torch.cuda.synchronize()
            duration=time.monotonic()-start
            size=torch.cuda.max_memory_allocated()
            if size>PEAK:
                raise MemoryError(size)
            rows=save_rows(out,values)
            audit=TEMP/(out.stem+'.audit.json')
            write(audit,checks)
            counts={group:sum(c.get(group,{}).get('same',False) for c in checks)
                    for group in ('letter','rotated') if common['protocol'][group]}
            stats=dict(matched=counts,count=len(checks),max_nats=max(
                   (r.get('max_drift',0.) for r in checks),default=0.))
            write(receipt,dict(request=common,sources=code,system=meta,rows=rows,seconds=duration,
                 sampling=sha(audit),control=stats,times=times,device_peak=size,device=torch.cuda.get_device_name(),
                 invocation=os.environ.get('INVOCATION_ID')))
            print('frozen',name,key,round(duration,2),'peak',size,stats)
        info=read(receipt)
        verify(info,common,code,meta)
        outputs[key]=sha(receipt)
    return outputs


def main(decision):
    if sha(DECISION)!=decision or SEALED.exists():
        raise ValueError('Need a verified, fresh decision')
    header=confirm(ROSTER)
    selected=read(DECISION)['selected']
    with job(fraction=.72) as owner,torch.inference_mode():
        if owner.world!=1:
            raise RuntimeError('One device only')
        start=time.monotonic()
        code=plan()
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        logs={}
        for label in ARMS:
            logs[label]=arm(owner,label,selected,decision,header,code)
            gc.collect()
            torch.cuda.empty_cache()
        if plan()!=code or sha(DECISION)!=decision or confirm(ROSTER)!=header:
            raise RuntimeError('Changed implementation')
        write(SEALED,dict(records=logs,roster=ROSTER,decision=decision,sources=code,
            chosen=selected,seconds=time.monotonic()-start,precision='FP32',
            invocation=os.environ.get('INVOCATION_ID'),
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print('sealed',sha(SEALED))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('decision')
    main(parser.parse_args().decision)
