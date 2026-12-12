"""Free responses on fixed bilingual requests. No access to reference strings."""
from __future__ import annotations

import argparse
import gc
import os
import resource
import time

import torch

from research.stream_exam_kit import MINI,PUBLIC,read,write,sha,save_rows,restore
from research.stream_reply_roster import FOLDER,CAPS,GROUPS,confirm,inputs
from research.stream_exam_runtime import Evaluation
from research.select_stream_assistant import RESULT as DECISION
from research.stream_runtime import job

REGISTERED='000cb567e79794fe71b2ca89e5270b9ab7d961d01bafe2431b988ceb43b61319'
HERE=PUBLIC/'replies'
SEALED=HERE/'freeze.json'
TEMP=FOLDER/'outputs'
ARMS=('corpus','shared','ordinary','address','disabled',MINI)
PEAK=18*2**30
FILES=('research/emit_stream_replies.py','research/grade_stream_replies.py',
       'research/stream_exam_runtime.py','research/stream_reply_roster.py',
       'research/stream_exam_kit.py','research/check_stream_exam_runtime.py',
       'research/native_transfer.py','radial/stream_batch.py','radial/stream_pointer.py',
       'radial/stream_decoding.py','radial/stream_language.py','tests/test_stream_replies.py')


def sources():
    if any(sha(k)!=v for k,v in read(PUBLIC/'runtime.json')['pins'].items()):
        raise ValueError('Changed inference code')
    return {str(f):sha(f) for f in (*FILES,PUBLIC/'runtime.json')}


def key(arm):
    return arm if arm in ('corpus',MINI) else 'native'


def sets(arm):
    return ('numbers',) if arm=='corpus' else GROUPS


def path(arm,group):
    name=arm+'-'+group
    return TEMP/(name+'.jsonl.gz'),TEMP/(name+'.audit.json'),HERE/(name+'.json')


def protocol(header,arm,group,decision):
    return dict(model=arm,task=group,n=header['sets'][group]['count'],
                data=header['sets'][group][key(arm)]['sha256'],limit=CAPS[group],
                roster=REGISTERED,decision=decision,trace=arm=='address')


def verify(r,call,bound,info):
    out,audit,_=path(call['model'],call['task'])
    if (r['request']!=call or r['sources']!=bound or r['system']!=info or
           sha(out)!=r['rows'] or sha(audit)!=r['audit'] or r['device_peak']>PEAK):
        raise ValueError('Changed reply release')


def collect(engine,rows,limit,trace):
    torch.cuda.synchronize()
    start=time.monotonic()
    results=engine.free([r['prompt'] for r in rows],limit,details=trace)
    torch.cuda.synchronize()
    duration=time.monotonic()-start
    logs=[]
    for row,value in zip(rows,results,strict=True):
        logs.append(dict(id=row['id'],lost=row['lost'],response=value))
    checks=[]
    for index in (0,len(rows)//2,len(rows)-1):
        # Full-prefix reference for MiniMind and separate cache path for the native model.
        # Check 12 leading decisions or the entire earlier-terminated answer.
        reply=engine.single(rows[index]['prompt'],min(12,limit))
        checks.append(dict(index=index,ids=reply,match=reply==results[index]['ids'][:12]))
    return logs,checks,duration


def single_arm(owner,label,external,header,code):
    sys=restore(label,external,owner.device)
    meta=sys.census()
    engine=Evaluation(sys)
    summaries={}
    for group in sets(label):
        common=protocol(header,label,group,external)
        out,audit,receipt=path(label,group)
        if not receipt.exists():
            if out.exists() or audit.exists():
                raise FileExistsError('Inspect interrupted release')
            rows=inputs(header,group,key(label))
            torch.cuda.reset_peak_memory_stats()
            t=time.monotonic()
            raw,checks,duration=collect(engine,rows,common['limit'],common['trace'])
            torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()
            if peak>PEAK:
                raise MemoryError(peak)
            decision_count=sum(len(z['response']['ids']) for z in raw)
            digest=save_rows(out,raw)
            write(audit,checks)
            integrity=dict(n=len(checks),same=sum(x['match'] for x in checks))
            write(receipt,dict(request=common,sources=code,system=meta,
                rows=digest,audit=sha(audit),sampling=integrity,
                generation_seconds=duration,decisions=decision_count,
                seconds=time.monotonic()-t,device_peak=peak,device=torch.cuda.get_device_name(),
                invocation=os.environ.get('INVOCATION_ID')))
            print('wrote',label,group,len(rows),decision_count,round(duration,3),peak,integrity)
        verify(read(receipt),common,code,meta)
        summaries[group]=sha(receipt)
    return summaries


def main(decision):
    if sha(DECISION)!=decision or SEALED.exists():
        raise ValueError('Need a verified selection and a fresh release')
    choice=read(DECISION)['selected']
    header=confirm(REGISTERED)
    code=sources()
    with job(fraction=.72) as owner,torch.inference_mode():
        if owner.world!=1:
            raise RuntimeError('One device only')
        start=time.monotonic()
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        records={}
        for name in ARMS:
            records[name]=single_arm(owner,name,decision,header,code)
            gc.collect()
            torch.cuda.empty_cache()
        if sources()!=code or sha(DECISION)!=decision or confirm(REGISTERED)!=header:
            raise ValueError('Changed implementation, selection or data')
        write(SEALED,dict(records=records,roster=REGISTERED,decision=decision,chosen=choice,
            sources=code,precision='FP32',seconds=time.monotonic()-start,
            invocation=os.environ.get('INVOCATION_ID'),
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print('sealed',sha(SEALED))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('decision')
    main(p.parse_args().decision)
