"""Closed and assisted evidence ablations. The assistants generate the full address."""
from __future__ import annotations

import argparse
from dataclasses import asdict,replace
import os
import resource
import time

import torch

from radial.stream_codec import ASSISTANT
from radial.stream_dialogue import Turn,input_frame,encode_turn,ID_MASK,ADDRESS
from radial.stream_open_model import OpenModel
from radial.stream_output import output
from radial.stream_shelf import normalized
from radial.stream_weave import Bank
from research.stream_entry_pairs import digest,enrolled,PARTS,PUBLIC,SHELF,reader
from research.stream_legend import sha,read,write,EVIDENCE
from research.stream_exam_kit import save_rows
from research.stream_runtime import job
from research.package_stream_chat import DEPLOY,checked


ROSTER='8790841b42b1f7d3fcd359aa558e2f458b5e18be557c1d8f897af1e180cab56d'
INTERNAL=SHELF/'pair-outputs'
HERE=PUBLIC/'answers'
BASIS=EVIDENCE/'partner/result.json'
FIXED='2627b84eefdcc312679723c8851c4228d8f3c882a36e95a5a4508ad370d04ca1'
BUDGET=112
SOURCES=['research/emit_stream_entry_pairs.py','research/grade_stream_entry_pairs.py',
         'research/stream_entry_pairs.py','research/grade_stream_replies.py','research/stream_exam_kit.py','research/package_stream_chat.py',
         'radial/ink_model.py',str(PUBLIC/'response-rules.md'),
         *['radial/stream_'+name+'.py' for name in ('agent','open_model','dialogue','codec','decoding',
            'language','pointer','output','actions','weave','factor_code','consult','partner',
            'partner_field','folio','shelf','capture','raster','visual_slots')]]
ROUTES=('native','with_partner')
CONDITIONS={'native':('intact','exchanged','missing','disabled'),
           'with_partner':('intact','exchanged','missing','stock')}


def contract(mode,card_pin,basis_pin=None):
    if mode not in ROUTES or not card_pin:
        raise ValueError('No route or package')
    base=checked(card_pin)
    settings=dict(route=mode,package=card_pin,card=base['package'],weights=base['weights'],
         chosen=base['selected'],basis='direct',limit=BUDGET,roster=ROSTER,
         source={s:sha(s) for s in SOURCES})
    if mode=='with_partner':
        if not basis_pin or basis_pin!=sha(BASIS):
            raise ValueError('Partner numerical check required')
        check=read(BASIS)
        a=BASIS.with_name('calls.json')
        if check['roster']!=FIXED or sha(a)!=check['calls'] or check['summary']['count']!=40:
            raise ValueError('Changed numerical comparison')
        settings.update(numerical=basis_pin,basis=check['summary']['default'],
              revision=check['revision'],partner=check['files']['model.safetensors'])
    return settings


def paths(route,part,i):
    out=INTERNAL/route/f'{part}-{i:04d}.jsonl.gz'
    return out,out.with_name(out.name+'.json')


def freeze(route):
    return HERE/(route+'.json')


def page_digest(page):
    if page is not None:
        return digest(page.text())


def native_prefix(codec,question,call=None,page=None):
    ids,flags=input_frame(codec,[Turn('user',question)])
    if call is not None:
        text=page.text() if page is not None else '∅'
        extra=[*call,*encode_turn(codec,Turn('source',text),flags=True),ASSISTANT]
        ids.extend(s&ID_MASK for s in extra)
        flags.extend(bool(s&ADDRESS) for s in extra)
    return ids,flags


def signature(e):
    """No canonical retokenization of a model-generated request."""
    return dict(tokens=e.ids,stop=e.stop,valid=e.valid_utf8,steps=[asdict(t) for t in e.trace],
                width=e.prompt_length)


def native_record(surface,emit,prefix,available):
    return dict(output=surface.receipt(),raw=signature(emit),
                prompt=list(prefix),copy=list(available))


def intact(reply):
    if reply.generator=='native':
        a=reply.raw
        r=native_record(reply.output,a.reply,a.prefix,a.available)
        call=None
        if a.lookup:
            o=a.lookup
            call=dict(head=o.head,field=o.field,found=o.found,
                      evidence=page_digest(o.page),raw=signature(o.request))
        return r,call
    s=reply.raw.describe()
    v=reply.visit
    call=None if v is None else dict(head=v.head,field='entry',found=v.page is not None,
                     evidence=page_digest(v.page),raw=v.call.describe())
    return s,call


def native_change(agent,q,observation,page):
    """Replay only the generated title and vary the source content."""
    query=q.seen.view.text
    call=observation.raw.lookup.request.ids
    model=agent.model
    ids,mask=native_prefix(model.codec,query,call,page)
    if len(ids)+BUDGET>model.language.cfg.context:
        raise ValueError('Reserved reply would be truncated')
    reply=model.decoder.generate(ids,mask,requests=False,limit=BUDGET,wire=True)
    bank=Bank.empty().include(q.seen.folio).page(page,model.shelf)
    surface=output(agent.channel,reply.ids,reply.stop,bank=bank)
    return native_record(surface,reply,ids,mask)


def rows(items):
    """Remove answers, names of requested fields and reference lengths before use."""
    for record in items:
        donor=items[record['donor']]
        if record['family']==donor['family']:
            raise ValueError('Self exchange')
        for i,r in enumerate(record['questions']):
            yield dict(id=[record['ordinal'],i],question=r['question'],target=record['head_sha'],
                       page=record['page_sha'],donor=donor['head'],donor_sha=donor['page_sha'])


def examine(agent,row,route):
    t=time.monotonic()
    native=route=='native'
    q=agent.see(row['question'])
    if native:
        first=agent.native(q,limit=BUDGET,wire=True)
    else:
        first=agent.assisted(q,limit=BUDGET)
    primary,call=intact(first)
    cost={'intact':time.monotonic()-t}
    results={'intact':primary}
    changed=bool(call and call['found'] and call['evidence']==row['page'])
    if changed:
        p=first.visit.page
        if digest(p.head)!=row['target'] or normalized(p.head)!=normalized(call['head']):
            raise ValueError('Wrong address for a matched page')
        if native:
            x,y=native_prefix(agent.model.codec,row['question'],call['raw']['tokens'],p)
            if (x,y)!=(primary['prompt'],primary['copy']):
                raise ValueError('Native continuation differs from product')
        donor=agent.model.shelf.lookup(row['donor'])
        if page_digest(donor)!=row['donor_sha']:
            raise ValueError('Wrong source exchange')
        for condition,evidence in [('exchanged',donor),('missing',None)]:
            begin=time.monotonic()
            if native:
                result=native_change(agent,q,first,evidence)
            else:
                visit=replace(first.visit,page=evidence)
                varied=agent.assisted(q,visit=visit,limit=BUDGET)
                if varied.visit.call is not first.visit.call:
                    raise ValueError('Regenerated a shared consultation')
                result=varied.raw.describe()
            results[condition]=result
            cost[condition]=time.monotonic()-begin
    else:
        for tag in ('exchanged','missing'):
            results[tag]=dict(reuse='intact')
    start=time.monotonic()
    if native:
        other=agent.native(q,limit=BUDGET,wire=True,can_read=False)
        tag='disabled'
    else:
        other=agent.assisted(q,limit=BUDGET,stock=True)
        tag='stock'
    a,b=intact(other)
    if b is not None:
        raise ValueError('Unsolicited lookup')
    results[tag]=a
    cost[tag]=time.monotonic()-start
    return dict(id=row['id'],question_sha=digest(row['question']),call=call,
                replies=results,interrupted=changed,seconds=cost)


def measured(records):
    calls=actions=visits=prompts=spent=0
    for row in records:
        spent+=sum(row['seconds'].values())
        for z in row['replies'].values():
            if 'reuse' not in z:
                calls+=1
                actions+=len(z['output']['actions'])
                prompts+=len(z['prompt']) if 'prompt' in z else len(z['request']['ids'])
        c=row['call']
        if c is not None:
            visits+=1
            r=c['raw']
            prompts+=r['width'] if 'width' in r else len(r['request']['ids'])
            actions+=len(r['tokens']) if 'tokens' in r else len(r['output']['actions'])
    return dict(n=len(records),visits=visits,responses=calls,decisions=actions,
                input_ids=prompts,seconds=spent,interrupted=sum(int(r['interrupted']) for r in records))


def group(agent,mode,part,roster,spec):
    summaries=[]
    invocations=[]
    keys=list(rows(roster))
    records={}
    with reader(part) as book:
        agent.model.shelf=book
        try:
            for i in range(len(roster)):
                out,rec=paths(mode,part,i)
                inputs=keys[2*i:2*i+2]
                if not rec.exists():
                    if out.exists():
                        raise FileExistsError('Inspect unfinished recording')
                    pair=[examine(agent,r,mode) for r in inputs]
                    name=save_rows(out,pair)
                    write(rec,dict(spec=spec,part=part,index=i,sha256=name,
                           requests=digest(inputs),counts=measured(pair),
                           invocation=os.environ.get('INVOCATION_ID')))
                receipt=read(rec)
                if (receipt['spec']!=spec or receipt['requests']!=digest(inputs) or
                     receipt['part']!=part or receipt['index']!=i or sha(out)!=receipt['sha256']):
                    raise ValueError('Changed request, output or previous stage')
                summaries.append(receipt['counts'])
                invocations.append(receipt['invocation'])
                records[str(i)]=sha(rec)
                if not i%4 or i==len(roster)-1:
                    print(mode,part,i+1,len(roster),round(sum(v['seconds'] for v in summaries),2))
        finally:
            agent.model.shelf=None
    sums={k:sum(row[k] for row in summaries) for k in summaries[0]}
    return dict(records=records,invocations=sorted(set(invocations),key=str),counts=sums)


def main(mode,card_pin,basis_pin=None):
    spec=contract(mode,card_pin,basis_pin)
    if freeze(mode).exists():
        raise FileExistsError('Preserve previous outputs')
    items=enrolled(ROSTER)
    with job(fraction=.74) as owner,torch.inference_mode():
        if owner.world!=1:
            raise ValueError('One device only')
        start=time.monotonic()
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        agent,_=OpenModel.load(DEPLOY,device=owner.device,with_shelf=False,expected=spec['card'])
        if mode=='with_partner':
            agent.connect(device='cuda',field=spec['basis']=='field')
        ready=time.monotonic()
        docs={part:group(agent,mode,part,items[part],spec) for part in PARTS}
        torch.cuda.synchronize()
        finish=time.monotonic()
        if contract(mode,card_pin,basis_pin)!=spec or enrolled(ROSTER)!=items:
            raise ValueError('Changed collection or model')
        write(freeze(mode),dict(spec=spec,records=docs,device=owner.usage(),
            invocation=os.environ.get('INVOCATION_ID'),load_seconds=ready-start,seconds=finish-start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print('sealed',sha(freeze(mode)),mode)
        agent.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=ROUTES)
    p.add_argument('package')
    p.add_argument('numerical',nargs='?')
    opts=p.parse_args()
    main(opts.mode,opts.package,opts.numerical)
