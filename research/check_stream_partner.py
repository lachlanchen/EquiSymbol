"""Check a real local multimodal language model in two coordinate systems.

The direct trajectories are retained before converting the partner. The
numerical comparison uses their original hidden states at every position.
The second free run has no teacher forcing or reference to those choices.
All signs come from training photographs, without readings.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import gc
import hashlib
import json
import os
import resource
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from radial.stream_partner import Partner, Plane, CONTENT, ENTRIES
from radial.stream_raster import Tiles
from radial.stream_visual_slots import ROOT as QWEN, REV, verified
from radial.stream_factor_code import VisualChannel
from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio,Glyph
from research.stream_legend import EVIDENCE, read, sha, write
from research.stream_impressions import PIN
from research.stream_tablets import training


OUT=EVIDENCE/'partner'
SOURCE=EVIDENCE/'preview'
BUDGET=48
DEPENDS=(EVIDENCE/'partner-plan.md',SOURCE/'result.json',Path('research/check_stream_partner.py'),
          Path('research/stream_tablets.py'),Path('evidence/multimodal/assets.json'),
          Path('models/glyph-stream/tiles/manifest.json'), Path('models/glyph-stream/bytes.json'),
          *(Path('radial')/f'stream_{k}.py' for k in
             ('partner','partner_field','factor_code','visual_slots','actions','output',
              'folio','field','weave','symbols','raster','codec')))


def pins():
    return {str(k):sha(k) for k in DEPENDS}


def cases():
    examples=read(SOURCE/'result.json')['cases']
    assert len(examples)==4
    for i,x in enumerate(examples,1):
        data=(SOURCE/f'prefix-{i}.png').read_bytes()
        assert hashlib.sha256(data).hexdigest()==x['png']
        from io import BytesIO
        from PIL import Image
        with Image.open(BytesIO(data)) as image:
            pic=Plane.photo(image.convert('RGB'))
        prompt='Continue the following text in its original language. Write one sentence.\n'
        yield f'prefix-{i}',[prompt+x['text']],dict(text=x['text'])
        yield f'photo-{i}',[pic,prompt.rstrip()],dict(png=x['png'])
    count=0
    for name,image,info in training('fit',PIN):
        for j,b in enumerate(info['boxes']):
            cell=Glyph.from_image(image.crop(b['box']))
            sample=Folio((cell,))
            plane=Plane.folio(sample,columns=1)
            prompt='Describe the visible shape in one sentence without guessing its reading.'
            count+=1
            yield f'crop-{count}',[plane,prompt],dict(photo=name,ordinal=j,rgba=sample.fingerprint)
            if count==32:
                return
    raise ValueError('Fewer than 32 training signs')


def elapsed():
    torch.cuda.synchronize()
    return time.perf_counter()


def memory(module):
    tensors=[*module.parameters(),*module.buffers()]
    bank={(t.device,t.untyped_storage().data_ptr()):t.untyped_storage().nbytes() for t in tensors}
    return dict(parameters=sum(p.numel() for p in module.parameters()),
                buffers=sum(p.numel() for p in module.buffers()),
                resident_tensor_bytes=sum(bank.values()),cuda=torch.cuda.memory_allocated(),
                cuda_peak=torch.cuda.max_memory_allocated())


def official(partner,item):
    inputs=partner._inputs(item)
    inputs.pop('cache_position')
    seq=partner.net.generate(**inputs,max_new_tokens=BUDGET,do_sample=False,
         top_p=None,top_k=None,temperature=None,repetition_penalty=1.,use_cache=True)
    return seq[0,len(item.ids):].tolist()


def signature(row):
    r=row.result
    return dict(codes=list(r.actions),stop=r.stop,valid_utf8=r.valid_utf8,
               raw=hashlib.sha256(r.raw).hexdigest(),cells=r.visible.fingerprint,
               ink=r.tiles.fingerprint,addresses=r.sent.summary(),steps=len(row.scores),
               logp=[v.log_p for v in row.scores])


def timed(partner,item):
    timeline=[]
    mark=lambda _:timeline.append(elapsed())
    start=elapsed()
    row=partner.generate(item,steps=BUDGET,notify=mark)
    end=elapsed()
    return signature(row),dict(first=timeline[0]-start,total=end-start,
             increments=[b-a for a,b in zip(timeline,timeline[1:])],join=end-timeline[-1])


def common(a,b):
    n=0
    for i,j in zip(a,b):
        if i!=j:
            break
        n+=1
    return n


def transport(head,weight):
    """Reconstruct all rows including reserved IDs against the direct weights."""
    stats=dict(rows=weight.size(0),elements=weight.numel(),max_error=0.,rows_different=0,
               columns=weight.size(1),differences=0)
    for i in range(0,len(weight),1536):
        j=min(len(weight),i+1536)
        proposed=head.embed(torch.arange(i,j,device=weight.device))
        actual=weight[i:j]
        diff=actual!=proposed
        stats['max_error']=max(stats['max_error'],float((actual-proposed).abs().max()))
        stats['differences']+=int(diff.sum())
        stats['rows_different']+=int(diff.any(-1).sum())
    return stats


def same_hidden(head,weight,h,scores=None):
    """Direct and field scores plus a single known edit at every saved state.

    The edit is diagnostic. It follows the same field -> score calculation as
    the live network, acts before reading logits, and cannot alter a free run.
    """
    if h.ndim!=2 or len(h)==0 or weight.size(0)<2:
        raise ValueError('Empty replay')
    size=weight.size(0)
    zs=torch.cat([head.field(x[None]) for x in h])
    normal=head.scores(zs,cast=False)
    from_saved=scores if scores is not None else torch.cat([F.linear(x[None],weight) for x in h])
    unrounded=torch.cat([F.linear(x[None].float(),weight.float()) for x in h]) if h.device.type=='cpu' else None
    # Suppress mixed precision in the independent accumulator with an explicit
    # float32 weight. Its multiplication order may differ from either kernel.
    if unrounded is None:
        unrounded=F.linear(h.float(),weight.float())
    recovered=normal.to(from_saved.dtype)
    old=from_saved.argmax(-1)
    alt=(old+1)%min(CONTENT,size)
    changed=normal.new_zeros(len(h),head.dimension)
    # Create the sign rows directly from digit parity, independently of the
    # transform used to recover scores. Keep all 262144 field coordinates.
    coordinate=torch.arange(head.dimension,device=zs.device)
    words=coordinate[None]&alt[:,None]
    parity=words.clone()
    shift=1
    while shift<head.dimension:
        parity.bitwise_xor_(parity>>shift)
        shift*=2
    changed.copy_((1-2*(parity&1))/head.dimension**.5)
    goal=normal.max(-1).values-normal.gather(1,alt[:,None]).flatten()+4
    other=head.scores(zs+goal[:,None]*changed,cast=False)
    err=other-normal
    err.scatter_add_(1,alt[:,None],-goal[:,None])
    winner=recovered.argmax(-1)
    eps=float((unrounded-normal).abs().max())
    stats=dict(positions=len(h),compared=normal.numel(),direct_cast_error=float(
                 (from_saved.float()-recovered.float()).abs().max()),
               reference_max_abs=eps,reference_rmse=float((unrounded-normal).square().mean().sqrt()),
               maximum_changes=int((winner!=old).sum()),
               tied_maxima=int((from_saved.eq(from_saved.amax(-1,keepdim=True)).sum(-1)>1).sum()),
               score_changes=int((recovered!=from_saved).sum()),interventions=len(goal),
               correct_edits=int((other.to(from_saved.dtype).argmax(-1)==alt).sum()),
               max_edit_error=float(err.abs().max()))
    if not torch.isfinite(other).all() or not torch.isfinite(unrounded).all():
        raise ArithmeticError('Unstable changed field')
    return stats


def timings(rows,key):
    raw=[r[key]['timing'] for r in rows]
    times=[v for z in raw for v in z['increments']]
    return dict(positions=len(times),median_seconds=statistics.median(times),
                p90_seconds=float(np.quantile(times,.90)),
                first_seconds=statistics.median(t['first'] for t in raw),
                total_seconds=sum(t['total'] for t in raw))


def summarize(rows):
    a=timings(rows,'direct')
    b=timings(rows,'field')
    ratio=b['median_seconds']/a['median_seconds']
    same=hosts=matches=0
    accum={}
    for r in rows:
        d,f=r['direct']['result'],r['field']['result']
        hosts+=int(d['codes']==r['official'])
        matches+=int(d['codes']==f['codes'])
        same+=int((d['raw'],d['cells'],d['stop'])==(f['raw'],f['cells'],f['stop']))
        for k,v in r['scores'].items():
            how=max if k in ('direct_cast_error','reference_max_abs','reference_rmse','max_edit_error') else sum
            accum[k]=how([accum.get(k,0),v])
    return dict(count=len(rows),direct=a,field=b,median_ratio=ratio,
                direct_matches_stock=hosts,identical_actions=matches,same_surface_and_stop=same,
                scores=accum,default='field' if same==len(rows) and ratio<=1.25 else 'direct')


def enroll():
    path=OUT/'roster.json'
    if path.exists():
        raise FileExistsError(path)
    inputs=pins()
    config=verified()
    for name in ('generation_config.json','tokenizer.json'):
        assert sha(QWEN/name)==config[name]['sha256']
    data=[dict(id=n,source=source,planes=[p.description() for p in parts if isinstance(p,Plane)],
           text=[p for p in parts if isinstance(p,str)]) for n,parts,source in cases()]
    assert len(data)==40 and inputs==pins()
    write(path,dict(cases=data,revision=REV,inputs=inputs,source_pin=PIN,steps=BUDGET))
    print('roster',sha(path),len(data),flush=True)


@torch.inference_mode()
def audit(expected):
    samples=OUT/'roster.json'
    if sha(samples)!=expected or read(samples)['inputs']!=pins():
        raise ValueError('Roster or implementation changed')
    dest=OUT/'result.json'
    if dest.exists():
        raise FileExistsError(dest)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    begin=elapsed()
    tiles=Tiles.load()
    code=StreamCodec.load('models/glyph-stream/bytes.json')
    dest_channel=VisualChannel(Alphabet.native(Spellings(tiles),code))
    a=Partner.load(tiles,device='cuda',destination=dest_channel)
    assert a.net.lm_head.weight.dtype==torch.bfloat16
    loaded=elapsed()-begin
    rows=[]
    items=[]
    for (name,parts,meta),orig in zip(cases(),read(samples)['cases'],strict=True):
        image=json.loads(json.dumps([p.description() for p in parts if isinstance(p,Plane)]))
        assert (name,meta,image,[p for p in parts if isinstance(p,str)])==(
               orig['id'],orig['source'],orig['planes'],orig['text'])
        item=a.make(parts)
        items.append(item)
        rows.append(dict(id=name,request=item.describe()))
    print('loaded',loaded,a.model_parameters,flush=True)
    for i,(r,item) in enumerate(zip(rows,items)):
        raw=official(a,item)
        r['official']=raw
        if not i: print('stock',r['id'],raw[:4])
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    a.generate(items[1],steps=3)
    for i,(r,item) in enumerate(zip(rows,items)):
        result,timing=timed(a,item)
        r['direct']=dict(result=result,timing=timing)
        print('direct',r['id'],result['steps'],result['codes']==r['official'],flush=True)
    direct=memory(a.net)
    record=[]
    audit_start=elapsed()
    for r,item in zip(rows,items):
        state=[]
        def save(t,h,p):
            state.append((h.detach().cpu(),p.detach().cpu().bfloat16()))
        replay=a.generate(item,steps=BUDGET,observe=save)
        assert signature(replay)==r['direct']['result']
        record.append((torch.cat([x[0] for x in state]),torch.stack([x[1] for x in state])))
    old=a.net.lm_head.weight
    t=elapsed()
    a.to_field()
    construction=elapsed()-t
    head=a.net.lm_head
    assert head.dimension==262144 and head.entries==ENTRIES
    restore=transport(head,old)
    print('all inputs',restore,flush=True)
    for r,item,(hidden,scores) in zip(rows,items,record):
        r['scores']=same_hidden(head,old,hidden.cuda(),scores.cuda())
        states=[]
        def align(t,h,y):
            states.append((float((h[0].cpu()-hidden[t]).abs().max()),
                           int(y.argmax().item())!=int(scores[t].argmax())))
        fixed=a.generate(item,steps=BUDGET,teacher=r['direct']['result']['codes'],observe=align)
        assert len(fixed.scores)==len(states)==len(hidden)
        r['matched_path']=dict(positions=len(states),hidden_max_error=max(a for a,b in states),
                           decision_changes=sum(b for a,b in states))
        print('check',r['id'],r['scores']['maximum_changes'],r['matched_path'])
    diagnostic=elapsed()-audit_start
    # No direct weight or saved activations are used to time field serving.
    del old,record,hidden,scores,align,states,state
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    a.generate(items[1],steps=3)
    for r,item in zip(rows,items):
        result,timing=timed(a,item)
        r['field']=dict(result=result,timing=timing)
        r['common_prefix']=common(r['direct']['result']['codes'],result['codes'])
        print('field',r['id'],result['steps'],r['common_prefix'])
    field=memory(a.net)
    for r,item in zip(rows,items):
        target=(r['direct']['result']['codes'][0]+1)%CONTENT
        def force(t,z):
            return head.code(target)[None]*(z.abs().max()+10)
        check=a.generate(item,steps=1,edit=force)
        assert check.result.actions==(target,)
        r['one_step_replacement']=target
    assert sha(samples)==expected and pins()==read(samples)['inputs']
    raw=OUT/'calls.json'
    write(raw,rows)
    summary=summarize(rows)
    verified()
    files=['config.json','generation_config.json','model.safetensors','tokenizer.json','preprocessor_config.json']
    write(dest,dict(roster=expected,calls=sha(raw),revision=REV,run=os.environ.get('INVOCATION_ID'),
          gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
          vocabulary=ENTRIES,public=CONTENT,visual_parameters=a.visual_parameters,
          trained_parameters=a.model_parameters,files={k:sha(QWEN/k) for k in files},
          bytes=sum((QWEN/k).stat().st_size for k in files),load_seconds=loaded,
          direct=direct,field=field,construction_seconds=construction,
          diagnostic_seconds=diagnostic,summary=summary,seconds=elapsed()-begin,
          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('result',sha(dest),summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('enroll','audit'))
    parser.add_argument('digest',nargs='?')
    cfg=parser.parse_args()
    enroll() if cfg.command=='enroll' else audit(cfg.digest)
