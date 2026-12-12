"""Run all matched fits in one bounded process. No test annotations here."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gc
import hashlib
import io
import math
import os
import resource
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import save_file, load_file
import torch
from torch.nn import functional as F

from radial.stream_folio import Glyph
from radial.stream_locator import Locator, detect, order, route
from radial.stream_visual_slots import VisualSlots, processor_plane
from research.stream_impression_loss import TrainNetwork
from research.stream_impressions import (boards, marks, make_negative, Sequence, shift,
    PIN, SEEDS, CONDITIONS, BATCH, UPDATES, NEG_DIR, WORK, STUDY)
from research.stream_tablets import (SOURCES, PUBLIC, training, pictures)
from research.stream_localization import record, select
from research.stream_legend import read, write, sha, EVIDENCE
from research.stream_runtime import job

CLOCK = time.perf_counter
LOC = 'locator.safetensors'
GAIN = .33
PLAN = PUBLIC/'localization.md'
METHOD = (
    'radial/stream_folio.py','radial/stream_capture.py','radial/stream_locator.py',
    'radial/stream_visual_slots.py','research/stream_tablets.py','research/stream_impressions.py',
    'research/stream_impression_loss.py','research/stream_localization.py',
    'research/train_stream_locator.py','research/stream_runtime.py',
    'research/stream_heritage.py','research/stream_pages.py','research/stream_series.py',
    'tests/test_stream_locator.py','tests/test_stream_impression_training.py',
    'evidence/multimodal/assets.json',EVIDENCE/'heritage/inventory.json',
    EVIDENCE/'open-glyph-plan.md',EVIDENCE/'optical-panel.json',
    EVIDENCE/'pages.json',PLAN,SOURCES)


def pins():
    commit={str(x):sha(x) for x in METHOD}
    files=read(EVIDENCE/'heritage/inventory.json')['files']
    if any(sha(NEG_DIR/name)!=files[name] for name in ('fit.bits','fit.jsonl')):
        raise ValueError('Unexpected negative source')
    if commit[str(SOURCES)]!=PIN or not read(SOURCES)['qualified']:
        raise ValueError('Unexpected enrollment')
    return commit


def fingerprint(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def per_seed(seed,tag):
    if seed not in SEEDS or tag not in CONDITIONS:
        raise ValueError('Unknown arm')
    return f'{seed}-{tag}'


@torch.inference_mode()
def target_table(device):
    """Single images per view ensure the targets have no neighbour information."""
    start=CLOCK()
    teacher=VisualSlots.load(device=device)
    views=[]
    labels=[]
    source=hashlib.sha256()
    for _,image,meta in training('fit',PIN):
        for obj in meta['boxes']:
            tile=Glyph.from_image(image.crop(obj['box'])).visual()
            source.update(tile.tobytes())
            views.append(tile)
            labels.append(obj['label'])
    outputs=[]
    for a in range(0,len(views),128):
        batch=views[a:a+128]
        patches,grid=processor_plane(batch)
        final,stages=teacher.features(patches,grid)
        if stages[0].shape!=(len(batch),2048) or set(grid[:,1:].reshape(-1).tolist())!={2}:
            raise ValueError('Unexpected teacher layer')
        outputs.append(stages[0].detach().float().cpu())
    raw=torch.cat(outputs)
    centered=raw-raw.mean(0,keepdim=True)
    if (not torch.isfinite(centered).all() or centered.norm(dim=-1).min()<1e-6
            or len(raw)!=3080):
        raise ValueError('Invalid teacher')
    z=F.normalize(centered,dim=-1)
    perm=shift(labels)
    mismatch=int((np.asarray(labels)[perm]!=labels).sum())
    state=dict(features=z,permutation=torch.from_numpy(perm))
    name=WORK/'teacher.safetensors'
    save_file(state,str(name))
    receipt=dict(parameters=sum(p.numel() for p in teacher.parameters()),
                 seconds=CLOCK()-start,cells=len(z),shape=list(z.shape),images=source.hexdigest(),
                 mismatched_labels=mismatch,shift=fingerprint(state['permutation']),
                 mean_norm=float(raw.norm(dim=-1).mean()),raw=fingerprint(raw),
                 target=fingerprint(z),file=sha(name))
    write(STUDY/'teacher.json',receipt)
    print('teacher',receipt,flush=True)
    return receipt


def inputs():
    start=CLOCK()
    train=boards()
    rng=np.random.default_rng(700815)
    old=marks()
    neg=[make_negative(old,rng) for _ in range(384)]
    h=hashlib.sha256()
    for z in neg:
        h.update(z.data)
    return train,neg,dict(tiles=len(old),negatives=h.hexdigest(),seconds=CLOCK()-start)


def lr_at(step):
    if step<=256:
        return .002*step/256
    u=(step-256)/(UPDATES-256)
    return .00004+(.002-.00004)*.5*(1+math.cos(u*math.pi))


def stress(trial):
    """The CPU admission run never updates a weight or reads a reserved source."""
    check=pins()
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    train,neg,stats=inputs()
    labs=np.concatenate([t.labels for t in train])
    assigned=shift(labs)
    assert (labs!=labs[assigned]).all()
    ticks=CLOCK()
    first=Sequence(train,neg,SEEDS[0])
    for _ in range(48):
        batch=first()
    stats.update(ms_per_batch=(CLOCK()-ticks)*1000/48,mismatches=len(labs),
                 positives=first.positives,inputs=first.digest.hexdigest())
    torch.manual_seed(SEEDS[0])
    net=TrainNetwork()
    # Only two training examples for this CPU numerical check.
    src,mask,c=(torch.from_numpy(z[:2]) for z in batch)
    vectors=F.normalize(torch.randn(len(labs),2048),dim=-1)
    losses=net(src[:,None],mask,c,vectors,GAIN)
    losses[0].backward()
    assert torch.isfinite(losses).all() and all(torch.isfinite(x.grad).all() for x in net.parameters())
    stats.update(values=losses.detach().tolist(),parameters=sum(t.numel() for t in net.net.parameters()),
                 auxiliary=sum(t.numel() for t in net.project.parameters()))
    assert pins()==check
    ema=deepcopy(net.net).requires_grad_(False).eval()
    step_ema(ema,net.net,1)
    assert all(x.isfinite().all() for x in ema.parameters())
    # This is still only a shape check on the untrained network.
    assert not ema.training
    print(stats)
    if trial:
        if (STUDY/'cpu.json').exists():
            raise FileExistsError('Training check already recorded')
        write(STUDY/'cpu.json',dict(bindings=check,check=stats,run=os.environ.get('INVOCATION_ID')))


def move(z,device):
    return torch.from_numpy(z).pin_memory().to(device,non_blocking=True)


def step_ema(ema,net,step):
    k=min(.997,1.-1./(step+1))
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1.-k)
        # Running normalization statistics come from the actual training sequence.
        buffers=list(ema.buffers())
        src=list(net.buffers())
        torch._foreach_copy_(buffers,src)


def state(net):
    return {k:x.detach().cpu().contiguous() for k,x in net.state_dict().items()}


def fit(device,train,neg,table,seed,tag):
    start=CLOCK()
    key=per_seed(seed,tag)
    dest=WORK/key
    dest.mkdir(exist_ok=False)
    stream=Sequence(train,neg,seed)
    torch.manual_seed(seed)
    net=TrainNetwork().to(device,memory_format=torch.channels_last)
    ema=deepcopy(net.net).requires_grad_(False).eval()
    init=hashlib.sha256()
    for p in net.parameters():
        init.update(fingerprint(p).encode())
    targets=table['features']
    if tag=='shuffled':
        targets=targets[table['permutation']]
    targets=targets.to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,betas=(.9,.99),
                                weight_decay=.012,fused=True)
    curve=[]
    gain=0. if tag=='plain' else GAIN
    meter=torch.zeros(7,device=device)
    with ThreadPoolExecutor(max_workers=1) as pool:
        req=pool.submit(stream)
        for j in range(1,UPDATES+1):
            data=req.result()
            if j<UPDATES:
                req=pool.submit(stream)
            image,mask,labels=[move(v,device) for v in data]
            optimizer.zero_grad(set_to_none=True)
            lr=lr_at(j)
            optimizer.param_groups[0]['lr']=lr
            with torch.autocast('cuda',dtype=torch.bfloat16):
                values=net(image[:,None],mask,labels,targets,gain)
            values[0].backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),max_norm=6.,foreach=True)
            optimizer.step()
            step_ema(ema,net.net,j)
            meter[:6]+=values.detach()
            meter[6]+=norm
            if j%256==0:
                numbers=(meter/256).tolist()
                if not all(map(math.isfinite,numbers)):
                    raise FloatingPointError('Nonfinite training loss')
                row=dict(zip(('total','location','box','quality','auxiliary','soft_iou','norm'),numbers))
                row.update(step=j,rate=lr,seconds=CLOCK()-start)
                curve.append(row)
                print(key,j,round(numbers[0],4),round(numbers[4],4),round(numbers[5],4),
                      round(row['seconds'],2),flush=True)
                meter.zero_()
    if stream.patches!=UPDATES*BATCH:
        raise ValueError('Unmatched training ledger')
    tensor=state(ema)
    save_file(tensor,str(dest/LOC))
    return dict(name=key,seed=seed,arm=tag,steps=UPDATES,patches=stream.patches,
                visible_positives=stream.positives,paired_input_sha=stream.digest.hexdigest(),
                initial=init.hexdigest(),teacher_coefficient=gain,
                bytes=(dest/LOC).stat().st_size,sha256=sha(dest/LOC),
                trained=sum(p.numel() for p in net.parameters()),
                deploy=sum(p.numel() for p in ema.parameters()),loss=curve,seconds=CLOCK()-start)


def restore(run,device):
    path=WORK/run['name']/LOC
    if sha(path)!=run['sha256']:
        raise ValueError('Model changed')
    net=Locator()
    net.load_state_dict(load_file(str(path)))
    return net.eval().to(device,memory_format=torch.channels_last)


def measure_one(run,split,device):
    m=restore(run,device)
    raw=[]
    start=CLOCK()
    for name,img in pictures(split,PIN):
        upright=ImageOps.exif_transpose(img)
        if upright.size!=img.size or not np.array_equal(np.asarray(upright),np.asarray(img)):
            raise ValueError('Unexpected EXIF transform')
        raw.append(record(name,img,detect(m,img)))
    path=WORK/run['name']/(split+'.json')
    write(path,raw)
    elapsed=CLOCK()-start
    return raw,dict(release=sha(path),n=len(raw),seconds=elapsed)


def develop(run,device):
    raw,info=measure_one(run,'dev',device)
    ref=[(n,meta) for n,im,meta in training('dev',PIN)]
    choices=select(ref,raw)
    info.update(choices)
    run['dev']=info
    run['threshold']=choices['selected']['cut']
    print(run['name'],'dev',info['selected'],flush=True)
    write(STUDY/(run['name']+'.json'),run)
    return run


def comparison(plan):
    for seed in SEEDS:
        matched=[r for r in plan if r['seed']==seed]
        assert len(matched)==len(CONDITIONS)
        assert len({r['paired_input_sha'] for r in matched})==1
        assert len({r['initial'] for r in matched})==1
    return max(plan,key=lambda r:(r['dev']['selected']['f1'],r['dev']['selected']['precision'],
                                  -CONDITIONS.index(r['arm']),-r['seed']))


def background(device,winner):
    from research.stream_pages import pages
    from research.stream_series import groups
    start=CLOCK()
    threshold=winner['threshold']
    m=restore(winner,device)
    def sources():
        for group in ('typeset','original'):
            for obj,img in pages('test',group):
                if group=='typeset' or obj['book']=='ayto':
                    yield group,obj['png'],img
        for img,obj in groups('test'):
            yield 'strips',obj['png'],Image.open(io.BytesIO(img)).convert('RGB')
    report={}
    for key,pin,img in sources():
        rows=report.setdefault(key,[])
        spots=order(detect(m,img),threshold)
        rows.append(dict(image=pin,proposed=len(spots),taken=bool(route(spots,threshold)),
                         max=float(max((s.score for s in spots),default=0.))))
    assert {k:len(v) for k,v in report.items()}==dict(typeset=180,original=33,strips=540)
    write(STUDY/'routing.json',dict(name=winner['name'],rows=report,seconds=CLOCK()-start))
    return {k:sum(r['taken'] for r in v) for k,v in report.items()}


def run():
    began=CLOCK()
    before=pins()
    if read(STUDY/'cpu.json')['bindings']!=before:
        raise ValueError('Implementation changed since CPU admission')
    if (STUDY/'fit.json').exists() or any((WORK/per_seed(seed,arm)).exists()
                           for seed in SEEDS for arm in CONDITIONS):
        raise FileExistsError('Existing experiment')
    WORK.mkdir(exist_ok=True,parents=True)
    STUDY.mkdir(exist_ok=True,parents=True)
    with job(.79) as owner:
        assert owner.world==1
        device=owner.device
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.deterministic=True
        teacher=target_table(device)
        gc.collect()
        torch.cuda.empty_cache()
        train,neg,prep=inputs()
        table=load_file(str(WORK/'teacher.safetensors'))
        assert teacher['file']==sha(WORK/'teacher.safetensors')
        runs=[]
        # Reverse condition order in seed two.
        for seed in SEEDS:
            for tag in CONDITIONS if seed==SEEDS[0] else CONDITIONS[::-1]:
                trial=fit(device,train,neg,table,seed,tag)
                runs.append(develop(trial,device))
        best=comparison(runs)
        checks={r['name']:sha(STUDY/(r['name']+'.json')) for r in runs}
        compact=dict(name=best['name'],threshold=best['threshold'],sha256=best['sha256'])
        write(WORK/best['name']/'model.json',compact)
        assert before==pins()
        result=dict(bindings=before,checks=checks,teacher=sha(STUDY/'teacher.json'),
                    cpu=sha(STUDY/'cpu.json'),prep=prep,chosen=best['name'],
                    private_release=sha(WORK/best['name']/'model.json'),
                    seconds=CLOCK()-began,device=owner.usage(),run=os.environ.get('INVOCATION_ID'))
        write(STUDY/'fit.json',result)
        print('fit sealed',sha(STUDY/'fit.json'),best['name'],flush=True)
        freeze(device,runs,best,began,owner)


def freeze(device,runs,best,began,owner):
    # No test annotation access. Only raw unmarked photos and optical controls.
    records={}
    for r in runs:
        proposals,info=measure_one(r,'test',device)
        records[r['name']]=info
        print('test frozen',r['name'],info['n'],round(info['seconds'],3),flush=True)
    negatives=background(device,best)
    assert pins()==read(STUDY/'fit.json')['bindings']
    summary=dict(fit=sha(STUDY/'fit.json'),files=records,
                 routing=sha(STUDY/'routing.json'),false_routes=negatives,
                 seconds=CLOCK()-began,device=owner.usage(),rss_kib=resource.getrusage(0).ru_maxrss,
                 run=os.environ.get('INVOCATION_ID'))
    write(STUDY/'freeze.json',summary)
    print('sealed',sha(STUDY/'freeze.json'),summary,flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['cpu','fit'])
    mode=p.parse_args().mode
    if mode=='cpu':
        stress(True)
    else:
        run()
