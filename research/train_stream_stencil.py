"""One complete small-print calibration on frozen optical features, CPU only."""
from pathlib import Path
import math
import random
import resource
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from radial.glyph_stencil import Stencil, WIDTH
from research.stream_legend import sha, read, write
from research.stream_stencil_data import SEED, DIR, DATA, PUBLIC, PLAN, bindings

FIT = PUBLIC/'stencil.json'
ASSET = DIR/'small-print.safetensors'
PASSES = 12


def batches(lengths, rng):
    # Length bucketing is specific to a training epoch. Every row occurs once.
    order = np.array(rng.sample(range(len(lengths)),len(lengths)),dtype=np.int32)
    groups = []
    for split in range(0,len(order),1024):
        block = order[split:split+1024]
        rows = block[np.argsort(lengths[block],kind='stable')]
        pos = 0
        while pos < len(rows):
            n = min(len(rows)-pos,96)
            while n>1 and lengths[rows[pos+n-1]]*n>4000:
                n -= 1
            groups.append(rows[pos:pos+n])
            pos += n
    rng.shuffle(groups)
    return groups


class Table:
    def __init__(self):
        self.labels = np.load(DIR/'targets.npy')
        self.features = np.memmap(DIR/'trunk.fp16',mode='r',dtype='<f2').reshape(-1,WIDTH)
        n = self.labels[:,1]
        assert (n>0).all() and n.sum()==len(self.features)
        assert (self.labels[:,0]==np.cumsum(n)-n).all()
        assert (self.labels[:,2]>0).all()

    def __call__(self, group):
        state = self.labels[group]
        steps = state[:,1]
        offsets = np.arange(steps.max(),dtype=np.int32)[None,:]
        live = offsets < steps[:,None]
        indices = state[:,0:1]+offsets*live
        x = self.features[indices].astype(np.float32)
        x[~live]=0.
        return (torch.from_numpy(x),torch.from_numpy(steps).long(),
                torch.from_numpy(state[:,3:3+state[:,2].max()]).long(),
                torch.from_numpy(state[:,2]).long())


def inputs():
    src = read(DATA)
    assert src['inputs']==bindings()
    assert all(sha(DIR/f)==digest for f,digest in src['files'].items())
    return {str(p):sha(p) for p in (DATA,PLAN,Path(__file__),'radial/glyph_stencil.py')}


def lr_at(progress):
    return .003 * min(1.,.025+progress/.05) * (.08+.46*(1+math.cos(math.pi*progress)))


def main():
    if FIT.exists() or ASSET.exists():
        raise FileExistsError(FIT)
    started = time.monotonic()
    pins = inputs()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = random.Random(SEED+1)
    tab = Table()
    net = Stencil().train()
    parameters = sum(p.numel() for p in net.parameters())
    assert parameters<=250000
    optimizer = torch.optim.AdamW(net.parameters(),lr=lr_at(0.),betas=(.9,.99),weight_decay=.014)
    logs = []
    updates = 0
    for epoch in range(PASSES):
        groups = batches(tab.labels[:,1],rng)
        assert np.array_equal(np.sort(np.concatenate(groups)),np.arange(len(tab.labels)))
        loss_sum = 0.
        worst = 0.
        for j,group in enumerate(groups):
            lr = lr_at((epoch+j/len(groups))/PASSES)
            optimizer.param_groups[0]['lr'] = lr
            x,steps,y,lengths = tab(group)
            optimizer.zero_grad(set_to_none=True)
            loss = net.loss(x,steps,y,lengths)
            if not torch.isfinite(loss):
                raise ValueError(f'Invalid loss at {updates}')
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            worst=max(worst,float(g))
            loss_sum += loss.item()*len(group)
            updates += 1
            if updates in (16,64,256):
                print('step',updates,float(loss.detach()),time.monotonic()-started,flush=True)
        report = dict(epoch=epoch+1, updates=updates, examples=len(tab.labels),
                      train=loss_sum/len(tab.labels), lr=lr,
                      max_grad=worst, seconds=time.monotonic()-started)
        logs.append(report)
        print('pass',report,flush=True)
    assert pins == inputs()
    net.eval()
    save_file(net.state_dict(),str(ASSET))
    second = Stencil().eval()
    second.load_state_dict(load_file(str(ASSET)))
    with torch.no_grad():
        for j in range(4):
            x,s,*_ = tab(groups[j])
            assert all(torch.equal(a,b) for a,b in zip(net(x,s), second(x,s), strict=True))
    write(FIT,dict(inputs=pins, model=sha(ASSET), bytes=ASSET.stat().st_size, trainable=parameters,
              observations=len(tab.labels), exposures=PASSES*len(tab.labels),
              ctc_targets=PASSES*int(tab.labels[:,2].sum()), seed=SEED,
              peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              seconds=time.monotonic()-started, updates=updates, history=logs))
    print('closed',sha(FIT),updates,parameters,flush=True)


if __name__=='__main__':
    main()
