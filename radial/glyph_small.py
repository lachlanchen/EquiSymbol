"""Recover a multilingual stream with optional supervision from small print."""
import hashlib
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from radial.glyph_detail import DetailReader, DetailCamera
from radial.glyph_line import collapse
from radial.glyph_pixels import stripe
from radial.glyph_stencil import Stencil, choose, frozen_features
from radial.stream_input import DEFAULT
from radial.stream_vision import line_record


def paired(line, calibration, patches):
    """One shared convolution per strip, multilingual and recurrent frame decisions."""
    steps = [(a.shape[1]+3)//4 for a in patches]
    x = np.zeros((len(patches),1,32,4*max(steps)),dtype=np.float32)
    for i,image in enumerate(patches):
        x[i,0,:,:image.shape[1]] = image
    dev = next(line.parameters()).device
    lengths = torch.tensor(steps)
    features = frozen_features(line,torch.from_numpy(x).to(dev))
    fields = line.project(features[:,:,:192])
    gate, groups, q = fields.split((1,line.cfg.groups,line.cfg.rank),-1)
    ids, costs, _ = line.winners((gate.squeeze(-1),groups,q))
    candidate, abstention = calibration(features,lengths)
    y, scores, active = choose(candidate,abstention,(ids,costs),lengths)
    return [collapse(row[:n],s[:n]) for row,s,n in
            zip(y.tolist(),scores.tolist(),steps,strict=True)], active.tolist()


def transcribe(net,regions):
    """Use the same stripe and right-padding conventions as the original reader."""
    patches = [stripe(r) for r in regions]
    order = sorted(range(len(patches)),key=lambda i:patches[i].shape[1])
    out = [None]*len(patches)
    while order:
        n = max(1,8192//patches[order[min(23,len(order)-1)]].shape[1])
        group, order = order[:min(24,n)], order[min(24,n):]
        records, active = paired(net.line,net.stencil,[patches[i] for i in group])
        for i,result,used in zip(group,records,active,strict=True):
            text = ''.join(net.alphabet[c] for c,*_ in result)
            out[i] = dict(text=text, events=result, width=patches[i].shape[1], contextual=used)
    return out


class SmallReader(DetailReader):
    def observed_rows(self,field,regions,height):
        responses = transcribe(self,regions)
        return tuple(line_record(r,a) for r,a in zip(regions,responses,strict=True) if a['text'])


class SmallCamera(DetailCamera):
    reader_class = SmallReader

    @classmethod
    def load(cls,root=DEFAULT,device='cpu',*,private=None,stencil,expected):
        path = Path(stencil)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Unverified small-print classifier')
        model = super().load(root,device,private=private)
        assert ''.join(model.reader.alphabet[:95]) == ''.join(chr(x) for x in range(32,127))
        model.reader.stencil = Stencil()
        model.reader.stencil.load_state_dict(load_file(str(path)))
        model.reader.stencil.eval().to(device)
        return model.eval()
