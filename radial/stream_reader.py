"""Automatic learned page, line and isolated sign input for the shared decoder."""
from dataclasses import asdict,dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file

from radial.glyph_orientation import Orientation,centered_patches,pool_views,identify
from radial.glyph_pixels import ink_field,read_strips
from radial.glyph_page import joined_text
from radial.glyph_columns import straighten,vertical_regions
from radial.glyph_sign import Reading,Sign,SignReader
from radial.stream_vision import (StreamVision,Row,Stream,image_from,line_record,infer_regions)


def freeze_norms(layer):
    """Replace adjacent frozen convolutions and batch means, retaining FP32."""
    if layer.training:
        raise RuntimeError('Only trained evaluation statistics can be folded')
    for child in list(layer.children()):
        freeze_norms(child)
    if isinstance(layer,nn.Sequential):
        for i in range(1,len(layer)):
            left,right=layer[i-1],layer[i]
            if isinstance(left,nn.Conv2d) and isinstance(right,nn.BatchNorm2d):
                layer[i-1]=nn.utils.fuse_conv_bn_eval(left,right).eval()
                layer[i]=nn.Identity().eval()
    return layer


@torch.inference_mode()
def adaptive(model,ink,quick=True):
    if model is None:
        return Orientation()
    patches=centered_patches(ink)
    if quick and len(patches)>=2:
        # One central sample and one from the ink at a different location.
        indices=[0,min(len(patches)-1,max(1,len(patches)//6))]
        x=torch.from_numpy(np.stack([patches[i] for i in indices])[:,None]).to(next(model.parameters()).device)
        z=model(x).float()
        p=z.softmax(1)
        avg=z.mean(0)
        prediction=avg.argmax()
        if bool((p.index_select(1,prediction.reshape(1)).min()>=.96)&(avg.softmax(0).max()>=.995)):
            return identify(avg.cpu().numpy().reshape(2,4))
    return identify(pool_views(model,patches))


@dataclass(frozen=True)
class SignStream(Stream):
    sign: Reading = None

    def payload(self):
        return dict(**super().payload(),sign=asdict(self.sign) if self.sign else None)


class GlyphReader(StreamVision):
    """Inputs from all modalities end as canonical text, codepoints and byte IDs."""
    def __init__(self,layout,line,alphabet,codec,compass=None,sign=None,quick=True):
        super().__init__(layout,line,alphabet,codec,compass)
        self.sign=sign
        self.quick=quick

    @classmethod
    def from_model(cls,base,*,quick=True,fold=True,sign=None):
        """Take ownership of an already restored reader for serving."""
        net=cls(base.layout,base.line,base.alphabet,base.codec,base.compass,sign,quick).eval()
        if fold:
            for block in (net.line,net.layout,net.compass):
                if block is not None:
                    freeze_norms(block).to(memory_format=torch.channels_last)
        return net

    @classmethod
    def load(cls,root,device='cpu',*,private=None):
        root=Path(root)
        config=json.loads((root/'vision.json').read_bytes())
        sign=None
        if private is not None:
            private=Path(private)
            spec=json.loads((private/'sign.json').read_bytes())
            for name in ('alphabet.json','sign.safetensors'):
                if hashlib.sha256((private/name).read_bytes()).hexdigest()!=spec['files'][name]:
                    raise ValueError('Sign reader differs from its manifest')
            labels=json.loads((private/'alphabet.json').read_bytes())
            if spec['threshold'] is not None:
                block=Sign(len(labels))
                block.load_state_dict(load_file(str(private/'sign.safetensors')))
                sign=SignReader(block,labels,spec['threshold']).eval().to(device)
        return cls.from_model(StreamVision.load(root,device),quick=config['quick'],fold=config['fold'],sign=sign)

    def optical(self,ink):
        angle=adaptive(self.compass,ink,self.quick)
        correction=0.
        regions=[]
        if angle.turns:
            ink=np.ascontiguousarray(np.rot90(ink,-angle.turns))
        if angle.vertical:
            regions_ink,correction=straighten(ink,vertical=True)
            regions=vertical_regions(regions_ink)
        if not regions:
            correction=0.
            regions=infer_regions(self.layout,ink)
        output=read_strips(self.line,self.alphabet,regions)
        rows=tuple(line_record(r,x) for r,x in zip(regions,output,strict=True) if x['text'])
        return rows,angle,correction

    @torch.inference_mode()
    def forward(self,value):
        if isinstance(value,(Stream,str,dict)):
            return super().forward(value)
        if self.training:
            raise RuntimeError('Call eval before reading images')
        pixels=ink_field(image_from(value))
        sign=self.sign(pixels) if self.sign is not None else None
        if sign is not None:
            x,_,z,_=sign.box
            r=Row(sign.prediction,sign.box,sign.score,((x,z,sign.score),),sum(sign.category_scores[:-2]),'sign')
            q=self.codec.project(r.text)
            return SignStream(q.text,q.ids,q.spans,(r,),'image',self.codec.sha,sign=sign)
        rows,angle,slant=self.optical(pixels)
        return self.emit(joined_text(rows),'image',rows,angle,slant)
