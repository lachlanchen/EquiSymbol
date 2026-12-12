"""One vision position per glyph using a local Qwen3-VL visual encoder.

The input is a sequence of images. There is no tokenizer on this path.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from PIL import Image

from radial.stream_folio import Folio
from radial.stream_shelf import file_hash

HOME=Path(__file__).resolve().parent.parent
ASSETS=HOME/'evidence/multimodal/assets.json'
ROOT=HOME/'.local/multimodal/base'
PIN='3126c8479e515f6164aa36c6cb05c298a4f35b0a17f27671dc3cdcaf2d36c936'
REV='89644892e4d85e24eaac8bacfd4f463576704203'


def verified(root=ROOT):
    root=Path(root)
    raw=ASSETS.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PIN:
        raise ValueError('Unexpected Qwen release metadata')
    spec=json.loads(raw)['base']
    if spec['revision']!=REV or spec['repo']!='Qwen/Qwen3-VL-2B-Instruct':
        raise ValueError('Unexpected visual encoder')
    files={r['file']:r for r in spec['files']}
    for name in ('config.json','model.safetensors','preprocessor_config.json'):
        rec=files[name]
        path=root/name
        if path.stat().st_size!=rec['bytes'] or file_hash(path)!=rec['sha256']:
            raise ValueError('Damaged visual asset: '+name)
    return files


def processor_plane(images):
    """Build a row-major sequence of groups of four 16 × 16 × RGB × 2 patches."""
    if not images:
        raise ValueError('Missing visual input')
    arrays=[]
    grid=[]
    for image in images:
        if (not isinstance(image,Image.Image) or not image.width or not image.height
            or image.width%32 or image.height%32 or image.width*image.height>4096*32*32):
            raise ValueError('Use whole 32-pixel slots')
        h,w=image.height//32,image.width//32
        x=torch.from_numpy(np.array(image.convert('RGB'))).float()
        x=x.mul_(1/255.).sub_(.5).mul_(2)
        x=x.reshape(h,2,16,w,2,16,3).permute(0,3,1,4,6,2,5)
        x=x.unsqueeze(-3).expand(h,w,2,2,3,2,16,16).reshape(4*h*w,1536)
        arrays.append(x)
        grid.append([1,2*h,2*w])
    return torch.cat(arrays),torch.tensor(grid,dtype=torch.long)


@dataclass(frozen=True)
class VisualState:
    output:torch.Tensor
    deep:tuple[torch.Tensor,...]
    cells:int
    shape:tuple[int,int]

    def stages(self):
        return (*self.deep,self.output)


class VisualSlots(nn.Module):
    def __init__(self,visual):
        super().__init__()
        self.visual=visual
        spec=visual.config
        if (spec.patch_size,spec.spatial_merge_size,spec.temporal_patch_size)!=(16,2,2):
            raise ValueError('Unsupported patch geometry')

    @classmethod
    def load(cls,root=ROOT,device='cpu',dtype=None):
        """Load only visual weights. Non-visual tensors remain on disk."""
        root=Path(root)
        verified(root)
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        from transformers.modeling_utils import no_init_weights
        cfg=Qwen3VLVisionConfig(**json.loads((root/'config.json').read_bytes())['vision_config'])
        cfg._attn_implementation='sdpa'
        if dtype is None:
            dtype=torch.float32 if torch.device(device).type=='cpu' else torch.bfloat16
        with no_init_weights():
            vision=Qwen3VLVisionModel(cfg)
        vision.requires_grad_(False).to(device=device,dtype=dtype)
        prefix='model.visual.'
        with safe_open(str(root/'model.safetensors'),framework='pt',device='cpu') as t:
            keys={k[len(prefix):] for k in t.keys() if k.startswith(prefix)}
            if set(vision.state_dict())!=keys:
                raise ValueError('Vision keys differ')
            for k,v in vision.state_dict().items():
                target=t.get_tensor(prefix+k)
                if v.shape!=target.shape:
                    raise ValueError('Vision shape differs')
                v.copy_(target)
        return cls(vision).eval()

    @torch.inference_mode()
    def features(self,pixels,thw):
        ref=next(self.visual.parameters())
        if (pixels.ndim!=2 or pixels.shape[1]!=1536 or thw.ndim!=2 or
            thw.shape[1]!=3 or len(thw)==0 or thw.dtype!=torch.int64 or
            torch.any(thw[:,0]!=1) or torch.any(thw[:,1:]%2) or torch.any(thw<=0)
            or torch.any(thw>8192) or len(pixels)!=int(thw.prod(-1).sum())):
            raise ValueError('Invalid visual positions')
        if self.training:
            raise RuntimeError('Use the fixed visual encoder in evaluation mode')
        final,deep=self.visual(hidden_states=pixels.to(ref),grid_thw=thw.to(ref.device))
        if final.shape!=(len(pixels)//4,self.visual.config.out_hidden_size) or any(
                v.shape!=final.shape for v in deep):
            raise ValueError('No bijection between merger positions and raster cells')
        return final,tuple(deep)

    def forward(self,folios,columns=16):
        if not folios or any(not isinstance(v,Folio) or not len(v) for v in folios):
            raise ValueError('Supply nonempty visual streams')
        images=[v.canvas(columns) for v in folios]
        data,grid=processor_plane(images)
        final,deep=self.features(data,grid)
        offset=0
        out=[]
        for item,grid_item in zip(folios,grid):
            h,w=(grid_item[1:]//2).tolist()
            actual=slice(offset,offset+len(item))
            out.append(VisualState(final[actual],tuple(v[actual] for v in deep),len(item),(h,w)))
            offset+=h*w
        return out
