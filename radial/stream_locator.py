"""A class-agnostic centre and box predictor for untranscribed pictures.

The only inputs are pixels. Every output carries its original, variable-size
rectangle. A low score defers to the ordinary page reader.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_folio import Folio, Glyph, size_ok
from radial.stream_capture import Capture, clipped

STRIDE = 4
MINIMUM = .05
TILE = 512
MARGIN = 64
USE = TILE - 2*MARGIN
MAX_SPOTS = 4096
MAX_RASTER = 64_000_000


class Unit(nn.Sequential):
    def __init__(self, a, b, k=3, s=1, active=True):
        super().__init__(nn.Conv2d(a, b, k, s, k//2, bias=False),
                         nn.BatchNorm2d(b, momentum=.05),
                         nn.SiLU() if active else nn.Identity())


class Skip(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.body = nn.Sequential(Unit(size, size), Unit(size, size, active=False))

    def forward(self, x):
        return F.silu(x + self.body(x))


class Locator(nn.Module):
    """Return three maps for centre score, side lengths and IoU.

    Pixel values start as 0..255. Three local contrasts make faint, unevenly
    illuminated impressions visible. None of the features encode a character.
    """
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(Unit(4, 24, 5, 2), Unit(24, 40, 3, 2), Skip(40))
        self.middle = nn.Sequential(Unit(40, 72, 3, 2), Skip(72), Skip(72))
        self.deep = nn.Sequential(Unit(72, 112, 3, 2), Skip(112), Skip(112))
        self.expand = Unit(112, 72, 1)
        self.combine = Unit(72, 64)
        self.low = Unit(40, 64, 1)
        self.fused = nn.Sequential(Unit(64, 64), Skip(64))
        self.cls = nn.Sequential(Unit(64, 48), nn.Conv2d(48, 1, 1))
        self.box = nn.Sequential(Unit(64, 64), nn.Conv2d(64, 5, 1))
        nn.init.constant_(self.cls[-1].bias, -3.)
        nn.init.zeros_(self.box[-1].bias)

    @staticmethod
    def features(gray):
        x = gray.float() * (1/127.5) - 1
        a = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        # Two small kernels at lower resolutions avoid wide per-pixel filters.
        b = F.avg_pool2d(F.avg_pool2d(x, 4, 4), 3, 1, 1, count_include_pad=False)
        c = F.avg_pool2d(F.avg_pool2d(x, 8, 8), 5, 1, 2, count_include_pad=False)
        b = F.interpolate(b, scale_factor=4, mode='bilinear', align_corners=False)
        c = F.interpolate(c, scale_factor=8, mode='bilinear', align_corners=False)
        return torch.cat((x, (x-a)*5, (x-b)*2.5, (b-c)*2), dim=1).contiguous(
            memory_format=torch.channels_last)

    def forward(self, gray, *, latent=False):
        low = self.stem(self.features(gray))
        mid = self.middle(low)
        up = self.expand(self.deep(mid))
        mix = self.combine(mid + F.interpolate(up, scale_factor=2, mode='nearest'))
        h = self.fused(self.low(low) + F.interpolate(mix, scale_factor=2, mode='nearest'))
        raw = self.box(h).float()
        heat = self.cls(h).float()
        sides = F.softplus(raw[:, :4]) * 24. + 1.
        quality = raw[:, 4:]
        vals = (heat, sides, quality)
        return (*vals, h) if latent else vals


@dataclass(frozen=True)
class Spot:
    box: tuple[int, int, int, int]
    score: float
    line: int = 0

    def __post_init__(self):
        x, y, r, b = self.box
        if min(x,y)<0 or r<=x or b<=y or not (math.isfinite(self.score) and 0<=self.score<=1):
            raise ValueError('Invalid sign proposal')


def suppress(boxes, scores, threshold=.45, limit=MAX_SPOTS):
    """Greedy NMS in descending score, then original proposal order."""
    if not len(boxes):
        return []
    if not 0 <= threshold <= 1 or not 0 < limit <= MAX_SPOTS:
        raise ValueError('Invalid suppression rule')
    boxes = np.asarray(boxes, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if (boxes.shape!=(len(scores), 4) or not np.isfinite(boxes).all()
            or not np.isfinite(scores).all() or (boxes[:, 2:] <= boxes[:, :2]).any()):
        raise ValueError('Invalid rectangles')
    x, y, r, b = boxes.T
    area = (r-x)*(b-y)
    order = np.argsort(-scores, kind='stable')[:MAX_SPOTS*4]
    keep = []
    while len(order) and len(keep)<limit:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        w = np.minimum(r[i], r[rest]) - np.maximum(x[i], x[rest])
        h = np.minimum(b[i], b[rest]) - np.maximum(y[i], y[rest])
        intr = np.maximum(0.,w) * np.maximum(0.,h)
        union = area[i] + area[rest] - intr
        order = rest[intr <= threshold*union]
    return keep


def line_order(proposals):
    """Use overlap with a running median band, so a tall mark cannot join rows.

    This is a visual order for display. It makes no assertion about how a
    language was written on the sides of a photographed object.
    """
    marks = sorted(proposals, key=lambda p:(p.box[1]+p.box[3],p.box[0]))
    lines = []
    for mark in marks:
        x, y, r, b = mark.box
        h = b-y
        m = .5*(y+b)
        candidates = [(abs(m-z)/max(1.,min(h,w)),i)
                      for i,(z,w,_) in enumerate(lines)
                      if abs(m-z) <= .42*min(w,h)]
        if not candidates:
            lines.append([m,h,[mark]])
        else:
            i = min(candidates)[1]
            line = lines[i][2]
            line.append(mark)
            areas = np.asarray([t.box for t in line])
            lo,hi = np.median(areas[:,(1,3)],axis=0)
            lines[i][:2] = [.5*(lo+hi),hi-lo]
    return tuple(Spot(p.box,p.score,j)
                 for j,(_,__,line) in enumerate(sorted(lines,key=lambda z:z[0]))
                 for p in sorted(line,key=lambda v:(v.box[0],v.box[1])))


def resolutions(height,width):
    """Read fine traces and broad impressions without assuming a tablet size."""
    if min(height,width)<24:
        return ()
    # Permit magnification of small images, cap temporary memory on big plates.
    cap = 3072. / max(height,width)
    s = min(cap, max(.84, min(1.65, 1160./max(height,width))))
    return (.57*s, s)


def _tiles(gray, scale):
    height,width = gray.shape
    h,w = max(1,round(height*scale)),max(1,round(width*scale))
    img = cv2.resize(gray, (w,h), interpolation=cv2.INTER_AREA if scale<=1 else cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(img,MARGIN,TILE,MARGIN,TILE,cv2.BORDER_CONSTANT,value=0)
    for y in range(0,h,USE):
        for x in range(0,w,USE):
            yield padded[y:y+TILE,x:x+TILE], (x,y,w,h)


@torch.inference_mode()
def detect(model, image, *, batch=6):
    """Infer on the complete visible image. Do not use annotated view bounds."""
    if not isinstance(image,Image.Image) or not size_ok(*image.size) or model.training or batch<1:
        raise ValueError('An evaluation network and a bounded image are required')
    gray = np.array(image.convert('L'))
    height,width = gray.shape
    dev = next(model.parameters()).device
    regions = []
    def run(parts):
        if not parts:
            return
        tiles = torch.as_tensor(np.stack([z[0] for z in parts]), device=dev).unsqueeze(1)
        heat, distances, quality = model(tiles)
        scores = torch.sigmoid(heat)*torch.sigmoid(quality)
        peaks = scores==F.max_pool2d(scores,3,1,1)
        a,b = MARGIN//STRIDE,(TILE-MARGIN)//STRIDE
        mask = peaks[:,0,a:b,a:b] & (scores[:,0,a:b,a:b] >= MINIMUM)
        p,y,x = torch.where(mask)
        v,u = y+a,x+a
        data = torch.stack([p.float(), x.float(), y.float(), scores[p,0,v,u],
                            *distances[p,:,v,u].unbind(1)],dim=-1).cpu().numpy()
        for ix,dx,dy,score,l,t,r,d in data:
            sx,sy,w,h = parts[int(ix)][1]
            x,y = sx+(.5+dx)*STRIDE,sy+(.5+dy)*STRIDE
            if x>=w or y>=h or min(l+r,t+d)<8 or max(l+r,t+d)>320:
                continue
            box = clipped(((x-l)*width/w,(y-t)*height/h,(x+r)*width/w,(y+d)*height/h),
                          width,height)
            if min(box[2]-box[0],box[3]-box[1])>=5:
                regions.append(Spot(box,float(score)))
    todo = []
    for scale in resolutions(height,width):
        for t in _tiles(gray,scale):
            todo.append(t)
            if len(todo)==batch:
                run(todo)
                todo = []
    run(todo)
    idx = suppress([p.box for p in regions], [p.score for p in regions])
    return tuple(regions[i] for i in idx)


def order(spots, threshold):
    return line_order(s for s in spots if s.score>=threshold)


def route(spots, threshold):
    """Three confident local readings are needed to override the page camera."""
    return len(spots)>=4 and sum(s.score>=max(.17,threshold) for s in spots)>=3


def surface(image, spots):
    if not size_ok(*image.size) or len(spots)>MAX_SPOTS:
        raise ValueError('Image or region limit exceeded')
    size = sum((p.box[2]-p.box[0])*(p.box[3]-p.box[1]) for p in spots)
    if size>MAX_RASTER or any(p.box[2]>image.width or p.box[3]>image.height for p in spots):
        raise ValueError('Proposals exceed the source image')
    return Folio(tuple(Glyph.from_image(image.crop(p.box),box=p.box,line=p.line,
                                        confidence=p.score,method='centre') for p in spots))


class RegionLayer:
    """Optional research-only detector for CaptureLayer. No question is needed."""
    def __init__(self, reader, model, threshold):
        if model.training or not MINIMUM<=threshold<1:
            raise ValueError('Invalid model or threshold')
        self.reader,self.model,self.threshold = reader,model,threshold

    @classmethod
    def load(cls, reader, file, *, expected, device='cpu'):
        from safetensors.torch import load_file
        f = Path(file)
        if sha256(f.read_bytes()).hexdigest()!=expected:
            raise ValueError('Unexpected local release')
        label=json.loads(f.read_bytes())
        state=f.parent/'locator.safetensors'
        if sha256(state.read_bytes()).hexdigest()!=label['sha256']:
            raise ValueError('Unexpected local detector')
        model=Locator()
        model.load_state_dict(load_file(str(state)))
        return cls(reader,model.eval().to(device,memory_format=torch.channels_last),label['threshold'])

    def __call__(self, image):
        picture=ImageOps.exif_transpose(image)
        proposals=order(detect(self.model,picture),self.threshold)
        if not route(proposals,self.threshold):
            return None
        folio=surface(picture,proposals)
        view=self.reader.emit(folio.project(),source='impressions')
        return Capture(view,folio,'impressions',image,picture)
