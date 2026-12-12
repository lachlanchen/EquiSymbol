"""Convert raw pixels to continuous ink, normalize a predicted region and read it."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from radial.glyph_line import collapse


@dataclass
class Region:
    # Gray values are normalized to 0 background, 1 strong ink.
    ink: np.ndarray
    left: float
    top: float
    right: float
    bottom: float
    score: float = 1.
    direction: str = "horizontal"


def ink_field(image):
    picture = ImageOps.exif_transpose(image)
    if picture.mode in ("RGBA","LA","P"):
        rgb = picture.convert("RGBA")
        picture = Image.alpha_composite(Image.new("RGBA",rgb.size,"white"),rgb)
    grey = np.asarray(picture.convert("L"))
    if grey.size==0 or min(grey.shape)<2 or grey.size>32000000:
        raise ValueError("Expected a nonempty image up to 32 megapixels")
    # Sample quantiles on large scans. Retain greyscale antialiasing in the crop.
    sample = grey.ravel()[::max(1,grey.size//150000)]
    lo,mid,hi=np.percentile(sample,[.2,50,99.8])
    if hi-lo<12:
        lo,hi=float(grey.min()),float(grey.max())
    if hi-lo<8:
        return np.zeros_like(grey,dtype=np.float32)
    s = np.clip((grey.astype(np.float32)-float(lo))/max(float(hi-lo),24),0.,1.)
    return (1-s if mid>(lo+hi)/2 else s).astype(np.float32)


def whole_line(ink, margin=.13):
    # This simple, single-line baseline cannot split a paragraph. The page model
    # predicts the individual region boundaries when layout inference is enabled.
    foreground = ink > .38
    bounds = cv2.boundingRect(foreground.astype(np.uint8))
    x,y,w,h = bounds
    if w*h==0:
        return Region(np.zeros((8,8),np.float32),0,0,8,8,0.)
    y_pad = max(1,int(round(margin*h)))
    x_pad = max(1,int(round(.25*h)))
    crop = cv2.copyMakeBorder(ink[y:y+h,x:x+w],y_pad,y_pad,x_pad,x_pad,cv2.BORDER_CONSTANT,value=0)
    return Region(crop,x-x_pad,y-y_pad,x+w+x_pad,y+h+y_pad)


def stripe(region, ratio=1.0):
    h,w = region.ink.shape
    width = max(4,round(w*32*ratio/h))
    if width>8192:
        raise ValueError("A single predicted strip exceeds 8192 columns")
    return cv2.resize(region.ink,(width,32),interpolation=cv2.INTER_AREA if h>=32 else cv2.INTER_LINEAR)


@torch.inference_mode()
def read_strips(model,alphabet,regions,device=None,ratio=1.,dense=False):
    """Predict text and each aligned optical event, without a word list."""
    if device is None:
        device = next(model.parameters()).device
    if not regions:
        return []
    stripes = [stripe(r,ratio) for r in regions]
    order = sorted(range(len(stripes)),key=lambda i:stripes[i].shape[1])
    result = [None for _ in stripes]
    while order:
        # Padding stops at a multiple of four for this stride-four convolution.
        sub = order[:min(24,max(1,8192//stripes[order[min(23,len(order)-1)]].shape[1]))]
        order = order[len(sub):]
        t = (stripes[sub[-1]].shape[1]+3)//4
        array=np.zeros((len(sub),1,32,4*t),dtype=np.float32)
        for j,i in enumerate(sub):
            array[j,0,:,:stripes[i].shape[1]]=stripes[i]
        batch=torch.from_numpy(array).to(device)
        features=model.optical_features(batch)
        if dense:
            lp,labels=model.dense(features).max(-1)
        else:
            labels,lp,_=model.winners(features)
        ids=labels.cpu().tolist()
        scores=lp.cpu().tolist()
        for j,i in enumerate(sub):
            width=stripes[i].shape[1]
            count=(width+3)//4
            seq=collapse(ids[j][:count],scores[j][:count])
            text="".join(alphabet[s[0]] for s in seq)
            result[i]=dict(text=text,events=seq,frame_count=count,width=width)
    return result
