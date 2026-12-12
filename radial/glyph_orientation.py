"""Learn a cardinal frame and writing direction from ink, independent of the layout head."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn

from radial.glyph_line import conv,Residual


class Compass(nn.Module):
    """Class k is k counterclockwise quarter turns of an upright patch.

    Scores 4..7 denote vertical script. Inference rotates all class indices
    back before pooling across views, so the undamped scores are equivariant.
    """
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(conv(1,16,(2,2)),Residual(16),
            conv(16,32,(2,2)),Residual(32),conv(32,48,(2,2)),Residual(48),
            conv(48,64,(2,2)),Residual(64),nn.Conv2d(64,8,1))

    def forward(self,x):
        return self.layers((x-.18)*2).mean((-1,-2))


@dataclass(frozen=True)
class Orientation:
    turns: int = 0
    vertical: bool = False
    confidence: float = 0.
    flow: float = 0.


def centered_patches(ink):
    """Several local windows preserve individual strokes on high-resolution pages."""
    h,w=ink.shape
    # Cap the large working copy. Keep a second scale for large titles and small type.
    factor=min(1024./max(w,h),min(3.,max(1.,33/min(w,h))))
    if factor!=1.:
        ink=cv2.resize(ink,(max(1,round(w*factor)),max(1,round(h*factor))),
                       interpolation=cv2.INTER_LINEAR if factor>1 else cv2.INTER_AREA)
    masks=(ink>.29).astype(np.uint8)
    left,top,w,h=cv2.boundingRect(masks)
    if h*w==0:
        return []
    ink=ink[top:top+h,left:left+w]
    masks=masks[top:top+h,left:left+w]
    # Use quantiles of ink, avoiding large empty borders.
    yy,xx=np.nonzero(masks)
    if len(xx)>8192:
        step=len(xx)//8192
        xx,yy=xx[::step],yy[::step]
    side=np.clip((min(w,h)*1.4),104,190)
    sides=(side, min(330,max(1.35*side,max(w,h)*.55)))
    centers=[(.5*w,.5*h)]
    count=min(6,max(w,h)//64)
    if count:
        order=np.argsort(xx if w>=h else yy,kind="stable")
        ids=order[((np.arange(count)+.5)*(len(xx)/count)).astype(int)]
        centers+=list(zip(xx[ids]+.5,yy[ids]+.5))
    patches=[]
    for size in sides:
        for x,y in centers:
            ratio=size/128
            m=np.array(((ratio,0,x-size*.5),(0,ratio,y-size*.5)),dtype=np.float32)
            patch=cv2.warpAffine(ink,m,(128,128),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            if (patch>.21).sum()>=25:
                patches.append(patch)
    return patches


@torch.inference_mode()
def pool_views(model,patches):
    if not patches:
        return np.zeros((2,4),np.float32)
    array=np.stack(patches)
    views=np.concatenate([np.rot90(array,k,(1,2)) for k in range(4)],axis=0)
    x=torch.from_numpy(views[:,None].copy()).to(next(model.parameters()).device)
    scores=model(x).float().view(4,len(array),2,4)
    logits=sum(s.roll(-k,-1) for k,s in enumerate(scores))/4
    return logits.mean(0).cpu().numpy()


def identify(logits,threshold=.85,flow_threshold=.7):
    P=np.exp((logits-logits.max()).astype(np.float64))
    P/=P.sum()
    angle=P.sum(0)
    k=int(np.argmax(angle))
    if angle[k]<threshold:
        k=0
    flow=float(P[1].sum())
    return Orientation(k,flow>flow_threshold,float(angle.max()),flow)


def orient(model,ink):
    return identify(pool_views(model,centered_patches(ink)))
