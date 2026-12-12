"""Evidence for a short, unsplit strip in a mixture of camera angles."""
import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from radial.glyph_light import Camera,FieldReader
from radial.glyph_line import collapse
from radial.glyph_orientation import Orientation
from radial.glyph_pixels import stripe,whole_line
from radial.stream_vision import line_record

TILTS=(0.,-4.,4.,-8.,8.)


def compact(field):
    """Determine whether a stroke group plausibly fits a short horizontal strip."""
    h,w=field.shape
    if min(h,w)<12 or max(h,w)>384 or not .44<=w/h<=3.25:
        return False
    binary=(field>.38).astype('u1')
    x,y,a,b=cv2.boundingRect(binary)
    if min(a,b)<3 or not .23<=a/b<=2.08 or b<.18*h:
        return False
    density=cv2.countNonZero(binary)/(a*b)
    return .045<=density<=.96


def view(field,tilt):
    if tilt==0.:
        return whole_line(field)
    h,w=field.shape
    pad=math.ceil(max(h,w)*.12)
    coeff=cv2.getRotationMatrix2D((w/2,h/2),-tilt,1.)
    coeff[:,2]+=pad
    rotated=cv2.warpAffine(field,coeff,(w+2*pad,h+2*pad))
    region=whole_line(rotated)
    region.left-=pad
    region.top-=pad
    region.right-=pad
    region.bottom-=pad
    return region


def path_logmass(local,codes,inputs,lengths):
    """Sum the compatible paths. The selected events retain original frame masses.

    Map a repeated symbol to its first column consistently. PyTorch's forward
    recursion only uses blank and target columns. This is an inference function.
    """
    if local.shape[0]!=len(inputs) or local.shape[2]!=codes.shape[1]+1:
        raise ValueError('Column or frame lengths mismatch')
    target=(codes[:,:,None]==codes[:,None,:]).int().argmax(2)+1
    with torch.no_grad():
        return -F.ctc_loss(local.transpose(0,1).contiguous(),target,inputs,lengths,reduction='none')


@torch.inference_mode()
def mixture(net,features,counts,strings):
    """Score each distinct string on every view, including paths with blanks."""
    columns={token:i for i,token in enumerate(sorted({x for seq in strings for x in seq}))}
    if not columns:
        return F.logsigmoid(features[0].float()).masked_fill(
            torch.arange(features[0].size(1),device=features[0].device)[None,:]>=counts[:,None],0
        ).sum(1,keepdim=True)
    n,m=len(counts),len(strings)
    k=max(map(len,strings))
    device=features[0].device
    codes=torch.tensor(list(columns),device=device).view(1,-1).expand(n,-1)
    lp=net.selected(features,codes)
    take=torch.tensor([[0]+[columns[c]+1 for c in seq]+[1]*(k-len(seq)) for seq in strings],
                      device=device)
    selected=lp[:,:,take].transpose(1,2).flatten(0,1).contiguous()
    width=torch.tensor(list(map(len,strings)),device=device)
    return path_logmass(selected,take[:,1:].repeat(n,1),counts.repeat_interleave(m),
                        width.repeat(n)).view(n,m)


@torch.inference_mode()
def aperture(net,alphabet,field):
    regions=[view(field,d) for d in TILTS]
    images=[stripe(region) for region in regions]
    widths=[im.shape[1] for im in images]
    if max(widths)>144:
        return None
    actual=[(w+3)//4 for w in widths]
    x=np.zeros((len(images),1,32,max(actual)*4),dtype=np.float32)
    for i,im in enumerate(images):
        x[i,0,:,:widths[i]]=im
    device=next(net.parameters()).device
    feat=net.optical_features(torch.from_numpy(x).to(device))
    labels,lp,_=net.winners(feat)
    events=[collapse(a[:n],b[:n]) for a,b,n in zip(labels.tolist(),lp.tolist(),actual)]
    keys=[tuple(event[0] for event in e) for e in events]
    if not any(keys):
        return None
    strings=list(dict.fromkeys(keys))
    all_lp=mixture(net,feat,torch.tensor(actual,device=device),strings)
    joint=torch.logsumexp(all_lp,0)-math.log(len(images))
    chosen=int(joint.argmax())
    tokens=strings[chosen]
    probability=float(joint[chosen].exp())
    if not tokens or probability<.24:
        return None
    # Transfer alignments only from an actual winning path with this spelling.
    scores=all_lp[:,chosen].tolist()
    winner=max((i for i,k in enumerate(keys) if k==tokens),key=lambda i:scores[i])
    rec=line_record(regions[winner],dict(events=events[winner],width=widths[winner],
                                         text=''.join(alphabet[t] for t in tokens)))
    # Zero quarter turns is the assumed frame of this proposal. Its row box
    # and event intervals are relative to the deskewed field, as on pages.
    return (rec,),Orientation(),TILTS[winner]


class ShortReader(FieldReader):
    def optical(self,ink):
        if compact(ink):
            proposed=aperture(self.line,self.alphabet,ink)
            if proposed is not None:
                return proposed
        return super().optical(ink)


class ShortCamera(Camera):
    reader_class=ShortReader
