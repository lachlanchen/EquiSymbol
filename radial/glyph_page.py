"""Bounded working space for large sheets and a separator for adjacent fragments."""
import math
import cv2
import numpy as np
import torch
from radial.glyph_layout import locate,recover


@torch.inference_mode()
def band_map(model,field,core=704,halo=128):
    """The network has a stride-16 pyramid. A tile boundary preserves each phase.

    Context beyond the tile core is read, predicted and dropped, never averaged
    into another core. Stitch probabilities before extracting connected bands.
    """
    if core%16 or halo%16 or halo<0 or core<16:
        raise ValueError("Layout window and overlap must align with every level")
    h,w=field.shape
    device=next(model.parameters()).device
    canvas=np.zeros(((h+15)//16*16,(w+15)//16*16),np.float32)
    canvas[:h,:w]=field
    H,W=canvas.shape
    out=np.empty((3,H//2,W//2),np.float32)
    for y0 in range(0,H,core):
        y1=min(H,y0+core)
        top,bottom=max(0,y0-halo),min(H,y1+halo)
        for x0 in range(0,W,core):
            x1=min(W,x0+core)
            left,right=max(0,x0-halo),min(W,x1+halo)
            a=torch.from_numpy(canvas[top:bottom,left:right])[None,None].to(device)
            p=model(a)[0,:, (y0-top)//2:(y1-top)//2, (x0-left)//2:(x1-left)//2].float()
            p=torch.cat((p[:1].sigmoid(),12*p[1:].clamp(-3.,3.).exp()))
            out[:,y0//2:y1//2,x0//2:x1//2]=p.cpu().numpy()
    return out[:,:(h+1)//2,:(w+1)//2]


def page_regions(model,ink):
    """Use the original detector on small inputs, preserve detail on large ones."""
    h,w=ink.shape
    if max(h,w)<1600 and h*w<1400000:
        return locate(model,ink)
    scale=min(1.,4096/max(h,w),math.sqrt(3700000/(h*w)))
    field=ink
    if scale<1:
        field=cv2.resize(ink,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    pred=band_map(model,field)
    return recover(ink,pred,scale)


def joined_text(rows):
    """Line break, word space or continuation, chosen solely from the predicted fragments."""
    pieces=[]
    for i,row in enumerate(rows):
        if i:
            last=rows[i-1]
            ax,ay,bx,by=last.box
            cx,cy,dx,dy=row.box
            lo,hi=sorted((by-ay,dy-cy))
            gap=cx-bx
            rise=abs(ay+by-cy-dy)/2
            adjacent=(-.54*lo<=gap<=(.36 if len(rows)>10 else .84)*lo and lo>=hi*.47
                      and rise<.67*lo and last.direction==row.direction=="horizontal")
            sep="\n"
            if adjacent:
                sep=" " if not (last.text[-1].isspace() or row.text[0].isspace() or
                     (ord(last.text[-1])>=0x3000 and ord(row.text[0])>=0x3000)) else ""
            pieces.append(sep)
        pieces.append(row.text)
    return "".join(pieces)
