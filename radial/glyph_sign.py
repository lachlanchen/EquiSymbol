"""A joint shape and writing-system encoder for an isolated sign."""
from dataclasses import dataclass
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from radial.glyph_line import conv,Residual

CATEGORIES=('oracle','bronze','spring_autumn','warring_states','seal','clerical','liushutong')
PRINT=len(CATEGORIES)
GROUP=PRINT+1
H=48


def center(ink):
    """Place the foreground on a fixed field, retaining greyscale and aspect."""
    p=np.asarray(ink,dtype=np.float32)
    x,y,w,h=cv2.boundingRect((p>.38).astype(np.uint8))
    if w*h==0:
        return None
    scale=42/max(w,h)
    a,b=max(1,round(w*scale)),max(1,round(h*scale))
    canvas=np.zeros((H,H),np.uint8)
    patch=cv2.resize(p[y:y+h,x:x+w],(a,b),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    dx,dy=(H-a)//2,(H-b)//2
    canvas[dy:dy+b,dx:dx+a]=np.rint(np.clip(patch,0,1)*255).astype(np.uint8)
    return canvas,(x,y,x+w,y+h)


def outline(canvas):
    shape=cv2.resize(canvas,(32,32),interpolation=cv2.INTER_AREA)
    return np.packbits(shape>=110).tobytes()


class Sign(nn.Module):
    """Shared normalized representation for character and era or collection."""
    def __init__(self,classes):
        super().__init__()
        self.extract=nn.Sequential(
            conv(1,32,(2,2)),Residual(32),
            conv(32,64,(2,2)),Residual(64),Residual(64),
            conv(64,96,(2,2)),Residual(96),Residual(96),
            conv(96,128,(2,2)),Residual(128))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(128*9,128,bias=False),nn.BatchNorm1d(128))
        self.category=nn.Linear(128,len(CATEGORIES)+2)
        self.prototype=nn.Parameter(torch.randn(classes,128)*.04)

    def forward(self,x):
        state=self.extract((x.float()-.18)*3.)
        pred=self.category(state.mean((-2,-1)))
        z=F.normalize(self.head(state).float())
        q=F.normalize(self.prototype.float())
        return 32*F.linear(z,q),pred

    @torch.inference_mode()
    def scores(self,tiles):
        x=torch.as_tensor(tiles,device=self.prototype.device).reshape(-1,1,H,H)
        char,kind=self(x.float()/255.)
        values=char.float().softmax(-1)
        types=kind.float().softmax(-1)
        prob,labels=torch.topk(values,min(5,values.shape[1]),dim=-1)
        # A single modern letter and a multi-letter crop are explicit negatives.
        confidence=prob[:,0]*types[:,:PRINT].sum(1)
        return confidence,labels,prob,types


@dataclass(frozen=True)
class Reading:
    prediction: str
    category: str
    score: float
    candidates: tuple
    near: tuple
    category_scores: tuple
    box: tuple


class SignReader(nn.Module):
    def __init__(self,model,alphabet,threshold):
        super().__init__()
        if len(alphabet)!=len(model.prototype) or len(set(alphabet))!=len(alphabet):
            raise ValueError('Invalid sign inventory')
        self.encoder=model
        self.letters=alphabet
        self.threshold=threshold

    @torch.inference_mode()
    def forward(self,ink):
        if self.training:
            raise RuntimeError('Switch to eval mode before reading')
        h,w=ink.shape
        if not (1/3<=h/w<=3):
            return None
        item=center(ink)
        if item is None:
            return None
        tile,box=item
        # A categorical output reports whether there is one historical sign.
        score,labels,probs,kinds=self.encoder.scores(tile)
        k=int(kinds[0].argmax())
        if k>=PRINT or float(score[0])<self.threshold:
            return None
        chars=[self.letters[i] for i in labels[0].tolist()]
        return Reading(chars[0],CATEGORIES[k],float(score[0]),tuple(chars),
                       tuple(probs[0].tolist()),tuple(kinds[0].tolist()),tuple(box))
