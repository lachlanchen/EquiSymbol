"""Random line composition and optical perturbations, entirely on the training device."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from research.stream_legend import BANK,CJK,LATIN,EVIDENCE,H,V,read,sha
from research.stream_line_data import L


class Typesetter:
    def __init__(self, device, verify=True):
        self.device = device
        meta = read(EVIDENCE/"line-data.json")
        self.legend = read(BANK/"alphabet.json")["alphabet"]
        if verify:
            assert sha(EVIDENCE/"legend.json")==meta["legend"]
            for base, spec in ((BANK,read(EVIDENCE/"legend.json")),(L,meta)):
                for f,digest in spec["files"].items():
                    assert sha(base/f) == digest
        self.atlas = torch.from_numpy(np.fromfile(BANK/"atlas.bin",np.uint8)).to(device)
        self.atlas = self.atlas.view(-1,H,H).transpose(1,2).contiguous().view(-1,H)
        self.entries,self.widths = torch.from_numpy(np.load(BANK/"index.npy")).to(device)
        def data(f):
            return torch.from_numpy(np.fromfile(L/f,np.uint16).astype(np.int32)).to(device)
        self.en,self.zh = data("english.u16"),data("chinese.u16")

    def sample(self, b, k):
        device = self.device
        def r(n, col=k):
            return torch.randint(n,(b,col),device=device)
        order = torch.arange(k,device=device)
        mode = r(100,1)
        size = torch.where(r(100,1)<83,k-r(3,1),r(k,1)+1)
        code = self.en[r(len(self.en)-k,1)+order].long()
        code = torch.where(mode>=20,self.zh[r(len(self.zh)-k,1)+order].long(),code)
        code = torch.where(mode>=43,r(V-768)+768,code)
        # A separate pool of almost uniformly distributed letters, symbols and diacritics.
        ascii = r(94)+1
        ascii = torch.where(r(12)==0,0,ascii)
        code = torch.where(mode>=78,ascii,code)
        code = torch.where(mode>=86,16+r(10),code)
        code = torch.where(mode>=94,r(767)+1,code)
        punctuation = torch.where(r(2)==0,95+r(30),1+r(94))
        mixed = (mode>=20) & (mode<78)
        code = torch.where(mixed & (r(14)==0), punctuation, code)
        # Internal spaces remain visible advances. Avoid impossible leading/trailing blanks.
        invalid = (order[None]==0) | (order[None]==size-1) | (code.roll(1,1)==0)
        code = torch.where(invalid & (code==0),65+r(26),code)
        font = torch.where(((mode<20)|((mode>=78)&(mode<94))) & (r(10,1)<8),
                           len(CJK)+r(len(LATIN),1), r(len(CJK),1))
        return code, size.flatten(), font

    @torch.no_grad()
    def compose(self, code, lengths, font, w=288, strength=1.):
        device = self.device
        b, k = code.shape
        def u(lo, hi, n=1):
            return torch.rand((b,n),device=device)*(hi-lo)+lo
        pos = torch.arange(k,device=device)[None]
        valid = pos < lengths[:,None]
        width = self.widths[font,code]
        index = self.entries[font,code]
        # Vary tracking for the full line, with smaller independent glyph jitter.
        tracking = u(-1.0,2.5)+u(-.75,.75,k)
        stretch_space = (code==0)*u(.9,1.5)*width
        advance = torch.where(code==0,stretch_space,width+tracking).round().int().clamp(5,H)
        edge = advance.cumsum(1)
        extent = (advance*valid).sum(1,keepdim=True)
        front = edge-advance
        x = torch.arange(k*H,device=device).expand(b,-1).contiguous()
        owner = torch.searchsorted(edge,x,right=True).clamp_max(k-1)
        within = x-front.gather(1,owner)
        address = index.gather(1,owner)*H+within.clamp(0,H-1)
        address = torch.where((x<extent) & (within<width.gather(1,owner)),address,0)
        line = self.atlas[address].transpose(1,2).float()[:,None]/255.
        tall = (code.ge(768) & valid).sum(1,keepdim=True) > 0
        sy = (torch.where(tall, .695, .82)+u(-.115,.115)*strength)*u(.95,1.03)
        sx = torch.minimum(sy*u(.87,1.10), (w-12)/extent.float())
        left = 4+(w-8-extent*sx)*torch.where(u(0,1)<.55,u(.0,.99),u(.0,.12))
        xmid = left+extent*sx*.5
        ymid = torch.where(tall, 23.0, 25.25)+u(-2.3,2.3)*strength
        tilt = u(-.013,.013)*strength
        shear = u(-.09,.09)*strength
        gx = torch.arange(w,device=device).float()[None,None]+.5
        gy = torch.arange(32,device=device).float()[None,:,None]-15.5
        xx = (gx-left[:,:,None]-gy*shear[:,:,None])/sx[:,:,None]
        yy = (gy-tilt[:,:,None]*(gx-xmid[:,:,None]))/sy[:,:,None]+ymid[:,:,None]
        grid = torch.stack((xx*(2/(k*H))-1,yy*(2/H)-1),-1)
        ink = F.grid_sample(line, grid, mode="bilinear", align_corners=False)
        center = (left+(front+advance*.5)*sx).div(4).floor().long().clamp(0,w//4-1)
        # Degrade resolution, edges, stroke weight and paper. These do not alter labels.
        a = u(-.48,.68)[:,:,None,None]*strength
        blur = F.avg_pool2d(ink,3,1,1)
        ink = ink+(blur-ink)*a
        half = F.interpolate(F.avg_pool2d(ink,2),size=(32,w),mode="bilinear",align_corners=False)
        ink = ink+(half-ink)*u(-1.5,.97).clamp(min=0)[:,:,None,None]*strength
        expand = u(-.38,.42)[:,:,None,None]*strength
        thick = F.max_pool2d(ink,3,1,1)
        ink = ink+(thick-ink)*expand
        ink = ink*u(1-.40*strength,1.25)[:,:,None,None]+u(-.05,.14)[:,:,None,None]*strength
        ink = ink+torch.randn_like(ink)*u(.0,.075)[:,:,None,None]*strength
        return ink.clamp_(0,1).contiguous(memory_format=torch.channels_last),center

    def draw(self,b,k=12,w=288,strength=1.):
        code,lengths,font = self.sample(b,k)
        ink,center = self.compose(code,lengths,font,w,strength)
        return ink,code,lengths,center


def preview():
    from PIL import Image,ImageDraw,ImageFont
    torch.set_num_threads(1)
    torch.manual_seed(331)
    t = Typesetter("cpu")
    im = Image.new("L",(720,32*32),255)
    pen = ImageDraw.Draw(im)
    f = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",21,index=2)
    ink,codes,lens,center = t.draw(32)
    for i,r in enumerate(ink):
        im.paste(Image.fromarray(255-(r[0].numpy()*255).round().astype(np.uint8)),(0,i*32))
        pen.text((305,i*32-3),"".join(t.legend[v] for v in codes[i,:lens[i]]),font=f,fill=0)
        for x in center[i,:lens[i]]:
            pen.point((int(x)*4+2,i*32+31),fill=0)
    im.save(L/"composition.png")


if __name__=="__main__":
    preview()
