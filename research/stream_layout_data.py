"""Compose paragraphs, columns and single lines with exact localization targets."""
from PIL import Image
import torch
from torch.nn import functional as F
from research.stream_type import Typesetter
from research.stream_legend import ROOT


def pages(types, b=12, h=192,w=384,strength=1.):
    dev=types.device
    a = 8
    cells = a*2
    def u(shape,lo,hi):
        return torch.rand(shape,device=dev)*(hi-lo)+lo
    def field(lo,hi):
        return u((b,1,1),lo,hi)
    def scores(lo,hi):
        return u((b,cells),lo,hi)
    stripes,_,_,_=types.draw(b*cells,strength=.15)
    evidence=stripes[:,0]>.37
    # Ink envelopes follow the physical extent of the font, including ascenders and punctuation.
    def bounds(line,default):
        x=torch.arange(line.size(1),device=dev)
        lo=torch.where(line,x,line.size(1)).amin(1).float()
        hi=torch.where(line,x+1,0).amax(1).float()
        valid=hi>lo
        return torch.where(valid,lo,0.).view(b,cells),torch.where(valid,hi,default).view(b,cells)
    l,r=bounds(evidence.any(1),16.)
    t,z=bounds(evidence.any(2),22.)
    rows=torch.randint(1,a+1,(b,1,1),device=dev)
    cols=(field(0,1)<.24).long()+1
    pitch=torch.minimum((h-field(0,12))/rows,field(22,59))
    gap=field(0,1)*(h-rows*pitch)
    height=pitch.flatten(1)*scores(.42,.83)
    width=w/cols.flatten(1)
    sx=torch.minimum(height/(z-t).clamp_min(8)*scores(.90,1.06),(width-14)/(r-l))
    dx=4+(width-8-(r-l)*sx)*scores(0,.95)
    # Preserve aspect ratios in narrow columns.
    sy=torch.minimum(height/(z-t).clamp_min(8),sx*1.20)
    dy=(pitch.flatten(1)-(z-t)*sy)*scores(.25,.75)
    dx=dx+width*(torch.arange(cells,device=dev)%2)
    dy=dy+gap.flatten(1)+pitch.flatten(1)*(torch.arange(cells,device=dev)//2)
    use=(scores(0,1)>.045) | (torch.arange(cells,device=dev)==0)
    slope=field(-.065,.065)*strength
    xx=torch.arange(w,device=dev)[None,None,:]+.5
    yy=torch.arange(h,device=dev)[None,:,None]+.5-(xx-w*.5)*slope
    row=((yy-gap)/pitch).floor().long()
    col=(xx/(w/cols)).floor().long()
    selected=row.clamp(0,a-1)*2+col
    batch=torch.arange(b,device=dev)[:,None,None]
    get=lambda table: table[batch,selected]
    sxp=get(sx)
    syp=get(sy)
    x0=get(dx)
    y0=get(dy)
    x1=get(dx+(r-l)*sx)
    y1=get(dy+(z-t)*sy)
    x=(xx-x0)/sxp+get(l)
    y=(yy-y0)/syp+get(t)
    valid=get(use) & (row>=0) & (row<rows)
    src=torch.stack((x*(2./stripes.size(-1))-1,(y+selected*32)*(2./(cells*32))-1),-1)
    arr=F.grid_sample(stripes.reshape(b,1,cells*32,-1),src,align_corners=False)
    ink=arr[:,0]*valid*((x0-2<=xx)&(xx<x1+2)&(y>=0)&(y<32))
    # Half-resolution cell centers retain continuous geometry after the page tilt.
    def mid(v):
        return F.avg_pool2d(v[:,None].float(),2)[:,0]
    band_full=valid&(x0<=xx)&(xx<x1)&(yy-y0>.29*(y1-y0))&(y1-yy>.29*(y1-y0))
    area=mid(band_full)
    upper=mid((yy-y0)*band_full)/area.clamp_min(.25)
    lower=mid((y1-yy)*band_full)/area.clamp_min(.25)
    band=area>.5
    targets=torch.stack((band.float(),(upper/12).clamp_min(.05).log(),
                         (lower/12).clamp_min(.05).log()),1)
    # Paper illumination, scan noise and rulings unrelated to reading are negative pixels.
    shading=F.interpolate(torch.rand((b,1,4,5),device=dev),size=(h,w),mode="bilinear",align_corners=False)[:,0]
    rules=(yy-field(0,h)).abs()<field(-1.3,1.2)
    ink=ink*field(.62,1.18)+(shading-.25)*field(.02,.34)+rules*field(.25,.85)*strength
    ink=ink+torch.randn_like(ink)*field(.0,.11)*strength
    return ink[:,None].clamp(0,1),targets


def preview():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    types=Typesetter("cpu")
    a,y=pages(types,6)
    mask=F.interpolate(y[:,:1],scale_factor=2)
    colors=(1-torch.cat((a*.9,a*.9+mask*.5,a*.9+mask*.5),1)).clamp(0,1)
    sheet=colors.permute(0,2,3,1).reshape(3,2,192,384,3).permute(0,2,1,3,4).reshape(576,768,3)
    Image.fromarray((sheet*255).byte().numpy()).save(ROOT/"layout-synthesis.png")


if __name__=="__main__":
    preview()
