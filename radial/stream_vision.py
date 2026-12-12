"""Automatic page-to-glyph front end and the typed/injected intermediate representation."""
from dataclasses import asdict,dataclass
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from safetensors.torch import load_file
from torch import nn
import torch

from radial.glyph_line import GlyphLine
from radial.glyph_layout import Bands
from radial.glyph_page import page_regions,joined_text
from radial.glyph_orientation import Compass,Orientation,orient
from radial.glyph_columns import straighten,vertical_regions
from radial.glyph_pixels import Region,read_strips,ink_field,whole_line
from radial.stream_codec import StreamCodec


@dataclass(frozen=True)
class Row:
    text: str
    box: tuple
    confidence: float
    positions: tuple
    layout: float
    direction: str = "horizontal"


@dataclass(frozen=True)
class Stream:
    """A complete intermediate that can be exported without the original file."""
    text: str
    ids: tuple
    spans: tuple
    rows: tuple
    source: str
    alphabet: str
    orientation: Orientation = Orientation()
    deskew: float = 0.

    def payload(self):
        return {"text":self.text,"ids":list(self.ids),"spans":[list(s) for s in self.spans],
                "rows":[asdict(row) for row in self.rows],"source":self.source,
                "orientation":asdict(self.orientation),"deskew":self.deskew,
                "alphabet":self.alphabet,"codepoints":[ord(c) for c in self.text]}


def image_from(value):
    if isinstance(value,(bytes,bytearray)):
        if len(value)>24*1024*1024:
            raise ValueError("Encoded picture exceeds 24 MiB")
        with Image.open(BytesIO(value)) as pic:
            if pic.width*pic.height>32000000:
                raise ValueError("Image exceeds 32 megapixels")
            return pic.copy()
    if isinstance(value,Image.Image):
        return value
    if isinstance(value,np.ndarray) and value.dtype==np.uint8 and value.ndim in (2,3):
        return Image.fromarray(value)
    raise TypeError("Use Unicode, a glyph stream, encoded image, PIL image or byte array")


def line_record(region,answer):
    """Half-open approximate horizontal locations derive from the emission frames."""
    events=answer["events"]
    start,end=((region.top,region.bottom) if region.direction=="vertical" else (region.left,region.right))
    scale=(end-start)*4/answer["width"]
    coordinates=tuple((round(start+lo*scale,2),round(min(end,start+hi*scale),2),
                       round(math.exp(prob),7)) for _,lo,hi,prob in events)
    quality=math.exp(sum(v[3] for v in events)/len(events)) if events else 0.
    return Row(answer["text"],tuple(round(float(v),2) for v in
               [region.left,region.top,region.right,region.bottom]),quality,coordinates,
               float(region.score),region.direction)


def infer_regions(layout,ink):
    if not np.any(ink):
        return []
    items=page_regions(layout,ink)
    if not items:
        items=[whole_line(ink)]
    if len(items)>1024:
        raise ValueError("More than 1024 detected regions")
    return items


class StreamVision(nn.Module):
    """Text, images and codepoint/symbol streams use one downstream representation."""
    def __init__(self,layout,line,alphabet,codec,compass=None):
        super().__init__()
        self.layout=layout
        self.line=line
        self.alphabet=alphabet
        self.codec=codec
        self.compass=compass
        if len(alphabet)!=line.cfg.groups*line.cfg.size or len(set(alphabet))!=len(alphabet):
            raise ValueError("Incompatible optical alphabet")

    @classmethod
    def load(cls,root,device="cpu"):
        root=Path(root)
        manifest=json.loads((root/"vision.json").read_bytes())
        for filename in ("layout.safetensors","line.safetensors","compass.safetensors","alphabet.json","bytes.json"):
            if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=manifest["sha256"][filename]:
                raise ValueError("Readout asset differs: "+filename)
        layout,line,compass=Bands(),GlyphLine(),Compass()
        compass.load_state_dict(load_file(str(root/"compass.safetensors")))
        layout.load_state_dict(load_file(str(root/"layout.safetensors")))
        line.load_state_dict(load_file(str(root/"line.safetensors")))
        return cls(layout,line,json.loads((root/"alphabet.json").read_bytes())["alphabet"],
                   StreamCodec.load(root/"bytes.json"),compass).eval().to(device)

    def emit(self,text,source="generated",rows=(),orientation=Orientation(),deskew=0.):
        if len(text)>131072:
            raise ValueError("Glyph stream exceeds 131072 Unicode codepoints")
        projection=self.codec.project(text)
        return Stream(text,projection.ids,projection.spans,tuple(rows),source,self.codec.sha,orientation,deskew)

    def inject(self,*,codepoints=None,ids=None):
        if (codepoints is None)==(ids is None):
            raise ValueError("Supply one symbol sequence")
        if ids is not None:
            ids=list(ids)
            obj=self.emit(self.codec.decode(ids),"symbols")
            if list(obj.ids)!=ids:
                raise ValueError("Noncanonical segmentation")
            return obj
        points=list(codepoints)
        if any(type(i)!=int or i<0 or i>0x10ffff or 0xd800<=i<=0xdfff for i in points):
            raise ValueError("Invalid Unicode scalar")
        return self.emit("".join(map(chr,points)),"glyphs")

    def optical(self,ink):
        angle=Orientation() if self.compass is None else orient(self.compass,ink)
        correction=0.
        regions=[]
        if angle.turns:
            ink=np.ascontiguousarray(np.rot90(ink,-angle.turns))
        if angle.vertical:
            adjusted,correction=straighten(ink,vertical=True)
            regions=vertical_regions(adjusted)
        if not regions:
            correction=0.
            regions=infer_regions(self.layout,ink)
        outputs=read_strips(self.line,self.alphabet,regions)
        rows=tuple(line_record(region,item) for region,item in zip(regions,outputs,strict=True)
                     if item["text"])
        return rows,angle,correction

    @torch.inference_mode()
    def forward(self,value):
        if isinstance(value,Stream):
            if value.alphabet!=self.codec.sha or self.inject(ids=value.ids).text!=value.text:
                raise ValueError("Mismatched text and symbol stream")
            return value
        if isinstance(value,str):
            return self.emit(value,"typed")
        if isinstance(value,dict):
            if set(value) not in ({"ids"},{"codepoints"}):
                raise ValueError("Supply only ids or codepoints")
            return self.inject(**value)
        if self.training:
            raise RuntimeError("Use eval() before reading a page")
        rows,angle,slant=self.optical(ink_field(image_from(value)))
        return self.emit(joined_text(rows),"image",rows,angle,slant)
