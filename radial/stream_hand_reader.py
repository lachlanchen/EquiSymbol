"""Connect the optical page partition to the local vocabulary and output layer."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import numpy as np
from PIL import Image

from radial.stream_atlas import Assignment,measure,luminance
from radial.stream_folio import Folio,Glyph,NotFolio
from radial.stream_hand_page import plane


@dataclass(frozen=True)
class Sheet:
    original:Folio
    optical:Folio

    def __post_init__(self):
        if len(self.original)!=len(self.optical):
            raise ValueError('Each optical slot must address an original')

    @classmethod
    def direct(cls,folio):
        # Without a page the exchange convention is dark ink on white.
        # This also handles a tight crop of a solid black dot.
        optical=[]
        for g in folio.cells:
            gray=np.pad(luminance(g),1,constant_values=255)
            optical.append(Glyph.from_image(Image.fromarray(gray),method='framed-view'))
        return cls(folio,Folio(tuple(optical)))

    @classmethod
    def inspect(cls,image,splitter):
        page,mask=plane(image)
        rectangles=splitter.locate(mask)
        cells=[]
        images=[]
        for item in rectangles:
            box=item.box
            cells.append(Glyph.from_image(page.crop(box),box=box,line=item.line,method='handwriting'))
            x,y,r,b=box
            # A dot or stroke can touch all four edges. Estimate polarity
            # on the complete document before cropping. Preserve the original
            # color, shape, position and alpha in a separate value slot.
            field=np.pad(mask[y:b,x:r],1,mode='constant')
            frame=Image.fromarray(np.where(field,np.uint8(0),np.uint8(255)))
            images.append(Glyph.from_image(frame,line=item.line,method='binary-view'))
        return cls(Folio(tuple(cells)),Folio(tuple(images)))

    @classmethod
    def read(cls,value,splitter):
        if isinstance(value,cls):
            return value
        if isinstance(value,Folio):
            return cls.direct(value)
        try:
            return cls.direct(Folio.read(value))
        except NotFolio:
            if isinstance(value,(bytes,bytearray)):
                with Image.open(BytesIO(value)) as photo:
                    return cls.inspect(photo,splitter)
            return cls.inspect(value,splitter)


class ReferencePage:
    """A support page binds a new output vocabulary. No optimizer runs."""
    def __init__(self,reader,splitter,reference,values=None):
        self.splitter=splitter
        self.reference=Sheet.read(reference,splitter)
        self.index=reader.bind(self.reference.optical,
                               self.reference.original if values is None else values)

    def __call__(self,value,*,reject=True,edit=None):
        query=Sheet.read(value,self.splitter)
        z,valid=measure(self.index.reader.model,query.optical,self.index.reader.views)
        field,scores=self.index.keys.predict(z,edit=edit)
        # Resolve a rejected query back to its source. Never return the
        # thresholded page or the normalized feature extractor's image.
        saved=self.index.resolve(query.original,field,scores,valid,reject)
        return Assignment(query.original,saved.surface,self.reference.original.fingerprint,
               saved.value_hash,saved.best,saved.runner,saved.used,saved.score,saved.margin,
               saved.words,saved.raw_field,saved.scores)
