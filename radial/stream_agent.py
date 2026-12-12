"""One assistant over camera input, Unicode and editable visual streams."""
from __future__ import annotations
from dataclasses import dataclass,replace

import numpy as np
from PIL import Image

from radial.ink_model import EquiSymbol,Result
from radial.stream_dialogue import Turn,encode_turn
from radial.stream_focus import SPAN,Excerpt,extract
from radial.stream_raster import Sheet,Tiles,NotASheet,MAX_CELLS,MAX_DIM,SIZE
from radial.stream_symbols import packet
from radial.stream_vision import Stream,image_from


@dataclass(frozen=True)
class Answer(Result):
    sheets:tuple[Sheet,...]=()
    excerpt:Excerpt|None=None
    dropped_turns:int=0

    @property
    def sheet(self):
        return self.sheets[0] if len(self.sheets)==1 else None


def whole_history(codec,history,available):
    """Retain a suffix of complete exchanges, never a dangling answer."""
    turns=tuple(history)
    units=[]
    group=[]
    n=0
    for turn in turns:
        if not isinstance(turn,Turn) or turn.role not in ('user','image','history','assistant'):
            raise ValueError('Expected previous messages with unprivileged roles')
        n+=len(encode_turn(codec,turn))
        group.append(turn)
        if turn.role in ('assistant','history'):
            if len(group)<2:
                raise ValueError('Assistant reply has no preceding question')
            units.append((group,n))
            group=[]
            n=0
    if group:
        raise ValueError('Missing reply in previous dialogue')
    keep=0
    for messages,count in reversed(units):
        if available<count:
            break
        available-=count
        keep+=len(messages)
    return list(turns[len(turns)-keep:]),len(turns)-keep


class Assistant(EquiSymbol):
    """A typed question and a photograph of its wording enter the same role.

    A separate question makes the first argument the document. The query
    can also be visual. Narrowing is available only with a verified selector.
    """
    def __init__(self,camera,language,*,address=None,shelf=None,compact=False,tiles=None,locator=None):
        super().__init__(camera,language,address=address,shelf=shelf,compact=compact)
        self.tiles=tiles
        self.locator=locator

    def inspect(self,value):
        if isinstance(value,Stream):
            if value.alphabet!=self.codec.sha:
                raise ValueError('Unexpected symbol table')
            rec=self.codec.project(value.text)
            if (value.ids,value.spans)!=(rec.ids,rec.spans):
                raise ValueError('Stream addresses do not reproduce its text')
            return value
        if isinstance(value,tuple) and value and all(isinstance(x,Sheet) for x in value):
            if self.tiles is None or len(value)>16:
                raise ValueError('Unexpected glyph sheet collection')
            parts=[]
            size=0
            for sheet in value:
                segment=self.tiles.read(sheet.png,explicit=True)
                size+=len(segment)
                if size>131072:
                    raise ValueError('Too many input glyphs')
                parts.append(segment)
            return self.camera.reader.emit(''.join(parts),source='tiles')
        if isinstance(value,Sheet):
            value={'sheet':value.png}
        if isinstance(value,dict) and 'sheet' in value:
            if self.tiles is None or set(value)!={'sheet'}:
                raise ValueError('Supply only the glyph sheet to the explicit reader')
            text=self.tiles.read(value['sheet'],explicit=True)
            return self.camera.reader.emit(text,source='tiles')
        if self.tiles is not None and isinstance(value,(Image.Image,np.ndarray,bytes,bytearray)):
            pic=image_from(value)
            try:
                text=self.tiles.read(pic,explicit=False)
            except NotASheet:
                return self.camera(pic)
            return self.camera.reader.emit(text,source='tiles')
        return self.camera(value)

    def visualize(self,value,*,columns=32):
        if self.tiles is None:
            raise ValueError('This version has no glyph palette')
        return self.tiles.render(self.inspect(value).text,columns)

    def pages(self,value):
        """Lossless ordered PNG transport up to the input layer's stream limit."""
        if self.tiles is None:
            raise ValueError('This version has no glyph palette')
        return self._pages(self.inspect(value).text)

    def _pages(self,text):
        cols=32 if len(text)<=32*(MAX_DIM//SIZE) else 64
        step=min(MAX_CELLS,cols*(MAX_DIM//SIZE))
        return tuple(self.tiles.render(text[i:i+step],columns=cols)
                     for i in range(0,max(1,len(text)),step))

    def symbols(self,value):
        return packet(self.inspect(value))

    def _result(self,observation,answer,prefix,available,visit=None):
        # Preserve both raw decoder addresses and the exact displayed Unicode.
        base=super()._result(observation,answer,prefix,available,visit)
        images=self._pages(base.output.text) if self.tiles is not None else ()
        return Answer(**vars(base),sheets=images)

    def prepare(self,value,question=None,history=(),*,limit=128):
        if type(limit)!=int or limit<=0:
            raise ValueError('Positive integer answer length required')
        view=self.inspect(value)
        excerpt=None
        # Maintain up to the calibrated 128-token reserve. Generation itself
        # always respects the remaining context and reports the actual stop.
        capacity=self.language.cfg.context
        reserve=min(limit,128,capacity//4)
        budget=capacity-reserve+1-2   # START and final ASSISTANT
        if question is None:
            text=view.text
            n=len(view.ids)
            if n+2>capacity-2:
                keep=budget-2
                excerpt=extract(self.codec,view,n-keep,keep,'recent')
                text=excerpt.text
                n=excerpt.tokens
            message=[Turn('user',text)]
            spent=n+2
        else:
            q=self.inspect(question)
            if not q.text.strip():
                raise ValueError('Expected a document question')
            text=view.text
            n=len(view.ids)
            # Two role markers and two END markers in addition to the above.
            room=budget-len(q.ids)-4
            if n>room:
                if n+len(q.ids)+6<=capacity:
                    # Never shorten an input that really fits. A long answer
                    # may hit the context limit. That stop is exposed as such.
                    pass
                elif room<4:
                    raise ValueError('The question alone fills the context')
                elif self.locator is None:
                    raise ValueError('This version has no qualified long-page selector')
                else:
                    excerpt=self.locator.locate(self.codec,view,q.text,limit=min(SPAN,room))
                    text=excerpt.text
                    n=excerpt.tokens
            message=[Turn('image',text),Turn('user',q.text)]
            spent=n+len(q.ids)+4
        retained,dropped=whole_history(self.codec,history,max(0,budget-spent))
        return view,retained+message,excerpt,dropped

    def forward(self,value,*,question=None,history=(),**kwargs):
        obs,messages,excerpt,dropped=self.prepare(value,question,history,limit=kwargs.get('limit',128))
        answer=self.respond(obs,messages,**kwargs)
        return replace(answer,excerpt=excerpt,dropped_turns=dropped)
