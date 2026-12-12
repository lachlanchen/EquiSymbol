"""One optical surface for typed questions, photographs and anonymous glyphs.

The local camera and native LM have no dependency on a pretrained partner.
Partner-assisted replies record their own full generation and evidence trail.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading

import torch

from radial.stream_actions import Spellings, Alphabet
from radial.stream_agent import Answer
from radial.stream_capture import CaptureLayer, Capture
from radial.stream_decoding import Decoder
from radial.stream_dialogue import Turn
from radial.stream_engine import load,DEFAULT
from radial.stream_factor_code import VisualChannel
from radial.stream_field import FieldDecoder
from radial.stream_output import Surface, Feedback, output
from radial.stream_shelf import Page
from radial.stream_weave import Bank


@dataclass(frozen=True)
class Request:
    seen: Capture
    question: Capture|None
    history: tuple[tuple[str,str],...]

    @property
    def query(self):
        return self.seen if self.question is None else self.question

    def turns(self):
        return tuple(z for q,a in self.history for z in (Turn('user',q),Turn('history',a)))


@dataclass(frozen=True)
class Visit:
    head: str
    page: Page|None
    call: object
    generator: str


@dataclass(frozen=True)
class Response:
    query: Request
    generator: str
    output: Surface
    bank: Bank
    visit: Visit|None
    raw: object
    details: dict

    @property
    def visual(self):
        return self.output.drawing.surface

    @property
    def projection(self):
        return self.output.reading

    def picture(self,**settings):
        return self.output.drawing.render(**settings)

    def receipt(self,*,trace=False):
        rec=self.output.receipt()
        rec.update(generator=self.generator,details=self.details)
        if self.visit is not None:
            v=self.visit
            rec['consultation']=dict(head=v.head,found=v.page is not None,model=v.generator,
                citations=v.page.citations() if v.page is not None else [])
            if trace and v.call is not None:
                if hasattr(v.call,'describe'):
                    rec['consultation']['raw']=v.call.describe()
                elif hasattr(v.call,'ids'):
                    rec['consultation']['raw']=dict(ids=v.call.ids,stop=v.call.stop,text=v.call.text)
        if trace:
            if isinstance(self.raw,Answer):
                rec['generation']=dict(prefix=self.raw.prefix,available=self.raw.available,
                         steps=[vars(x) for x in self.raw.reply.trace])
            else:
                rec['generation']=self.raw.describe()
        return rec


class Direct(Feedback,Decoder):
    pass


class Explicit(Feedback,FieldDecoder):
    pass


def packed_decoder(model,channel):
    from radial.stream_causal import ConsistentDecoder
    class Compact(Feedback,ConsistentDecoder):
        pass
    return Compact(model.language,model.codec,model.address,causal=getattr(model._session,'ops',None))


def pick_indices(seen,excerpt=None,cap=768):
    """An excerpt always uses original cell indices, never an edited transcription."""
    f=seen.folio
    if not 1<=cap<=2048:
        raise ValueError('Invalid contact size')
    if len(f)<=cap:
        return tuple(range(len(f)))
    t=f.project(suggestions=True)
    if excerpt is not None and seen.view.text==t:
        a=max(0,min(len(f)-cap,(excerpt.start+excerpt.stop-cap)//2))
    else:
        a=0
    return tuple(range(a,a+cap))


def history_rows(history):
    if type(history) not in (list,tuple) or len(history)>16:
        raise ValueError('Expected a short sequence of question and reply pairs')
    rows=[]
    for item in history:
        if (not isinstance(item,(list,tuple)) or len(item)!=2 or
               not all(isinstance(x,str) and len(x)<=8192 for x in item)):
            raise ValueError('Unexpected conversation')
        rows.append(tuple(item))
    return tuple(rows)


class OpenModel:
    """A single serialized conversation at a time. No query-specific rules.

    The 'field' construction consumes the passed model's dictionary. Never
    restore or train it afterward. A deployment owns one instance and closes
    it when a study or service finishes.
    """
    def __init__(self,model,*,mode='dialogue',basis='direct',detector=None,partner=None,
                 edit=None,observe=None):
        if (model.training or model.tiles is None or mode not in ('continuation','dialogue')
                or basis not in ('direct','field','int8')):
            raise ValueError('Use a frozen model and a supported spelling basis')
        self.model=model
        self.mode=mode
        self.basis=basis
        self.guard=threading.RLock()
        self.partner=partner
        self.camera=CaptureLayer(model,detector=detector)
        self.channel=VisualChannel(Alphabet.native(Spellings(model.tiles),model.codec))
        if basis=='field':
            reader=Explicit(model.language,model.codec,model.tiles,model.address,
                            edit=edit,observe=observe)
        elif edit is not None or observe is not None:
            raise ValueError('Interventions need field coordinates')
        elif basis=='int8':
            reader=packed_decoder(model,self.channel)
        else:
            reader=Direct(model.language,model.codec,model.address,compact=True)
        reader.channel=self.channel
        self.model._session=reader

    @classmethod
    def load(cls,card=DEFAULT,*,root=None,expected=None,device='cpu',with_shelf=True,
             basis='direct',locator=None,partner=None):
        args={} if root is None else dict(root=root)
        if basis=='int8':
            from radial.stream_small import load_compact
            if str(device)!='cpu':
                raise ValueError('Packed models require a CPU')
            m,spec=load_compact(card,expected=expected,with_shelf=with_shelf,**args)
        else:
            m,spec=load(card,expected=expected,device=device,with_shelf=with_shelf,**args)
        if spec.get('format') not in ('equisymbol-stream/2','equisymbol-stream/3-cpu'):
            raise ValueError('Use the current stream deployment')
        detection=None
        if locator is not None:
            from radial.stream_locator import RegionLayer
            path,identity=locator
            detection=RegionLayer.load(m.camera.reader,path,expected=identity)
        agent=cls(m,mode=spec['mode'],basis=basis,detector=detection)
        if partner is not None:
            agent.connect(**partner)
        return agent,spec

    def connect(self,**kwargs):
        from radial.stream_partner import Partner
        with self.guard:
            if self.partner is not None:
                raise ValueError('A visual partner is already attached')
            self.partner=Partner.load(self.model.tiles,destination=self.channel,**kwargs)
            return self.partner

    def close(self):
        with self.guard:
            if self.model.shelf is not None:
                self.model.shelf.close()
                self.model.shelf=None
            self.partner=None

    def see(self,value,question=None,history=()):
        """No privileged roles, character readings or code assignments from a caller."""
        with self.guard:
            seen=self.camera(value)
            q=self.camera(question) if question is not None else None
            if q is not None and not q.view.text.strip():
                raise ValueError('A document query cannot be empty')
            return Request(seen,q,history_rows(history))

    def _wire(self,c):
        # Use exact typed pixels or an explicitly marked, fallible optical view.
        f=c.folio
        if f and all(g.text is not None for g in f.cells):
            transport=self.channel.input(f)
        else:
            transport=self.channel.text(c.view.text)
        if transport.addresses!=tuple(c.view.ids):
            raise RuntimeError('Glyph and byte input paths disagree')
        return transport

    @torch.inference_mode()
    def native(self,query,*,limit=128,can_read=True,resolve=True,**kwargs):
        """Unassisted generation. An unlabelled position has no implicit text ID."""
        with self.guard:
            inp=self._wire(query.seen)
            hints=[inp.summary()]
            if query.question is not None:
                hints.append(self._wire(query.question).summary())
            if self.mode=='continuation':
                if query.question is not None or query.history:
                    raise ValueError('Continuation weights accept one stream, without chat roles')
                raw=self.model.continue_text(query.seen.view,limit=limit,**kwargs)
            else:
                raw=self.model(query.seen.view,question=query.question.view if query.question else None,
                        history=query.turns(),limit=limit,can_read=can_read,**kwargs)
            selected=pick_indices(query.seen,raw.excerpt)
            bank=Bank.empty().include(query.seen.folio,selected)
            visit=None
            if raw.lookup is not None:
                rec=raw.lookup
                visit=Visit(rec.head,rec.page,rec.request,'native')
                bank=bank.page(rec.page,self.model.shelf)
            msg=output(self.channel,raw.reply.ids,raw.reply.stop,bank=bank if resolve else None)
            if msg.valid_utf8 and msg.text!=raw.generated and raw.reply.stop!='invalid_request':
                raise RuntimeError('Surface changed the emitted spelling')
            return Response(query,'native',msg,bank,visit,raw,
                dict(basis=self.basis,mode=self.mode,source_indices=selected,
                     missing_text=sum(c.text is None and c.suggested is None for c in query.seen.folio.cells),
                     sources=hints,excerpt=vars(raw.excerpt) if raw.excerpt else None,
                     prior_turns_removed=raw.dropped_turns))

    def assisted(self,query,**kwargs):
        from radial.stream_consult import assisted
        if self.partner is None:
            raise ValueError('Attach a local visual partner for this mode')
        with self.guard:
            return assisted(self,query,**kwargs)

    def __call__(self,value,*,question=None,history=(),route='native',**kwargs):
        obs=self.see(value,question,history)
        if route=='native':
            return self.native(obs,**kwargs)
        if route in ('partner','assisted'):
            return self.assisted(obs,stock=route=='partner',**kwargs)
        raise ValueError('Unknown generation route')
