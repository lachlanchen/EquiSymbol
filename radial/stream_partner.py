"""Optional local partner. Ordinary glyph content and internal control roles are disjoint.

The vision and text stacks are pretrained Qwen3-VL. Only their surface, wire
and field adapters are part of the small research model. All pictures stay
local. No external API or Python code from a model repository is loaded.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import threading

from PIL import Image, ImageOps
import torch

from radial.stream_actions import Alphabet, Spellings
from radial.stream_factor_code import VisualChannel
from radial.stream_folio import size_ok
from radial.stream_output import Surface, output
from radial.stream_partner_field import PartnerField, InputSide
from radial.stream_visual_slots import ROOT, REV, processor_plane, verified
from radial.stream_shelf import file_hash

CONTENT=151643
ENTRIES=151936
OPEN=151644
CLOSE=151645
START_IMAGE=151652
END_IMAGE=151653
PATCH=151655
LIMIT=8192
STOPS=(CLOSE,CONTENT)


@dataclass(frozen=True)
class Plane:
    """A normalized model view. The caller keeps any original crops separately."""
    image: Image.Image
    kind: str
    slots: int=0
    source: str=''

    @property
    def length(self):
        return (self.image.height//32)*(self.image.width//32)

    @classmethod
    def folio(cls,cells,columns=16):
        if not 0<len(cells)<=2048:
            raise ValueError('A contact sheet needs 1 to 2048 glyphs')
        return cls(cells.canvas(columns), 'cells',len(cells),cells.fingerprint)

    @classmethod
    def photo(cls,value,max_patches=768):
        """Fit a complete photograph onto a bounded grid. Never crop the edges."""
        if (not isinstance(value,Image.Image) or not size_ok(*value.size)
                or type(max_patches)!=int or not 16<=max_patches<=2048):
            raise ValueError('Expected a bounded visual input')
        photo=ImageOps.exif_transpose(value).convert('RGBA')
        paper=Image.new('RGB',photo.size,'white')
        paper.paste(photo,mask=photo.getchannel('A'))
        w,h=paper.size
        zoom=min(math.sqrt(max_patches*32**2/(w*h)),192./min(w,h))
        # Tiny photographs still need enough detail for the merger. Do not
        # depend on system fonts or the physical dimensions of a tablet.
        if min(w,h)>=192:
            zoom=min(zoom,1.)
        zoom=min(zoom,96.*32/max(w,h))
        p=max(1,round(w*zoom/32))
        q=max(1,round(h*zoom/32))
        while p*q>max_patches:
            if p>q:
                p-=1
            else:
                q-=1
        scale=min(32*p/w,32*q/h)
        resized=paper.resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.LANCZOS)
        out=Image.new('RGB',(32*p,32*q),'white')
        out.paste(resized,((out.width-resized.width)//2,(out.height-resized.height)//2))
        return cls(out,'picture',source=hashlib.sha256(paper.tobytes()).hexdigest())

    def description(self):
        return dict(kind=self.kind,size=self.image.size,positions=self.length,valid_slots=self.slots,
                    source=self.source,pixels=hashlib.sha256(self.image.tobytes()).hexdigest())


@dataclass(frozen=True)
class Request:
    ids: tuple[int,...]
    planes: tuple[Plane,...]
    traces: tuple[dict,...]

    def __post_init__(self):
        if not self.ids or len(self.ids)>LIMIT:
            raise ValueError('Query exceeds the local partner window')
        if any(type(i)!=int or not 0<=i<ENTRIES for i in self.ids):
            raise ValueError('Invalid prompt action')
        if self.ids.count(PATCH)!=sum(p.length for p in self.planes):
            raise ValueError('Expected one vision position per patch group')

    def describe(self):
        return dict(ids=self.ids,images=[a.description() for a in self.planes],carriers=self.traces)


def request(channel,parts,*,system='',history=()):
    """Build one chat prompt without interpreting raw special-token strings."""
    ids=[]
    images=[]
    traces=[]

    def write(s):
        if not isinstance(s,str) or len(s)>16368:
            raise ValueError('Expected bounded content')
        run=channel.text(s)
        if not all(0<=j<CONTENT for j in run.addresses):
            raise ValueError('Control in a content channel')
        ids.extend(run.addresses)
        traces.append(run.summary())

    def role(label):
        ids.append(OPEN)
        write(label+'\n')

    def end():
        ids.append(CLOSE)
        write('\n')

    if not isinstance(system,str):
        raise ValueError('System instructions must be text')
    if system:
        role('system')
        write(system)
        end()
    if len(history)>16:
        raise ValueError('Conversation too long')
    for q,a in history:
        role('user')
        write(q)
        end()
        role('assistant')
        write(a)
        end()
    role('user')
    elements=[parts] if isinstance(parts,(str,Plane)) else list(parts)
    if not elements or len(elements)>32:
        raise ValueError('No content or too many input parts')
    for piece in elements:
        if isinstance(piece,str):
            write(piece)
            continue
        if (not isinstance(piece,Plane) or not isinstance(piece.image,Image.Image)
                or piece.image.width%32 or piece.image.height%32
                or not 1<=piece.length<=4096 or not 0<=piece.slots<=piece.length):
            raise ValueError('A visual view needs an integral number of slots')
        images.append(piece)
        ids.extend([START_IMAGE,*([PATCH]*piece.length),END_IMAGE])
    if len(images)>8 or sum(p.length for p in images)>4096:
        raise ValueError('Too many visual positions')
    end()
    role('assistant')
    return Request(tuple(ids),tuple(images),tuple(traces))


@dataclass(frozen=True)
class Step:
    action: int
    raw: int
    log_p: float


@dataclass(frozen=True)
class Sequence:
    result: Surface
    request: Request
    scores: tuple[Step,...]
    basis: str

    def describe(self):
        return dict(basis=self.basis,model='Qwen3-VL-2B-Instruct',revision=REV,
                    request=self.request.describe(),output=self.result.receipt(),
                    scores=[vars(s) for s in self.scores])


class Partner:
    def __init__(self,net,channel,*,destination=None,field=False):
        if net.training or len(channel.alphabet.words)!=CONTENT:
            raise ValueError('Expected a frozen Qwen3-VL model and matching action table')
        self.guard=threading.RLock()
        self.net=net
        self.channel=channel
        self.destination=destination
        self.basis='direct'
        self.device=next(net.parameters()).device
        self.model_parameters=sum(p.numel() for p in net.parameters())
        self.visual_parameters=sum(p.numel() for p in net.model.visual.parameters())
        if field:
            self.to_field()

    @classmethod
    def load(cls,tiles,*,root=ROOT,device='cuda',destination=None,field=False):
        root=Path(root)
        spec=verified(root)
        for f in ('generation_config.json','tokenizer.json'):
            if file_hash(root/f)!=spec[f]['sha256']:
                raise ValueError('Unexpected local generation settings')
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
        dtype=torch.bfloat16 if torch.device(device).type=='cuda' else torch.float32
        net=Qwen3VLForConditionalGeneration.from_pretrained(str(root),local_files_only=True,
                dtype=dtype,attn_implementation='sdpa',use_safetensors=True)
        net.requires_grad_(False).eval().to(device)
        cfg=net.config
        if (net.get_input_embeddings().weight is not net.lm_head.weight
                or tuple(net.lm_head.weight.shape)!=(ENTRIES,2048)
                or (cfg.vision_start_token_id,cfg.image_token_id,cfg.vision_end_token_id)!=(
                    START_IMAGE,PATCH,END_IMAGE)
                or list(net.generation_config.eos_token_id)!=list(STOPS)):
            raise ValueError('Incompatible Qwen release')
        spelling=Spellings(tiles)
        channel=VisualChannel(Alphabet.qwen(spelling,root))
        return cls(net,channel,destination=destination,field=field)

    def to_field(self):
        with self.guard:
            if self.basis!='direct':
                raise ValueError('The partner is already in field coordinates')
            w=self.net.get_input_embeddings().weight
            if w is not self.net.lm_head.weight:
                raise ValueError('Untied input and output tables')
            head=PartnerField(w)
            self.net.model.set_input_embeddings(InputSide(head))
            self.net.lm_head=head
            self.basis='field'

    def make(self,parts,*,system='',history=()):
        return request(self.channel,parts,system=system,history=history)

    def _inputs(self,q):
        # Repeated temporal coordinates of image cells belong to one example.
        # Explicit padding masks prevent inference of packed training sequences.
        items=dict(input_ids=torch.tensor([q.ids],device=self.device,dtype=torch.long),
                   attention_mask=torch.ones(1,len(q.ids),device=self.device,dtype=torch.long),
                   cache_position=torch.arange(len(q.ids),device=self.device,dtype=torch.long))
        if q.planes:
            x,grid=processor_plane([p.image for p in q.planes])
            items.update(pixel_values=x.to(self.device),image_grid_thw=grid.to(self.device))
        return items

    @torch.inference_mode()
    def generate(self,q:Request,*,steps=128,bank=None,edit=None,observe=None,notify=None,
                 teacher=None,temperature=0.,top_p=.9,seed=0):
        """One call, its own KV cache. The decoder consumes the recovered glyph address.

        'teacher' is a numerical replay of a fixed trajectory, never used in
        interactive replies. Editing acts on the full field, before scoring.
        """
        if (not isinstance(q,Request) or type(steps)!=int or not 1<=steps<=1024
                or len(q.ids)+steps>LIMIT+1024 or not 0<=temperature<=2 or not 0<top_p<=1):
            raise ValueError('Invalid generation request')
        if edit is not None and self.basis!='field':
            raise ValueError('Use an explicit field for an intervention')
        if teacher is not None and (not 0<len(teacher)<=steps or temperature or
                    any(type(a)!=int or not 0<=a<CONTENT for a in teacher[:-1])):
            raise ValueError('Invalid replay')
        rng=None
        if temperature:
            rng=torch.Generator(device=self.device).manual_seed(seed)
        with self.guard:
            tokens=[]
            trace=[]
            status='cap'
            state=self._inputs(q)
            for t in range(steps if teacher is None else len(teacher)):
                out=self.net.model(return_dict=True,use_cache=True,**state)
                hidden=out.last_hidden_state[:,-1]
                if edit is None:
                    scores=self.net.lm_head(hidden)
                else:
                    scores=self.net.lm_head(hidden,edit=lambda z:edit(t,z))
                logits=scores[0].float()
                if observe is not None:
                    observe(t,hidden,logits)
                raw=int(logits.argmax().item())
                if teacher is not None:
                    chosen=teacher[t]
                elif temperature:
                    weights,rank=(logits/temperature).softmax(-1).sort(descending=True)
                    mass=weights.cumsum(-1)-weights
                    draw=torch.multinomial(weights.masked_fill(mass>=top_p,0.),1,generator=rng)
                    chosen=int(rank[draw].item())
                else:
                    chosen=raw
                if type(chosen)!=int or not 0<=chosen<ENTRIES:
                    raise ValueError('Invalid generated action')
                lp=float(logits.log_softmax(-1)[chosen].item())
                if not math.isfinite(lp):
                    raise ArithmeticError('Non-finite next-action score')
                trace.append(Step(chosen,raw,lp))
                tokens.append(chosen)
                if notify is not None:
                    notify(trace[-1])
                if chosen>=CONTENT:
                    status='eos' if chosen in STOPS else 'control'
                    break
                next_id=self.channel.feedback(chosen)
                state=dict(input_ids=state['input_ids'].new_tensor([[next_id]]),
                           cache_position=state['cache_position'][-1:]+1,
                           attention_mask=state['attention_mask'].new_ones(1,len(q.ids)+t+1),
                           past_key_values=out.past_key_values)
                del out
            msg=output(self.channel,tokens,status,bank=bank,destination=self.destination,entries=ENTRIES)
            return Sequence(msg,q,tuple(trace),self.basis)
