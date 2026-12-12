"""Package and open an eight-bit release without restoring dense inference weights."""
from __future__ import annotations

from dataclasses import asdict
import copy
import json
from pathlib import Path

from safetensors.torch import load_file

from radial.glyph_steady import SteadyCamera
from radial.stream_agent import Assistant
from radial.stream_engine import FORMAT, HERE, verify, resolve
from radial.stream_precision import PackedLM, Dot, Packed
from radial.stream_pointer import AddressHead
from radial.stream_raster import Tiles
from radial.stream_release import sources
from radial.stream_shelf import file_hash
from radial.stream_structure import Structure


SMALL='equisymbol-stream/3-cpu'


def relative(path,root):
    return str(Path(path).resolve().relative_to(Path(root).resolve()))


def package(compact,base,*,address=None,root=HERE,reference=None):
    """Bind shared sensor files, optional copy head and a private int8 file.

    The parent card remains available for full precision tests. No paths to
    full-precision tensors are required when restoring this release.
    """
    root=Path(root)
    if base.get('format')!=FORMAT:
        raise ValueError('Expected the camera and full language manifest')
    card=copy.deepcopy(base)
    full=card['language']['file']
    card['format']=SMALL
    card['parent_language']=card['bindings'].pop(full)
    card['reference']=reference
    name=relative(compact,root)
    card['language']['file']=name
    card['bindings'][name]=file_hash(root/name)
    card['weight_bytes']=sum((root/f).stat().st_size for f in card['bindings'])
    if (address is None)!=(base['components']['address']==0):
        raise ValueError('Missing or extraneous pointer')
    if address is not None:
        fname=relative(address,root)
        card['pointer']=dict(file=fname,sha256=file_hash(address))
        card['weight_bytes']+=Path(address).stat().st_size
    # The packed path replaces exactly one language asset in the previous
    # card. The optional pointer lives separately and is independently bound.
    verify(dict(card,format=FORMAT),root)
    return card


def logical(model):
    """Scalar parameters represented by the packed arrays, excluding scales."""
    # PackedKeys stores the trained tail projection as a frozen buffer.
    return model.dic.projection.numel()+sum(p.numel() for p in model.parameters())+sum(
        p.m*p.k for p in model.modules() if isinstance(p,Packed))


def load_compact(path,*,expected=None,root=HERE,with_shelf=True):
    root=Path(root)
    card=json.loads(Path(path).read_bytes())
    if expected is not None and file_hash(path)!=expected:
        raise ValueError('Unexpected compact release')
    if card.get('format')!=SMALL:
        raise ValueError('Supply the eight-bit card')
    bound=verify(dict(card,format=FORMAT),root)
    a=card['assets']
    cs=card['components']
    language=card['language']
    basis=language['file']
    lm=PackedLM.restore(resolve(root,basis),bound[basis],Dot())
    if (lm.mode!='int8' or asdict(lm.cfg)!=language['config']
            or logical(lm)!=cs['language']):
        raise ValueError('Mismatched compact language metadata')
    extra=None
    total=sum((root/name).stat().st_size for name in bound)
    if 'pointer' in card:
        address=card['pointer']
        state=resolve(root,address['file'])
        if address['file'] in bound or file_hash(state)!=address['sha256']:
            raise ValueError('Unverified address projection')
        tensors=load_file(str(state))
        extra=AddressHead(lm.cfg.width,tensors['key.weight'].shape[0])
        extra.load_state_dict(tensors,strict=True,assign=True)
        extra.eval().requires_grad_(False)
        total+=state.stat().st_size
    if total!=card['weight_bytes'] or (not cs['address'])!=(extra is None):
        raise ValueError('Unexpected deployed footprint')
    camera=SteadyCamera.load(root=(root/a['vision']).parent,private=(root/a['sign']).parent,
        mode='spelling',stencil=root/a['stencil'],expected=bound[a['stencil']],
        prior=root/a['prior'],prior_sha=bound[a['prior']])
    palette=Tiles.load((root/a['palette']).parent,expected=bound[a['palette']])
    selector=Structure.load(root/a['locator'],bound[a['locator']])
    for name,part in (('camera',camera),('address',extra),('locator',selector)):
        actual=sum(v.numel() for v in part.parameters()) if part is not None else 0
        if cs[name]!=actual:
            raise ValueError('Mismatched parameter inventory')
    if sum(cs.values())!=card['parameters']:
        raise ValueError('Unverified parameter budget')
    model=Assistant(camera,lm,address=extra,compact=True,tiles=palette,locator=selector).eval()
    if with_shelf:
        model.shelf=sources(card,root)
    # Also give low-level users the same numerical path. OpenModel adds
    # visual feedback and reuses the same trained weights.
    from radial.stream_causal import ConsistentDecoder
    model._session=ConsistentDecoder(lm,camera.codec,extra)
    return model,card
