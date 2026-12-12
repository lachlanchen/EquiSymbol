"""Load the local EquiSymbol bundle from weights, data fingerprints and config."""
from __future__ import annotations

import json
from pathlib import Path

from radial.glyph_detail import DetailCamera
from radial.ink_model import EquiSymbol
from radial.stream_shelf import Shelf, file_hash


HERE = Path(__file__).resolve().parents[1]
BUNDLE = HERE/'evidence/stream-v1'


def data(path):
    return json.loads(Path(path).read_text())


def check_release(card,root=HERE):
    if card.get('format')!='equisymbol-stream/1' or card['mode'] not in ('continuation','dialogue'):
        raise ValueError('Unexpected model format')
    for f,digest in card['bindings'].items():
        p=(root/f).resolve()
        if not p.is_relative_to(root.resolve()) or file_hash(p)!=digest:
            raise ValueError('A local asset is missing or differs from the released model')
    model=card['language']
    if model['file'] not in card['bindings']:
        raise ValueError('Unbound checkpoint')
    if not all(x in card['bindings'] for x in card['assets'].values()):
        raise ValueError('Unbound image assets')


def perception(card,root=HERE,device='cpu'):
    files=card['assets']
    options=dict(root=(root/files['vision']).parent, device=device)
    if files.get('sign'):
        options['private']=(root/files['sign']).parent
    if card['camera']=='detail':
        return DetailCamera.load(**options)
    if card['camera']=='stencil':
        from radial.glyph_small import SmallCamera
        return SmallCamera.load(**options,stencil=root/files['stencil'],
                                expected=card['bindings'][files['stencil']])
    raise ValueError('Unknown optical architecture')


def sources(card,root=HERE):
    address=card.get('library')
    if not address:
        return None
    return Shelf(root/address['file'],sha256=address['index'],
                 tiles=root/address['pictures'] if address.get('pictures') else None,
                 tile_hash=address.get('tiles'))


def load(path,*,root=HERE,device='cpu',with_shelf=True,compact=True):
    root=Path(root)
    card=data(path)
    check_release(card,root)
    camera=perception(card,root,device)
    slot=card['language']
    model=EquiSymbol.load(camera,root/slot['file'],slot['config'],
                sha256=card['bindings'][slot['file']],device=device,compact=compact)
    if card.get('parameters')!=sum(p.numel() for p in model.parameters()):
        raise ValueError('Model implementation differs from the stored configuration')
    if with_shelf:
        model.shelf=sources(card,root)
    return model,card
