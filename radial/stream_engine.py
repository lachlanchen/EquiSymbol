"""Local model loader and image, stream and text entry point.

No training imports, assessment data, automatic retrieval rules or third-party
model runtime. The camera, selection and language parameters belong to one
module. An optional library can be opened by a generated address.
"""
from __future__ import annotations

from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
import sys

from radial.glyph_steady import SteadyCamera
from radial.ink_model import restore_language
from radial.stream_agent import Assistant
from radial.stream_raster import Tiles
from radial.stream_release import HERE, BUNDLE, data, load as legacy, sources
from radial.stream_shelf import file_hash
from radial.stream_structure import Structure

FORMAT = 'equisymbol-stream/2'
DEFAULT = BUNDLE/'release/model.json'
REQUIRED = {'vision','sign','stencil','prior','palette','locator'}


def paths(card):
    """All paths are relative to an explicit read-only model root."""
    a=card['assets']
    if set(a)!=REQUIRED:
        raise ValueError('Incomplete camera, grid or selector configuration')
    fixed={'vision':'vision.json','sign':'script.json','palette':'manifest.json'}
    if any(Path(a[x]).name!=name for x,name in fixed.items()):
        raise ValueError('Unexpected package layout')
    required={card['language']['file'],*a.values()}
    for key,names in [('vision',('layout.safetensors','line.safetensors','compass.safetensors',
                                 'bytes.json','alphabet.json')),
                      ('sign',('sign.safetensors','sign.json','alphabet.json',
                               'script.safetensors','isolation.safetensors','isolation.json')),
                      ('palette',('palette.bin',))]:
        required.update(str(Path(a[key]).with_name(f)) for f in names)
    return required


def resolve(base,path):
    p=Path(path)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Model assets must stay under their root')
    dest=(base/p).resolve()
    if not dest.is_relative_to(base.resolve()):
        raise ValueError('Model asset escapes its root')
    return dest


def verify(card,root=HERE):
    if card.get('format')!=FORMAT or card['mode'] not in ('dialogue','continuation'):
        raise ValueError('Unsupported version or model type')
    if card.get('camera')!='steady' or card.get('selector')!='packet':
        raise ValueError('Unrecognized visual model or locator')
    if set(card['bindings'])!=paths(card):
        raise ValueError('Wrong number or identities of bound assets')
    root=Path(root)
    for name in ('file','pictures'):
        if (card.get('library') or {}).get(name):
            resolve(root,card['library'][name])
    for name,expected in card['bindings'].items():
        p=resolve(root,name)
        if not p.is_file() or file_hash(p)!=expected:
            raise ValueError(f'Unavailable or changed model asset {name}')
    return card['bindings']


def load(path=DEFAULT,*,root=HERE,device='cpu',compact=True,with_shelf=True,expected=None):
    """Keep image and page work on CPU. device specifies the language decoder."""
    path=Path(path)
    raw=path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError('Unexpected model release')
    card=json.loads(raw)
    root=Path(root)
    if card.get('format')=='equisymbol-stream/1':
        return legacy(path,root=root,device=device,compact=compact,with_shelf=with_shelf)
    bound=verify(card,root)
    a=card['assets']
    camera=SteadyCamera.load(root=(root/a['vision']).parent,private=(root/a['sign']).parent,
        mode='spelling',stencil=root/a['stencil'],expected=bound[a['stencil']],
        prior=root/a['prior'],prior_sha=bound[a['prior']])
    grid=Tiles.load((root/a['palette']).parent,expected=bound[a['palette']])
    locator=Structure.load(root/a['locator'],bound[a['locator']])
    item=card['language']
    net,address=restore_language(root/item['file'],item['config'],bound[item['file']],device=device)
    model=Assistant(camera,net,address=address,compact=compact,tiles=grid,locator=locator).eval()
    components=counts(model)
    if card['components']!=components or sum(components.values())!=card['parameters']:
        raise ValueError('Parameter counts differ from the release')
    if with_shelf:
        model.shelf=sources(card,root)
    return model,card


def counts(model):
    return {k:sum(p.numel() for p in m.parameters()) if m is not None else 0 for k,m in (
        ('language',model.language),('address',model.address),('camera',model.camera),
        ('locator',model.locator))}


def bounded_prefix(model,obs,cap):
    """Reserve a complete, live prefix for document continuation."""
    n=model.language.cfg.context-cap
    if n<1:
        raise ValueError('No room left for the prompt')
    if len(obs.ids)<=n:
        return obs
    start=obs.spans[-n][0]
    while start<len(obs.text):
        seq=model.inspect(obs.text[start:])
        if len(seq.ids)<=n:
            return seq
        start+=1
    raise ValueError('Empty continuation')


def read_input(args):
    if args.text is not None:
        return args.text
    if args.image:
        return args.image.read_bytes()
    if args.stream:
        content=data(args.stream)
        if not isinstance(content,dict):
            raise ValueError('Expected a stream object')
        return content
    return sys.stdin.read()


def serial(result):
    obs=result.observation
    payload=dict(observation=obs.payload(), reply=asdict(result.reply), output=result.output.payload(),
                 prefix=result.prefix,available=result.available)
    if result.lookup:
        x=result.lookup
        payload.update(lookup=dict(head=x.head,field=x.field,found=x.found,request=asdict(x.request),
                                  citations=x.page.citations() if x.page else []))
    if getattr(result,'excerpt',None):
        payload.update(excerpt=asdict(result.excerpt))
    return payload


def export(folder,model,observation,answer=None,*,balanced=False):
    """Atomic creation of the user-visible directory, without stale pages."""
    import tempfile
    folder=Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        stage=Path(work)/'files'
        stage.mkdir()
        def save(name,obj):
            (stage/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
        entries=[('input',observation)]
        if answer is not None:
            entries.append(('output',answer.output))
        for key,v in entries:
            save(key+'.ids.json',dict(alphabet=v.alphabet,ids=v.ids))
            save(key+'.glyphs.json',dict(alphabet=v.alphabet,codepoints=list(map(ord,v.text))))
            if hasattr(model,'pages'):
                for i,sheet in enumerate(model.pages(v)):
                    (stage/f'{key}-{i+1}.png').write_bytes(sheet.png)
            if balanced:
                from radial.stream_symbols import packet
                save(key+'.balanced.json',packet(v))
        save('result.json',serial(answer) if answer is not None else observation.payload())
        stage.rename(folder)


def main():
    import cv2
    import torch
    p=argparse.ArgumentParser(description='Read an unmarked image or run the local model')
    p.add_argument('--card',type=Path,default=DEFAULT)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda:0','cuda:1'])
    p.add_argument('--threads',type=int,default=1)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--text')
    group.add_argument('--image',type=Path)
    group.add_argument('--stream',type=Path)
    p.add_argument('--question',help='Use the input as a document and ask about it')
    p.add_argument('--inspect',action='store_true',help='Read the input only')
    p.add_argument('--no-library',action='store_true')
    p.add_argument('--out',type=Path,help='New directory for pixels, stream and decoder trace')
    p.add_argument('--balanced',action='store_true',help='Also export expanded balanced words')
    p.add_argument('--raw',action='store_true',help='Do not constrain the decoder to complete UTF-8')
    p.add_argument('--limit',type=int,default=128)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    if not 1<=args.threads<=16 or args.limit<=0:
        p.error('Use 1 to 16 threads and a positive limit')
    if args.balanced and not args.out:
        p.error('Balanced export needs --out')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model,card=load(args.card,device=args.device,with_shelf=not (args.no_library or args.inspect))
    try:
        obs=model.inspect(read_input(args))
        kwargs=dict(limit=args.limit,wire=not args.raw)
        if args.inspect:
            answer=None
        elif not obs.text.strip():
            p.error('No input could be read')
        elif card['mode']=='continuation':
            if args.question is not None:
                p.error('The selected checkpoint has not reached instruction training')
            if args.limit>=model.language.cfg.context:
                p.error('Requested continuation fills the context')
            answer=model.continue_text(bounded_prefix(model,obs,args.limit),**kwargs)
        else:
            answer=model(obs,question=args.question,can_read=not args.no_library,**kwargs)
        if args.out:
            export(args.out,model,obs,answer,balanced=args.balanced)
        if args.json:
            print(json.dumps(serial(answer) if answer is not None else obs.payload(),ensure_ascii=False))
        else:
            print(answer.generated if answer is not None else obs.text)
            if answer is not None:
                print('stop',answer.reply.stop,'steps',len(answer.reply.trace),file=sys.stderr)
    finally:
        if model.shelf:
            model.shelf.close()


if __name__=='__main__':
    main()
