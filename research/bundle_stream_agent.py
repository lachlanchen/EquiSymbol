"""Join independently checked sensory weights, language and the visible alphabet."""
from pathlib import Path
import os
import resource
import time

import cv2
from safetensors import safe_open
import torch

from radial.stream_engine import FORMAT, counts, load, verify
from research.stream_legend import read,write,ROOT,ASSETS,EVIDENCE,sha

PREVIEW=EVIDENCE/'preview/model.json'
UPDATED=EVIDENCE/'preview/camera.json'
PROOFS={
 'optical-lock.json':'fbb2e9f7d7414d94ca16c5a7ec75b3169d54a50eb67dba64419718ef85ef0341',
 'optics/recount.json':'90b830c2648c30904a5186e9a92e34cb3ee5f1047c434b93f694e071d515a8a3',
 'tiles/replay.json':'bcec5eef3968f50dd1634f347c512d728dff8dfe2b88ce3b7bee6430b5b84fb1',
 'focus/bindings/result.json':'3f9f253ae499f9bc096f8e609ea9ef6d09f227180aa7c549f5218a9a59b923ef',
 'focus/bindings/fit.json':'7354f302aae4fbfcbc988514d9b44898f8fba9c1b5972ffa9557706921727141',
 'focus/bindings/recount.json':'dc3c68142ac2c38b009c5fa0247d0770dafd0d8966b8b6fd449b708074fd1330'
}


def sizes(path):
    lm=aux=0
    with safe_open(str(path),framework='numpy') as model:
        for name in model.keys():
            shape=model.get_slice(name).get_shape()
            from math import prod
            if name.startswith('address.'):
                aux+=prod(shape)
            elif name!='dic.unpack':
                lm+=prod(shape)
    return lm,aux


def card_for(language,weights,step,mode,library,*,level='experimental'):
    for key,h in PROOFS.items():
        if sha(EVIDENCE/key)!=h:
            raise ValueError('Unverified supporting calculation')
    focus=read(EVIDENCE/'focus/bindings/result.json')
    if not focus['deploy']:
        raise ValueError('Locator did not qualify')
    lock=read(EVIDENCE/'optical-lock.json')
    verified=read(EVIDENCE/'tiles/replay.json')
    if sha(language['file'])!=weights:
        raise ValueError('Wrong language checkpoint')
    vocab=ASSETS/'tiles/manifest.json'
    locator=ASSETS/'packet.safetensors'
    labels=read(EVIDENCE/'focus/bindings/fit.json')['export']
    assets=dict(vision=str(ASSETS/'vision.json'),sign=str(ROOT/'heritage/script.json'),
        stencil=str(ROOT/'forms/stencil/small-print.safetensors'),
        prior=str(ROOT/'forms/letter-prior.int8'),palette=str(vocab),locator=str(locator))
    hashes={**lock['files'],language['file']:weights,str(locator):labels['sha256']}
    for slot in [vocab,vocab.with_name('palette.bin')]:
        hashes[str(slot)]=verified['inputs'][str(slot)]
    lm,aux=sizes(language['file'])
    components=dict(language=lm,address=aux,locator=labels['parameters'],camera=lock['params'])
    body=dict(format=FORMAT,level=level,mode=mode,assets=assets,bindings=hashes,language=language,
        parameters=sum(components.values()),components=components,selector='packet',camera='steady',
        weights_step=step,library=library,evidence=PROOFS,
        weight_bytes=sum(Path(k).stat().st_size for k in hashes))
    verify(body)
    return body


def preview():
    old=read(PREVIEW)
    digest=old['bindings'][old['language']['file']]
    if digest!=read(EVIDENCE/'preview/result.json')['checkpoint']['weights']:
        raise ValueError('Previous release differs')
    return card_for(old['language'],digest,old['weights_step'],old['mode'],old['library'])


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start=time.monotonic()
    card=preview()
    if UPDATED.exists() and read(UPDATED)!=card:
        raise FileExistsError(UPDATED)
    stage=UPDATED.with_suffix('.verified')
    write(stage,card)
    model,loaded=load(stage,expected=sha(stage))
    assert loaded==card and counts(model)==card['components']
    assert model.shelf.identity==card['library']['index']
    for j,ref in enumerate(read(EVIDENCE/'tiles/replay.json')['calls']['rows'],1):
        assert model.inspect((EVIDENCE/f'tiles/input-{j}.png').read_bytes()).text==ref['text']
        decoded=model.inspect((EVIDENCE/f'tiles/answer-{j}.png').read_bytes())
        assert decoded.text==ref['reply']['text']
        assert model.inspect(model.symbols(decoded)).ids==decoded.ids
    model.shelf.close()
    stage.replace(UPDATED)
    print(sha(UPDATED),card['parameters'],card['weight_bytes'],round(time.monotonic()-start,3),
          os.getenv('INVOCATION_ID'),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    main()
