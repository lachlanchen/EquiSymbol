"""Create a content-addressed model card. Original predictions never enter serving."""
import argparse
from pathlib import Path

from research.stream_legend import read, sha, write, ROOT, ASSETS, EVIDENCE
from research.evaluate_stream_sign import TARGET
from radial.stream_release import load

BASE=EVIDENCE/'preview/model.json'


def card_for(config, file, checksum, step, parameters, *, mode, camera='detail',
             level='experimental', stencil=None, shelf='fit'):
    assert sha(file)==checksum
    references=read(EVIDENCE/'shelf'/(shelf+'.json'))
    assets=dict(vision=ASSETS/'vision.json',sign=TARGET/'script.json')
    if stencil is not None:
        assets['stencil']=Path(stencil)
    return dict(format='equisymbol-stream/1',mode=mode,level=level,camera=camera,
                parameters=parameters,weights_step=step,
                language=dict(config=config,file=str(file)),
                bindings={str(k):sha(k) for k in [*assets.values(),file]},
                assets={k:str(p) for k,p in assets.items()},
                library=dict(file=str(ROOT/'shelf'/(shelf+'.db')),index=references['index'],
                    pictures=str(TARGET/'fit.bits'),tiles=references['tiles'],partition=shelf,
                    counts=references['counts']))


def preview():
    record=EVIDENCE/'preview/result.json'
    if sha(record)!='1fa3eb90668505868cde6bae0b001689e79437c6fba1dfaf90365e1c3f9d3256':
        raise ValueError('Early model audit differs')
    report=read(record)
    card=card_for(report['config'],report['weights'],report['checkpoint']['weights'],
                  report['checkpoint']['step'],report['parameters']['total'],mode='continuation')
    if BASE.exists():
        assert read(BASE)==card
    else:
        write(BASE,card)
    model,public=load(BASE)
    assert public==card and model.shelf.identity==card['library']['index']
    print('early bundle',sha(BASE),card['parameters'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['preview'])
    p.parse_args()
    preview()
