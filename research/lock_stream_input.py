"""Bind the selected camera and its representation before held evaluation."""
from pathlib import Path

import cv2
import torch

from radial.glyph_steady import SteadyCamera
from research.stream_heritage import ASSETS,TEMP,PUBLIC,TARGET,EVIDENCE,sha,read,write
from research.stream_roll import load
from research.check_stream_spelling import ASSET,FIT,FILE,RECEIPT

LOCK=EVIDENCE/'optical-lock.json'
SPEC=TARGET/'sign.json'
DEV=PUBLIC/'dev.json'
OUTPUT=EVIDENCE/'optics'


def bind():
    spec=read(SPEC)
    assert spec['threshold']==read(DEV)['threshold'] and spec['dev']==sha(DEV)
    cards=[TARGET/(s+'.json') for s in ('sign','isolation','script')]
    assets={p for p in cards}
    for p in cards:
        card=read(p)
        for name,h in card['files'].items():
            assert sha(TARGET/name)==h
            assets.add(TARGET/name)
    for f,path in [('isolation','isolation/dev'),('script','script/dev')]:
        conf=read(TARGET/(f+'.json'))
        assert conf['enabled'] and conf['dev']==sha(EVIDENCE/(path+'.json'))
    image=read(ASSETS/'vision.json')
    for k,h in image['sha256'].items():
        assert sha(ASSETS/k)==h
        assets.add(ASSETS/k)
    assert all(sha(k)==h for k,h in image['source'].items())
    assert sha(ASSET)==read(FIT)['model'] and sha(FILE)==read(RECEIPT)['quantized']
    assets.update((FILE,ASSET,ASSETS/'vision.json',ASSETS/'bytes.json'))
    cohort=read(TEMP)['files']
    assert all(sha(TARGET/k)==v for k,v in cohort.items() if k.startswith(('test','alphabet')))
    assert all(sha(f)==h for f,h in read(PUBLIC/'fit.json')['pins'].items())
    controls=[('isolation/dev','pass_dev'),('script/dev','chosen'),('aperture/dev','accepted'),
              ('forms/stencil-choice','accepted'),('series/dev','selected'),('roll/steady-comparison','passed')]
    decisions=[EVIDENCE/(name+'.json') for name,k in controls]
    assert all(read(p)[k] for p,(_,k) in zip(decisions,controls))
    assert read(EVIDENCE/'forms/prefix.json')['selected']=='spelling'
    for f in [DEV,*decisions,EVIDENCE/'forms/prefix.json']:
        info=read(f)
        for k,v in info.get('inputs',info.get('bindings',{})).items():
            if isinstance(v,str) and len(v)==64:
                assert sha(k)==v,(f,k)
    src=list(Path('radial').glob('glyph_*.py'))+[Path('radial/stream_'+x+'.py') for x in
                      ('codec','reader','vision','input','symbols')]
    plans=[EVIDENCE/(x+'-plan.md') for x in ('reader','heritage','image','forms','pages','optical-release',
                 'roll','series','spelling','form-detail','print','aperture','typography','routing','orientation')]
    collectors=[Path('research')/(name+'.py') for name in ('lock_stream_input','evaluate_stream_input',
           'stream_roll','stream_page_dev','stream_forms','stream_series','check_stream_roll','check_stream_script',
           'stream_pages','stream_probe','stream_whole_dev','stream_heritage','evaluate_stream_sign',
           'check_stream_spelling','check_stream_stencil','stream_spelling')]
    files=src+plans+collectors+decisions+[TEMP,DEV,RECEIPT,FIT,PUBLIC/'fit.json',
             EVIDENCE/'optical-panel.json',EVIDENCE/'pages.json',EVIDENCE/'forms/prefix.json']
    return dict(files={str(p):sha(p) for p in sorted(assets)},
             inputs={str(p):sha(p) for p in sorted(files)},sign=sha(DEV),threshold=spec['threshold'],
             bytes=sum(x.stat().st_size for x in assets),camera='SteadyCamera',mode='spelling')


def lock():
    if LOCK.exists() or (PUBLIC/'test.json').exists():
        raise FileExistsError('Already locked')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    record=bind()
    net=load(SteadyCamera)
    assert net.reader.sign is not None
    probe=net('朝夕 and art 🐦')
    assert net({'ids':probe.ids}).text==probe.text
    record['params']=sum(p.numel() for p in net.parameters())
    record['buffers']=sum(b.numel() for b in net.buffers())
    OUTPUT.mkdir(exist_ok=True)
    write(LOCK,record)
    print('locked',sha(LOCK),record['params'],record['bytes'])


def check():
    record=read(LOCK)
    for k,v in bind().items():
        if record[k]!=v:
            raise ValueError(f'Changed camera binding {k}')
    return record


if __name__=='__main__':
    lock()
