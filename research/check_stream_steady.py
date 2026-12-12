"""Verify high-confidence camera roll on every strip and every affected control."""
from pathlib import Path
import time

import cv2
import torch

from radial.glyph_steady import SteadyCamera
from research.stream_legend import EVIDENCE,read,sha,write
from research.stream_roll import run,load,PUB,PLAN
from research.check_stream_roll import contrast,check_controls
from research.check_stream_axis import kinds


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    start=time.monotonic()
    base=read(PUB/'dev-joint.json')
    assert base['losses']>=.1*base['by']['clean']['groups']['all']['examples']
    earlier=read(PUB/'axis-comparison.json')
    assert not earlier['passed'] and not earlier['controls']['passed']
    assert all(sha(k)==v for k,v in earlier['inputs'].items())
    arm='steady'
    result=PUB/f'{arm}-comparison.json'
    if result.exists():
        raise FileExistsError(result)
    if not (PUB/f'dev-{arm}.json').exists():
        run(load(SteadyCamera),arm,'dev')
    check={}
    for k in ('clean','altered'):
        r=check[k]=contrast('dev',arm,k)
        print(k,r['groups']['all'],r['relative_cer_drop'],r['interval'],flush=True)
    check['controls']=check_controls(arm,SteadyCamera)
    print(check['controls']['groups'],flush=True)
    check['passed']=all(v['passed'] for v in check.values())
    check['historical']={k:kinds('dev',k) for k in ('joint',arm)}
    check['inputs']={str(p):sha(p) for p in [PLAN,PUB/'dev-joint.json',PUB/f'dev-{arm}.json',
          PUB/'axis-comparison.json',PUB/'concentration-comparison.json',
          'radial/glyph_steady.py','radial/glyph_axis.py','radial/glyph_roll.py','research/stream_roll.py',
          'research/check_stream_roll.py','research/check_stream_axis.py','research/check_stream_steady.py',
          'research/check_stream_light.py','research/check_stream_script.py','research/stream_series.py']}
    check['seconds']=time.monotonic()-start
    write(result,check)
    print('passed',check['passed'])


if __name__=='__main__':
    main()
