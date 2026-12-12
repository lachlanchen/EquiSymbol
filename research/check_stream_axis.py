"""Second camera experiment after measuring false historical routes on rolled type."""
import argparse
from collections import Counter
from itertools import chain
from pathlib import Path
import time

import cv2
import torch

from radial.glyph_axis import AxialCamera
from research.stream_roll import run,load,HERE,PUB,PLAN
from research.stream_legend import EVIDENCE,read,sha,write
from research.check_stream_roll import read_branch,contrast,check_controls


def kinds(part,arm):
    a=read_branch(part,arm,'altered')
    return dict(single=sum(x['frame'].get('sign') is not None for x in a),
                series=sum(bool(x['frame'].get('signs')) for x in a))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('--controls',action='store_true')
    args=ap.parse_args()
    arm=args.arm
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    prev=PUB/'dev-joint.json'
    start=time.monotonic()
    base=read(prev)
    assert base['losses']>=.1*base['by']['clean']['groups']['all']['examples']
    assert all(sha(k)==v for k,v in base['inputs'].items())
    result=PUB/f'{arm}-comparison.json'
    if result.exists():
        raise FileExistsError(result)
    if not (PUB/f'dev-{arm}.json').exists():
        run(load(AxialCamera),arm,'dev')
    check={}
    for k in ('clean','altered'):
        r=check[k]=contrast('dev',arm,k)
        print(k,r['groups']['all'],r['relative_cer_drop'],r['interval'],flush=True)
    if all(r['passed'] for r in check.values()) or args.controls:
        check['controls']=check_controls(arm,AxialCamera)
        print(check['controls']['groups'],flush=True)
    check['passed']=all(v['passed'] for v in check.values())
    check['historical']={k:kinds('dev',k) for k in ('joint',arm)}
    check['inputs']={str(p):sha(p) for p in [PLAN,prev,PUB/f'dev-{arm}.json',
          'radial/glyph_axis.py','radial/glyph_roll.py','research/stream_roll.py',
          'research/check_stream_roll.py','research/check_stream_axis.py',
          'research/check_stream_light.py','research/check_stream_script.py','research/stream_series.py']}
    check['seconds']=time.monotonic()-start
    write(result,check)
    print('passed',check['passed'])


if __name__=='__main__':
    main()
