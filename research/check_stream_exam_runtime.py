"""Preflight on arbitrary synthetic material, with real local weights."""
from __future__ import annotations

import os
import time
import resource
from pathlib import Path
import torch

from radial.ink_model import restore_language
from research.stream_exam_kit import System,MINI,MINI_SHA,MINI_REV,mini,native_codec,sha,read,write,PUBLIC
from research.stream_exam_runtime import Evaluation
from research.stream_choice_roster import chat_ids
from research.train_stream_corpus import state_path,BASE


CASES=['银色信封里放着一把红色的尺子。尺子是什么颜色？',
       'Two apples are on the table. How many are there?',
       'What is the sum of twelve and three?',
       'A shape can have many spellings.\n'*22+'How many spellings may a shape have?']
FINAL=PUBLIC/'runtime.json'


def probe(system):
    prompts=[chat_ids(t,system.codec,system.name,12)[0] for t in CASES]
    tasks=[dict(base=system.codec.encode(t),parts=[system.codec.encode(o) for o in
                       (' A',' More than one',' 两个')]) for t in CASES]
    ev=Evaluation(system)
    answers=ev.free(prompts,12)
    scores=ev.plain(tasks)
    batches=[ev.single(i,12) for i in prompts]
    changed=sum(x['ids']!=j for x,j in zip(answers,batches))
    drift=max(abs(hit-ev.single_cost(t['base'],p)) for t,values in zip(tasks,scores)
               for hit,p in zip(values,t['parts']))
    stats=dict(**system.census(),n=len(CASES),lengths=[len(i) for i in prompts],
               scores=sum(len(t['parts']) for t in tasks),max_error=drift,greedy_differences=changed)
    if changed or drift>.001:
        raise ValueError(stats)
    return stats


def main():
    start=time.monotonic()
    if FINAL.exists():
        raise FileExistsError(FINAL)
    codec,net=mini('cpu')
    stats=[probe(System(MINI,MINI_SHA,codec,net,None,MINI_REV))]
    del codec,net
    print('checked',stats[-1])
    path=state_path(8192)
    expected='53efc326def333e6efbaf28eed2f7ad0bfa34b7015ab0a5e1f21a4e124a7dd9f'
    cfg=read(Path('evidence/stream-v1/preview/camera.json'))['language']['config']
    net,addr=restore_language(path,cfg,expected)
    stats.append(probe(System('native',expected,native_codec(),net,addr,'preview')))
    print('checked',stats[-1])
    files=[Path('research')/(name+'.py') for name in (
          'stream_choice_roster','stream_exam_kit','stream_exam_runtime','check_stream_exam_runtime')]
    write(FINAL,dict(checks=stats,pins={str(k):sha(k) for k in files},
              invocation=os.environ.get('INVOCATION_ID'),seconds=time.monotonic()-start,
              peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(sha(FINAL))


if __name__=='__main__':
    main()
