"""Attribution only. These runs get the word coordinates from the released form annotations."""
from collections import Counter,defaultdict
from io import BytesIO
import hashlib
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np
import orjson
from PIL import Image
from rapidfuzz.distance.Levenshtein import distance
import torch

from radial.glyph_form import RuledCamera,extent,suppress
from radial.glyph_line import collapse
from radial.glyph_pixels import Region,ink_field,stripe,whole_line
from research.stream_forms import PUBLIC,STASH,ZIP,examples,tokens,compress
from research.stream_form_detail import PLAN,SPLIT,CONTROL,TARGET,split
from research.stream_legend import sha,read,write

REPORT=PUBLIC/'words.json'


def input_data(part='all'):
    inventory=read(SPLIT)
    assert inventory==split()
    selected=set(inventory['fit']) if part=='fit' else set(inventory['internal']) if part=='internal' else None
    assert part in ('all','fit','internal')
    with zipfile.ZipFile(ZIP) as z:
        for name,pic,label in examples('training'):
            k=hashlib.sha256(pic).hexdigest()
            if selected is not None and k not in selected:
                continue
            d=orjson.loads(z.read(label))
            yield name,k,pic,d['form']


def word_image(field,box):
    x,y,r,b=map(int,box)
    h,w=field.shape
    if x>=r or y>=b or min(x,y)<0 or r>w+2 or b>h+2:
        return None
    region=field[y:b,x:r].copy()
    return region if region.size else None


def target_rect(crop):
    h,w=crop.shape
    dy=max(1,round(h*.08))
    dx=max(1,round(h*.20))
    f=np.pad(crop,((dy,dy),(dx,dx)))
    return Region(f,0.,0.,f.shape[1],f.shape[0])


def normalize(s):
    return ''.join(tokens(s))


@torch.inference_mode()
def decode(net,segments):
    assert ''.join(net.alphabet[:95])==''.join(chr(c) for c in range(32,127))
    outputs=[None]*len(segments)
    order=sorted(range(len(segments)),key=lambda i:segments[i].shape[1])
    while order:
        n=min(48,len(order))
        while n>1 and n*segments[order[n-1]].shape[1]>6800:
            n-=1
        now,order=order[:n],order[n:]
        widths=[(segments[i].shape[1]+3)//4 for i in now]
        img=np.zeros((n,1,32,max(widths)*4),dtype=np.float32)
        for j,i in enumerate(now):
            img[j,0,:,:segments[i].shape[1]]=segments[i]
        f=net.line.optical_features(torch.from_numpy(img))
        ids,lp,_=net.line.winners(f)
        blank,gr,q=f
        conditional=(q@net.line.weight[0].T).log_softmax(-1)[:,:,:95]
        subset=(torch.nn.functional.logsigmoid(-blank)+gr.log_softmax(-1)[:,:,0])[:,:,None]+conditional
        scores,latin=torch.cat((torch.nn.functional.logsigmoid(blank)[:,:,None],subset),-1).max(2)
        for j,i in enumerate(now):
            a=widths[j]
            def text(l,s):
                return ''.join(net.alphabet[c] for c,*_ in collapse(l[j,:a].tolist(),s[j,:a].tolist()))
            outputs[i]=[text(ids,lp),text(latin,scores)]
    return outputs


def measures(target,prediction):
    a,b=tokens(target),tokens(prediction)
    x,y=''.join(a),''.join(b)
    return dict(condensed_match=int(x==y),expected=len(a),hits=(Counter(a)&Counter(b)).total(),
                predicted=len(b),raw=int(target==prediction),chars=len(x),
                edits=distance(x,y),empty=int(not y),n=1)


@torch.inference_mode()
def main():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    start=time.monotonic()
    camera=RuledCamera.load(private=TARGET)
    records=[]
    stats=Counter()
    grouped=defaultdict(lambda:defaultdict(Counter))
    for i,(page,k,pic,fields) in enumerate(input_data()):
        with Image.open(BytesIO(pic)) as im:
            field=camera.reader.transform(ink_field(im))
        d=extent(field)
        if d is not None:
            field=suppress(field,d)
        clips=[]
        meta=[]
        for j,block in enumerate(fields):
            for p,item in enumerate(block['words']):
                stats['boxes']+=1
                label=item['text']
                stats['words']+=len(tokens(label))
                crop=word_image(field,item['box'])
                if crop is None:
                    stats['invalid']+=1
                    continue
                if not normalize(label):
                    stats['no_word']+=1
                    continue
                if crop.shape[1]/crop.shape[0]>150:
                    stats['wide']+=1
                    continue
                clips.extend([stripe(target_rect(crop)),stripe(whole_line(crop))])
                meta.append(dict(page=page,source=k,field=j,index=p,text=label,box=item['box'],height=crop.shape[0]))
        output=decode(camera.reader,clips)
        assert len(meta)*2==len(output)
        for a,row in enumerate(meta):
            h=row['height']
            bucket='up to 10' if h<=10 else '11-16' if h<=16 else 'over 16'
            for mode,pred in zip(('box','box_latin','tight','tight_latin'),output[2*a]+output[2*a+1]):
                val=measures(row['text'],pred)
                for b in ('all',bucket):
                    grouped[b][mode].update(val)
                row[mode]=pred
            records.append(row)
        if i%20==19:
            print('pages',i+1,len(records),round(time.monotonic()-start,2))
    assert stats['words']==read(CONTROL)['metrics']['total']['expected'] and i+1==149
    raw=compress(STASH/'word-locations.jsonl.gz',records)
    for bucket in grouped.values():
        for stats0 in bucket.values():
            stats0.update(dict(recall=stats0['hits']/stats0['expected'],cer=stats0['edits']/stats0['chars']))
    pins={str(f):sha(f) for f in (PLAN,CONTROL,SPLIT,'radial/glyph_form.py','research/stream_forms.py',Path(__file__))}
    write(REPORT,dict(inputs=pins,ledger=raw,statistics=stats,positions=len(records),by_height=grouped,
                  seconds=time.monotonic()-start))
    print('recount',sha(REPORT),stats,[(k,round(v['recall'],4),round(v['cer'],4)) for k,v in grouped['all'].items()])


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main()
