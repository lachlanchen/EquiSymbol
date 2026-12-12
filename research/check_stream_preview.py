"""Continuation diagnostics and an early, explicitly non-chat model card."""
from pathlib import Path
from io import BytesIO
import resource
import time

from PIL import Image, ImageFont, ImageDraw
import torch
import cv2

from radial.glyph_detail import DetailCamera
from radial.ink_model import EquiSymbol
from radial.stream_codec import START
from radial.stream_decoding import Decoder
from radial.stream_symbols import packet
from research.stream_legend import EVIDENCE, ROOT, ASSETS, read, sha, write, FONTROOT
from research.evaluate_stream_sign import TARGET

PUBLIC=EVIDENCE/'preview'
PLAN=EVIDENCE/'preview-plan.md'
TRAIN=ROOT/'corpus-training'
ANCHOR='53efc326def333e6efbaf28eed2f7ad0bfa34b7015ab0a5e1f21a4e124a7dd9f'
FONT=FONTROOT/'opentype/noto/NotoSansCJK-Regular.ttc'
INITIAL=EVIDENCE/'pretrain/initial.json'
PROMPTS=('The moon shines at night and','雨停了，我们一起','The word telephone comes from','汉字的演变经历了')


def asset():
    entry=next(x for x in read(TRAIN/'progress.json')['evaluations'] if x['step']==8192)
    path=TRAIN/'checkpoints'/entry['file']
    assert sha(path)==entry['weights']==ANCHOR
    return entry,path


def roster():
    items=[PLAN,Path(__file__),FONT,INITIAL,ASSETS/'vision.json',EVIDENCE/'forms/detail-choice.json',
           *(TARGET/n for n in ['script.json','isolation.json','sign.json']),
           *(Path('radial')/(n+'.py') for n in ('glyph_detail','stream_decoding','stream_language',
              'stream_pointer','stream_codec','stream_input','ink_model','stream_vision','stream_symbols'))]
    return {str(p):sha(p) for p in items}


def draw(text):
    font=ImageFont.truetype(str(FONT),36,index=2)
    l,t,r,b=font.getbbox(text)
    im=Image.new('L',(r-l+42,b-t+36),color=255)
    ImageDraw.Draw(im).text((21-l,18-t),text,font=font,fill=0)
    buffer=BytesIO()
    im.save(buffer,format='PNG')
    return buffer.getvalue()


def run(model,value):
    start=time.perf_counter()
    answer=model.continue_text(value,limit=32)
    elapsed=time.perf_counter()-start
    item=answer.reply
    return dict(read=answer.observation.text, symbols=answer.observation.ids, raw=item.ids,
                text=item.text, stop=item.stop, valid=item.valid_utf8,
                logp=[i.logp for i in item.trace], seconds=elapsed)


@torch.inference_mode()
def main():
    report=PUBLIC/'result.json'
    if report.exists():
        raise FileExistsError(report)
    t0=time.perf_counter()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    assert read(EVIDENCE/'forms/detail-choice.json')['accepted']
    entry,path=asset()
    refs=roster()
    config=read(INITIAL)['config']
    camera=DetailCamera.load(private=TARGET)
    model=EquiSymbol.load(camera,path,config,sha256=ANCHOR,compact=True)
    assert model.address is None and model.shelf is None
    expanded=Decoder(model.language,model.codec)
    restored=time.perf_counter()-t0
    ledger=[]
    for j,text in enumerate(PROMPTS):
        png=draw(text)
        file=PUBLIC/f'prefix-{j+1}.png'
        file.write_bytes(png)
        typed=run(model,text)
        result=run(model,png)
        view=model.inspect(png)
        cases=[view.text,{'codepoints':[ord(c) for c in view.text]},
               {'ids':list(view.ids)},packet(view)]
        replay=[run(model,x) for x in cases]
        for test in replay:
            assert all(test[k]==result[k] for k in ('read','symbols','raw','text','stop','valid','logp'))
        exact=typed['read']==result['read']
        if exact:
            assert typed['raw']==result['raw']
        # Compare the exact vocabulary at the actual observed and generated states.
        prefix=[START,*view.ids]
        ids=torch.tensor([prefix+list(result['raw'])[:-1]])
        logits=[]
        for decoder in (model.decoder,expanded):
            h=decoder.hidden(ids,{})
            logits.append(decoder.readout(h))
        a,b=logits
        full=expanded.generate(prefix,limit=32)
        diff=dict(positions=ids.numel(),values=a.numel(),max_logit=(a-b).abs().max().item(),
                  max_probability=(a.softmax(-1)-b.softmax(-1)).abs().max().item(),
                  changed=int((a.argmax(-1)!=b.argmax(-1)).sum()),same_generation=full.ids==result['raw'])
        ledger.append(dict(text=text,png=sha(file),typed=typed,picture=result,exact=exact,
                        repeats=[r['seconds'] for r in replay],comparison=diff))
        print(j+1,exact,diff,flush=True)
    assert refs==roster()
    card=dict(inputs=refs,checkpoint=entry,config=config,camera='detail',kind='continuation',
              decoder='compact',weights=str(path),cases=ledger,typed_exact=sum(r['exact'] for r in ledger),
              replayed=len(ledger)*4,seconds=time.perf_counter()-t0,restore_seconds=restored,
              parameters=dict(total=sum(x.numel() for x in model.parameters()),
                              language=model.language.parameters_by_part()),
              peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(report,card)
    print('closed',sha(report),card['typed_exact'],card['parameters'],card['seconds'])


if __name__=='__main__':
    main()
