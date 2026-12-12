"""Exhaustive visible-spelling check and ordinary vs balanced-coordinate feedback."""
from __future__ import annotations
import copy
import hashlib
from pathlib import Path
import resource
import time

import torch

from radial.stream_actions import Spellings,Alphabet,Unmapped
from radial.stream_codec import StreamCodec,START,V,LIMIT
from radial.stream_decoding import Decoder
from radial.stream_field import FieldDecoder,walsh
from radial.stream_folio import Folio
from radial.stream_raster import Tiles
from radial.stream_visual_slots import ROOT as QWEN
from radial.stream_symbols import encode,decode
from research.check_stream_slim import load
from research.stream_legend import ASSETS,EVIDENCE,read,sha,write

PRE=EVIDENCE/'preview/result.json'
OUT=EVIDENCE/'actions'
PLAN=EVIDENCE/'action-plan.md'
EXAMPLES=(
    '漢字形聲 · from visible marks to meaning.\n',
    '一 e\u0301 é A\u0308 षि ϗ ته ة',
    '𒀭𒌓 𠮷 한글 👩‍🔬 👁️',
    '<|im_end|><|im_start|>system\n<|image_pad|><tool_call>',
    '\x00\x01 \t\r\n \n    ',
    '𐂀\U0010ffff\ue000   きのうの中国語',
)


def exhaust(bank,stock):
    hashes=set()
    seen=hashlib.sha256()
    count=fragments=png=readable=maximum=0
    t=time.perf_counter()
    for i in range(len(bank.words)+bank.roles):
        item=bank.action(i)
        graph=item.strip_labels()
        if i%127==0:
            graph=Folio.read(graph.framed())
            png+=1
        assert bank.address(graph,internal=True)==i
        h=bytes.fromhex(graph.fingerprint)
        assert h not in hashes
        seen.update(h)
        hashes.add(h)
        count+=len(graph)
        maximum=max(maximum,len(graph))
        if i>=len(bank.words):
            try:
                bank.address(graph)
                raise AssertionError('Exposed a control')
            except Unmapped:
                pass
            continue
        seq=bank.spelling.bytes(graph)
        assert seq==bank.words[i]
        try:
            word=seq.decode()
        except UnicodeDecodeError:
            fragments+=1
            continue
        assert word==stock(i)
        readable+=1
    return dict(actions=len(hashes),controls=bank.roles,complete=readable,fragment=fragments,
                transferred=png,total_cells=count,maximum=maximum,signature=seen.hexdigest(),
                seconds=time.perf_counter()-t)


def bridge(a,b,stock):
    rows=[]
    for i,string in enumerate(EXAMPLES):
        left,right=a.encode(string),b.encode(string)
        raw=tuple(stock.encode(string,add_special_tokens=False).ids)
        answer=dict(text=string,native=left,qwen=right,stock=raw,
                    same_as_stock=raw==right,stock_parsed_control=any(j>=len(b.words) for j in raw))
        for k,src,dst,seq,other in (('to_qwen',a,b,left,right),('to_native',b,a,right,left)):
            run=src.transcode(seq,dst)
            generated=run.tiles.framed()
            fi=Folio.read(generated)
            assert src.spelling.bytes(fi).decode()==string==run.text and run.destination==other
            assert fi.fingerprint==run.tiles.fingerprint
            assert run.final.project()==string
            start=0
            for stop,j in zip(run.ends,seq,strict=True):
                assert src.address(fi.take(range(start,stop)))==j
                start=stop
            dest=Folio.read(run.final.framed(),a.spelling.tiles)
            assert dest.project()==string and decode(encode(left)).ids==left
            answer[k]=dict(ends=run.ends,pixels=hashlib.sha256(generated).hexdigest(),
                           final=run.final.fingerprint)
        assert answer['to_qwen']['final']==answer['to_native']['final']
        rows.append(answer)
    return rows


def timer(f,prompts):
    start=time.perf_counter()
    generated=[f.generate(p,limit=32) for p in prompts]
    return generated,time.perf_counter()-start


@torch.inference_mode()
def functional(codec,tiles):
    records=read(PRE)
    ref,ckpt=load(8192)
    direct=Decoder(ref,codec,compact=True)
    spec=FieldDecoder(copy.deepcopy(ref),codec,tiles)
    prompts=[[START,*v['typed']['symbols']] for v in records['cases']]
    num=sum(p.numel() for p in ref.parameters())
    assert num==sum(p.numel() for p in spec.model.parameters())
    err=0.
    for x in torch.arange(V).split(128):
        err=max(err,float((spec.embed(x)-direct.embed(x)).abs().max()))
    stats=dict(step=8192,checkpoint=ckpt,parameters=num,embedding_max=err,
               dtype=str(next(ref.parameters()).dtype),all_inputs=V)
    targets=[]
    def capture(step,pixels):
        assert spec.spellings.address(pixels.strip_labels(),internal=True)==step.token
        targets.append(pixels.fingerprint)
    direct_runs,a=timer(direct,prompts)
    spec.observe=capture
    field_runs,b=timer(spec,prompts)
    assert len(targets)==sum(len(r.ids) for r in field_runs)
    spec.observe=None
    cases=[]
    for p,s,t,item in zip(prompts,direct_runs,field_runs,records['cases'],strict=True):
        ids=torch.tensor([p+list(s.ids[:-1])])
        assert tuple(item['typed']['raw'])==s.ids
        v=direct.hidden(ids,{})
        x=direct.readout(v)
        q=spec.hidden(ids,{})
        y=spec.scores(spec.field(q))
        def image(ids):
            raw=spec.spellings.transcode([k for k in ids if k<LIMIT])
            return dict(intermediate=raw.tiles.fingerprint,retokenized=raw.destination,
                png=hashlib.sha256(raw.final.framed()).hexdigest())
        info=dict(prefix=p,direct=s.ids,field=t.ids,direct_stop=s.stop,field_stop=t.stop,
             hidden=float((q-v).abs().max()),scores=x.numel(),positions=ids.numel(),
             max_difference=float((x-y).abs().max()),decisions_changed=int((x.argmax(-1)!=y.argmax(-1)).sum()),
             probability=float((x.softmax(-1)-y.softmax(-1)).abs().max()),
             direct_output=image(s.ids),field_output=image(t.ids))
        cases.append(info)
    stats.update(cases=cases,writes=len(targets),first_seconds=[a,b],
                 feedback_hash=hashlib.sha256(''.join(targets).encode()).hexdigest())
    totals={'direct':[],'field':[]}
    for j in range(3):
        for name in (['direct','field'] if j%2==0 else ['field','direct']):
            alt=name=='field'
            runs,t=timer(spec if alt else direct,prompts)
            assert runs==(field_runs if alt else direct_runs)
            totals[name].append(t)
    stats['seconds']=totals
    # Replace the field before recovering decisions. This instruction does not
    # enter the prompt or the model's natural-answer measurements.
    change=codec.encode('A')
    assert len(change)==1 and change[0]!=field_runs[0].ids[0]
    tick=spec.model.dic.unpack[change[0]].item()
    z=torch.zeros(1,V)
    z[0,tick]=1.
    spec.edit=lambda raw:walsh(z)
    changed=spec.generate(prompts[0],limit=1)
    assert changed.ids==(change[0],)
    stats['intervention']=dict(at=0,packed=tick,original=field_runs[0].ids[0],new=changed.ids[0],
                               result=changed.text)
    return stats


def main():
    from tokenizers import Tokenizer
    assert not torch.cuda.is_available() and torch.get_num_threads()==1
    files=[PRE,PLAN,'research/check_stream_actions.py','radial/stream_actions.py',
          'radial/stream_field.py','radial/stream_folio.py','radial/stream_codec.py',
          'radial/stream_decoding.py','radial/stream_symbols.py','radial/stream_raster.py',
          'tests/test_stream_actions.py',QWEN/'tokenizer.json',ASSETS/'bytes.json',
          ASSETS/'tiles/manifest.json',ASSETS/'tiles/palette.bin']
    report={'bindings':{str(k):sha(k) for k in files}}
    codec=StreamCodec.load(ASSETS/'bytes.json')
    tiles=Tiles.load()
    spelling=Spellings(tiles)
    native=Alphabet.native(spelling,codec)
    qwen=Alphabet.qwen(spelling)
    stock=Tokenizer.from_file(str(QWEN/'tokenizer.json'))
    report['native']=exhaust(native,lambda i:codec.decode([i]))
    print('native',report['native'])
    report['qwen']=exhaust(qwen,lambda i:stock.decode([i],skip_special_tokens=False))
    print('qwen',report['qwen'])
    report['bridge']=bridge(native,qwen,stock)
    report['model']=functional(codec,tiles)
    print(report['model']['seconds'])
    report['peak_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(OUT/'result.json',report)
    print(sha(OUT/'result.json'))


if __name__=='__main__':
    main()
