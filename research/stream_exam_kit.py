"""Local evaluation assets. No network fallback or evaluation-time optimization."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess

from radial.stream_codec import StreamCodec
from research.stream_legend import EVIDENCE,ROOT,ASSETS,sha,read,write
from research.stream_held import LOCK,DOWNLOAD,LOCAL
from research.vision_paths import ilm_root


PRIVATE=ROOT/'exams'
PUBLIC=EVIDENCE/'exams'
RESERVATION='ce9750d473bf9cea746924a9a3ef83fe6eeaaff630d6d7ec2b5c48ec6e6857e7'
NATIVE=ASSETS/'bytes.json'
NATIVE_HASH='98de8154a5583711163b1229caeb972dcd8a5fa31c4a4e8e209cad2c9d7ed4ed'
MINI='minimind3'
MINI_ROOT=Path(os.environ.get('EQUISYMBOL_MINIMIND_ROOT','../minimind'))
MINI_WEIGHTS=Path(os.environ.get('EQUISYMBOL_MINIMIND_WEIGHTS',
                   ilm_root()/'artifacts/minimind_reference/full_sft_768.pth'))
MINI_REV='858008eb98da4428f78053a1cc4d3a3bd5973629'
MINI_SHA='5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0'
UPSTREAM={'model_minimind.py':'333fd29bf3b25009542fad58a304b00a214fbadc0a379b669e1130e68d1cae53',
      'tokenizer.json':'71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668',
      'tokenizer_config.json':'d7cd6a60c9f191c4f9ffec69b2eb289ad2f960366724f328b681ae1e46e4c110'}


def audit_sources():
    if sha(LOCK)!=RESERVATION or sha('research/stream_held.py')!=read(LOCK)['source']:
        raise ValueError('Exclusion list changed')
    header=read(LOCK)
    for entry in header['external']:
        if entry['sha256']!=sha(DOWNLOAD/entry['key']/entry['name']):
            raise ValueError('Wrong external evaluation file')
    for name,h in header['files'].items():
        p=(ilm_root() if name.startswith('data/') else Path('.'))/name
        if sha(p)!=h:
            raise ValueError('Unexpected reserved input '+name)
    if sha(LOCAL/'exclude.json.gz')!=header['exclude']:
        raise ValueError('Altered exclusion file')
    if sha(NATIVE)!=NATIVE_HASH:
        raise ValueError('Wrong token spellings')


def native_codec():
    if sha(NATIVE)!=NATIVE_HASH:
        raise ValueError('Unexpected codec')
    return StreamCodec.load(NATIVE)


def check_mini():
    rev=subprocess.check_output(['git','-C',str(MINI_ROOT),'rev-parse','HEAD'],text=True).strip()
    if rev!=MINI_REV or sha(MINI_WEIGHTS)!=MINI_SHA:
        raise ValueError('Unexpected MiniMind release')
    for k,h in UPSTREAM.items():
        if sha(MINI_ROOT/'model'/k)!=h:
            raise ValueError('Unexpected upstream file '+k)


class ByteText:
    def __init__(self,tokenizer):
        self.tokenizer=tokenizer
        self.end=tokenizer.eos_token_id
        if self.end!=2:
            raise ValueError('Unexpected generation terminator')

    def encode(self,text):
        return self.tokenizer.encode(text,add_special_tokens=False)

    def decode(self,ids):
        return self.tokenizer.decode(ids,clean_up_tokenization_spaces=False)

    def chat(self,content):
        prompt=self.tokenizer.apply_chat_template([dict(role='user',content=content)],
                tokenize=False,open_thinking=False,add_generation_prompt=True)
        return self.encode(prompt)


def mini_codec():
    check_mini()
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(MINI_ROOT/'model',local_files_only=True,trust_remote_code=False)
    return ByteText(tokenizer)


def mini(device):
    """Load a verified upstream architecture and its original full SFT checkpoint."""
    codec=mini_codec()
    import torch
    source=MINI_ROOT/'model/model_minimind.py'
    spec=importlib.util.spec_from_file_location('external_minimind3',str(source))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model=module.MiniMindForCausalLM(module.MiniMindConfig())
    model.load_state_dict(torch.load(MINI_WEIGHTS,map_location='cpu',weights_only=True),strict=True)
    model.eval().requires_grad_(False).to(device)
    return codec,model


@dataclass
class System:
    name:str
    sha256:str
    codec:object
    net:object
    head:object
    source:str

    def census(self):
        n=sum(p.numel() for p in self.net.parameters())
        extra=sum(p.numel() for p in self.head.parameters()) if self.head is not None else 0
        return dict(label=self.name,weights=self.sha256,params=n,extra=extra,source=self.source)


def restore(arm,decision,device):
    from research.select_stream_assistant import RESULT
    from research.train_stream_assistant import exported,receipt,parent
    from radial.ink_model import restore_language
    if sha(RESULT)!=decision:
        raise ValueError('Invalid assistant selection')
    trial=read(RESULT)
    for p,v in trial['inputs'].items():
        if sha(p)!=v:
            raise ValueError('Changed selection release')
    if arm==MINI:
        codec,net=mini(device)
        return System(MINI,MINI_SHA,codec,net,None,MINI_REV)
    if arm=='corpus':
        cfg=parent('shared')
        p=Path(cfg['file'])
        config=cfg['config']
        weights=cfg['weights']
        owner='corpus'
    else:
        owner='address' if arm=='disabled' else trial['selected'] if arm=='chosen' else arm
        pin=trial['arms'][owner]
        p=exported(owner,pin['step'])
        config=read(receipt(owner))['config']
        weights=pin['weights']
    model,head=restore_language(p,config,weights,device=device)
    if (owner=='address')!=(head is not None):
        raise ValueError('Wrong trained address layer')
    return System(arm,weights,native_codec(),model.requires_grad_(False),
                  None if arm=='disabled' else head,owner)


def save_rows(path,items):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.writing')
    with tmp.open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',filename='',compresslevel=4,mtime=0) as z:
            for r in items:
                z.write(json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()+b'\n')
    os.replace(tmp,path)
    return sha(path)


def load_rows(path,expected):
    if sha(path)!=expected:
        raise ValueError('Changed observations')
    with gzip.open(path,'rb') as z:
        for raw in z:
            yield json.loads(raw)
