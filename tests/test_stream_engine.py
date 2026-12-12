from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch

from radial.stream_agent import Assistant
from radial.stream_engine import FORMAT, paths, verify, resolve, counts, export, bounded_prefix
from radial.stream_codec import V
from radial.stream_input import Input
from radial.stream_language import LanguageConfig, StreamLM
from radial.stream_shelf import file_hash
from radial.stream_raster import Tiles
from research.bundle_stream_agent import sizes
from safetensors.torch import save_file


def test_all_files_required(tmp_path):
    assets=dict(vision='optical/vision.json',sign='archive/script.json',
        stencil='book.safetensors',prior='letter-prior',palette='font/manifest.json',
        locator='locator.safetensors')
    card=dict(format=FORMAT,mode='dialogue',camera='steady',selector='packet',assets=assets,
              language=dict(file='model.safetensors'),bindings={})
    for key in paths(card):
        file=tmp_path/key
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text(key)
        card['bindings'][key]=file_hash(file)
    verify(card,tmp_path)
    for key in paths(card):
        issue=card['bindings'].pop(key)
        with pytest.raises(ValueError):
            verify(card,tmp_path)
        card['bindings'][key]=issue
    (tmp_path/'archive/script.safetensors').write_bytes(b'')
    with pytest.raises(ValueError):
        verify(card,tmp_path)
    for x in ['../file',str(tmp_path/'font/manifest.json'), 'optical/../../unknown']:
        with pytest.raises(ValueError):
            resolve(tmp_path,x)


def test_exports(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(1)
    cfg=LanguageConfig(depth=1,width=32,hidden=64,heads=4,kv=2,context=96,tail=8192,tail_rank=16)
    m=Assistant(Input.load(),StreamLM(cfg,torch.randperm(V)),tiles=Tiles.load()).eval()
    check=tmp_path/'model.safetensors'
    save_file(m.language.state_dict(),str(check))
    assert sizes(check)==(counts(m)['language'],0)
    text='Test \n  木地水。'*50
    view=m.inspect(text)
    short=bounded_prefix(m,view,14)
    assert text.endswith(short.text) and 75<=len(short.ids)<=82
    answer=m.continue_text(short,limit=5,wire=True)
    p=tmp_path/'out'
    export(p,m,view,answer,balanced=True)
    assert json.loads((p/'result.json').read_bytes())['reply']['ids']==list(answer.reply.ids)
    for k,s in [('input',text),('output',answer.generated)]:
        for form in ('balanced','ids','glyphs'):
            assert m.inspect(json.loads((p/f'{k}.{form}.json').read_bytes())).text==s
        assert m.inspect({'sheet':(p/f'{k}-1.png').read_bytes()}).text==s
    with pytest.raises(FileExistsError):
        export(p,m,view)
    with pytest.raises(ValueError):
        bounded_prefix(m,view,96)
