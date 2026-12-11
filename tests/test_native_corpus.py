import json
from pathlib import Path

from PIL import Image
import pytest

from radial.native_corpus import Corpus, require_disjoint
from radial.native_glyph import codec, EOS


def make(tmp, name, rows, width=8):
    root = tmp/name
    root.mkdir(exist_ok=True)
    source = root/"examples.jsonl"
    source.write_text("".join(json.dumps(r)+"\n" for r in rows))
    return Corpus(source,root,codec(),width)


def test_every_response_and_document_token_is_learned_once(tmp_path):
    tok=codec()
    question="Please translate this short notice."
    answer="A long answer with multiple sentences. "*15
    document="一场大雨持续了很久。"*20
    c=make(tmp_path,"train",[{"messages":[{"role":"user","content":question},{"role":"assistant","content":answer}]},
                              {"text":document}])
    observed=[]
    for i in range(len(c.rows)):
        x,y,pixels=c.batch([i])
        assert x.size(1)<=8 and pixels is None
        observed.extend(y[y>=0].tolist())
    assert observed==tok.encode(answer,add_special_tokens=False).ids+[EOS]+tok.encode(document,add_special_tokens=False).ids+[EOS]


def test_source_attachment_and_split_separation(tmp_path):
    turn=[{"role":"user","content":"Read this."},{"role":"assistant","content":"你好"}]
    Image.new("L",(50,30),0).save(tmp_path/"source.png")
    train=make(tmp_path,"train",[{"messages":turn,"image":"../source.png"}])
    _,_,pixels=train.batch([0])
    assert list(pixels.shape)==[1,1,160,384] and int(pixels.max())==255
    val=make(tmp_path,"val",[{"messages":[*turn[:1],{"role":"assistant","content":"another answer"}],"image":"../source.png"}])
    with pytest.raises(ValueError, match="share"):
        require_disjoint(train,val)
