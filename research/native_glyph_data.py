"""Verified corpus streams and supervised text/image inputs for the native model."""
import gzip
import hashlib
import json
import math
import os
import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

from radial.native_glyph import ASSETS, EOS, image_tensor, prompt_ids
from research.long_vision_data import DB, RUN as OLD
from research.vision_paths import ilm_root

RUN = Path(".local/native-glyph-v1")
PUBLIC = Path("evidence/native-glyph-v1")
TEXT = ilm_root() / "artifacts/e66b_like_text/B"
PAIRS = Path(".local/public-qa-v1/character-clause-reading")
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
BATCH, WINDOW, SEED = 24, 256, 612123
TEXT_SLOTS = (0,1,3,5,6,8)
OCR_PROMPT = "Read the number in the image."


def read(path):
    return json.loads(path.read_bytes())


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")
    os.replace(tmp, path)


def sha(path):
    with open(path,"rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def draw_alphabet(tok):
    font = ImageFont.truetype(str(FONT),24,index=2)
    with TTFont(str(FONT),fontNumber=2) as face:
        supported = set(face.getBestCmap())
    bank = np.zeros((6400,128),np.uint8)
    for i in range(3,6400):
        word = tok.decode([i],skip_special_tokens=False).strip()
        if not word or "\ufffd" in word or any(ord(c) not in supported for c in word):
            continue
        x,y,r,b = font.getbbox(word)
        if b <= y or r <= x:
            continue
        im = Image.new("L",(r-x,b-y),0)
        ImageDraw.Draw(im).text((-x,-y),word,fill=255,font=font)
        im.thumbnail((16,8),Image.Resampling.LANCZOS)
        cell = Image.new("L",(16,8))
        cell.paste(im,((16-im.width)//2,(8-im.height)//2))
        bank[i] = np.asarray(cell).ravel()
    return torch.from_numpy(bank)


@lru_cache(12)
def number_font(name,size):
    return ImageFont.truetype(name,size)


def number_image(number, variant=0):
    names = ("DejaVuSans.ttf","LiberationSans-Regular.ttf")
    im = Image.new("L",(180,70),255)
    ImageDraw.Draw(im).text((12+variant%5,1+variant%3),number,fill=0,
                            font=number_font(names[variant%2],44+variant%3))
    return im


def held_number(s):
    return hashlib.sha256(("native-glyph/number/"+s).encode()).digest()[0] < 24


class Sources:
    def __init__(self,tok):
        self.tok = tok
        self.text = np.load(TEXT/"train_tokens.npy",mmap_mode="r")
        self.dev = np.load(TEXT/"dev_tokens.npy",mmap_mode="r")
        self.blocks = (len(self.text)-1)//WINDOW
        self.stride = 65537
        while math.gcd(self.blocks,self.stride)!=1:
            self.stride += 2
        self.db = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1",uri=True)
        self.counts = read(OLD/"data.json")["counts"]
        self.pairs = read(PAIRS/"train.json")
        self.blank = torch.zeros((1,160,384),dtype=torch.uint8)

    def lm(self,step):
        lap, slot = divmod(step-1,10)
        first = (lap*len(TEXT_SLOTS)+TEXT_SLOTS.index(slot))*BATCH
        blocks = (np.arange(first,first+BATCH,dtype=np.int64)*self.stride+29)%self.blocks
        data = torch.from_numpy(self.text[blocks[:,None]*WINDOW + np.arange(WINDOW+1)].astype(np.int64))
        return data[:,:-1],data[:,1:],None

    def source(self,domain,rng):
        idx = int(rng.integers(self.counts[domain]))
        return json.loads(self.db.execute("select payload from samples where domain=? and idx=?",(domain,idx)).fetchone()[0])

    def batch(self, step):
        slot = (step-1)%10
        if slot in TEXT_SLOTS:
            return self.lm(step),"pretraining"
        rng = np.random.default_rng(SEED+step)
        if slot==9:
            rows=[]
            while len(rows)<BATCH:
                size = int(rng.integers(2,6))
                number = str(rng.integers(10**(size-1),10**size))
                if not held_number(number):
                    rows.append((OCR_PROMPT,number,number_image(number,int(rng.integers(6)))))
            return self.supervised(rows),"numeric_ocr"
        visual = slot==7
        domains = ("formation","charts","science","duan") if visual else ("dialogue","translation","cmrc","books")
        domain = domains[((step-1)//10 + int(slot==4)*2)%len(domains)]
        rows = []
        while len(rows)<BATCH:
            if domain=="duan":
                r = self.pairs[int(rng.integers(len(self.pairs)))]
            else:
                r = self.source(domain,rng)
            pic = None
            if domain=="translation":
                direction = int(rng.integers(2))
                src,dst = ("zh","en") if direction else ("en","zh")
                prompt = ("Translate into English." if direction else "请翻译成中文。")+"\n"+r[src]
                answer = r[dst]
            else:
                prompt,answer = r["prompt"],r["answer"]
                if r.get("passage"):
                    prompt = r["passage"]+"\n"+prompt
                if visual:
                    path = r.get("path") or str(OLD.parent/"images"/r["image"])
                    with Image.open(path) as im:
                        pic = im.convert("L")
            rows.append((prompt,answer,pic))
        return self.supervised(rows),domain

    def supervised(self, rows):
        pairs = []
        for prompt,answer,_ in rows:
            prefix = prompt_ids(self.tok,[("user",prompt)])[-192:]
            suffix = (self.tok.encode(answer,add_special_tokens=False).ids+[EOS])[:WINDOW+1-len(prefix)]
            pairs.append((prefix,suffix))
        width = max(len(p)+len(s)-1 for p,s in pairs)
        x = torch.zeros((len(rows),width),dtype=torch.long)
        y = torch.full_like(x,-100)
        for i,(p,s) in enumerate(pairs):
            n = len(p)+len(s)-1
            x[i,:n] = torch.tensor((p+s)[:-1])
            y[i,len(p)-1:n] = torch.tensor(s)
        pictures = None if rows[0][2] is None else torch.stack([image_tensor(im) for _,_,im in rows])
        return x,y,pictures


def verify():
    from radial.native_glyph import codec
    corpus = read(TEXT/"manifest.json")
    assert sha(ASSETS/"tokenizer.json") == corpus["tokenizer_sha256"]
    for split in ("train","dev"):
        array = np.load(TEXT/(split+"_tokens.npy"),mmap_mode="r")
        assert hashlib.sha256(memoryview(array)).hexdigest()==corpus["sha256"][split+"_tokens"]
    db = read(OLD/"data.json")
    assert sha(DB)==db["database"] and sha(OLD/"development.json")==db["development"]
    pairs = read(Path("evidence/character-clause-reading/reservation.json"))
    assert sha(PAIRS/"train.json")==pairs["train"]
    for r,p in zip(read(PAIRS/"train.json"),pairs["fit_rows"],strict=True):
        assert sha(r["path"])==p["image"]
    bank=draw_alphabet(codec()).numpy()
    np.save(ASSETS/"alphabet.npy",bank,allow_pickle=False)
    put(PUBLIC/"sources.json",dict(text_tokens=corpus["train_tokens"],text_sha=corpus["sha256"]["train_tokens"],
        dev_sha=corpus["sha256"]["dev_tokens"],database=db["database"],domains=db["counts"],paired_images=len(pairs["fit_rows"]),
        pairs=pairs["train"],tokenizer=sha(ASSETS/"tokenizer.json"),alphabet=sha(ASSETS/"alphabet.npy"),font=sha(FONT),
        visible_tiles=int((bank.max(axis=1)>0).sum()),pretrained_parameters_loaded=0))


if __name__=="__main__":
    verify()
