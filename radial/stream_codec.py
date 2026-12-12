"""Reversible byte BPE at glyph boundaries. Control IDs cannot be typed as text."""
from dataclasses import dataclass
from pathlib import Path
import base64
import hashlib
import json

import tiktoken

PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|\p{Han}| ?[\p{L}&&[^\p{Han}]]+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
V = 16384
LIMIT = V-16
END,START,USER,ASSISTANT,SOURCE,PICTURE,ANSWER,SYSTEM,FORM,GLYPH,SPACE,SEGMENT,READ,MASK,REPLAY,PAD = range(LIMIT,V)


@dataclass(frozen=True)
class GlyphText:
    """A lossless sequence with each BPE symbol's half-open codepoint coverage."""
    text: str
    ids: tuple
    spans: tuple


class StreamCodec:
    def __init__(self,ranks):
        if len(ranks)!=LIMIT or set(ranks.values())!=set(range(LIMIT)):
            raise ValueError("Non-contiguous vocabulary")
        self.engine=tiktoken.Encoding(name="equisymbol-stream-1",pat_str=PATTERN,
                                       mergeable_ranks=ranks,special_tokens={})
        self.vocabulary=tuple(sorted(ranks,key=ranks.get))
        self.sha=hashlib.sha256(serialize(self.vocabulary)).hexdigest()

    @classmethod
    def load(cls,path):
        table=json.loads(Path(path).read_bytes())
        if table["pattern"]!=PATTERN or table["size"]!=V:
            raise ValueError("Unsupported glyph codec")
        return cls({base64.b64decode(b,validate=True):i for i,b in enumerate(table["bytes"])})

    def encode(self,text):
        if not isinstance(text,str):
            raise TypeError("Expected Unicode text")
        text.encode("utf-8",errors="strict")
        return self.engine.encode_ordinary(text)

    def decode(self,ids,errors="strict"):
        if any(type(i)!=int or not 0<=i<LIMIT for i in ids):
            raise ValueError("Invalid text address or control symbol")
        return self.engine.decode(ids,errors=errors)

    def project(self,text):
        ids=self.encode(text)
        spans=[]
        pos=0
        char=0
        for token in ids:
            a=char
            pos+=len(self.vocabulary[token])
            # A symbol can end partway through a multibyte Unicode character.
            while char<len(text) and pos>=len(text[char].encode()):
                pos-=len(text[char].encode())
                char+=1
            spans.append((a,char+int(pos>0)))
        if pos!=0 or char!=len(text) or self.decode(ids)!=text:
            raise ValueError("Text projection did not round trip")
        return GlyphText(text,tuple(ids),tuple(spans))

    def chat(self,messages):
        ids=[START]
        roles={"user":USER,"assistant":ASSISTANT,"source":SOURCE,"system":SYSTEM,"image":PICTURE}
        for message in messages:
            ids.extend([roles[message["role"]],*self.encode(message["content"]),END])
        return ids+[ASSISTANT]


def serialize(vocabulary):
    return (json.dumps(dict(size=V,pattern=PATTERN,bytes=[base64.b64encode(x).decode()
                         for x in vocabulary]),separators=(",",":"))+"\n").encode()
