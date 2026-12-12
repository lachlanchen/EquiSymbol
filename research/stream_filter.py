"""One fixed corpus exclusion screen and document split across all text sources."""
from collections import Counter
from pathlib import Path
import gzip
import hashlib
import json
import sys
import unicodedata

from research.stream_held import ROOT,LOCAL,LOCK,sha,read,norm

try:
    import ahocorasick_rs as aho
except ModuleNotFoundError:
    sys.path.insert(0,str(ROOT/"python"))
    import ahocorasick_rs as aho


def content_key(text):
    return hashlib.blake2b(text.encode(),digest_size=16,person=b"equidoc1").digest()


def split(key):
    code=int.from_bytes(key[:2],"little")%2048
    return "dev" if code==0 else "test" if code==1 else "fit"


class FastReject:
    def __init__(self):
        data=LOCAL/"exclude.json.gz"
        if sha(data)!=read(LOCK)["exclude"]:
            raise ValueError("Changed exclusion list")
        phrases=json.loads(gzip.decompress(data.read_bytes()))
        self.keys=list(phrases.values())
        self.machine=aho.BytesAhoCorasick([k.encode() for k in phrases],
                                         implementation=aho.Implementation.ContiguousNFA)

    def check(self,text):
        matches=self.machine.find_matches_as_indexes(norm(text).encode())
        if matches:
            return self.keys[matches[0][0]]
        return None
