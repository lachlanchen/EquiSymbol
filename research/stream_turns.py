"""Keep private per-example addresses. Publish source and training aggregates only."""
from collections import Counter,defaultdict
from contextlib import ExitStack
from pathlib import Path
import hashlib
import re
import struct
import time

import numpy as np
import orjson

from radial.stream_codec import StreamCodec,START,END
from radial.stream_dialogue import Turn,SUPERVISE,ADDRESS,ID_MASK,encode_turn
from research.stream_filter import FastReject
from research.stream_held import norm,OLD,LOCK
from research.stream_legend import ROOT,ASSETS,EVIDENCE,read,sha,write
from research.stream_chat_sources import PLAN,RECORD
from research.vision_paths import raw_root

LOCAL=ROOT/'chat'
PUBLIC=EVIDENCE/'chat'
MIN=5
MAX=1025
DATA_FILES=(PLAN,LOCK,'radial/stream_codec.py','radial/stream_dialogue.py',
            'research/stream_turns.py','research/stream_filter.py',ASSETS/'bytes.json')
# offset in tokens, counts, source/family/prompt/reply digests. Hashes are
# always binary. V16 avoids C-string treatment of trailing zero bytes.
INDEX=struct.Struct('<QHH16s16s16s16s')
TABLE=np.dtype([('offset','<u8'),('n','<u2'),('loss','<u2'),
                ('source','V16'),('family','V16'),('context','V16'),('response','V16')])
assert TABLE.itemsize==INDEX.size
VALID=1/512


def key(value):
    if not isinstance(value,(str,bytes)):
        value=orjson.dumps(value)
    if isinstance(value,str):
        value=value.encode()
    return hashlib.blake2b(value,digest_size=16,person=b'EqChat-1').digest()


def split_group(group):
    return 'dev' if int.from_bytes(group[:2],'little')<round(VALID*65536) else 'fit'


def clean(value):
    if not isinstance(value,str):
        return ''
    return value.strip().replace('\r\n','\n').replace('\r','\n')


def valid(text):
    if not text or '\ufffd' in text or len(text)>24000:
        return False
    if re.search(r'[\x00-\x08\x0b-\x1f]',text):
        return False
    return True


def pins(files):
    return {str(f):sha(f) for f in (*DATA_FILES,*files)}


def read_index(folder,mode):
    name=folder/(mode+'.idx')
    if name.stat().st_size%INDEX.size:
        raise ValueError('Invalid record table')
    return np.memmap(name,mode='r',dtype=TABLE)


def read_tokens(folder,mode):
    return np.memmap(folder/(mode+'.u16'),mode='r',dtype='<u2')


class Screening:
    def __init__(self):
        self.phrases=FastReject()
        self.exact=set()
        expected=read(LOCK)['files']
        for path in OLD:
            assert sha(path)==expected[str(path)]
            for r in read(path):
                if 'passage' in r:
                    self.exact.add(norm(r['passage']))
                    self.exact.update(norm(q['question']) for q in r['questions'])
                else:
                    self.exact.update(norm(r[k]) for k in ('en','zh'))
        self.exact.discard('')

    def blocked(self,turns):
        for turn in turns:
            for value in (turn.text,turn.field):
                if not value:
                    continue
                v=norm(value)
                if v in self.exact:
                    return 'held-exact'
                matches=self.phrases.machine.find_matches_as_indexes(v.encode())
                if matches:
                    return 'held-'+self.phrases.keys[matches[0][0]]
        return ''


class Writer:
    """Write a bounded complete episode with assistant-only loss and copy addresses."""
    def __init__(self,group,codec,owner):
        self.name=group
        self.codec=codec
        self.owner=owner
        self.folder=owner.folder/group
        self.folder.mkdir(parents=True,exist_ok=True)
        self.stat=defaultdict(Counter)
        self.reasons=Counter()
        self.families=defaultdict(set)
        self.exact=set()
        self.tuples={}
        self.tokenfiles={}
        self.tables={}
        for s in ('fit','dev'):
            self.tokenfiles[s]=owner.fds.enter_context((self.folder/(s+'.u16')).open('wb',buffering=2**20))
            self.tables[s]=owner.fds.enter_context((self.folder/(s+'.idx')).open('wb',buffering=2**20))

    def add(self,source,family,turns,*,maxlen=MAX):
        if not turns or turns[-1].role!='assistant' or not any(x.role=='user' for x in turns):
            raise ValueError('The reply must follow a user request')
        for turn in turns:
            if not valid(turn.text) or (turn.role=='lookup' and not valid(turn.field)):
                self.reasons['malformed']+=1
                return False
        parts=[START]
        for turn in turns:
            seq=encode_turn(self.codec,turn,flags=True)
            if turn is turns[-1]:
                boundary=len(parts)+1
            parts.extend(seq)
            if len(parts)>min(MAX,maxlen):
                self.reasons['length']+=1
                return False
        if not MIN<=len(parts)<=MAX or max(parts)>65535 or parts[-1]!=END|SUPERVISE:
            raise ValueError('Invalid training episode')
        cause=self.owner.guard.blocked(turns)
        if cause:
            self.reasons[cause]+=1
            return False
        data=np.asarray(parts,'<u2')
        raw=data.tobytes()
        identity=key(raw)
        if identity in self.exact:
            self.reasons['duplicate episode']+=1
            return False
        # Hash every visible turn before the last assistant response, ignoring masks.
        before=key((data[:boundary]&ID_MASK).tobytes())
        after=key((data[boundary:]&ID_MASK).tobytes())
        if before in self.tuples:
            self.reasons['repeated input']+=1
            if self.tuples[before]!=after:
                self.reasons['of which conflicting replies']+=1
            return False
        self.tuples[before]=after
        self.exact.add(identity)
        group=key(family)
        part=split_group(group)
        self.families[part].add(group)
        n=sum((v&SUPERVISE)!=0 for v in parts)
        assert n>1
        stat=self.stat[part]
        self.tables[part].write(INDEX.pack(stat['positions'],len(parts),n,key(source),group,before,after))
        self.tokenfiles[part].write(raw)
        stat['positions']+=len(parts)
        stat['supervised']+=n
        stat['episodes']+=1
        stat['queries']+=sum(t.role=='lookup' for t in turns)
        stat['answers']+=sum(t.role=='assistant' for t in turns)
        stat['images']+=sum(t.role=='image' for t in turns)
        stat['sources']+=sum(t.role=='source' for t in turns)
        return True

    def summarize(self):
        assert not (self.families['fit']&self.families['dev'])
        for part,stat in self.stat.items():
            stat['families']=len(self.families[part])
        return dict(added=dict(self.stat),removed=self.reasons)


class Corpus:
    """One pass over a known source class. A release is complete only after close()."""
    def __init__(self,title,files=()):
        self.start=time.perf_counter()
        self.path=PUBLIC/(title+'.json')
        if self.path.exists():
            raise FileExistsError(self.path)
        self.folder=LOCAL/title
        self.folder.mkdir(parents=True,exist_ok=True)
        self.sources=pins(files)
        self.codec=StreamCodec.load(ASSETS/'bytes.json')
        self.guard=Screening()
        self.fds=ExitStack()
        self.data={}
        self.counts=Counter()
        self.ledger={}
        self.written=set()

    def group(self,name):
        if name not in self.data:
            if name in self.written:
                raise ValueError('Group already complete')
            if not re.fullmatch('[a-z0-9-]+',name):
                raise ValueError('Invalid group')
            self.data[name]=Writer(name,self.codec,self)
        return self.data[name]

    def finish(self,name):
        writer=self.data.pop(name)
        self.ledger[name]=writer.summarize()
        self.written.add(name)
        for f in (*writer.tokenfiles.values(),*writer.tables.values()):
            f.close()
        print('finished',name,dict(writer.stat['fit']),round(time.perf_counter()-self.start,3),flush=True)

    def close(self):
        for name in list(self.data):
            self.finish(name)
        self.fds.close()
        files={}
        for name in sorted(self.written):
            for s in ['dev','fit']:
                for ext in ['idx','u16']:
                    path=self.folder/name/(s+'.'+ext)
                    files[str(path.relative_to(self.folder))]=sha(path)
        assert all(sha(p)==k for p,k in self.sources.items())
        result=dict(inputs=self.sources,counts=self.counts,groups=self.ledger,files=files,
                    alphabet=self.codec.sha,seconds=time.perf_counter()-self.start)
        write(self.path,result)
        print('closed',self.path,sha(self.path),flush=True)
        return result
