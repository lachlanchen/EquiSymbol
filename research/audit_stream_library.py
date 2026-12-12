"""Reconstruct every original field surface from the packed training records."""
from collections import Counter
import gzip
import hashlib
import struct

import numpy as np
import orjson

from radial.stream_codec import START,END,StreamCodec
from research.stream_library import LIB,LANDING,REPORT,ASSETS,EVIDENCE,read,write,sha
from research.stream_filter import FastReject
from research.stream_line_data import NATIVE,SCANS


def check():
    evidence=read(REPORT)
    target=EVIDENCE/'documents'/'library-check.json'
    codec=StreamCodec.load(ASSETS/'bytes.json')
    assert codec.sha==evidence['codec']
    guard=FastReject()
    used,groups,heads=set(),{},{}
    counts={}
    direct={'entry','origin','paragraph','scan reading','reviewed reading','glyph origin'}
    by_source={}
    for part in ('fit','dev','test'):
        meta=LIB/(part+'.jsonl.gz')
        idx=LANDING/(part+'.idx')
        u16=LANDING/(part+'.u16')
        assert sha(meta)==evidence['ledger'][meta.name]
        assert all(sha(f)==evidence['files'][f.name] for f in (idx,u16))
        buf=np.memmap(u16,'<u2','r')
        pos=0
        n=0
        l=0
        source=Counter()
        with idx.open('rb') as f,gzip.open(meta,'rb') as rows:
            for row in rows:
                v=orjson.loads(row)
                cursor,identifier,size=struct.unpack('<Q16sI',f.read(28))
                assert pos==cursor and size>=3 and identifier.hex()==v['id']
                assert identifier not in used
                used.add(identifier)
                head=v['head']
                assert groups.setdefault(v['group'],part)==part
                if head:
                    assert heads.setdefault(head.casefold(),part)==part
                assert v['loc'] is not None and v['source'] in evidence['groups']
                assert buf[pos]==START and buf[pos+size-1]==END
                tokens=buf[pos+1:pos+size-1].tolist()
                recovered=codec.decode(tokens)
                lines=([head] if head else [])+[
                    value if field in direct else ' '.join([field,value]) for field,value in v['fields'].items()]
                assert recovered=='\n'.join(lines)
                assert hashlib.blake2b(recovered.encode(),digest_size=16,person=b'equidoc1').digest()==identifier
                assert guard.check(recovered) is None
                n+=1
                pos+=size
                l+=len(recovered)
                source[v['source']]+=1
            assert f.read(1)==b''
        assert pos==len(buf)==evidence['tokens'][part]
        assert n==evidence['documents'][part] and l==evidence['characters'][part]
        for s,count in source.items():
            assert count==evidence['groups'][s][part]
        counts[part]=dict(ok=n,characters=l,tokens=pos,books=sum(v for k,v in source.items()
                  if k in (*NATIVE,*SCANS,'oracle-epub') or k.endswith('-parts')))
        by_source[part]=dict(source)
        print(part,counts[part])
    assert dict(Counter(groups.values()))==evidence['families']
    result=dict(source=sha(REPORT),code=sha(__file__),cases=counts,groups=evidence['families'],
                books=list(NATIVE)+list(SCANS)+['oracle-epub'],crossed_groups=0,duplicates=0,
                duplicate_complete_head_across_partitions=0,full_reading_failures=0,
                reproduced_counts_by_source=by_source)
    write(target,result)
    print(sha(target))


if __name__=='__main__':
    check()
