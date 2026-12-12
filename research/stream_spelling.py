"""A small letter-continuation table from an actual segment of the text training stream."""
import math
from pathlib import Path
import time

from numba import njit
import numpy as np

from radial.stream_codec import StreamCodec, LIMIT
from research.stream_forms import STASH,PUBLIC
from research.stream_mixture import BASE, PUBLIC as CORPUS, SOURCES, data, batch
from research.stream_legend import EVIDENCE,ASSETS,sha,read,write

FILE=STASH/'letter-prior.int8'
PLAN=EVIDENCE/'spelling-plan.md'
RECEIPT=PUBLIC/'letter-prior.json'


@njit(cache=True)
def count_symbols(d):
    counts=np.zeros((27**3,27),np.int64)
    word=0
    for raw in d:
        n=int(raw)-96 if 97<=raw<=122 else 0
        if n or word:
            counts[word,n]+=1
        word=(word*27+n)%(27**3) if n else 0
    if word:
        counts[word,0]+=1
    return counts


def statistics(counts):
    # Grow the context with 32 observations of the shorter distribution.
    # An unseen prefix retains the shorter law exactly before quantization.
    v=counts.sum(0)+1
    prior=v/v.sum()
    result=prior[None,:]
    for length in (1,2,3):
        local=counts.reshape(-1,27**length,27).sum(0)
        probs=np.tile(result,(27,1))
        result=(local+32*probs)/(local.sum(1,keepdims=True)+32)
    assert np.allclose(result.sum(1),1.)
    return np.rint(np.log(result/prior).clip(-4.,4.)*31).astype(np.int8)


def main():
    if RECEIPT.exists() or FILE.exists():
        raise FileExistsError('Letter table already present')
    start=time.monotonic()
    order=BASE/'positions.npy'
    ledger=CORPUS/'mixture.json'
    src='wikipedia-en'
    ids=SOURCES.index(src)
    book=read(ledger)
    extra=BASE/'excluded.json'
    pins={str(p):sha(p) for p in (PLAN,ledger,order,extra,ASSETS/'bytes.json',Path(__file__),
          'research/stream_mixture.py','radial/stream_codec.py')}
    from research.stream_mixture import authenticate
    authenticate(book)
    starts=np.load(order,mmap_mode='r').ravel()
    matched=starts[starts>>32==ids][:8192]
    assert len(matched)==8192
    codec=StreamCodec.load(ASSETS/'bytes.json')
    words=codec.vocabulary+(b' ',)*16
    corpus=data()
    # The first position is input. Include each of its 1,024 training targets.
    counts=np.zeros((27**3,27),np.int64)
    for subset in np.array_split(matched,32):
        group=batch(corpus,subset)[:,1:]
        data_bytes=b' '.join(b''.join(words[k] for k in seq) for seq in group.tolist())
        counts+=count_symbols(np.frombuffer(data_bytes.lower(),dtype=np.uint8))
    quant=statistics(counts)
    FILE.write_bytes(quant.tobytes())
    assert FILE.stat().st_size<2**20
    write(RECEIPT,dict(inputs=pins,group=src,blocks=len(matched),positions=len(matched)*1024,
          letters=int(counts[:,1:].sum()),runs=int(counts[:,0].sum()),
          nonempty=int((counts.sum(1)>0).sum()),quantized=sha(FILE),bytes=FILE.stat().st_size,
          seconds=time.monotonic()-start))
    print(sha(RECEIPT),read(RECEIPT)['letters'],flush=True)


if __name__=='__main__':
    main()
