import numpy as np
import torch

from research.train_native_parallel import BATCH, Pairs, schedule


def test_both_directions_cover_every_row_once_and_mask_only_the_request():
    for n in (1,BATCH,BATCH+1,2*BATCH+3):
        rows=[]; stream=[]
        for i in range(n):
            parts=([1,3+i,2],[10,2],[1,7,2,1],[11+i,9,2])
            rows.append((len(stream),*map(len,parts)))
            for part in parts:
                stream.extend(part)
        pairs=Pairs.__new__(Pairs)
        pairs.index=np.array(rows);pairs.tokens=np.array(stream,dtype=np.uint16)
        pairs.orders={"zh":np.arange(n),"en":np.arange(n)[::-1]}
        pairs.batches=(n+BATCH-1)//BATCH
        seen={"en":[],"zh":[]}
        for domain,j in schedule(pairs.batches):
            if domain=="replay":
                continue
            (x,y,pic),size=pairs.batch(domain,j)
            assert x.shape==y.shape and pic is None and x.shape[0]==size
            assert torch.all(y[:,-1]==2)
            if domain=="zh":
                assert torch.all(y[:,:2]==-100) and torch.all(y[:,2]==10)
                seen[domain].extend((x[:,1]-3).tolist())
            else:
                assert torch.all(y[:,:3]==-100) and torch.all(y[:,-2]==9)
                seen[domain].extend((y[:,3]-11).tolist())
        assert all(sorted(ids)==list(range(n)) for ids in seen.values())
