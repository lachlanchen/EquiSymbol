"""Causal, bounded text adaptation shared by conventional and radial heads."""
from collections import Counter, defaultdict, deque
import math


class Cache:
    def __init__(self, limit=2048):
        self.limit=limit
        self.counts=defaultdict(Counter)
        self.totals=Counter()
        self.queue=deque()
        self.last=None

    def contexts(self,token):
        return [(token,)] if self.last is None else [(token,), (self.last,token)]

    def coefficients(self,token,target):
        """Return a,b such that the target probability is a*p_neural + b."""
        scale,offset=3.,0.
        for key in self.contexts(token):
            n=self.totals[key]
            scale-=n/(16+n)
            if n: offset+=self.counts[key][target]/(16+n)
        return scale/3,offset/3

    def observe(self,token,target):
        keys=self.contexts(token)
        for key in keys:
            self.counts[key][target]+=1
            self.totals[key]+=1
        self.queue.append((keys,target))
        self.last=token
        if len(self.queue)>self.limit:
            keys,old=self.queue.popleft()
            for key in keys:
                counts=self.counts[key]
                counts[old]-=1
                if not counts[old]: del counts[old]
                self.totals[key]-=1
                if not self.totals[key]:
                    del self.counts[key],self.totals[key]

    def distribution(self,token,prob):
        """Full law on the same categorical alphabet as prob (a 1D Tensor)."""
        out=prob.clone()
        for key in self.contexts(token):
            n=self.totals[key]
            if n:
                out.add_(prob,alpha=-n/(3*(16+n)))
                for word,count in self.counts[key].items():
                    out[word]+=count/(3*(16+n))
        return out
