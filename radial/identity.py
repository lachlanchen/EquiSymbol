"""Exact identity geometry and neutral sampling for a finite active alphabet."""
from dataclasses import dataclass
from fractions import Fraction
import secrets


@dataclass(frozen=True)
class Alphabet:
    size:int

    def __post_init__(self):
        if type(self.size) is not int or self.size < 2:
            raise ValueError("At least two active symbols required")

    def check(self,index):
        if type(index) is not int or not 0<=index<self.size: raise ValueError("Inactive symbol")

    def gram(self,i,j):
        self.check(i)
        self.check(j)
        return Fraction(1) if i==j else Fraction(-1,self.size-1)

    def squared_distance(self,i,j):
        return 2-2*self.gram(i,j)

    def sample(self,exclude=None):
        if exclude is None:return secrets.randbelow(self.size)
        self.check(exclude)
        j=secrets.randbelow(self.size-1)
        return j+int(j>=exclude)
