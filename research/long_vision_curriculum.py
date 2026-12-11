"""Continue the same optimizer with a sealed supplement to the formation examples."""
import json
import math
from pathlib import Path

from research.formation_clauses import DIR
from research.long_vision_data import checksum, digest


class EditionStream:
    def __init__(self, original, start_cursor):
        self.original = original
        self.start_cursor = start_cursor
        self.rows = json.loads((DIR/"train.json").read_bytes())
        seal = json.loads((DIR/"seal.json").read_bytes())
        if checksum(DIR/"train.json") != seal["train"] or checksum(DIR/"development.json") != seal["development"]:
            raise ValueError("Edition curriculum roster changed")
        held = json.loads((DIR/"development.json").read_bytes())
        if {r["group"] for r in self.rows} & {r["group"] for r in held}:
            raise ValueError("Edition development family in training")
        for r in self.rows + held:
            if checksum(Path(r["path"])) != r["image_sha"]:
                raise ValueError("Edition source pixels changed")
        self.stride = 101
        while math.gcd(self.stride, len(self.rows)) != 1:
            self.stride += 1

    def get(self,index):
        row, domain = self.original.get(index)
        if index < self.start_cursor or domain != "formation":
            return row,domain
        block, slot = divmod(index,32)
        if slot==1:
            visit = 2*block if block<2000 else 4000+(block-2000)
        elif slot==8 and block<2000:
            visit=2*block+1
        else:
            return row,domain
        n=len(self.rows)
        epoch,offset=divmod(visit,n)
        rotation=int(digest(f"edition/{epoch}")[:12],16)
        return self.rows[(offset*self.stride+rotation)%n],"formation_clause"


def compatible_prior(old, new, trainer_file):
    """Allow only the published first-stage trainer and otherwise byte-identical inputs."""
    key=str(trainer_file)
    if old.get(key)!="87c63943cf87140e1a00577c83ef7f998080cd87ac49c4a11571505ab468d0a3":
        return False
    added={str(DIR/"seal.json"),"research/formation_clauses.py","research/long_vision_curriculum.py"}
    if set(new)-set(old)!=added or set(old)-set(new):
        return False
    return all(k==key or new[k]==v for k,v in old.items())
