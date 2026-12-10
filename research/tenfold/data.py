"""Reserve fresh publisher documents and fixed pairs before any model sees them."""
import hashlib
import json
from pathlib import Path

from research.chat_assets import checksum
from research.extended.probes import NAMES, OBJECTS, COLORS, PLACES
from research.story.data import key, records
from research.story.train import write

OUT = Path("evidence/tenfold")
WORK = Path(".local/tenfold")


def probes():
    result = []
    for i, ((a,b),(x,y)) in enumerate(zip(NAMES,OBJECTS)):
        c,d = COLORS[i % len(COLORS)]
        u,v = PLACES[i % len(PLACES)]
        forms = [
            ("color",c,d,lambda c,d:f"The {y} was {d}. {a} chose {c} paint for the {x}. Looking at the {x}, {b} said its color was"),
            ("recipient",b,a,lambda who,other:f"{other} held a marble and passed it to {who}. Now the child holding the marble was"),
            ("destination",v,u,lambda dest,src:f"{a} found a marble in the {src} and put it into the {dest}. Later, {b} found the marble in the"),
            ("negation",y,x,lambda dry,wet:f"Only the {wet} fell into the pond. The {dry} stayed on the shore. The object that remained dry was the"),
        ]
        for task,left,right,make in forms:
            result.append(dict(id=f"{task}-{i+1:02}",task=task,contexts=[make(left,right),make(right,left)],answers=[left,right]))
    return result


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    valid = {key(t):t for t in records(Path(".local/story/valid.txt"))}
    order = sorted(valid,key=lambda h:hashlib.sha256(("equisymbol-v1:"+h).encode()).digest())
    past = json.loads(Path("evidence/extended/corpus.json").read_text())["panels"]["test"]
    assert order[512:1024] == past
    ids=order[1024:1536]
    assert len(ids)==len(set(ids))==512
    write(WORK/"stories.json",[valid[h] for h in ids])
    write(OUT/"reservation.json",dict(stories=ids,source_sha256=checksum(Path(".local/story/valid.txt")),
          ordered_texts=checksum(WORK/"stories.json"),protocol=checksum(Path("research/tenfold/protocol.md")),probes=probes()))


if __name__=="__main__":
    setup()
