"""Create family-disjoint English records with paired changes of fact."""
import hashlib
import json
import random
from itertools import combinations, product
from pathlib import Path

from research.chat_assets import checksum
from research.story.data import records, key
from research.story.train import write

OUT = Path("evidence/tenfold-ledger")
WORK = Path(".local/tenfold-ledger")
SEED = 20261216
NAMES = "Alice Ben Emma Jack Jane Lily Lucy Max Molly Sam Tom Zoe".split()
OBJECTS = "ball bell book box brush coin cup doll drum hat key pen ring rope toy".split()
COLORS = "black blue brown green pink purple red white yellow".split()
PLACES = "bag bath bed bin boat car cart drawer pocket shelf tent tray".split()
TASKS = ["color", "location", "recipient"]
CLAUSES = {
    "color": ["{name} had a {value} {item}.", "{name} said the {item} was {value}.", "{name} painted the {item} {value}.", "{name} had painted the {item} {value}."],
    "location": ["{name} put the {item} in the {value}.", "{name} left the {item} in the {value}.", "{name} kept the {item} in the {value}.", "{name} had left the {item} in the {value}."],
    "recipient": ["The {item} went to {value}.", "{value} received the {item}.", "{value} got the {item}.", "The {item} was given to {value}."],
}
QUESTIONS = {
    "color": ["What color was the {item}?", "What was the color of the {item}?", "Which color was the {item}?", "Which color did the {item} have?"],
    "location": ["Where was the {item}?", "Where did the {item} end up?", "Where was the {item} kept?", "Where had the {item} been left?"],
    "recipient": ["Who received the {item}?", "Who got the {item}?", "Who ended up with the {item}?", "Who was given the {item}?"],
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def families():
    held, train = [], []
    for names, items in product(combinations(NAMES, 2), combinations(OBJECTS, 2)):
        family = (*names, *items)
        rank = digest("equisymbol-records-v1:" + "/".join(family))
        (held if int(rank[:8], 16) % 5 == 0 else train).append((rank, family))
    return [f for _, f in sorted(train)], [f for _, f in sorted(held)[:128]]


def pair(rng, family, task, form):
    names = list(family[:2])
    items = list(family[2:])
    rng.shuffle(names)
    rng.shuffle(items)
    query = rng.randrange(2)
    values = rng.sample(COLORS if task == "color" else PLACES, 2) if task != "recipient" else names
    examples = []
    for assigned in (values, values[::-1]):
        lines = [CLAUSES[task][form].format(name=n, item=i, value=v) for n,i,v in zip(names, items, assigned)]
        question = QUESTIONS[task][form].format(item=items[query])
        examples.append((" ".join(lines) + "\nQuestion: " + question + "\nAnswer:", assigned[query]))
    return examples


def cases():
    rng = random.Random(SEED + 1)
    return [dict(family="/".join(f), level=l, task=t, records=pair(rng,f,t,3 if l=="unseen" else rng.randrange(3)))
            for f in families()[1] for l in ("familiar","unseen") for t in TASKS]


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    train, held = families()
    valid = {key(t): t for t in records(Path(".local/story/valid.txt"))}
    ids = sorted(valid, key=lambda h:digest("equisymbol-v1:"+h))[1536:1792]
    assert len(ids)==256 and set(train).isdisjoint(held)
    write(WORK/"stories.json", [valid[h] for h in ids])
    write(OUT/"reservation.json",dict(families=held, train_families=len(train), pairs=len(cases()), story_ids=ids,
          case_digest=digest(json.dumps(cases())), sources={p:checksum(Path(p)) for p in
          ["research/tenfold/ledger-protocol.md","research/tenfold/ledger_data.py","research/tenfold/ledger.py",
           "docs/model/release.json","docs/micro/model/release.json"]}))


if __name__ == "__main__":
    reserve()
