"""Assemble all cyclic relabellings from source. No gold index enters a scoring request."""

from __future__ import annotations
from time import perf_counter
from collections import Counter
from radial.stream_codec import END
from research.stream_legend import sha, read, write
from research.stream_choice_roster import (
    ALPH,
    COUNTS,
    bank,
    confirm,
    requests,
    chat_ids,
    CONTEXT,
    LIMIT,
    digest,
)
from research.stream_exam_kit import (
    PUBLIC,
    PRIVATE,
    MINI,
    native_codec,
    mini_codec,
    save_rows,
    load_rows,
)
from research.emit_stream_choices import DECISION, ROSTER, SEALED, plan
from research.emit_stream_inline import cpu, receipt

PUB = PUBLIC / "cycles"
HOME = PRIVATE / "cycles"
PREP = PUB / "preparation.json"
PLAN = PUB / "plan.md"
PIN = "bc412be27d8ff680d72bbfd5f0f683485359fff05d96f911a5136460cb5bbca4"
ORIGINAL = "b0d33b2ab30018934c9efd58e18427850d047bc85450ed3f737380c33ea96844"
ARMS = ("ordinary", MINI)


def file(test, arm):
    if test not in COUNTS or arm not in ARMS:
        raise ValueError("unknown condition")
    return HOME / f"{arm}-{test}.jsonl.gz"


def pins():
    if not __debug__ or sha(PLAN) != PIN or sha(SEALED) != ORIGINAL:
        raise ValueError("study preconditions")
    seal = read(SEALED)
    assert (
        seal["roster"] == ROSTER and seal["decision"] == sha(DECISION) and seal["chosen"] == "ordinary"
    )
    assert plan() == seal["sources"]
    return dict(
        previous=ORIGINAL, study=PIN, decision=seal["decision"], software=sha(__file__), roster=ROSTER
    )


def label_words(arm, codec):
    labels = []
    for c in ALPH:
        word = codec.encode(c)
        assert len(word) in range(1, LIMIT) and codec.decode(word) == c
        labels.append(word)
    assert len(set(map(tuple, labels))) == len(labels)
    return dict(words=labels, stop=codec.end if arm == MINI else END)


def pack(arm, name, codec, header):
    code = "native" if arm == "ordinary" else MINI
    initial = requests(header, code, name)
    corpus = list(bank(name))
    labels = label_words(arm, codec)
    rows = []
    observations = Counter()
    for card, base in zip(corpus, initial, strict=True):
        n = len(card.choices)
        assert base["index"] == card.index and n == len(base["parts"]) and 2 <= n <= len(ALPH)
        for k in range(n):
            content = card.ask(k)
            prompt, lost = chat_ids(content, codec, code, LIMIT)
            if k < 2:
                assert base["prompts"][k] == prompt and base["removed"][k + 1] == lost
                observations["replayed"] += 1
            assert len(prompt) + LIMIT <= CONTEXT
            rows.append(
                dict(i=card.index, order=k, options=n, prompt=prompt, lost=lost, content=digest(content))
            )
            observations["truncated"] += lost > 0
            observations["options"] += n
            observations["prefix_tokens"] += len(prompt)
            observations["full_tokens"] += sum(len(prompt) + len(v) for v in labels["words"][:n])
    return dict(
        questions=len(corpus),
        rotations=len(rows),
        counts=observations,
        texts=digest([q["content"] for q in rows]),
        requests=save_rows(file(name, arm), rows),
    )


def verify(pin):
    if not pin or sha(PREP) != pin:
        raise ValueError("unbound cycle requests")
    rec = read(PREP)
    assert rec["registration"] == pins()
    for arm, b in rec["systems"].items():
        assert arm in ARMS
        for name, row in b["data"].items():
            assert file(name, arm).exists() and sha(file(name, arm)) == row["requests"]
    return rec


def views(record, arm, name):
    meta = record["systems"][arm]["data"][name]
    rows = list(load_rows(file(name, arm), meta["requests"]))
    assert len(rows) == meta["rotations"] and digest([r["content"] for r in rows]) == meta["texts"]
    return rows


def main():
    t = perf_counter()
    cg = cpu()
    assert not PREP.exists()
    original = pins()
    header = confirm(ROSTER)
    systems = {}
    for arm, codec in [("ordinary", native_codec()), (MINI, mini_codec())]:
        data = {}
        for name in COUNTS:
            data[name] = pack(arm, name, codec, header)
            print(arm, name, data[name]["rotations"], flush=True)
        systems[arm] = dict(labels=label_words(arm, codec), data=data)
    for name in COUNTS:
        for key in ("texts", "questions", "rotations"):
            assert systems[MINI]["data"][name][key] == systems["ordinary"]["data"][name][key]
    assert pins() == original
    write(PREP, dict(registration=original, systems=systems, cost=receipt(cg, t)))
    verify(sha(PREP))
    print("ready", sha(PREP))


if __name__ == "__main__":
    main()
