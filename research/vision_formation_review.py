"""Prepare anonymous book-formation cards and join a complete private ballot."""
import argparse
import collections
import json

import numpy as np

from research.chat_assets import checksum
from research.vision_data import atom, digest
from research.vision_reference_books import LOCAL, OUT


def load(path):
    return json.loads(path.read_text())


def prepare():
    prep = load(OUT / "preparation.json")
    decision = load(OUT / "decision.json")
    if decision["preparation"] != checksum(OUT / "preparation.json"):
        raise ValueError("Source roster mismatch")
    root = LOCAL / "reference-books"
    source = root / "formation-test.jsonl"
    if checksum(source) != prep["test"]:
        raise ValueError("Private references differ from the reserved source")
    targets = [json.loads(s) for s in source.read_text().splitlines()]
    if len(targets) != 24 or len({t["family"] for t in targets}) != 24:
        raise ValueError("Expected 24 distinct source families")
    cards = {}
    mapping = {}
    for arm in ("parent", "candidate"):
        answers = load(LOCAL / "rounds" / prep["train"]["sha256"] / f"{arm}-formation.json")
        manifest = decision["metrics"][arm]["formation"]["cases"]
        if len(answers) != len(targets) or len(manifest) != len(targets):
            raise ValueError("Incomplete evaluation")
        mapping[arm] = []
        for target, answer, bound in zip(targets, answers, manifest):
            reply = answer["output"]
            head = target["head"]
            if (answer["group"] != target["family"] or head != answer["head"] or head != bound["head"]
                    or target["address"] != bound["address"] or answer["address"] != bound["address"]
                    or digest(target["answer"].encode()) != bound["reference"]
                    or digest(reply["text"].encode()) != bound["output"]):
                raise ValueError("Source or emission mismatch")
            key = digest(json.dumps([target["family"], reply["text"], reply["stop"]],
                                    ensure_ascii=False).encode())[:16]
            cards[key] = dict(ticket=key, head=head, reference=target["answer"],
                              answer=reply["text"], stop=reply["stop"])
            mapping[arm].append(key)
    packet = [cards[k] for k in sorted(cards)]
    atom(root / "anonymous.json", packet)
    return root, packet, mapping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "score"])
    mode = parser.parse_args().mode
    root, cards, mapping = prepare()
    if mode == "prepare":
        print(len(cards), checksum(root / "anonymous.json"))
        return
    ballot = load(root / "ballot.json")
    if set(ballot) != {r["ticket"] for r in cards}:
        raise ValueError("Ballot does not cover exactly the reserved cards")
    for row in cards:
        vote = ballot[row["ticket"]]
        if vote not in ("whole", "partial", "wrong") or vote == "whole" and row["stop"] != "eos":
            raise ValueError("Invalid ballot")
    votes = {arm: [ballot[k] for k in keys] for arm, keys in mapping.items()}
    delta = np.array([int(b == "whole") - int(a == "whole")
                      for a, b in zip(votes["parent"], votes["candidate"])])
    draws = np.random.default_rng(20261211).choice(delta, (10000, len(delta))).mean(axis=1)
    result = dict(source=checksum(OUT / "decision.json"), packet=checksum(root / "anonymous.json"),
                  ballot=ballot, counts={k: dict(collections.Counter(v)) for k, v in votes.items()},
                  families=len(delta), distinct_cards=len(cards), gains=int((delta > 0).sum()),
                  losses=int((delta < 0).sum()), interval=np.quantile(draws, [.025, .975]).tolist(),
                  addresses=mapping, reviewer="One masked model reader familiar with the design")
    atom(OUT / "meaning.json", result)
    print(result["counts"], result["gains"], result["losses"], result["interval"])


if __name__ == "__main__":
    main()
