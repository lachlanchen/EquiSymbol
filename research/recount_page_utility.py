"""Recount paired page decisions from original free responses and the sealed masked ballot."""
from collections import Counter
import hashlib
import json

from research.vision_grounded_data import CMRC
from research.vision_page_utility import PRIVATE, PUBLIC
from research.vision_retention_data import comparison


def read(path):
    return json.loads(path.read_bytes())


def hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def main():
    decision_path = PUBLIC / "decision.json"
    decision = read(decision_path)
    freeze = read(PUBLIC / "freeze.json")
    cases = read(PRIVATE / "test.json")
    assert hash_bytes((PRIVATE / "test.json").read_bytes()) == read(PUBLIC / "reservation.json")["files"]["test"]
    assert len({case["group"] for case in cases}) == len(cases) == 32
    by_system = {}
    wording = {}
    for arm in ("parent", "fitted"):
        filename = arm + "-answers.json"
        assert hash_bytes((PRIVATE / filename).read_bytes()) == freeze["files"][filename]
        answers = read(PRIVATE / filename)
        groups = {}
        outcomes = []
        for case, reply in zip(cases, answers, strict=True):
            right, wrong = (reply["arms"][name] for name in ("page", "exchanged"))
            assert (reply["address"], right["source"], wrong["source"]) == (case["address"], case["image"], case["donor"])
            label = "instruction" if case["prompt"].startswith(CMRC) else "bare"
            ticket = json.dumps([case["address"], wrong["text"], wrong["stop"]], ensure_ascii=False)
            decline = decision["ballot"][hash_bytes(ticket.encode())[:16]]
            _, exact = comparison(right["text"], case["answers"], "zh")
            joint = int(bool(exact and decline))
            groups.setdefault(label, Counter()).update(n=1, exact=exact, decline=decline, joint=joint)
            outcomes.append(joint)
        for key in ("exact", "decline", "joint"):
            assert sum(group[key] for group in groups.values()) == decision["articles"][arm][key]
        assert {group["n"] for group in groups.values()} == {16}
        by_system[arm] = outcomes
        wording[arm] = groups
    pairs = list(zip(by_system["parent"], by_system["fitted"], strict=True))
    transitions = dict(gains=pairs.count((0, 1)), losses=pairs.count((1, 0)))
    for key, value in transitions.items():
        assert value == decision["paired"]["joint"][key]
    report = dict(decision_sha256=hash_bytes(decision_path.read_bytes()), wording=wording, transitions=transitions)
    (PUBLIC / "recount.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
