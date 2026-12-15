"""Verify all maxima and serialized glyphs. Test the detached control against its prior run."""

from collections import Counter
from time import perf_counter
import sys
from research import emit_ilm_interaction as emission, ilm_drawing_trials as bench
from research.ilm_biography_data import check, read, write, sha

prev = bench.prev
PATH = emission.PUBLIC / "verified.json"
TWO = "facc6f16145f01237712d3c05a5639b4a82f2a5cdd1f8ee9f05d845032c87f76"


def control(key, new, old):
    prior = emission.old.saved(key, old)[-1]
    current = emission.saved(key, new)[-1]
    c = Counter(requests=0, positions=0, glyphs=0, logits=0, records=0)
    for a, b in zip(prior, current, strict=True):
        common = set(a) - {"scores", "arms"}
        check(set(a) == set(b) and all(a[k] == b[k] for k in common), "different observations")
        x, y = a["arms"]["two"], b["arms"]["detached"]
        c["requests"] += 1
        c["positions"] += int(x["edges"] == y["edges"])
        c["glyphs"] += int(x["rgba"] == y["rgba"])
        c["logits"] += int(a["scores"]["two"] == b["scores"]["detached"])
        c["records"] += int((x | dict(arm="detached")) == y)
    return dict(c)


def identity(pin):
    return dict(freeze=pin, code=sha(__file__), prior=bench.base.identify(pin), earlier=TWO)


def main(pin):
    start = perf_counter()
    root = prev.cpu()
    check(not PATH.exists(), "one audit")
    r = emission.sealed(pin)
    answers = {k: bench.check_ink(emission, k, r) for k in emission.PINS}
    earlier = emission.old.sealed(TWO)
    same = {k: control(k, r, earlier) for k in emission.PINS}
    counts = prev.receipt(root, start)
    write(PATH, dict(**identity(pin), answers=answers, detached=same, cost=counts))
    print(sha(PATH), answers, counts)


def verified(pin, checkpin):
    check(sha(PATH) == checkpin, "audit")
    doc = read(PATH)
    check(all(doc[k] == v for k, v in identity(pin).items()), "verifier")
    return emission.sealed(pin)


if __name__ == "__main__":
    main(*sys.argv[1:])
