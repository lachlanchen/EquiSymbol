"""Full enumeration by equality of ordered character handles for physical marks."""

from collections import Counter
from itertools import accumulate


def scan(words, probabilities):
    # Convert the actual binary64 weights using their IEEE 754 exponent and significand.
    # The largest single weight is all that is needed to recover its witness.
    from struct import pack, unpack

    total = Counter()
    first, strongest = {}, {}
    freq = Counter()
    ends = [0, *accumulate(map(len, words))]
    assert len(probabilities) == ends[-1]
    limit = probabilities.shape[1]
    for i, line in enumerate(words):
        for offset in range(len(line)):
            values = probabilities[ends[i] + offset]
            n = min(limit, len(line) - offset)
            assert not values[n:].any()
            for j in range(n):
                end = offset + j + 1
                address = (i, offset, end)
                string = line[offset:end]
                x = float(values[j])
                u = unpack("!Q", pack("!d", x))[0]
                exponent = u >> 52
                assert exponent < 2047
                significant = u & ((1 << 52) - 1)
                dyadic = (
                    ((1 << 52) + significant) << (exponent - 1)
                    if exponent
                    else significant
                )
                total[string] += dyadic
                freq[string] += 1
                if string not in first:
                    first[string] = address
                    strongest[string] = (x, address)
                elif x > strongest[string][0]:
                    strongest[string] = (x, address)
    best = max(total, key=total.get)
    mass = total[best]
    x, (i, s, t) = strongest[best]
    assert x > 0
    return dict(
        window=i,
        start=s,
        end=t,
        first=list(first[best]),
        numerator=str(mass),
        ties=sum(v == mass for v in total.values()),
        occurrences=freq[best],
        witness_prob=x,
    )
