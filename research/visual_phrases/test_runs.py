from functools import lru_cache
from itertools import product
import numpy as np
import pytest
from equisymbol.phrase_runs import Lexicon, LIMIT, WIDTH

KEYS = ((), (), (), (), (1,), (1, 2), (1, 2, 3), (2,), (2, 3), (2, 3, 2), (3,), (3, 2, 1, 2))
COST = (0, 0, 0, 100, 2, 2.1, 2.5, 1.8, 3.7, 3.1, 2.2, 1.9)


def oracle(seq):
    original = tuple(seq)
    prefix = int(seq[0] != 1)
    seq = (1,) * prefix + original

    @lru_cache(maxsize=None)
    def paths(i):
        if i == len(seq):
            return [(0, (), ())]
        out = []
        for k in range(3, len(KEYS)):
            key = KEYS[k] if k > 3 else (seq[i],)
            j = i + len(key)
            if seq[i:j] == key:
                for cost, words, owners in paths(j):
                    out.append(
                        (COST[k] + cost, (k,) + words, (0,) * len(key) + tuple(c + 1 for c in owners))
                    )
        return out

    all_paths = paths(0)
    minimum = min(x[0] for x in all_paths)
    return {(codes, owners[prefix:]) for cost, codes, owners in all_paths if abs(cost - minimum) < 1e-8}


def test_exact():
    trie = Lexicon(KEYS, -np.array(COST))
    inputs = [a for n in range(1, 6) for a in product([1, 2, 3, 0, 3718], repeat=n)]
    sizes = [(len(a), len(a)) for a in inputs]
    stream = [m for a in inputs for m in (a + a)]
    runs = trie.group(stream, sizes)
    offset = 0
    for a, r, n in zip(inputs, runs.words, runs.lengths, strict=True):
        width = (int(n) - 4) // 2
        ids = tuple(r[1 : 1 + width])
        assert tuple(r[:n]) == (0,) + ids + (2, 2) + ids + (2,)
        assert np.all(r[n:] == 1)
        owners = runs.owners[offset : offset + 2 * len(a)].reshape(2, -1)
        assert np.all(owners[1] == owners[0] + width + 2)
        assert (ids, tuple((owners[0] & 1023) - 1)) in oracle(a)
        offset += 2 * len(a)
    assert offset == len(stream)


def test_keep_every_glyph():
    lex = Lexicon(KEYS, -np.array(COST))
    seq = [2, 3, 0, 1, 2, 3, 0]
    run = lex.group(seq, [[3, 4]])
    assert run.words[0, :8].tolist() == [0, 6, 3, 2, 2, 6, 3, 2]
    assert (run.owners & 1023).tolist() == [1, 1, 2, 5, 5, 5, 6]
    assert (run.owners >> 10).tolist() == [1, 2, 11, 4, 1, 2, 11]
    maxed = lex.group([65535] * LIMIT, [[1, LIMIT - 1]])
    assert maxed.lengths[0] == WIDTH and maxed.owners[-1] & 1023 == WIDTH - 2
    assert (maxed.owners >> 10 == 11).all()


def test_reject():
    lex = Lexicon(KEYS, -np.array(COST))
    for glyphs, sizes in [
        ([-1, 1], [[1, 1]]),
        ([2, 3], [[0, 2]]),
        ([2, 3], [[2, 2]]),
        ([3.7, 2.0], [[1, 1]]),
        ([2, 3], [[1, 65537]]),
        ([1] * 961, [[500, 461]]),
    ]:
        with pytest.raises(ValueError):
            lex.group(glyphs, sizes)
    for bad in [(), (0,), (1,), (65536,)]:
        with pytest.raises(ValueError):
            Lexicon(KEYS + (bad,), np.array(COST + (2,)) * -1)
