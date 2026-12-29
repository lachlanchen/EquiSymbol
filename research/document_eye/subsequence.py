"""Answer reachability with competing spellings of indivisible ink cells.

Rows are in reading order. Each row offers one or more strings after
normalization. It is legal to skip the entire row. A row cannot be spent twice.
"""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache


def exact(rows, text):
    """Set bit j iff some selection emits the entire j-character prefix."""

    @lru_cache(maxsize=None)
    def starts(piece):
        bits = 0
        i = text.find(piece)
        while i >= 0:
            bits |= 1 << i
            i = text.find(piece, i + 1)
        return bits

    state = 1
    for choices in rows:
        before = state
        for word in choices:
            if word:
                state |= (starts(word) & before) << len(word)
        if state >> len(text):
            return True
    return not text


def route(rows, text):
    """Independent shortest-prefix witness by indexing original addresses.

    Reaching a prefix earlier leaves at least all the same later options.
    Use strictly increasing positions. This also verifies exact negatives.
    """
    positions = defaultdict(lambda: defaultdict(list))
    for j, choices in enumerate(rows):
        for word in set(choices):
            if word:
                positions[word[0]][word].append(j)
    last = [len(rows)] * (len(text) + 1)
    last[0] = -1
    back = {}
    for i, char in enumerate(text):
        if last[i] == len(rows):
            continue
        for word, available in positions.get(char, {}).items():
            if not text.startswith(word, i):
                continue
            at = bisect_left(available, last[i] + 1)
            end = i + len(word)
            if at < len(available) and available[at] < last[end]:
                last[end] = available[at]
                back[end] = (i, word)
    if last[-1] == len(rows):
        return None
    n = len(text)
    result = []
    while n:
        j, token = back[n]
        assert last[j] < last[n] and token in rows[last[n]]
        result.append((last[n], token))
        n = j
    result.reverse()
    assert "".join(token for _, token in result) == text
    return result


def _join(x, y):
    """Union of LCS frontiers. The k-th equal-length run ends at the earlier bit."""
    if x == y:
        return x
    result = 0
    while x and y:
        result |= min(x & -x, y & -y)
        x &= x - 1
        y &= y - 1
    return result | x | y


def frontier(rows, text):
    """LCS with freedom to split a spelling, and no freedom to fuse choices."""
    bits = defaultdict(int)
    for i, ch in enumerate(text):
        bits[ch] |= 1 << i

    def advance(state, symbols):
        u = state | symbols
        return u & ~(u - (state * 2 + 1))

    state = 0
    for choices in rows:
        combined = 0
        expanded = []
        for token in choices:
            if len(token) == 1:
                combined |= bits.get(token, 0)
            elif token:
                expanded.append(token)
        now = advance(state, combined) if combined else state
        for token in expanded:
            branch = state
            for ch in token:
                branch = advance(branch, bits.get(ch, 0))
            now = _join(now, branch)
        state = now
    return state


def thresholds(rows, text):
    """Separate sparse sequence matching in increasing target position."""
    where = defaultdict(list)
    for j, ch in enumerate(text):
        where[ch].append(j)

    def update(table, positions):
        for p in reversed(positions):
            k = bisect_left(table, p)
            if k == len(table):
                table.append(p)
            else:
                table[k] = p

    table = []
    for choices in rows:
        options = []
        for word in choices:
            if len(word) > 1 and any(ch in where for ch in word):
                frozen = table.copy()
                for ch in word:
                    update(frozen, where.get(ch, ()))
                options.append(frozen)
        single = sorted(j for word in choices for j in where.get(word, ()))
        update(table, single)
        for extra in options:
            if len(extra) > len(table):
                table[len(table) :] = extra[len(table) :]
            for i, v in enumerate(extra):
                table[i] = min(table[i], v)
    return table


def evaluate(rows, text):
    if not text:
        raise ValueError("Use a nonempty target")
    witness = route(rows, text)
    whole = exact(rows, text)
    assert whole == (witness is not None)
    state = frontier(rows, text)
    checks = thresholds(rows, text)
    assert state == sum(1 << k for k in checks)
    length = state.bit_count()
    assert not whole or length == len(text)
    return dict(
        exact=int(whole),
        split_exact=int(length == len(text)),
        relaxed=2 * length / (length + len(text)),
        common=length,
        witness=None if witness is None else [j for j, _ in witness],
    )
