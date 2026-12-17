from collections import Counter
from hashlib import sha256
import pytest
from . import reserve as r, exposure, requests


def artificial():
    docs = []
    for k in r.NAMES:
        group = []
        for j in range(r.LIMIT[k]):
            p = f"document-{j}-{k} " + ("a" * 60)
            group.append(
                dict(key=k, id=r.uid(k, p), passage=p, questions=[f"{k} {j} {q}" for q in (1, 2)])
            )
        docs.extend(sorted(group, key=lambda x: x["id"]))
    return docs


def test_family_selection():
    x = artificial()
    r.verify(x)
    with pytest.raises(AssertionError):
        r.verify(x[::-1])
    assert (
        r.uid("zh-news", "人") == sha256(b"context-words-v1\x00zh-news\x00" + "人".encode()).hexdigest()
    )
    hits = [False] * len(x)
    hits[0] = hits[-1] = True
    chosen, counts = exposure.choose(x, hits)
    assert x[0] not in chosen and x[-1] not in chosen
    assert Counter(y["key"] for y in chosen) == r.KEEP
    assert sum(y["pretraining"] for y in counts.values()) == 2
    assert sum(y["surplus"] for y in counts.values()) == len(x) - len(chosen) - 2


def test_unbalanced_quota_and_equal_clock():
    x = artificial()
    docs, _ = exposure.choose(x, [False] * len(x))
    photos = [dict(id=d["id"], sans="a", serif="b") for d in docs]
    rows = list(requests.addresses(docs, photos))
    count = Counter((d["key"], v) for d, j, v, h, t in rows if t)
    assert count == {(k, v): 32 for k in r.NAMES for v in r.VIEWS}
    assert len(rows) == 6 * (2 * 192 + 2 * 24)
    assert all(h is not None or (v == "question" and not t) for d, j, v, h, t in rows)
    assert len(list(requests.sweeps([dict(clock=t, format=v) for _, _, v, _, t in rows]))) == 768
