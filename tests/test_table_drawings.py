"""Distinct visual keys can share a textual placeholder without losing pixels."""

from equisymbol.reading_tables import identity, stream
from research.reading_tables.illustrate import crossing


def test_keys():
    page, qs, targets = crossing()
    form = stream.obtain(None, page.eqr)
    requests = [stream.question(None, q.eqr) for q in qs]
    assert requests[0].text == requests[1].text and qs[0] != qs[1]
    for i, request in enumerate(requests):
        data, phrase, count = identity.pair_rows(form.doc, request)
        assert count == dict(page=5, question=1, shapes=3, shared=1)
        assert stream.grid(data)[1 + i][1].text in phrase
        assert stream.grid(data)[2 - i][1].text not in phrase
        assert page.select(*form.get(i + 1, 2).span) == targets[i]
