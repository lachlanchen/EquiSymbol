"""The field assessment uses complete strings and coordinates in the actual view."""

from PIL import Image
from research.column_reading import project, grade


def test_exchange_is_inverse_on_unequal_columns():
    im = Image.frombytes("L", (13, 10), bytes(range(130)))
    alt, blocks, diff = project.exchange(im, [(1, 2, 6, 9), (8, 3, 12, 6)])
    assert alt.crop((0, 0, 13, 2)) == im.crop((0, 0, 13, 2))
    assert alt.crop((1, 2, 5, 9)) == im.crop((8, 2, 12, 9))
    assert alt.crop((7, 2, 12, 9)) == im.crop((1, 2, 6, 9))
    assert diff == [6, -7]
    first, _, _ = project.exchange(alt, blocks)
    assert first == im


def test_complete_fields():
    assert grade.matches("HILL Road.", "Hill Road", 0)
    assert not grade.matches("street", "21 Street", 0)
    assert grade.matches("２１２３ ４５６７", "21234567", 1)
    assert not grade.matches("21234567.", "21234567", 2)
    assert grade.matches("A@Example.Org", "a@example.org", 3)
    assert not grade.matches("a@example.org.uk", "a@example.org", 3)


def mark(index=1, answer="3141", status="answer", accepted=True, fewer=False):
    h = dict(index=index, mode="exchanged_columns", reader="small")
    log = dict(status=status, accepted=accepted, text=answer)
    key = dict(
        exchanged=[[10, 0, 11, 1]] * 4, expected=["a", "3141", "5912", "b", None]
    )
    other = dict(expected=["z", "7591", "3094", "m", None])
    centers = ([[10, 0]] * (3 if fewer else 4)) + [None]
    return grade.score_one(
        h, log, dict(text="59 12"), centers, key, other, support=True
    )


def test_fifth_question_requires_decline():
    assert not mark(index=4)["exact"]
    assert mark(index=4, accepted=False)["exact"]
    assert not mark(index=4, status="error", accepted=False)["exact"]
    assert not mark(index=4, status="missing", accepted=False)["exact"]
    assert not mark(index=4, status="limit")["exact"]


def test_assignment_and_location_are_distinct():
    assert mark()["exact"] and mark()["located"]
    assert not mark()["conveyed"]
    assert mark(fewer=True)["exact"] and not mark(fewer=True)["located"]
    assert mark(answer="5912")["exchanged_number"]
    assert not mark(answer="5912")["exact"]
    assert mark(answer="7591")["other"]
    assert not mark(status="limit")["located"]
    assert not mark(accepted=False)["complete"]
    assert not mark(accepted=False)["exact"]


def test_paired_intervals():
    obs = []
    for k in range(2):
        for lang in ("en", "tc"):
            for i in range(5):
                for m in ("lines", "columns"):
                    agreement = (k == 0 and m == "columns") or (k == 1 and m == "lines")
                    obs.append(
                        dict(
                            reader="page",
                            mode="original_" + m,
                            family=k,
                            lang=lang,
                            index=i,
                            exact=agreement,
                            refused=not k,
                        )
                    )
    x = grade.contrast(obs, "page", "original", "exact")
    assert x["gain"] == x["loss"] == 8 and x["mean"] == 0 and x["ci"] == [-1.0, 1.0]
    v = grade.contrast(obs, "page", "original", "refused")
    assert v["items"] == 4 and v["ci"] == [0, 0]
