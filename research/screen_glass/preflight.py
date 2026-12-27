"""Exercise both actual renderers on an unrelated fixture. No trained model."""

from . import glass
from .study import VIEWS


def main():
    p = "清早，车站里有一只斑斓的小鸟。末班车会开到上海南站。"
    q = "最后一班车开到哪里？"
    with glass.browser() as (r, info):
        print(info, flush=True)
        for face in VIEWS[1:]:
            a = r.open(face, p, q)
            b = r.erase()
            start = p.index("上海南站")
            c = r.erase((start, start + 4))
            x = glass.hide(a, b)
            y = glass.hide(a, c)
            assert ((x == 255) | (y == 255)).all()
            assert a == r.open(face, p, q)
            print(
                face,
                glass.read(a).size,
                int((x != 255).sum()),
                int((y != 255).sum()),
                flush=True,
            )


if __name__ == "__main__":
    main()
