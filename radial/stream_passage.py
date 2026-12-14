"""Run the reading desk and the visual passage reader on one loopback port."""

from functools import cached_property
from . import stream_desk as base
from .stream_glance_desk import Excerpt


class ReadingDesk(base.Desk):
    @cached_property
    def excerpt(self):
        return Excerpt(self.agent.joint)

    def handle(self, obj, send):
        if obj.get("op") != "excerpt":
            return super().handle(obj, send)
        with self.agent.guard:
            send(self.excerpt.request(obj))


def install():
    base.UI.update(
        {
            "/excerpt": ("text/html; charset=utf-8", base.FOLDER / "excerpt.html"),
            "/excerpt.css": ("text/css; charset=utf-8", base.FOLDER / "excerpt.css"),
            "/excerpt.js": ("text/javascript; charset=utf-8", base.FOLDER / "excerpt.js"),
        }
    )
    base.Desk = ReadingDesk


def main():
    install()
    base.main()


if __name__ == "__main__":
    main()
