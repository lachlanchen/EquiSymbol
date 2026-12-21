"""Integrated proof of provenance for either a CPU reader or the shared reading desk."""

from . import catalogue_room as old


def shell(policy, volume):
    if policy not in ("local", "joint", "deferred") or volume not in (
        "commons",
        "fit",
        "expanded",
    ):
        raise ValueError("Choose a released reader and edition")
    root = old.shell().decode()
    return (
        root.replace(
            '<html lang="en">',
            f'<html lang="en" data-route="{policy}" data-edition="{volume}">',
        )
        .replace("Sightline · EquiSymbol", "Historical forms · EquiSymbol")
        .replace('id="engine">Qwen3-VL-8B', 'id="engine">EquiSymbol')
        .encode()
    )


class Handler(old.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        path = self.path.partition("?")[0]
        if path == "/":
            r = self.server.edition
            data, mime = shell(r.policy, r.edition), "text/html"
        elif path == "/library.js":
            data, mime = (old.HERE / "subject.js").read_bytes(), "text/javascript"
        elif path == "/library.css":
            data = (
                (old.HERE / "library.css").read_bytes()
                + b"\n"
                + (old.HERE / "subject.css").read_bytes()
            )
            mime = "text/css"
        else:
            return super().do_GET()
        self.begin(200, mime, len(data))
        self.wfile.write(data)


class Room(old.Room):
    def __init__(self, reader, edition, port=8199):
        super().__init__(reader, edition, port)
        self.RequestHandlerClass = Handler

    def dispatch(self, key, msg, send):
        if self.edition.policy == "local":
            if msg.get("op") == "ask" or msg.get("field") == "page":
                raise ValueError(
                    "This optical reader handles illustrated requests for one character"
                )
        return super().dispatch(key, msg, send)
