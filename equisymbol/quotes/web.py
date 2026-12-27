"""A local browser session reuses the original reader's locked request handler."""

from pathlib import Path
from equisymbol.ink_span import desk


class Handler(desk.Handler):
    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send({}, 403)
        path = self.path.split("?")[0]
        if path not in desk.PAGES:
            return super().do_GET()
        name, kind = desk.PAGES[path]
        return self.send(Path(__file__).with_name(name).read_bytes(), kind=kind)


class Desk(desk.Desk):
    def __init__(self, net, stamp, port=8199):
        super().__init__(net, stamp, port)
        self.RequestHandlerClass = Handler


def serve(net, stamp, port):
    with Desk(net, stamp, port) as app:
        print(
            f"Open http://{app.host}/ on this computer. Press Ctrl+C to close.",
            flush=True,
        )
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass
