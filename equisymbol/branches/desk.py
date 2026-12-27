"""Read printed questions on localhost, with or without visible alternatives."""

import argparse
from pathlib import Path
import json
import os
import torch
from equisymbol.ink_span import desk
from equisymbol.quotes import restore as intervals, web
from . import sheet
from .__main__ import restore


class Handler(web.Handler):
    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send({}, 403)
        route = self.path.split("?")[0]
        if route == "/choice/model":
            return self.send(self.server.choices[1])
        if route in ("/choose", "/choice.css", "/choice.js"):
            name, typ = {
                "/choose": ("choice.html", "text/html"),
                "/choice.css": ("choice.css", "text/css"),
                "/choice.js": ("choice.js", "text/javascript"),
            }[route]
            return self.send(
                Path(__file__).with_name(name).read_bytes(),
                kind=typ + "; charset=utf-8",
            )
        if route == "/":
            # Keep the original reader unchanged. Add only a link to this desk.
            html = Path(web.__file__).with_name("desk.html").read_text()
            if 'class="controls"' not in html:
                return super().do_GET()
            link = "/choose?lang=en" if "lang=en" in self.path else "/choose"
            return self.send(
                html.replace(
                    '<div class="controls">',
                    '<div class="controls"><a data-en="Multiple choice" href="'
                    + link
                    + '">选择题</a>',
                    1,
                ).encode(),
                kind="text/html; charset=utf-8",
            )
        super().do_GET()

    def do_POST(self):
        if self.path != "/choice":
            return super().do_POST()
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != "http://" + self.server.host
            or self.headers.get_content_type() != "application/json"
            or self.headers.get("Transfer-Encoding")
            or len(self.headers.get_all("Content-Length", [])) != 1
        ):
            return self.send({}, 403)
        try:
            size = int(self.headers["Content-Length"])
        except ValueError:
            size = -1
        if not 0 < size <= desk.MAXIMUM:
            return self.send({}, 413)
        if not self.server.lock.acquire(False):
            return self.send({}, 429)
        try:
            body = json.loads(self.rfile.read(size))
            answer = sheet.respond(*self.server.choices, body)
        except (
            KeyError,
            ValueError,
            TypeError,
            AttributeError,
            RecursionError,
            OSError,
            OverflowError,
            IndexError,
        ):
            return self.send({}, 400)
        except Exception as err:
            print("Could not read sheet", type(err).__name__, flush=True)
            return self.send({}, 500)
        finally:
            self.server.lock.release()
        self.send(answer)


def opened(quote="empty", port=8199, *, study=False, arm="full"):
    reader, details = restore(arm, study=study)
    net, stamp = intervals(quote, study=study)
    common = getattr(net, "net", net)
    if details["eye"] != stamp["visual"]:
        raise ValueError("The two readers need the same camera")
    reader.model.optical = common.optical
    app = web.Desk(net, stamp, port)
    app.RequestHandlerClass = Handler
    app.choices = (reader, details)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", choices=["whole", "empty"], default="empty")
    parser.add_argument("--arm", choices=("full", "shared", "repeat"), default="full")
    parser.add_argument("--port", type=int, default=8199)
    parser.add_argument(
        "--study",
        action="store_true",
        help="Include research comparisons in this local session",
    )
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    with opened(args.reader, args.port, study=args.study, arm=args.arm) as app:
        print(
            f"Open http://{app.host}/ or http://{app.host}/choose on this computer. Ctrl+C to close.",
            flush=True,
        )
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
