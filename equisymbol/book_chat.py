"""Start the ordinary reading room with a separate local reference action."""

import argparse
from pathlib import Path
from time import monotonic

from . import reading_room as ui
from .visual_dialogue import consult, runtime

UI = Path(__file__).with_name("book_chat_ui")


class Handler(ui.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        url = self.path.split("?", 1)[0]
        if url == "/":
            source = (ui.UI / "index.html").read_bytes()
            # The base reader is also available without the licensed books.
            extra = b'<link rel="stylesheet" href="/books.css"><script src="/books.js" defer></script>'
            page = source.replace(b"</head>", extra + b"</head>", 1)
            mime = "text/html"
        elif url in ("/books.css", "/books.js"):
            page = (UI / url[1:]).read_bytes()
            mime = "text/css" if url.endswith(".css") else "text/javascript"
        else:
            return super().do_GET()
        self.begin(200, mime, len(page))
        self.wfile.write(page)


def display(result):
    """Do not send a substitute page if the title never finished."""
    record, assets = result.export()
    response = dict(
        status=result.status, proposed=result.title.text, lookup_s=result.elapsed
    )
    if result.sheet is not None:
        response.update(
            title=result.table.title,
            image=ui.encoded(assets["entry.png"]),
            boxes=list(result.boxes),
            labels=[s.label for s in result.table.rows],
            credits=[
                [
                    {
                        key: str(addr[key])
                        for key in (
                            "source",
                            "stage",
                            "title",
                            "id",
                            "location",
                            "field",
                        )
                        if key in addr
                    }
                    for addr in item["addresses"]
                ]
                for item in record["rows"]
            ],
            rows=dict(kind="glyphs", value=ui.encoded(assets["rows.eqg"])),
            pixels=record["sheet"],
        )
    return response


class Room(ui.Room):
    def __init__(self, port, reader):
        super().__init__(port, reader.model)
        self.RequestHandlerClass = Handler
        self.books = reader

    def dispatch(self, key, msg, send):
        if msg["op"] != "consult":
            return super().dispatch(key, msg, send)
        with self.running:
            if key not in self.tabs:
                raise ValueError("Open a conversation first.")
            stamp, chat = self.tabs[key]
            if (
                stamp + 1200 < monotonic()
                or msg.get("tab") != chat.token
                or msg.get("revision") != chat.revision
            ):
                raise ValueError("Conversation changed. Start again.")
            if msg.get("page") is not None or msg.get("follow"):
                raise ValueError(
                    "Open a reference for a new question without an attachment."
                )
            with self.model.lock:
                q = ui.unpack(self.model, msg["question"])
                found = self.books.find(q)
                send(dict(event="evidence", source=display(found)))
                if found.sheet is None:
                    return dict(**chat.state, miss=True)
                # Use the same grammar, positions and history as a user-supplied page.
                answer = chat.process(
                    dict(msg, op="ask", page=ui.packet(found.sheet), follow=False), send
                )
                if chat.page != found.sheet:
                    raise ArithmeticError("Wrong page reached the writer.")
                self.tabs[key] = monotonic(), chat
                return answer


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=runtime.ARMS, default="predict")
    p.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    p.add_argument("--port", type=int, default=8193)
    p.add_argument(
        "--expanded",
        action="store_true",
        help="Include the local interactive character edition",
    )
    a = p.parse_args(argv)
    if not 1024 <= a.port <= 65535:
        p.error("Use a port from 1024 through 65535")
    with runtime.machine(a.device) as device:
        model = runtime.load(a.model, device=device)
        with consult.Books(model, expanded=a.expanded) as reader, Room(
            a.port, reader
        ) as server:
            print(f"EquiSymbol · http://127.0.0.1:{a.port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
