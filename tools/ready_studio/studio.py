"""Use a single local form. A larger writer is restored only on first use."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
from threading import Thread
from page import augment
from runtime import Ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    from equisymbol.glyph_studio import profile, session

    profile.enable()
    from equisymbol.glyph_studio.serve import Interface, server
    from research.vision_paths import ilm_root

    if Path(profile.__file__).resolve().parents[2] != Path.cwd():
        raise RuntimeError("Choose the separate, installed edition")
    ilm_root()  # Refuse a private lock different from the training process.

    class Page(Interface):
        def send(self, typ, raw):
            return super().send(typ, augment(typ, raw))

    app = Ready(session, profile.DRAWINGS)
    try:
        with server.service.Local(app, args.port) as http:
            http.RequestHandlerClass = Page
            host = Thread(target=http.serve_forever, args=(0.1,))
            host.start()
            try:
                address = http.url + "/"
                print("EquiSymbol · Glyph Studio    " + address, flush=True)
                print("Quick quote uses the CPU. Press Ctrl+C to close.", flush=True)
                if not args.no_open:
                    try:
                        subprocess.Popen(
                            ["xdg-open", address],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    except OSError:
                        print("Open this local address on the workstation.", flush=True)
                while True:
                    signal.pause()
            except KeyboardInterrupt:
                pass
            finally:
                http.shutdown()
                host.join()
                with http.lock:
                    pass
    finally:
        app.close()
        import torch

        print(
            "Studio closed. CUDA initialized:", torch.cuda.is_initialized(), flush=True
        )


if __name__ == "__main__":
    os.umask(0o077)
    main()
