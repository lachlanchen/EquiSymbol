"""Switch the local desktop only between the two checked installations."""

from pathlib import Path
import argparse
import json
from tools import field_edition as older
from tools.studio_shortcut import CMD


ROOT = older.ROOT
TRIAL = ROOT / "evidence/stream-v1/first-pass"
STAGE = ROOT / ".local/stream-v1/first-pass" / CMD
FILE = ROOT / "tools/ilm-first-pass"
PREVIOUS = "20cb86878027487a43a2fd329b45e16d486a3042e16f6be014bfeb9288b99db2"
PANEL = "77558aed6e004dfdeeb48eb929cd638366a0004e20e25a45cc2117e9d12572bf"


def read(name, pin):
    return json.loads(older.previous.checked(TRIAL / (name + ".json"), pin))


def require(value, reason):
    if not value:
        raise ValueError(reason)


def desktops(pin, restore=False):
    (_, previous), (_, menu) = older.candidates(PREVIOUS, False)
    current = menu.replace(bytes(previous), bytes(STAGE))
    require(current.count(bytes(STAGE)) == 2, "Missing command in desktop entry")
    if not restore:
        panel = read("panel", PANEL)
        install = read("application", pin)
        cold = read("cold", panel["cold"])
        for item, name in [(panel, "panel"), (install, "application"), (cold, "cold")]:
            require(
                item["verified"] and item["stage"] == name,
                "Verification record mismatch",
            )
            for key, h in item["bindings"].items():
                older.previous.checked(ROOT / key, h)
        for k, h in panel["files"].items():
            older.previous.checked(TRIAL / k, h)
        require(
            panel["eligible"]
            and all(panel["criteria"].values())
            and len(cold["paired"]) == 3
            and cold["ratio"] <= 0.85
            and max(cold["paired"]) < 1,
            "Loader did not qualify",
        )
        require(
            install["panel"] == PANEL
            and install["previous"] == PREVIOUS
            and install["ready"]
            and install["batch"]["rows"] == 24
            and install["batch"]["packets"] == 62
            and install["service"]["closed"]
            and install["service"]["cuda"]
            and install["service"]["local_requests"],
            "Incomplete product check",
        )
        require(
            STAGE.is_symlink()
            and STAGE.readlink() == FILE
            and older.digest(FILE) == install["command"],
            "Staged file mismatch",
        )
    return (previous, STAGE), (menu, current)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("verified")
    p.add_argument("--restore", action="store_true")
    o = p.parse_args()
    print(
        json.dumps(
            older.switch(
                Path.home() / ".local",
                *desktops(o.verified, o.restore),
                restore=o.restore,
            )
        )
    )


if __name__ == "__main__":
    main()
