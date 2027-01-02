"""Run the staged desktop executable from outside either checkout.

This process owns its single short-lived browser. The only GPU owner is the
foreground app under test. Keep benchmark answers private.
"""

from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from tools import studio_on_demand as prior
from research.ready_studio import workspace as clients
from equisymbol.field_studio.release import ACTIVE
from . import browser, trial
from .trial import c, E, W


def load_trial(pin):
    issued = c.read(E / "trial.json", pin)
    origin = trial.current(issued["release"])
    assert issued["verified"] and issued["enabled"] == origin["enabled"]
    assert issued["web"]["errors"] == 0 and not issued["web"]["network"].get("other")
    assert set(issued["protected"]) == set(origin["application"])
    c.verify(issued["bindings"])
    start = c.read(E / "cpu.json", issued["control"])
    c.verify(start["bindings"])
    assert start["verified"] and start["release"] == issued["release"]
    assert issued["allocated"] <= 18 << 30
    return issued, start


def assets_of(issued):
    return {
        k: c.check(E / "trial" / k, v).read_bytes()
        for k, v in issued["assets"].items()
        if k.startswith("ink-") and k.endswith(".png")
    }


def terminal(alias):
    # Reuse the same example file from a non-project cwd.
    with TemporaryDirectory(dir=W.resolve()) as root:
        result = subprocess.run(
            [alias, "--help"], cwd=root, capture_output=True, check=True, timeout=60
        )
        for action, on in ACTIVE.flags().items():
            assert (b"--" + action.encode() in result.stdout) == on
        paths = [
            "--quick",
            "--text",
            clients.NOTICES[0][0],
            "--question",
            clients.NOTICES[0][1],
        ]
        quick = subprocess.run(
            [alias, *paths], cwd=root, capture_output=True, timeout=180
        )
        if quick.returncode:
            print(quick.stderr.decode()[-420:], flush=True)
        quick.check_returncode()
        import json

        receipt = json.loads(quick.stdout)
        assert receipt["trace"]["writer_loaded"] is False
        assert receipt["trace"]["method"] == "small"
        return dict(
            help=c.digest(result.stdout),
            text=receipt["text"],
            bounds=receipt["trace"]["bounds"],
        )


def run(pin):
    issued, first = load_trial(pin)
    _, clock, b = trial.begin("installed", issued["release"])
    b.update(c.pins([E / "trial.json", E / "cpu.json", Path("tools/field_edition.py")]))
    exe = Path("tools/ilm-field-studio").resolve()
    staged = W.resolve() / prior.old.CMD
    if not staged.is_symlink():
        staged.symlink_to(exe)
    assert staged.readlink() == exe and os.access(staged, os.X_OK)
    activation = terminal(staged)
    expected = first["check"]["desktop"]
    assert (
        activation["text"] == expected["text"]
        and activation["bounds"] == expected["bounds"]
    )
    fields = {}
    assets = assets_of(issued)
    passed = {}
    quick = {}
    with clients.actual(staged, fields) as (br, url, _):
        for i, lang in enumerate(("en", "zh")):
            with clients.page(br, url, lang, fields) as pg:
                browser.menu(pg, ACTIVE)
                _, basic = clients.simple(pg, i)
                assert (
                    basic["reused"] == first["check"][("desktop", "phone")[i]]["reused"]
                )
                quick[lang] = basic
        with clients.page(br, url, "en", fields) as pg:
            passed = browser.test_page(
                pg, "installed", assets, issued["samples"], ACTIVE
            )
            assert set(passed["checked"]) == set(issued["samples"])
    assert fields["cuda"] and fields["closed"] and fields["local_requests"]
    trial.close(
        clock,
        "installed",
        b,
        {k: v for k, v in assets.items() if k.startswith("installed-")},
        cli=activation,
        service=fields,
        compared=passed,
        quick=quick,
        trial=pin,
        command=c.digest(staged.read_bytes()),
        enabled=ACTIVE.flags(),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
