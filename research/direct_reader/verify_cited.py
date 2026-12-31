"""Measure the independent cited deployment, with all legacy bank aliases.

The English receipt binds its original driver. Reuse its isolation,
accounting and measurement functions directly without changing that driver.
"""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import msgpack

from . import study as s
from .study import c
from .verify import (
    guard,
    isolated,
    inputs,
    programs,
    through,
    summary,
    load_size,
    run,
    OLD,
    DIRECT,
)


def main(network, created, source):
    from research.two_questions import study as tw
    from research.turn_memory import study as english
    from . import build as make

    assert network == "cited"
    key = network + "-verify"
    t, b = s.begin(
        key,
        s.path(network + "-build"),
        tw.path("source"),
        s.R / "verify.py",
        s.R / "verify_cited.py",
        s.R / "worker.py",
        tw.R / "emit.py",
        tw.R / "reserve.py",
        english.R / "delivery.py",
        s.E / "follow_page.py",
        s.R / "build.py",
    )
    meta = s.read(network + "-build", created)
    index = s.path(network).resolve()
    spec = c.read(index, meta["index"])
    derived, earlier, old_path = make.catalog(network, meta["release"])
    assert derived == spec and meta["original_manifest"] == str(old_path)
    assert len(earlier) == len(spec["files"]) + len(meta["earlier"])
    # Only the inherited pen reopens this historical descriptor. A clean
    # checkout exposed the transitive read after the two indexes were sealed.
    atlas = Path("evidence/stream-v1/page-encoder/writing/whole-ink/atlas.json")
    ref = "29dd4569ff5dbb6265fdc206dd9bb170924fe25b15a2deb03ed3359dc45e5791"
    assert c.sha(atlas) == ref and str(atlas) not in earlier
    b[str(atlas)] = ref
    supplemental = {str(atlas): dict(bytes=atlas.stat().st_size, sha256=ref)}
    # The old loader resolves the bank relative to the deployed root. These
    # are names for the same inodes. Preserve both names and charge once.
    aliases = {}
    for i in range(8):
        original = Path(spec["parts"][f"word{i}"])
        alias = Path(spec["parts"]["state"]).parent / "course" / original.name
        info = spec["files"][str(original)]
        assert alias.samefile(original) and c.sha(alias) == info["sha256"]
        assert str(alias) not in earlier
        aliases[str(alias)] = str(original)
        b[str(alias)] = info["sha256"]
        supplemental[str(alias)] = info
    meta["earlier"].update(supplemental)
    meta["original_bytes"] += atlas.stat().st_size
    batches, indices = inputs(source)
    first, all_cases = [msgpack.packb(buf, use_bin_type=True) for buf in batches]
    scripts = programs()
    offers = {OLD: [], DIRECT: []}
    long = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        home = Path(tmp).resolve()
        for k in offers:
            isolated(home / k, index, spec, meta, k, scripts)
        guard(home / DIRECT, index, spec, meta)
        for i, order in enumerate(((OLD, DIRECT), (DIRECT, OLD), (OLD, DIRECT))):
            for k in order:
                item = run(home / k, network, k, meta, "first", first)
                offers[k].append(item)
                print(
                    k,
                    "cold",
                    i,
                    round(item["total"], 4),
                    item["first_peak_kib"],
                    flush=True,
                )
        for k in (DIRECT, OLD):
            v = run(home / k, network, k, meta, "all", all_cases)
            long[k] = v
            print(k, "application", through(v), flush=True)
    common = long[OLD]
    assert all(
        x["first"] == common["first"] for group in offers.values() for x in group
    )
    for k in ("first", "unknown", "tensors", "signals"):
        assert long[DIRECT][k] == common[k], k
    stats = {k: summary(v) for k, v in offers.items()}
    outputs = {k: through(v) for k, v in long.items()}
    record = common["tensors"]
    packages = {k: v["software"] for k, v in long.items()}
    sizes = {k: load_size(v) + meta[k + "_bytes"] for k, v in packages.items()}
    lower = sizes[DIRECT] < sizes[OLD] and meta["direct_bytes"] < meta["original_bytes"]
    memory = stats[DIRECT]["first_peak_kib"] <= stats[OLD]["first_peak_kib"]
    no_missing = outputs[DIRECT]["errors"] == 0
    answer = lower and memory and no_missing
    location = s.W / (key + ".gz")
    assert not location.exists()
    files = {location.name: c.rows(location, [long[OLD], long[DIRECT]])}
    assert list(c.consume(location, files[location.name])) == [long[OLD], long[DIRECT]]
    c.verify(scripts)
    for k, v in packages.items():
        for p in v["code"]:
            b[p] = scripts[p]
    # Keep the physical questions, intermediate packets and individual records local.
    condensed = {
        k: [{name: v for name, v in row.items() if name != "first"} for row in group]
        for k, group in offers.items()
    }
    s.finish(
        key,
        t,
        b,
        files=files,
        index=meta["index"],
        network=network,
        build=created,
        source=source,
        summaries=stats,
        output=outputs,
        software=packages,
        cold=condensed,
        tensors=len(record["values"]),
        tensor_identity=c.digest(json.dumps(record, sort_keys=True)),
        parameters=record["count"],
        active=record["parameters"],
        novel=common["unknown"],
        comparisons=587,
        documents=len(indices),
        inherited_only=supplemental,
        shared_inodes=aliases,
        loaded_bytes=sizes,
        guards=["bad_manifest", "missing_asset"],
        verified=True,
        complete=no_missing,
        qualified=answer,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
