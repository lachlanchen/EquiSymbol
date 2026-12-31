"""Release four unchanged responses to two of the constructed office tasks."""

import base64
from .study import c, BASE, WORK
from .check import check_packet


def main():
    original = c.read(
        BASE / "8b.json",
        "9b8ec362444d441e5d41583ae8fdabb628c3f66eb24835dd572640504457b611",
    )
    result = c.read(
        BASE / "result.json",
        "13d6f5ec878f6acae1d82c1c277bf13b2f2d1565e5651da6f0411393643fc863",
    )
    valid = c.read(
        BASE / "check.json",
        "0a05f3b49a6fe40878298be0f74ce257dafc624e32547ceab6cc293c14a28213",
    )
    inputs = c.read(
        BASE / "inputs.json",
        "da9f6cdfc32eafc645fe0e629bcd0fc43624d9f107f8defdff288204cac4597e",
    )
    assert valid["verified"] and valid["result"] == c.sha(BASE / "result.json")
    c.check(BASE / "poster.png", inputs["art"]["poster"])
    cases = {x["name"]: x["turns"] for x in result["systems"]["8b"]["threads"]}

    def save(name, payload):
        p = BASE / "specimens" / name
        if not p.exists():
            c.install(p, lambda stream: stream.write(payload))
        assert p.read_bytes() == payload
        return c.sha(p)

    selected = {}
    for row in c.consume(WORK / "8b.jsonl.gz", original["archive"]):
        name = row["name"]
        if row["set"] != "office" or name not in ("poster", "purchase"):
            continue
        k = row["turn"]
        label = name + str(k + 1)
        photo = row["images"]["answer"]
        reply = row["reading"]["reply"]
        surface = check_packet(photo, reply["answer"])
        assert (
            cases[name][k]["answer"] == surface == reply["text"]
            and reply["stop"] == "eos"
        )
        assert label not in selected
        selected[label] = dict(
            text=surface,
            png=save(label + ".png", base64.b64decode(photo["png"], validate=True)),
            eqg=save(label + ".eqg", base64.b64decode(photo["eqg"], validate=True)),
            accepted=cases[name][k]["accepted"],
        )
    assert len(selected) == 4
    data = dict(
        examples=selected,
        result=c.sha(BASE / "result.json"),
        archive=original["archive"],
        source=inputs["art"]["poster"],
        reader=c.sha(BASE / "8b.json"),
    )
    path = BASE / "specimens.json"
    if not path.exists():
        c.save(path, data)
    assert c.read(path) == data
    print(c.sha(path))


if __name__ == "__main__":
    main()
