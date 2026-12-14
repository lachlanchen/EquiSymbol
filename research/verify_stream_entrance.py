"""Replay image identity, clipped latent positions and actual generated pixels before the reference join."""

from hashlib import sha256
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np
from radial.stream_codec import START, USER, ASSISTANT, END, LIMIT
from radial.stream_selection_base import lexicon
from research import emit_stream_entrance as native
from research import verify_stream_reading_transfer as old
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

HERE = "research/verify_stream_entrance.py"
VERIFY = native.PUBLIC / "confirmation.json"


def measures(paths, records):
    sigma = np.memmap(native.FOLDER / "means.f32", mode="r", dtype="<f4")
    entries = {}
    left = 0
    for v in records:
        k = v["packet"]
        assert k not in entries and paths[k].fingerprint == v["pixels"]
        assert len(v["counts"]) == len(paths[k]) and all(0 <= i <= 4 for i in v["counts"])
        n = sum(v["counts"])
        assert n == len(v["top"]) and all(0 <= id_ < LIMIT for id_ in v["top"])
        assert v["offset"] == 4 * left
        m = sigma[left : left + 640 * n].reshape(n, 640)
        assert np.isfinite(m).all() and sha256(m.tobytes()).hexdigest() == v["mean"]
        entries[k] = (v["top"], m)
        left += 640 * n
    assert left == len(sigma) and set(entries) == set(paths)
    return entries


def replay(codec, articles, rows, slots):
    table = {a["id"]: a for a in articles}
    prompts = {}
    i = 0
    for item in articles:
        reading = item["task"] == "read"
        for j, expected in enumerate(item["prompts"]):
            for arm in native.READ if reading else native.MATS:
                row = rows[i]
                assert (row["index"], row["id"], row["number"], row["arm"], row["task"]) == (
                    i,
                    item["id"],
                    j,
                    arm,
                    item["task"],
                )
                i += 1
                alternative = arm.endswith("-swapped")
                src = (table[item["donor"]] if alternative else item)["print"]
                if arm.endswith("-clean") or arm.endswith("-noisy"):
                    src = item["camera"][arm.split("-")[1]]["file"]
                if arm == "segmented":
                    src = None
                q = item["ask"][j] if arm.endswith("-both") else None
                assert (row["source"], row["question"]) == (src, q)
                if src is None and arm != "segmented":
                    assert row["answer"] is None
                    continue
                content = []
                extra = []

                def field(address, text):
                    if address is None:
                        content.extend(codec.encode(text))
                    elif arm.startswith("mean"):
                        vectors = slots[address][1]
                        extra.append((len(content), vectors))
                        content.extend([0] * len(vectors))
                    else:
                        content.extend(slots[address][0])

                if reading:
                    field(src, item["source"])
                    field(None, "\n")
                    field(q, item["questions"][j])
                    field(
                        None,
                        "\n"
                        + (
                            "Answer briefly using the passage."
                            if item["lang"] == "en"
                            else "请根据原文简短回答。"
                        ),
                    )
                else:
                    field(
                        None,
                        ("Translate into English." if item["lang"] == "en" else "请翻译成中文。") + "\n",
                    )
                    field(src, item["source"])
                room = 1024 - 4 - native.CAP[item["task"]]
                lost = max(0, len(content) - room)
                ids = [START, USER] + content[-room:] + [END, ASSISTANT]
                assert row["lost"] == lost and row["prefix"]["ids"] == ids
                spans = []
                for index, m in extra:
                    cut = m[max(0, lost - index) :]
                    if len(cut):
                        spans.append(
                            dict(
                                left=2 + max(0, index - lost),
                                n=len(cut),
                                digest=sha256(cut.tobytes()).hexdigest(),
                            )
                        )
                assert row["prefix"]["clips"] == spans
                assert row["answer"] == str(i - 1)
                prompts[row["answer"]] = (ids, item["task"])
    assert i == len(rows)
    return prompts


def confirmed(pin, check):
    if not __debug__ or sha(VERIFY) != check:
        raise ValueError("Confirm every generated visual reply first")
    m = read(VERIFY)
    assert m["freeze"] == pin and m["implementation"] == sha(HERE) and m["old_check"] == native.OLD_CHECK
    return native.verify(pin)


def main(pin):
    start = perf_counter()
    unit = cpu()
    if VERIFY.exists():
        raise FileExistsError("Preserve this verification")
    x, articles, rows, replies, records = native.verify(pin)
    codec, joint = lexicon()
    prior, units, *_ = old.confirmed(native.CONTROL, native.OLD_CHECK)
    assert units == articles and prior["selected"] == "field"
    bank = native.inputs.load_ink(joint, articles)
    index = measures(bank, records)
    prompts = replay(codec, articles, rows, index)
    unique = set()
    count = 0
    with ZipFile(native.FOLDER / "pixels.zip") as archive:
        for r in replies:
            ids, task = prompts.pop(r["key"])
            assert task == r["task"]
            count += old.check_reply(archive, joint.alphabet, joint, r | dict(prompt=ids))
            unique.add(r["wire"])
        assert sorted(unique) == sorted(archive.namelist()) and not prompts
    assert len(rows) == 5064 and sum(len(v[0]) for v in index.values()) == x["counts"]["vectors"]
    write(
        VERIFY,
        dict(
            freeze=pin,
            implementation=sha(HERE),
            old_check=native.OLD_CHECK,
            requests=len(rows),
            replies=len(replies),
            unique=len(unique),
            cells=count,
            cost=receipt(unit, start),
        ),
    )
    print(sha(VERIFY), len(unique), count, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
