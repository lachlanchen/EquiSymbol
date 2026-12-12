import json
from pathlib import Path
import pytest
from radial.stream_image_dictionary import main, read

PIX = Path("evidence/stream-v1/ancient/outside/")


def test_lookup_without_addresses(tmp_path):
    bank = [PIX / f"{k}-gold.png" for k in ["first", "win", "loss"]]
    query = [PIX / f"{k}-source.png" for k in ["win", "first"]]
    out = tmp_path / "a"
    main(["--bank", *map(str, bank), "--query", *map(str, query), "--out", str(out)])
    rec = json.loads((out / "match.json").read_bytes())
    assert [r["index"] for r in rec["positions"]] == [1, 0]
    assert read([out / "source-000.png"]) == read(query)
    assert read([out / "selected-000.png"]) == read([bank[1], bank[0]])
    with pytest.raises(FileExistsError):
        main(["--bank", str(bank[0]), "--query", str(query[0]), "--out", str(out)])
    p = tmp_path / "bank.png"
    p.write_bytes(read(bank).framed())
    main(
        [
            "--bank",
            str(p),
            "--query",
            str(out / "source-000.png"),
            "--values",
            *map(str, bank[::-1]),
            "--out",
            str(tmp_path / "b"),
        ]
    )
    assert read([tmp_path / "b" / "selected-000.png"]) == read([bank[1], bank[2]])
